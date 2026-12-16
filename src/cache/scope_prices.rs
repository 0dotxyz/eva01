//! Scope entries eva prices from Pyth Lazer, ahead of the chain.
//!
//! Scope's own crank refreshes the entries marginfi reads about once a minute, while Lazer signs a
//! new price every second. eva writes each Lazer price into the cached Scope account as the entry
//! Scope would write, and keeps the chain's account apart, as it does for Pyth feeds: an account
//! is evaluated on both, and a liquidation that needs a newer price refreshes the entry in its
//! bundle (`PythPusher`) from the signed message kept here.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicI64, AtomicU64, Ordering},
        Arc, Mutex, RwLock,
    },
};

use marginfi_type_crate::pdas::SCOPE_PROGRAM_ID;
use scope_mocks::state::{ScopeDatedPrice, SCOPE_ORACLE_PRICES_DISCRIMINATOR};
use solana_account::Account;
use solana_clock::Clock;
use solana_pubkey::Pubkey;

use crate::utils::pyth_lazer::{
    feed_update_us_of, lazer_entries, lazer_storage, LazerEntry, LazerStorage, LazerUpdate,
    ScopeAccounts,
};

/// An `OraclePrices` account: discriminator, mappings account, then 512 dated prices.
const ENTRIES_AT: usize = 8 + 32;
const ENTRY_LEN: usize = std::mem::size_of::<ScopeDatedPrice>();
const ENTRIES: usize = 512;
const PRICES_LEN: usize = ENTRIES_AT + ENTRIES * ENTRY_LEN;

/// A Scope entry eva prices from Lazer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeFeed {
    pub scope: ScopeAccounts,
    pub entry: u16,
    pub lazer: LazerEntry,
}

/// One entry's refresh: the update it posts, the entry as Scope writes it from the chain's, and
/// the Lazer treasury the verification pays.
#[derive(Clone, Debug)]
pub struct ScopeRefresh {
    pub feed: ScopeFeed,
    pub update: LazerUpdate,
    pub price: ScopeDatedPrice,
    pub treasury: Pubkey,
}

/// A Scope prices account marginfi banks read: its mappings account, and the entries the banks
/// read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopeSource {
    pub prices: Pubkey,
    pub mappings: Pubkey,
    pub entries: Vec<u16>,
}

/// The slot an account was read at. Of two reads of one slot the later to arrive is taken: a
/// Geyser connection delivers a slot's writes in order, and a replay re-delivers them in order.
pub type ReadAt = u64;

/// What decides the entries eva refreshes from Lazer, as read so far.
#[derive(Default)]
struct ScopeConfig {
    /// Each source's TWAP account, which a refresh writes too.
    twaps: HashMap<Pubkey, Pubkey>,
    /// Each mappings account's data, and when it was read.
    mappings: HashMap<Pubkey, (ReadAt, Vec<u8>)>,
    /// The Lazer program's storage (`None` unreadable), and when it was read.
    lazer: Option<(ReadAt, Option<LazerStorage>)>,
}

/// What hasn't been read yet (`ScopePrices::missing`).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct MissingConfig {
    /// Sources whose TWAP account isn't known.
    pub twaps: Vec<(Pubkey, Pubkey)>,
    pub mappings: Vec<Pubkey>,
    pub lazer_storage: bool,
}

/// How far ahead of wall time a Lazer message may be dated (µs).
const MAX_MESSAGE_LEAD_US: u64 = 5_000_000;

/// A time before which no cached Lazer price lapses; `i64::MIN` while unsettled. None can lapse
/// until a storage is read.
struct TrustedBefore(AtomicI64);

impl Default for TrustedBefore {
    fn default() -> Self {
        Self(AtomicI64::new(i64::MAX))
    }
}

#[derive(Default)]
pub struct ScopePrices {
    /// Set once at startup.
    sources: Vec<ScopeSource>,
    config: RwLock<ScopeConfig>,
    /// The entries eva prices from Lazer, as the config stands.
    feeds: RwLock<Vec<ScopeFeed>>,
    /// Bumped whenever `feeds` changes.
    generation: AtomicU64,
    /// Each Scope prices account as the chain holds it, and when it was read.
    onchain: RwLock<HashMap<Pubkey, (ReadAt, Account)>>,
    /// The newest update each entry (prices account, index) takes.
    newest: RwLock<HashMap<(Pubkey, u16), Arc<LazerUpdate>>>,
    /// Before this time, every Lazer price cached is signed by a key the storage trusts. Reset
    /// when the storage changes, until the cache is rebuilt on it (`trust_settled`).
    trusted_before: TrustedBefore,
    /// Held while `trusted_before` is written, so a cutoff from one storage never replaces the
    /// reset for the next.
    trust_written: Mutex<()>,
}

impl ScopePrices {
    pub fn set_sources(&mut self, sources: Vec<ScopeSource>) {
        self.sources = sources;
    }

    pub fn sources(&self) -> &[ScopeSource] {
        &self.sources
    }

    /// Whether entry `index` of `prices` is among the sources eva prices from Lazer.
    pub fn covers(&self, prices: &Pubkey, index: u16) -> bool {
        self.sources
            .iter()
            .any(|source| source.prices == *prices && source.entries.contains(&index))
    }

    /// The mappings accounts of every source, which decide the feeds.
    pub fn mappings_accounts(&self) -> Vec<Pubkey> {
        let mut mappings: Vec<Pubkey> = self.sources.iter().map(|s| s.mappings).collect();
        mappings.sort_unstable();
        mappings.dedup();
        mappings
    }

    /// What is still to be read before every source is priced from Lazer.
    pub fn missing(&self) -> MissingConfig {
        let config = self.config.read().unwrap_or_else(|e| e.into_inner());
        MissingConfig {
            twaps: self
                .sources
                .iter()
                .filter(|s| !config.twaps.contains_key(&s.prices))
                .map(|s| (s.prices, s.mappings))
                .collect(),
            mappings: self
                .mappings_accounts()
                .into_iter()
                .filter(|m| !config.mappings.contains_key(m))
                .collect(),
            lazer_storage: !matches!(config.lazer, Some((_, Some(_)))),
        }
    }

    /// Takes `twaps` as the TWAP account of the source at `prices`. The prices accounts whose
    /// feeds changed.
    pub fn set_twaps(&self, prices: &Pubkey, twaps: Pubkey) -> Vec<Pubkey> {
        let mut config = self.config.write().unwrap_or_else(|e| e.into_inner());
        config.twaps.insert(*prices, twaps);
        self.derive_feeds(&config)
    }

    /// Takes the mappings account at `address` as read at `at`, unless a later read was taken.
    /// The prices accounts whose feeds changed.
    pub fn update_mappings(&self, address: &Pubkey, data: &[u8], at: ReadAt) -> Vec<Pubkey> {
        let mut config = self.config.write().unwrap_or_else(|e| e.into_inner());
        if config
            .mappings
            .get(address)
            .is_some_and(|(read, _)| *read > at)
        {
            return Vec::new();
        }
        config.mappings.insert(*address, (at, data.to_vec()));
        self.derive_feeds(&config)
    }

    /// Takes the Lazer storage account as read at `at`, unless a later read was taken; whether
    /// what it says changed. Unreadable, no refresh is built.
    pub fn update_lazer_storage(&self, data: &[u8], at: ReadAt) -> bool {
        let _trust = self.trust_written.lock().unwrap_or_else(|e| e.into_inner());
        let mut config = self.config.write().unwrap_or_else(|e| e.into_inner());
        if config.lazer.as_ref().is_some_and(|(read, _)| *read > at) {
            return false;
        }
        let storage = lazer_storage(data)
            .inspect_err(|e| log::warn!("Lazer storage: {e}"))
            .ok();
        let changed = config.lazer.as_ref().map(|(_, known)| known) != Some(&storage);
        config.lazer = Some((at, storage));
        if changed {
            self.trusted_before.0.store(i64::MIN, Ordering::Release);
        }
        changed
    }

    fn lazer_storage(&self) -> Option<LazerStorage> {
        self.config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .lazer
            .as_ref()
            .and_then(|(_, storage)| storage.clone())
    }

    /// Recomputes the feeds from `config`: a source's entries priced from Lazer once its TWAP
    /// account and mappings are known. Unreadable mappings price nothing: no refresh is built on a
    /// guess. The prices accounts whose feeds changed.
    fn derive_feeds(&self, config: &ScopeConfig) -> Vec<Pubkey> {
        let mut feeds = self.feeds.write().unwrap_or_else(|e| e.into_inner());
        let mut changed = Vec::new();
        for source in &self.sources {
            let mut new: Vec<ScopeFeed> = match (
                config.twaps.get(&source.prices),
                config.mappings.get(&source.mappings),
            ) {
                (Some(twaps), Some((_, data))) => lazer_entries(data, &source.entries)
                    .inspect_err(|e| log::warn!("Scope mappings {}: {e}", source.mappings))
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(entry, lazer)| ScopeFeed {
                        scope: ScopeAccounts {
                            prices: source.prices,
                            mappings: source.mappings,
                            twaps: *twaps,
                        },
                        entry,
                        lazer,
                    })
                    .collect(),
                _ => Vec::new(),
            };
            new.sort_by_key(|feed| feed.entry);
            let old: Vec<ScopeFeed> = feeds
                .iter()
                .filter(|feed| feed.scope.prices == source.prices)
                .copied()
                .collect();
            if old != new {
                feeds.retain(|feed| feed.scope.prices != source.prices);
                feeds.extend(new);
                changed.push(source.prices);
            }
        }
        if !changed.is_empty() {
            self.generation.fetch_add(1, Ordering::Relaxed);
        }
        changed
    }

    pub fn feeds(&self) -> Vec<ScopeFeed> {
        self.feeds.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    pub fn feed(&self, prices: &Pubkey, entry: u16) -> Option<ScopeFeed> {
        self.feeds
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|feed| feed.scope.prices == *prices && feed.entry == entry)
            .copied()
    }

    /// Records that the chain holds `account`, a Scope prices account, at `address` as read at
    /// `at`; whether it is the latest read (a replayed earlier one isn't).
    pub fn record_onchain(&self, address: Pubkey, account: &Account, at: ReadAt) -> bool {
        if !is_scope_prices(account) {
            return false;
        }
        // Copied before the lock, which evaluations read under.
        let account = account.clone();
        let mut onchain = self.onchain.write().unwrap_or_else(|e| e.into_inner());
        if onchain.get(&address).is_some_and(|(read, _)| *read > at) {
            return false;
        }
        onchain.insert(address, (at, account));
        true
    }

    /// Forgets the chain's copy of the account at `address`, if any.
    pub fn forget_onchain(&self, address: &Pubkey) {
        let known = self
            .onchain
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(address);
        if known {
            self.onchain
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(address);
        }
    }

    /// Entry `index` of the chain's prices account at `address`.
    pub fn onchain_entry(&self, address: &Pubkey, index: u16) -> Option<ScopeDatedPrice> {
        let onchain = self.onchain.read().unwrap_or_else(|e| e.into_inner());
        entry(&onchain.get(address)?.1, index)
    }

    pub fn onchain(&self, address: &Pubkey) -> Option<Account> {
        self.onchain
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(address)
            .map(|(_, account)| account.clone())
    }

    /// Keeps `update`, signed by a key the Lazer storage trusts, for each entry on its feed that
    /// takes it and holds none newer, and drops the kept updates whose signer the storage no
    /// longer trusts; the feeds whose update changed. An entry that refuses an update keeps the
    /// last it took.
    pub fn record_update(&self, update: LazerUpdate, now_us: u64) -> Vec<u32> {
        let Some(storage) = self.lazer_storage() else {
            return Vec::new();
        };
        // Trust is judged at the later of the message's time and `now_us` (wall time), as lapses
        // are (`drop_lapsed`).
        let now = i64::try_from(update.payload_us.max(now_us) / 1_000_000).unwrap_or(i64::MAX);
        // A message from the future, or a feed updated after its message was sent, is malformed,
        // and would outrank every later one.
        let valid = update.payload_us <= now_us.saturating_add(MAX_MESSAGE_LEAD_US)
            && update
                .feed_update_us
                .is_some_and(|changed| changed <= update.payload_us)
            && storage.trusts(&update.signer, now);
        let takers: Vec<(Pubkey, u16)> = if valid {
            self.feeds
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|feed| feed.lazer.feed_id == update.feed_id)
                .filter(|feed| update.accepted_price(&feed.lazer).is_some())
                .map(|feed| (feed.scope.prices, feed.entry))
                .collect()
        } else {
            Vec::new()
        };
        let mut newest = self.newest.write().unwrap_or_else(|e| e.into_inner());
        let mut changed: Vec<u32> = Vec::new();
        newest.retain(|_, kept| {
            let trusted = storage.trusts(&kept.signer, now);
            if !trusted {
                changed.push(kept.feed_id);
            }
            trusted
        });
        let update = Arc::new(update);
        for taker in takers {
            if newest.get(&taker).is_none_or(|known| {
                known.feed_id != update.feed_id || known.feed_update_us < update.feed_update_us
            }) {
                changed.push(update.feed_id);
                newest.insert(taker, update.clone());
            }
        }
        drop(newest);
        changed.sort_unstable();
        changed.dedup();
        if !changed.is_empty() {
            let _trust = self.trust_written.lock().unwrap_or_else(|e| e.into_inner());
            // Unless the storage changed and the cache isn't rebuilt on it yet.
            if self.trusted_before.0.load(Ordering::Acquire) != i64::MIN {
                self.store_trust_cutoff();
            }
        }
        changed
    }

    /// The prices account at `address` rebuilt from the chain's, when a Lazer price eva may have
    /// cached for it is signed by a key no longer trusted at `clock` (trust lapses with time,
    /// without an update to rebuild on).
    pub fn rebuilt_if_lapsed(&self, address: &Pubkey, clock: &Clock) -> Option<Account> {
        if clock.unix_timestamp < self.trusted_before.0.load(Ordering::Acquire)
            || !self.sources.iter().any(|source| source.prices == *address)
        {
            return None;
        }
        let storage = self.lazer_storage();
        let lapsed = {
            let newest = self.newest.read().unwrap_or_else(|e| e.into_inner());
            self.feeds
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|feed| feed.scope.prices == *address)
                .filter_map(|feed| newest.get(&(feed.scope.prices, feed.entry)))
                .any(|update| {
                    !storage
                        .as_ref()
                        .is_some_and(|s| s.trusts(&update.signer, clock.unix_timestamp))
                })
        };
        if !lapsed {
            return None;
        }
        let onchain = self.onchain(address)?;
        Some(
            self.with_newest(address, &onchain, clock)
                .unwrap_or(onchain),
        )
    }

    /// Marks the cache rebuilt on the Lazer storage as it stands.
    pub fn trust_settled(&self) {
        let _trust = self.trust_written.lock().unwrap_or_else(|e| e.into_inner());
        self.store_trust_cutoff();
    }

    fn store_trust_cutoff(&self) {
        let storage = self.lazer_storage();
        let newest = self.newest.read().unwrap_or_else(|e| e.into_inner());
        self.trusted_before
            .0
            .store(trust_cutoff(storage.as_ref(), &newest), Ordering::Release);
    }

    /// Drops the kept updates whose signer's trust lapsed by `now`, without a Lazer message to
    /// purge them on, leaving the cache to rebuild (`trust_unsettled`); whether any was.
    pub fn drop_lapsed(&self, now: i64) -> bool {
        let cutoff = self.trusted_before.0.load(Ordering::Acquire);
        if cutoff == i64::MIN || now < cutoff {
            return false;
        }
        let storage = self.lazer_storage();
        let _trust = self.trust_written.lock().unwrap_or_else(|e| e.into_inner());
        let mut newest = self.newest.write().unwrap_or_else(|e| e.into_inner());
        let kept = newest.len();
        newest.retain(|_, update| {
            storage
                .as_ref()
                .is_some_and(|storage| storage.trusts(&update.signer, now))
        });
        let dropped = newest.len() != kept;
        if dropped {
            self.trusted_before.0.store(i64::MIN, Ordering::Release);
        }
        dropped
    }

    /// Whether the cache awaits a rebuild on the Lazer storage (`trust_settled`).
    pub fn trust_unsettled(&self) -> bool {
        self.trusted_before.0.load(Ordering::Acquire) == i64::MIN
    }

    /// The bytes of entry `index` of the chain's prices account at `address`.
    pub fn onchain_entry_bytes(&self, address: &Pubkey, index: u16) -> Option<Vec<u8>> {
        let onchain = self.onchain.read().unwrap_or_else(|e| e.into_inner());
        entry_bytes(&onchain.get(address)?.1, index)
    }

    /// Whether `refresh` still posts as it did when sized: its entry mapped to the same feed, its
    /// treasury the storage's, and its message signed by a key the storage trusts at `clock`.
    pub fn still_posts(&self, refresh: &ScopeRefresh, clock: &Clock) -> bool {
        self.feed(&refresh.feed.scope.prices, refresh.feed.entry) == Some(refresh.feed)
            && self.lazer_storage().is_some_and(|storage| {
                storage.treasury == refresh.treasury
                    && storage.trusts(&refresh.update.signer, clock.unix_timestamp)
            })
    }

    /// The refresh of `feed` at its newest update, when the chain's entry is behind it and Scope
    /// would take it.
    pub fn refresh(&self, feed: &ScopeFeed, clock: &Clock) -> Option<ScopeRefresh> {
        let update = self
            .newest
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(feed.scope.prices, feed.entry))
            .filter(|update| update.feed_id == feed.lazer.feed_id)
            .cloned()?;
        let storage = self.lazer_storage()?;
        if !storage.trusts(&update.signer, clock.unix_timestamp) {
            return None;
        }
        let chain = self.onchain_entry(&feed.scope.prices, feed.entry)?;
        let price = update.scope_price(&feed.lazer, &chain)?;
        Some(ScopeRefresh {
            feed: *feed,
            update: (*update).clone(),
            price,
            treasury: storage.treasury,
        })
    }

    /// `account`, the prices account at `address`, with every entry eva prices from Lazer written
    /// at its newest update, as Scope would write it. `None` when no entry moves, or none can be
    /// refreshed.
    pub fn with_newest(
        &self,
        address: &Pubkey,
        account: &Account,
        clock: &Clock,
    ) -> Option<Account> {
        // A price eva can't post isn't priced on: no refresh is built without the Lazer storage,
        // or from a message it doesn't trust.
        let storage = self.lazer_storage()?;
        let newest = self.newest.read().unwrap_or_else(|e| e.into_inner());
        // Copied once an entry moves.
        let mut written: Option<Account> = None;
        for feed in self
            .feeds()
            .iter()
            .filter(|feed| feed.scope.prices == *address)
        {
            let Some(update) = newest
                .get(&(feed.scope.prices, feed.entry))
                // Not one taken for the feed the entry was mapped to before.
                .filter(|update| update.feed_id == feed.lazer.feed_id)
                .filter(|update| storage.trusts(&update.signer, clock.unix_timestamp))
            else {
                continue;
            };
            if let Some(price) = entry(written.as_ref().unwrap_or(account), feed.entry)
                .and_then(|previous| update.scope_price(&feed.lazer, &previous))
            {
                let written = written.get_or_insert_with(|| account.clone());
                set_entry(written, feed.entry, &price);
            }
        }
        written
    }

    /// The prices account at `address` once `refreshes` land: the chain's with their entries.
    pub fn refreshed(&self, address: &Pubkey, refreshes: &[ScopeRefresh]) -> Option<Account> {
        let mut account = self.onchain(address)?;
        for refresh in refreshes.iter().filter(|r| r.feed.scope.prices == *address) {
            set_entry(&mut account, refresh.feed.entry, &refresh.price)?;
        }
        Some(account)
    }

    /// Whether the chain moved `refresh`'s entry past the update it posts: the program would read
    /// a newer price than the liquidation was sized on. Holding that very update, the refresh is a
    /// no-op and the sizing stands.
    pub fn chain_moved_past(&self, refresh: &ScopeRefresh) -> bool {
        let Some(changed) = refresh.update.feed_update_us else {
            return true;
        };
        self.onchain_entry(&refresh.feed.scope.prices, refresh.feed.entry)
            .is_some_and(|chain| feed_update_us_of(&chain) > changed)
    }
}

/// Before this time every kept update's signer is trusted. Without the storage no Lazer price is
/// priced on, so none can lapse.
fn trust_cutoff(
    storage: Option<&LazerStorage>,
    newest: &HashMap<(Pubkey, u16), Arc<LazerUpdate>>,
) -> i64 {
    let Some(storage) = storage else {
        return i64::MAX;
    };
    newest
        .values()
        // A signer no longer listed has lapsed; `i64::MIN` is kept for an unsettled cache.
        .map(|update| {
            storage
                .trusted_before(&update.signer)
                .unwrap_or(i64::MIN + 1)
        })
        .min()
        .unwrap_or(i64::MAX)
}

/// Whether `account` is a Scope `OraclePrices` account.
pub fn is_scope_prices(account: &Account) -> bool {
    account.owner == SCOPE_PROGRAM_ID
        && account.data.len() == PRICES_LEN
        && account.data[..8] == SCOPE_ORACLE_PRICES_DISCRIMINATOR
}

/// Entry `index` of a Scope prices account.
pub fn entry(account: &Account, index: u16) -> Option<ScopeDatedPrice> {
    if !is_scope_prices(account) || usize::from(index) >= ENTRIES {
        return None;
    }
    let at = ENTRIES_AT + usize::from(index) * ENTRY_LEN;
    Some(bytemuck::pod_read_unaligned(
        &account.data[at..at + ENTRY_LEN],
    ))
}

/// How far apart the prices of two entries' bytes are, relative to `to`'s: infinite when either
/// isn't an entry or `to`'s price is zero.
pub fn price_gap(from: &[u8], to: &[u8]) -> f64 {
    let price = |bytes: &[u8]| -> Option<f64> {
        let entry: ScopeDatedPrice = bytemuck::try_pod_read_unaligned(bytes).ok()?;
        let exp = i32::try_from(entry.price.exp).ok()?;
        Some(entry.price.value as f64 / 10f64.powi(exp))
    };
    match (price(from), price(to)) {
        (Some(from), Some(to)) if to > 0.0 => (from / to - 1.0).abs(),
        _ => f64::INFINITY,
    }
}

/// The bytes of entry `index` of a Scope prices account.
pub fn entry_bytes(account: &Account, index: u16) -> Option<Vec<u8>> {
    if !is_scope_prices(account) || usize::from(index) >= ENTRIES {
        return None;
    }
    let at = ENTRIES_AT + usize::from(index) * ENTRY_LEN;
    Some(account.data[at..at + ENTRY_LEN].to_vec())
}

/// Whether entry `index` differs between two Scope prices accounts.
pub fn entry_differs(a: &Account, b: &Account, index: u16) -> bool {
    entry_bytes(a, index) != entry_bytes(b, index)
}

/// Dates every entry of a Scope prices account dated after `now` at `now`.
pub fn date_by(account: &mut Account, now: i64) {
    let Ok(now) = u64::try_from(now) else {
        return;
    };
    if !is_scope_prices(account) {
        return;
    }
    for index in 0..ENTRIES {
        let at =
            ENTRIES_AT + index * ENTRY_LEN + std::mem::offset_of!(ScopeDatedPrice, unix_timestamp);
        let ts = &mut account.data[at..at + 8];
        if u64::from_le_bytes(ts.try_into().expect("8 bytes")) > now {
            ts.copy_from_slice(&now.to_le_bytes());
        }
    }
}

/// Writes `price` as entry `index` of a Scope prices account.
pub fn set_entry(account: &mut Account, index: u16, price: &ScopeDatedPrice) -> Option<()> {
    if !is_scope_prices(account) || usize::from(index) >= ENTRIES {
        return None;
    }
    let at = ENTRIES_AT + usize::from(index) * ENTRY_LEN;
    account.data[at..at + ENTRY_LEN].copy_from_slice(bytemuck::bytes_of(price));
    Some(())
}

#[cfg(test)]
pub mod test_support {
    use super::*;
    use scope_mocks::state::ScopePrice;

    /// A Scope prices account whose entries hold `(index, price, unix timestamp, Lazer µs)`.
    pub fn scope_prices_account(entries: &[(u16, u64, u64, u64)]) -> Account {
        let mut data = vec![0u8; PRICES_LEN];
        data[..8].copy_from_slice(&SCOPE_ORACLE_PRICES_DISCRIMINATOR);
        let mut account = Account {
            lamports: 1,
            data,
            owner: SCOPE_PROGRAM_ID,
            executable: false,
            rent_epoch: 0,
        };
        for &(index, value, unix_timestamp, lazer_us) in entries {
            let mut generic_data = [0u8; 24];
            generic_data[..8].copy_from_slice(&lazer_us.to_le_bytes());
            set_entry(
                &mut account,
                index,
                &ScopeDatedPrice {
                    price: ScopePrice { value, exp: 8 },
                    last_updated_slot: 1,
                    unix_timestamp,
                    generic_data,
                },
            )
            .unwrap();
        }
        account
    }
}

#[cfg(test)]
mod tests {
    use super::{test_support::scope_prices_account, *};

    /// Records `update` as if it arrived when it was sent.
    fn record(scope: &ScopePrices, update: LazerUpdate) -> Vec<u32> {
        let sent = update.payload_us;
        scope.record_update(update, sent)
    }

    #[test]
    fn a_lazer_update_prices_ahead_of_the_chain_until_the_chain_takes_it() {
        use crate::utils::pyth_lazer::test_support::{
            eth_message, eth_signer, freeze, mappings, storage, ETH,
        };
        let (prices, mappings_address, twaps) = (
            Pubkey::new_unique(),
            Pubkey::new_unique(),
            Pubkey::new_unique(),
        );
        let mut scope = ScopePrices::default();
        scope.set_sources(vec![ScopeSource {
            prices,
            mappings: mappings_address,
            entries: vec![66, 67],
        }]);
        assert_eq!(
            scope.missing(),
            MissingConfig {
                twaps: vec![(prices, mappings_address)],
                mappings: vec![mappings_address],
                lazer_storage: true,
            }
        );
        // Priced from Lazer once both its mappings and its TWAP account are read.
        let mut mapped = mappings(&[(66, ETH)]);
        assert!(scope
            .update_mappings(&mappings_address, &mapped, 10)
            .is_empty());
        assert_eq!(scope.set_twaps(&prices, twaps), [prices]);
        let feed = scope.feed(&prices, 66).unwrap();
        assert_eq!((feed.lazer, feed.scope.twaps), (ETH, twaps));
        let clock = Clock {
            unix_timestamp: 1_797_365_948,
            ..Clock::default()
        };
        let update = LazerUpdate::parse(eth_message(), 2).unwrap();
        let changed = update.feed_update_us.unwrap();
        // The chain's entry is dated later, as its clock may run ahead of eva's; the update is
        // still newer by when the feed changed, which is what Scope compares.
        let chain = scope_prices_account(&[(66, 1, 1_797_366_000, changed - 1)]);
        scope.record_onchain(prices, &chain, 1);
        // Not taken without the storage, nor signed by a key the Lazer program doesn't trust (or
        // whose trust ends within the margin): no refresh could post it.
        assert!(record(&scope, update.clone()).is_empty());
        let treasury = Pubkey::new_unique();
        for signers in [vec![], vec![(eth_signer(), clock.unix_timestamp + 30)]] {
            assert!(scope.update_lazer_storage(&storage(&treasury, &signers), 10));
            assert!(record(&scope, update.clone()).is_empty());
        }
        let trusted = storage(&treasury, &[(eth_signer(), i64::MAX)]);
        assert!(scope.update_lazer_storage(&trusted, 10));
        assert!(!scope.update_lazer_storage(&trusted, 10), "unchanged");
        assert_eq!(record(&scope, update.clone()), [2]);
        assert!(record(&scope, update.clone()).is_empty(), "once");
        let mut wide = update;
        wide.feed_update_us = Some(changed + 1);
        wide.payload_us = wide.payload_us.max(changed + 1);
        wide.confidence = Some(140_679_500_000 / 10);
        assert!(record(&scope, wide.clone()).is_empty(), "no entry takes it");
        assert_eq!(scope.missing(), MissingConfig::default());
        let written = scope.with_newest(&prices, &chain, &clock).unwrap();
        assert_eq!(entry(&written, 66).unwrap().price.value, 140_679_500_000);
        let refresh = scope.refresh(&feed, &clock).unwrap();
        assert_eq!(refresh.treasury, treasury);
        assert_eq!(
            scope.refreshed(&prices, std::slice::from_ref(&refresh)),
            Some(written.clone())
        );
        assert!(!scope.chain_moved_past(&refresh));
        assert!(scope.still_posts(&refresh, &clock));
        // Read on an earlier clock, the chain's later date is the evaluation's.
        let mut read = chain.clone();
        date_by(&mut read, 1_797_365_955);
        assert_eq!(entry(&read, 66).unwrap().unix_timestamp, 1_797_365_955);
        // Frozen, the entry is no longer priced from Lazer nor refreshed; an older read of the
        // mappings changes nothing.
        freeze(&mut mapped, 66);
        assert!(scope
            .update_mappings(&mappings_address, &mapped, 9)
            .is_empty());
        let generation = scope.generation();
        assert_eq!(
            scope.update_mappings(&mappings_address, &mapped, 11),
            [prices]
        );
        assert!(scope.generation() > generation);
        assert!(scope.feed(&prices, 66).is_none());
        assert!(!scope.still_posts(&refresh, &clock), "Scope would skip it");
        assert!(scope.with_newest(&prices, &chain, &clock).is_none());
        assert!(scope
            .update_mappings(&mappings_address, &mapped, 12)
            .is_empty());
        // The chain takes the update: nothing left to write or refresh, and the sizing stands.
        scope.update_mappings(&mappings_address, &mappings(&[(66, ETH)]), 13);
        scope.record_onchain(prices, &written, 2);
        assert!(!scope.chain_moved_past(&refresh));
        assert!(scope.refresh(&feed, &clock).is_none());
        assert!(scope.with_newest(&prices, &written, &clock).is_none());
        // A later one lands: the sizing is stale.
        let later = scope_prices_account(&[(66, 2, 1_797_366_000, changed + 1)]);
        scope.record_onchain(prices, &later, 3);
        assert!(scope.chain_moved_past(&refresh));
        // A replayed earlier chain account is ignored.
        assert!(!scope.record_onchain(prices, &chain, 0));
        // The storage unreadable: known no more, nothing priced on; an earlier read changes
        // nothing.
        assert!(scope.update_lazer_storage(&[], 14));
        assert!(!scope.update_lazer_storage(&trusted, 13));
        assert!(scope.with_newest(&prices, &chain, &clock).is_none());
        // An update one entry refuses is still taken for another on its feed that takes it, and
        // only that one is priced and refreshed from it; the other keeps the last it took.
        let expires = clock.unix_timestamp + 1_000;
        scope.update_lazer_storage(&storage(&treasury, &[(eth_signer(), expires)]), 15);
        scope.trust_settled();
        let lenient = LazerEntry {
            confidence_factor: 0,
            ..ETH
        };
        scope.update_mappings(
            &mappings_address,
            &mappings(&[(66, ETH), (67, lenient)]),
            16,
        );
        let mut taken = refresh.update.clone();
        taken.feed_update_us = Some(changed + 2);
        taken.payload_us = taken.payload_us.max(changed + 2);
        assert_eq!(record(&scope, taken), [2]);
        wide.feed_update_us = Some(changed + 3);
        wide.payload_us = wide.payload_us.max(changed + 3);
        let mut ahead = wide.clone();
        ahead.feed_update_us = Some(ahead.payload_us + 1);
        assert!(
            record(&scope, ahead).is_empty(),
            "a feed updated after its message is refused"
        );
        assert!(
            scope
                .record_update(wide.clone(), wide.payload_us - 6_000_000)
                .is_empty(),
            "a message dated ahead of wall time is refused"
        );
        assert_eq!(record(&scope, wide.clone()), [2]);
        let strict = scope.refresh(&feed, &clock).unwrap();
        assert_eq!(strict.update.feed_update_us, Some(changed + 2));
        let lenient = scope.feed(&prices, 67).unwrap();
        assert_eq!(
            scope
                .refresh(&lenient, &clock)
                .unwrap()
                .update
                .feed_update_us,
            Some(changed + 3)
        );
        let written = scope.with_newest(&prices, &later, &clock).unwrap();
        assert_eq!(
            entry(&written, 66).unwrap().price.value,
            strict.price.price.value
        );
        assert_eq!(entry(&written, 67).unwrap().price.value, 140_679_500_000);
        // Once the signer's trust lapses, the account is priced as the chain holds it.
        assert!(scope.rebuilt_if_lapsed(&prices, &clock).is_none());
        let lapsed = Clock {
            unix_timestamp: expires - 59,
            ..clock
        };
        assert_eq!(scope.rebuilt_if_lapsed(&prices, &lapsed), Some(later));
        // Without a message, the lapse drops it and leaves the cache to rebuild.
        assert!(!scope.drop_lapsed(clock.unix_timestamp));
        assert!(scope.drop_lapsed(lapsed.unix_timestamp));
        assert!(scope.trust_unsettled());
        assert!(scope.refresh(&lenient, &clock).is_none());
        scope.trust_settled();
        assert!(!scope.drop_lapsed(lapsed.unix_timestamp));
        assert_eq!(record(&scope, wide), [2]);
        // A message that arrives once the kept one's signer is no longer trusted drops it.
        let ending = storage(&treasury, &[(eth_signer(), clock.unix_timestamp + 30)]);
        scope.update_lazer_storage(&ending, 17);
        scope.trust_settled();
        assert_eq!(
            record(&scope, LazerUpdate::parse(eth_message(), 2).unwrap()),
            [2]
        );
        assert!(scope.refresh(&lenient, &clock).is_none());
        assert!(
            !scope.still_posts(&refresh, &clock),
            "the Lazer program would fail it"
        );
    }
}
