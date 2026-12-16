//! Reads what decides the Scope entries eva refreshes from Pyth Lazer, until all of it is known:
//! each Scope prices account's TWAP account, its mappings, and the Lazer program's storage (the
//! treasury a refresh pays). Geyser keeps the mappings and the storage current afterwards; an RPC
//! read and a Geyser update are ordered by slot, so the older never wins.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{anyhow, Result};
use crossbeam::channel::Sender;
use log::{error, info, warn};
use marginfi_type_crate::pdas::SCOPE_PROGRAM_ID;
use solana_account::Account;
use solana_account_decoder_client_types::{UiAccountEncoding, UiDataSliceConfig};
use solana_client::{
    rpc_client::RpcClient,
    rpc_config::{RpcAccountInfoConfig, RpcProgramAccountsConfig},
    rpc_filter::{Memcmp, MemcmpEncodedBytes, RpcFilterType},
};
use solana_commitment_config::CommitmentConfig;
use solana_pubkey::Pubkey;

use crate::{
    cache::{scope_prices::MissingConfig, Cache},
    geyser::{AccountType, GeyserUpdate},
    utils::pyth_lazer::{LAZER_STORAGE, TWAPS_MAPPINGS_AT, TWAPS_PRICES_AT},
};

/// How long after a failed read the next is tried, doubling up to `MAX_RETRY`.
const RETRY: Duration = Duration::from_secs(30);
const MAX_RETRY: Duration = Duration::from_secs(300);

pub struct ScopeConfigFetcher {
    rpc_client: RpcClient,
    cache: Arc<Cache>,
    updates: Sender<GeyserUpdate>,
    stop: Arc<AtomicBool>,
}

impl ScopeConfigFetcher {
    pub fn new(
        rpc_url: String,
        cache: Arc<Cache>,
        updates: Sender<GeyserUpdate>,
        stop: Arc<AtomicBool>,
    ) -> Self {
        Self {
            rpc_client: RpcClient::new_with_commitment(rpc_url, CommitmentConfig::confirmed()),
            cache,
            updates,
            stop,
        }
    }

    /// Reads whatever is missing, then again after `RETRY`, backing off, until nothing is; then
    /// re-reads the mappings and the Lazer storage every `MAX_RETRY`, for a change Geyser missed (a
    /// resubscription that skipped slots). Reads are ordered by slot with Geyser's.
    pub fn start(&self) {
        let scope = &self.cache.pyth_prices.scope;
        if scope.sources().is_empty() {
            return;
        }
        let mut next = Instant::now();
        let mut retry = RETRY;
        let mut complete = false;
        while !self.stop.load(Ordering::Relaxed) {
            if Instant::now() >= next {
                let missing = scope.missing();
                if missing == Default::default() {
                    if complete {
                        let all = MissingConfig {
                            twaps: Vec::new(),
                            mappings: scope.mappings_accounts(),
                            lazer_storage: true,
                        };
                        if let Err(e) = self.fetch(&all) {
                            warn!("ScopeConfigFetcher: re-reading: {e:#}");
                        }
                    } else {
                        info!("ScopeConfigFetcher: every Scope source is read");
                        complete = true;
                    }
                    next = Instant::now() + MAX_RETRY;
                    continue;
                }
                if let Err(e) = self.fetch(&missing) {
                    // Scope entries stay priced on the chain's until it's read.
                    if retry >= MAX_RETRY {
                        error!("ScopeConfigFetcher: {e:#}; retrying in {retry:?}");
                    } else {
                        warn!("ScopeConfigFetcher: {e:#}; retrying in {retry:?}");
                    }
                }
                next = Instant::now() + retry;
                retry = (retry * 2).min(MAX_RETRY);
            }
            thread::sleep(Duration::from_millis(500));
        }
    }

    fn fetch(&self, missing: &MissingConfig) -> Result<()> {
        let scope = &self.cache.pyth_prices.scope;
        let mut failed = None;
        for (prices, mappings) in &missing.twaps {
            match self.twaps(prices, mappings) {
                Ok(twaps) => {
                    // Its entries now priced from Lazer: rebuilt by the Liquidator, as on a price.
                    for address in scope.set_twaps(prices, twaps) {
                        self.updates
                            .send(GeyserUpdate {
                                account_type: AccountType::LazerPrice,
                                address,
                                account: Account::default(),
                                slot: 0,
                            })
                            .map_err(|e| anyhow!("failed to publish {address}: {e}"))?;
                    }
                }
                Err(e) => failed = Some(e),
            }
        }
        // Applied by the Liquidator, in order with Geyser's updates of the same accounts.
        let mut accounts = missing.mappings.clone();
        if missing.lazer_storage {
            accounts.push(LAZER_STORAGE);
        }
        for address in accounts {
            match self
                .rpc_client
                .get_account_with_commitment(&address, self.rpc_client.commitment())
            {
                Ok(read) => {
                    let Some(account) = read.value else {
                        failed = Some(anyhow!("{address} doesn't exist"));
                        continue;
                    };
                    self.updates
                        .send(GeyserUpdate {
                            account_type: AccountType::ScopeConfig,
                            address,
                            account,
                            slot: read.context.slot,
                        })
                        .map_err(|e| anyhow!("failed to publish {address}: {e}"))?;
                }
                Err(e) => failed = Some(anyhow!("can't read {address}: {e}")),
            }
        }
        failed.map_or(Ok(()), Err)
    }

    /// The Scope TWAP account of `prices` and `mappings`.
    fn twaps(&self, prices: &Pubkey, mappings: &Pubkey) -> Result<Pubkey> {
        let memcmp = |at: usize, key: &Pubkey| {
            RpcFilterType::Memcmp(Memcmp::new(at, MemcmpEncodedBytes::Base58(key.to_string())))
        };
        let found = self.rpc_client.get_program_ui_accounts_with_config(
            &SCOPE_PROGRAM_ID,
            RpcProgramAccountsConfig {
                filters: Some(vec![
                    memcmp(TWAPS_PRICES_AT, prices),
                    memcmp(TWAPS_MAPPINGS_AT, mappings),
                ]),
                account_config: RpcAccountInfoConfig {
                    encoding: Some(UiAccountEncoding::Base64),
                    data_slice: Some(UiDataSliceConfig {
                        offset: 0,
                        length: 0,
                    }),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        match found.as_slice() {
            [(twaps, _)] => Ok(*twaps),
            found => Err(anyhow!(
                "{} Scope TWAP accounts belong to {prices}, not one",
                found.len()
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::scope_prices::ScopeSource;
    use solana_pubkey::pubkey;

    /// Reads marginfi's Scope config through the RPC eva derives from `YELLOWSTONE_ENDPOINT`.
    #[test]
    #[ignore = "reads the RPC"]
    fn the_live_scope_config_is_read() {
        let rpc_url = crate::config::derive_rpc_url(
            &std::env::var("YELLOWSTONE_ENDPOINT").unwrap(),
            std::env::var("YELLOWSTONE_X_TOKEN").ok().as_deref(),
        );
        let prices = pubkey!("AMjqm5S4QaAHWLv52jJiRpFNW1qo23F6ZM5ChCF5tYgc");
        let mappings = pubkey!("CX3u7L7HbBknwDdkHmzkKiMex6oF35s5NjGNZFUFCxpH");
        let mut cache = Cache::new(
            Pubkey::new_unique(),
            Pubkey::new_unique(),
            Arc::new(std::sync::Mutex::new(solana_clock::Clock::default())),
            std::collections::HashSet::new(),
        );
        cache.pyth_prices.scope.set_sources(vec![ScopeSource {
            prices,
            mappings,
            entries: vec![66, 70],
        }]);
        let cache = Arc::new(cache);
        let (updates, received) = crossbeam::channel::unbounded();
        let fetcher = ScopeConfigFetcher::new(
            rpc_url,
            Arc::clone(&cache),
            updates,
            Arc::new(AtomicBool::new(false)),
        );
        let scope = &cache.pyth_prices.scope;
        fetcher.fetch(&scope.missing()).unwrap();
        for update in received.try_iter() {
            assert!(update.slot > 0);
            if update.address == LAZER_STORAGE {
                scope.update_lazer_storage(&update.account.data, update.slot);
            } else {
                scope.update_mappings(&update.address, &update.account.data, update.slot);
            }
        }
        assert_eq!(scope.missing(), Default::default());
        let feed = scope.feed(&prices, 66).unwrap();
        assert_eq!(
            feed.scope.twaps,
            pubkey!("8VDWC2Xotbfd4JaS14u1BpHRYmdZiwgqXCHD2smKSfq4")
        );
        assert_eq!(feed.lazer.feed_id, 2);
    }
}
