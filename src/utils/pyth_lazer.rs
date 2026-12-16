//! Pyth Lazer prices for the Scope entries marginfi banks read, and the Scope refresh that posts
//! one on chain.
//!
//! Scope takes a Lazer-priced entry's price from a signed Lazer message: `refresh_pyth_lazer_price`
//! verifies it through the Lazer program, which reads the signature off an Ed25519 instruction
//! ahead of it, and writes the entry as Scope computes it. eva reproduces that computation to price
//! accounts on the newest message before any refresh lands.

use std::{collections::HashMap, sync::Arc};

use anyhow::{anyhow, bail, Result};
use marginfi_type_crate::pdas::SCOPE_PROGRAM_ID;
use scope_mocks::state::{ScopeDatedPrice, ScopePrice};
use solana_instruction::{AccountMeta, Instruction};
use solana_pubkey::{pubkey, Pubkey};

pub const LAZER_PROGRAM_ID: Pubkey = pubkey!("pytd2yyk641x7ak7mkaasSJVXh6YYZnC7wTmtgAyxPt");
pub const LAZER_STORAGE: Pubkey = pubkey!("3rdJbqfnagQ4yx9HXJViD4zc4xpiSqmFsKpPuSCQVyQL");
const ED25519_PROGRAM_ID: Pubkey = pubkey!("Ed25519SigVerify111111111111111111111111111");
const INSTRUCTIONS_SYSVAR: Pubkey = pubkey!("Sysvar1nstructions1111111111111111111111111");
const SYSTEM_PROGRAM: Pubkey = pubkey!("11111111111111111111111111111111");

/// Anchor's discriminator of Scope's `refresh_pyth_lazer_price`.
const REFRESH_PYTH_LAZER_PRICE: [u8; 8] = [122, 47, 177, 133, 177, 35, 93, 118];

const SOLANA_FORMAT_MAGIC: u32 = 2_182_742_457;
const PAYLOAD_FORMAT_MAGIC: u32 = 2_479_346_549;
/// A Solana-format message: magic, Ed25519 signature, signer key, payload length, payload.
const SIGNATURE_AT: usize = 4;
const PUBKEY_AT: usize = SIGNATURE_AT + 64;
const PAYLOAD_LEN_AT: usize = PUBKEY_AT + 32;
const PAYLOAD_AT: usize = PAYLOAD_LEN_AT + 2;

/// Scope's `OracleType::PythLazer`; a frozen entry's type byte also carries `SCOPE_FROZEN_FLAG`, so
/// isn't it.
const SCOPE_PYTH_LAZER: u8 = 29;
#[cfg(test)]
const SCOPE_FROZEN_FLAG: u8 = 0x80;
const SCOPE_MAX_ENTRIES: usize = 512;
/// `OracleMappings` after its discriminator: per entry a source account, a type byte, a TWAP
/// source or tolerance (u16), a TWAP bitmask (u8), a reference price entry (u16), and 20 bytes of
/// type-specific data.
const MAPPING_TYPES_AT: usize = 8 + 32 * SCOPE_MAX_ENTRIES;
const MAPPING_TWAPS_AT: usize = MAPPING_TYPES_AT + SCOPE_MAX_ENTRIES * (1 + 2);
const MAPPING_REF_PRICES_AT: usize = MAPPING_TWAPS_AT + SCOPE_MAX_ENTRIES;
const MAPPING_GENERIC_AT: usize = MAPPING_REF_PRICES_AT + SCOPE_MAX_ENTRIES * 2;
const MAPPINGS_LEN: usize = MAPPING_GENERIC_AT + SCOPE_MAX_ENTRIES * 20;
/// `OracleTwaps` starts with the prices and mappings accounts it belongs to.
pub const TWAPS_PRICES_AT: usize = 8;
pub const TWAPS_MAPPINGS_AT: usize = 40;
/// `OraclePrices` starts with its mappings account.
pub const PRICES_MAPPINGS_AT: usize = 8;

/// Solana slots last 400 ms, which Scope assumes when it dates a price in slots.
const MS_PER_SLOT: u64 = 400;

/// How a Scope entry takes Lazer prices, from its mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LazerEntry {
    pub feed_id: u32,
    pub exponent: u8,
    /// Factors the bid/ask spread and the confidence must stay under the price by; 0 skips.
    pub spread_factor: u32,
    pub confidence_factor: u32,
    /// A refresh also writes the entry's TWAPs.
    pub twap: bool,
}

/// The Scope accounts an entry's refresh writes and reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeAccounts {
    pub prices: Pubkey,
    pub mappings: Pubkey,
    pub twaps: Pubkey,
}

/// The entries of `mappings` among `entries` that eva can refresh from Lazer: Lazer-priced, not
/// frozen, with no reference price to agree with and no EMA, which a Lazer price alone satisfies.
pub fn lazer_entries(mappings: &[u8], entries: &[u16]) -> Result<HashMap<u16, LazerEntry>> {
    if mappings.len() != MAPPINGS_LEN {
        bail!(
            "a Scope mappings account is {MAPPINGS_LEN} bytes, not {}",
            mappings.len()
        );
    }
    let mut lazer = HashMap::new();
    for &entry in entries {
        let i = usize::from(entry);
        if i >= SCOPE_MAX_ENTRIES {
            continue;
        }
        let source = &mappings[8 + 32 * i..8 + 32 * (i + 1)];
        let kind = mappings[MAPPING_TYPES_AT + i];
        let ref_price = u16_at(mappings, MAPPING_REF_PRICES_AT + 2 * i);
        let generic = &mappings[MAPPING_GENERIC_AT + 20 * i..MAPPING_GENERIC_AT + 20 * (i + 1)];
        // `PythLazerData`: feed id (u16), exponent (u8), spread factor (u32), EMA (bool), EMA
        // confidence factor (u32), confidence factor (u32).
        let ema = generic[7] != 0;
        if kind != SCOPE_PYTH_LAZER
            || source != SCOPE_PROGRAM_ID.as_ref()
            || ref_price != u16::MAX
            || ema
        {
            continue;
        }
        lazer.insert(
            entry,
            LazerEntry {
                feed_id: u32::from(u16_at(generic, 0)),
                exponent: generic[2],
                spread_factor: u32_at(generic, 3),
                confidence_factor: u32_at(generic, 12),
                twap: mappings[MAPPING_TWAPS_AT + i] != 0,
            },
        );
    }
    Ok(lazer)
}

/// The feed a Lazer message carries beside `feed_id`'s: a refresh of one entry then passes the entry
/// once per feed, and Scope, given more than one, skips the one that doesn't match its feed (or
/// isn't newer) instead of failing the transaction, as it does for a single one.
pub fn companion_feed(feed_id: u32) -> u32 {
    if feed_id == 1 {
        2
    } else {
        1
    }
}

/// One feed's update, from a signed Solana-format Lazer message carrying it and its companion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LazerUpdate {
    /// The signed message, as Scope's refresh takes it.
    pub message: Arc<Vec<u8>>,
    /// The feeds the message carries, each taking a token in the refresh.
    pub feeds: usize,
    /// The key that signed it.
    pub signer: Pubkey,
    pub feed_id: u32,
    /// When the message was built, and when the feed last changed (µs).
    pub payload_us: u64,
    pub feed_update_us: Option<u64>,
    pub price: Option<i64>,
    pub exponent: Option<i16>,
    pub best_bid: Option<i64>,
    pub best_ask: Option<i64>,
    pub confidence: Option<i64>,
}

impl LazerUpdate {
    /// `feed_id`'s update in `message`, which must carry it and at least one other feed.
    pub fn parse(message: Vec<u8>, feed_id: u32) -> Result<Self> {
        if message.len() < PAYLOAD_AT || u32_at(&message, 0) != SOLANA_FORMAT_MAGIC {
            bail!("not a Solana-format Lazer message");
        }
        let len = usize::from(u16_at(&message, PAYLOAD_LEN_AT));
        if message.len() != PAYLOAD_AT + len {
            bail!("the Lazer message's payload is {len} bytes, not what follows it");
        }
        let mut payload = Reader(&message[PAYLOAD_AT..]);
        if payload.u32()? != PAYLOAD_FORMAT_MAGIC {
            bail!("not a Lazer payload");
        }
        let payload_us = payload.u64()?;
        let _channel = payload.u8()?;
        let feeds = usize::from(payload.u8()?);
        if feeds < 2 {
            bail!("a Lazer message of {feeds} feed(s), without a companion");
        }
        let mut update = Self {
            message: Arc::new(Vec::new()),
            feeds,
            signer: Pubkey::new_from_array(message[PUBKEY_AT..PAYLOAD_LEN_AT].try_into()?),
            feed_id,
            payload_us,
            feed_update_us: None,
            price: None,
            exponent: None,
            best_bid: None,
            best_ask: None,
            confidence: None,
        };
        let mut found = false;
        for _ in 0..feeds {
            let id = payload.u32()?;
            // Another feed's properties are read past into a scratch copy.
            let mut other = update.clone();
            let into = if id == feed_id && !found {
                found = true;
                &mut update
            } else {
                &mut other
            };
            for _ in 0..payload.u8()? {
                // Prices are mantissas, 0 when absent; optional timestamps carry a presence byte.
                match payload.u8()? {
                    0 => into.price = payload.price()?,
                    1 => into.best_bid = payload.price()?,
                    2 => into.best_ask = payload.price()?,
                    3 => payload.skip(2)?,
                    4 => into.exponent = Some(payload.u16()? as i16),
                    5 => into.confidence = payload.price()?,
                    6..=8 => payload.optional(8)?,
                    9 => payload.skip(2)?,
                    10 | 11 => payload.skip(8)?,
                    12 => {
                        into.feed_update_us = match payload.u8()? {
                            0 => None,
                            _ => Some(payload.u64()?),
                        }
                    }
                    property => bail!("unknown Lazer property {property}"),
                }
            }
        }
        if !found {
            bail!("the Lazer message doesn't carry feed {feed_id}");
        }
        update.message = Arc::new(message);
        Ok(update)
    }

    /// The entry as Scope's refresh writes it over `previous`: `None` when Scope would reject the
    /// update (another feed, a wrong exponent, a spread or confidence too wide, not newer).
    /// Scope also dates it no later than its clock, which an evaluation does at its own
    /// (`date_by`); the slot, which marginfi doesn't read, is estimated from `previous`. So the
    /// same update over the same entry writes the same bytes, whatever eva's clock.
    pub fn scope_price(
        &self,
        entry: &LazerEntry,
        previous: &ScopeDatedPrice,
    ) -> Option<ScopeDatedPrice> {
        if !newer_than(self.feed_update_us?, previous) {
            return None;
        }
        let price = self.accepted_price(entry)?;
        let published = self.feed_update_us?.min(self.payload_us) / 1_000_000;
        let mut generic_data = previous.generic_data;
        generic_data[..8].copy_from_slice(&self.feed_update_us?.to_le_bytes());
        Some(ScopeDatedPrice {
            price: ScopePrice {
                value: price,
                exp: u64::from(entry.exponent),
            },
            last_updated_slot: previous.last_updated_slot.saturating_add(
                published
                    .saturating_sub(previous.unix_timestamp)
                    .saturating_mul(1000)
                    .div_ceil(MS_PER_SLOT),
            ),
            unix_timestamp: published,
            generic_data,
        })
    }
}

impl LazerUpdate {
    /// The price Scope takes for `entry` from this update, whatever the entry held: `None` for
    /// another feed, a wrong exponent, or a spread or confidence too wide.
    pub fn accepted_price(&self, entry: &LazerEntry) -> Option<u64> {
        if self.feed_id != entry.feed_id || self.exponent? != -i16::from(entry.exponent) {
            return None;
        }
        let price = u64::try_from(self.price?).ok()?;
        if entry.spread_factor > 0 {
            let ask = u64::try_from(self.best_ask?).ok()?;
            let bid = u64::try_from(self.best_bid?).ok()?;
            within(price, ask.checked_sub(bid)?, entry.spread_factor)?;
        }
        if entry.confidence_factor > 0 {
            let confidence = u64::try_from(self.confidence?).ok()?;
            within(price, confidence, entry.confidence_factor)?;
        }
        Some(price)
    }
}

/// Whether a Lazer price changed at `feed_update_us`, later than `previous` was: Scope keeps that
/// time in the entry's first 8 bytes of generic data and refuses a price not newer.
pub fn newer_than(feed_update_us: u64, previous: &ScopeDatedPrice) -> bool {
    feed_update_us > feed_update_us_of(previous)
}

/// When the Lazer price `price` holds last changed (µs), as Scope keeps it.
pub fn feed_update_us_of(price: &ScopeDatedPrice) -> u64 {
    u64_at(&price.generic_data, 0)
}

/// Scope's spread and confidence check: `price` above `deviation` times `factor`, both mantissas
/// of the same exponent.
fn within(price: u64, deviation: u64, factor: u32) -> Option<()> {
    (u128::from(price) > u128::from(deviation) * u128::from(factor)).then_some(())
}

/// The Ed25519 instruction verifying `update`'s message and Scope's refresh of `entry` from it,
/// which must follow it directly in a transaction, placed first (`place` moves them). The entry is
/// passed once per feed the message carries: Scope takes it from its own feed and skips the rest.
pub fn refresh_instructions(
    payer: &Pubkey,
    scope: &ScopeAccounts,
    treasury: &Pubkey,
    entry: u16,
    update: &LazerUpdate,
) -> Result<[Instruction; 2]> {
    let entries = vec![entry; update.feeds];
    let message = update.message.as_slice();
    let mut data = REFRESH_PYTH_LAZER_PRICE.to_vec();
    data.extend(u32::try_from(entries.len())?.to_le_bytes());
    for entry in &entries {
        data.extend(entry.to_le_bytes());
    }
    data.extend(u32::try_from(message.len())?.to_le_bytes());
    let message_at = data.len();
    data.extend(message);
    data.extend(0u16.to_le_bytes());

    let offset = |at: usize| u16::try_from(message_at + at).map_err(|e| anyhow!(e));
    let payload_len = u16_at(message, PAYLOAD_LEN_AT);
    // One signature: its offsets, each in the refresh instruction's data.
    let mut ed25519 = vec![1u8, 0];
    for field in [
        offset(SIGNATURE_AT)?,
        1,
        offset(PUBKEY_AT)?,
        1,
        offset(PAYLOAD_AT)?,
        payload_len,
        1,
    ] {
        ed25519.extend(field.to_le_bytes());
    }
    Ok([
        Instruction::new_with_bytes(ED25519_PROGRAM_ID, &ed25519, vec![]),
        Instruction::new_with_bytes(
            SCOPE_PROGRAM_ID,
            &data,
            vec![
                AccountMeta::new(*payer, true),
                AccountMeta::new(scope.prices, false),
                AccountMeta::new_readonly(scope.mappings, false),
                AccountMeta::new(scope.twaps, false),
                AccountMeta::new_readonly(LAZER_PROGRAM_ID, false),
                AccountMeta::new_readonly(LAZER_STORAGE, false),
                AccountMeta::new(*treasury, false),
                AccountMeta::new_readonly(SYSTEM_PROGRAM, false),
                AccountMeta::new_readonly(INSTRUCTIONS_SYSVAR, false),
            ],
        ),
    ])
}

/// Points a refresh pair (`refresh_instructions`) at where it sits in its transaction: the Ed25519
/// instruction at `index`, the refresh right after it.
pub fn place(ed25519: &mut Instruction, refresh: &mut Instruction, index: u16) {
    let refresh_index = index.saturating_add(1).to_le_bytes();
    // The signature's, key's and message's instruction indices.
    for at in [4, 8, 14] {
        ed25519.data[at..at + 2].copy_from_slice(&refresh_index);
    }
    let len = refresh.data.len();
    refresh.data[len - 2..].copy_from_slice(&index.to_le_bytes());
}

/// Whether `ed25519` and `refresh` are a refresh pair (`refresh_instructions`).
pub fn is_refresh_pair(ed25519: &Instruction, refresh: &Instruction) -> bool {
    ed25519.program_id == ED25519_PROGRAM_ID
        && ed25519.data.len() == 16
        && refresh.program_id == SCOPE_PROGRAM_ID
        && refresh.data.len() >= 2
}

/// How long before a signer's expiry its messages stop being used, for the chain's clock running
/// ahead of eva's.
const SIGNER_EXPIRY_MARGIN_S: i64 = 60;
/// The most signers the Lazer storage holds.
const MAX_TRUSTED_SIGNERS: usize = 5;

/// The Lazer program's storage: the treasury each verification pays, and the keys whose messages
/// it verifies, each until when.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LazerStorage {
    pub treasury: Pubkey,
    pub signers: Vec<(Pubkey, i64)>,
}

impl LazerStorage {
    /// Whether the Lazer program verifies a message `signer` signed at `now`: a refresh carrying
    /// one it doesn't fails its transaction.
    pub fn trusts(&self, signer: &Pubkey, now: i64) -> bool {
        self.signers.iter().any(|(key, expires_at)| {
            key == signer && *expires_at > now.saturating_add(SIGNER_EXPIRY_MARGIN_S)
        })
    }

    /// Before this time `signer` is trusted (`trusts`); `None` for a key not listed.
    pub fn trusted_before(&self, signer: &Pubkey) -> Option<i64> {
        self.signers
            .iter()
            .filter(|(key, _)| key == signer)
            .map(|(_, expires_at)| expires_at.saturating_sub(SIGNER_EXPIRY_MARGIN_S))
            .max()
    }
}

/// The Lazer storage account's data: discriminator, top authority, treasury, fee (u64), then the
/// count of trusted signers (u8) and the signers, each a key and its expiry (i64).
pub fn lazer_storage(data: &[u8]) -> Result<LazerStorage> {
    const SIGNERS_AT: usize = 8 + 32 + 32 + 8;
    let short = || anyhow!("the Lazer storage account is {} bytes", data.len());
    let treasury: [u8; 32] = data.get(40..72).ok_or_else(short)?.try_into()?;
    let count = usize::from(*data.get(SIGNERS_AT).ok_or_else(short)?);
    if count > MAX_TRUSTED_SIGNERS {
        bail!("the Lazer storage names {count} signers");
    }
    let mut signers = Vec::with_capacity(count);
    for i in 0..count {
        let at = SIGNERS_AT + 1 + 40 * i;
        let signer = data.get(at..at + 40).ok_or_else(short)?;
        signers.push((
            Pubkey::new_from_array(signer[..32].try_into()?),
            i64::from_le_bytes(signer[32..].try_into()?),
        ));
    }
    Ok(LazerStorage {
        treasury: Pubkey::new_from_array(treasury),
        signers,
    })
}

fn u16_at(data: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([data[at], data[at + 1]])
}

fn u32_at(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(data[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(data: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(data[at..at + 8].try_into().expect("8 bytes"))
}

/// Reads a little-endian Lazer payload.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        if self.0.len() < n {
            bail!("the Lazer payload ends early");
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        self.take(n).map(|_| ())
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16_at(self.take(2)?, 0))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32_at(self.take(4)?, 0))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64_at(self.take(8)?, 0))
    }

    fn price(&mut self) -> Result<Option<i64>> {
        Ok(Some(self.u64()? as i64).filter(|mantissa| *mantissa != 0))
    }

    fn optional(&mut self, n: usize) -> Result<()> {
        match self.u8()? {
            0 => Ok(()),
            _ => self.skip(n),
        }
    }
}

#[cfg(test)]
pub mod test_support {
    use super::*;

    /// A signed Lazer message for ETH (feed 2) and its companion BTC (feed 1). ETH: price
    /// 140679500000, bid 140678121341, ask 140689183279, exponent -8, confidence 125305616,
    /// changed at 1797365946000000 µs.
    pub fn eth_message() -> Vec<u8> {
        let hex =
            "b9011a82abb3e2ae320528075d27c51560d2ad62e373990ce3ea00f0263e1f985fa1124078f83b7c\
                   f9cc39b4fec6f4ed54d39d49c0ed19f6aaa577963be66a778149720680efc1f480c5615af3fb673d\
                   42287e993da9fbc3506b6e41dfa32950820c2e6c7a0075d3c7938022bedeb16206000402020000\
                   000600e0d026c120000000017dc711c120000000022f92bac12000000004f8ff05100378070000\
                   00000c018022bedeb1620600010000000600cec475352004000001e278612e20040000022fe2d1\
                   492004000004f8ff05f211ef12010000000c018022bedeb1620600";
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    pub const ETH: LazerEntry = LazerEntry {
        feed_id: 2,
        exponent: 8,
        spread_factor: 50,
        confidence_factor: 50,
        twap: false,
    };

    /// A Scope mappings account pricing `entries` from Lazer, every other entry unmapped.
    pub fn mappings(entries: &[(u16, LazerEntry)]) -> Vec<u8> {
        let mut data = vec![0u8; MAPPINGS_LEN];
        for i in 0..SCOPE_MAX_ENTRIES {
            let at = MAPPING_REF_PRICES_AT + 2 * i;
            data[at..at + 2].copy_from_slice(&u16::MAX.to_le_bytes());
        }
        for &(entry, lazer) in entries {
            let i = usize::from(entry);
            data[8 + 32 * i..8 + 32 * (i + 1)].copy_from_slice(SCOPE_PROGRAM_ID.as_ref());
            data[MAPPING_TYPES_AT + i] = SCOPE_PYTH_LAZER;
            let generic = &mut data[MAPPING_GENERIC_AT + 20 * i..MAPPING_GENERIC_AT + 20 * (i + 1)];
            generic[..2].copy_from_slice(&u16::try_from(lazer.feed_id).unwrap().to_le_bytes());
            generic[2] = lazer.exponent;
            generic[3..7].copy_from_slice(&lazer.spread_factor.to_le_bytes());
            generic[12..16].copy_from_slice(&lazer.confidence_factor.to_le_bytes());
            data[MAPPING_TWAPS_AT + i] = u8::from(lazer.twap);
        }
        data
    }

    /// `mappings` with `entry` frozen.
    pub fn freeze(mappings: &mut [u8], entry: u16) {
        mappings[MAPPING_TYPES_AT + usize::from(entry)] |= SCOPE_FROZEN_FLAG;
    }

    /// A Lazer storage account naming `treasury`, and trusting `signers` until when.
    pub fn storage(treasury: &Pubkey, signers: &[(Pubkey, i64)]) -> Vec<u8> {
        let mut data = vec![0u8; 381];
        data[40..72].copy_from_slice(treasury.as_ref());
        data[80] = signers.len() as u8;
        for (i, (signer, expires_at)) in signers.iter().enumerate() {
            data[81 + 40 * i..113 + 40 * i].copy_from_slice(signer.as_ref());
            data[113 + 40 * i..121 + 40 * i].copy_from_slice(&expires_at.to_le_bytes());
        }
        data
    }

    /// The key that signed `eth_message`.
    pub fn eth_signer() -> Pubkey {
        Pubkey::new_from_array(eth_message()[PUBKEY_AT..PAYLOAD_LEN_AT].try_into().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::{test_support::*, *};
    use bytemuck::Zeroable;

    #[test]
    fn a_lazer_price_is_written_as_scope_writes_it() {
        let update = LazerUpdate::parse(eth_message(), 2).unwrap();
        assert_eq!(update.feeds, 2);
        assert!(LazerUpdate::parse(eth_message(), 3).is_err(), "not carried");
        assert_eq!(
            (update.feed_id, update.price, update.exponent),
            (2, Some(140_679_500_000), Some(-8))
        );
        assert_eq!(update.feed_update_us, Some(1_797_365_946_000_000));
        let previous = ScopeDatedPrice {
            last_updated_slot: 1_000,
            unix_timestamp: 1_797_365_940,
            ..ScopeDatedPrice::zeroed()
        };
        let price = update.scope_price(&ETH, &previous).unwrap();
        assert_eq!((price.price.value, price.price.exp), (140_679_500_000, 8));
        assert_eq!(price.unix_timestamp, 1_797_365_946);
        assert_eq!(price.last_updated_slot, 1_015, "six seconds on");
        // Scope refuses the same update twice, and a confidence too wide for the entry.
        assert!(update.scope_price(&ETH, &price).is_none());
        let strict = LazerEntry {
            confidence_factor: 2_000,
            ..ETH
        };
        assert!(update.accepted_price(&strict).is_none());
        // Its mapping read back, TWAPs flagged.
        let twap = LazerEntry { twap: true, ..ETH };
        let read = lazer_entries(&mappings(&[(66, ETH), (67, twap)]), &[66, 67]).unwrap();
        assert_eq!((read[&66], read[&67]), (ETH, twap));
    }

    #[test]
    fn a_refresh_verifies_the_message_it_carries_where_it_is_placed() {
        let message = eth_message();
        let scope = ScopeAccounts {
            prices: Pubkey::new_unique(),
            mappings: Pubkey::new_unique(),
            twaps: Pubkey::new_unique(),
        };
        let update = LazerUpdate::parse(message.clone(), 2).unwrap();
        let [mut ed25519, mut refresh] = refresh_instructions(
            &Pubkey::new_unique(),
            &scope,
            &Pubkey::new_unique(),
            66,
            &update,
        )
        .unwrap();
        // The entry once per feed: ETH's and its companion's.
        assert_eq!(refresh.data[8..16], [2, 0, 0, 0, 66, 0, 66, 0]);
        place(&mut ed25519, &mut refresh, 3);
        let field = |i: usize| usize::from(u16_at(&ed25519.data, 2 + 2 * i));
        // Signature, key and payload, each read from the refresh right after.
        assert_eq!([field(1), field(3), field(6)], [4; 3]);
        let data = &refresh.data;
        assert_eq!(
            data[field(0)..field(0) + 64],
            message[SIGNATURE_AT..PUBKEY_AT]
        );
        assert_eq!(
            data[field(2)..field(2) + 32],
            message[PUBKEY_AT..PAYLOAD_LEN_AT]
        );
        assert_eq!(data[field(4)..field(4) + field(5)], message[PAYLOAD_AT..]);
        assert_eq!(
            u16_at(data, data.len() - 2),
            3,
            "the Ed25519 instruction's index"
        );
    }

    /// Reads marginfi's Scope mappings on mainnet: ETH (66) and WIF (70) are priced from Lazer
    /// feeds 2 and 10.
    #[test]
    #[ignore = "reads the RPC"]
    fn the_live_mappings_price_eth_and_wif_from_lazer() {
        let rpc = solana_client::rpc_client::RpcClient::new(crate::config::derive_rpc_url(
            &std::env::var("YELLOWSTONE_ENDPOINT").unwrap(),
            std::env::var("YELLOWSTONE_X_TOKEN").ok().as_deref(),
        ));
        let data = rpc
            .get_account_data(&solana_pubkey::pubkey!(
                "CX3u7L7HbBknwDdkHmzkKiMex6oF35s5NjGNZFUFCxpH"
            ))
            .unwrap();
        let entries = lazer_entries(&data, &[66, 70, 46]).unwrap();
        println!("{entries:?}");
        assert_eq!(entries[&66].feed_id, 2);
        assert!(!entries[&66].twap);
        assert_eq!(entries[&70].feed_id, 10);
        assert!(!entries.contains_key(&46), "syrupUSDC isn't a Lazer entry");
    }
}
