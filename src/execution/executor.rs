//! Submission + orchestration engine for the execution layer.
//!
//! `try_execute()` turns a prepared liquidation into a landed liquidation, always one liquidation
//! transaction, fastest first:
//! 1. repaid from the wallet's holdings, when that earns enough of the profit: no swap quote. It
//!    claims the tokens it repays with until it has landed or failed and the wallet balances have
//!    been re-read;
//! 2. otherwise the sandwich (`[liquidate]` with the seized collateral sold in-tx), which touches
//!    no wallet inventory.
//!
//! With bundles on it always goes as a Jito bundle, `[push..] [refresh] [liquidate] [tip]`,
//! unsimulated, waiting for a request slot when all are held; with bundles off, as a single
//! transaction over RPC.
//! The push, when the chain's Pyth prices aren't enough (decided at evaluation), is never sent
//! outside its bundle: on its own it would hand the prices to whoever liquidates next. A bundle
//! that doesn't land is retried on a later cycle.
//!
//! Nothing waits for another plan: any number of liquidations run at once, bounded by the workers.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use anyhow::{anyhow, Result};
use fixed::types::I80F48;
use fixed_macro::types::I80F48;
use log::{debug, info, warn};
use solana_client::rpc_client::RpcClient;
use solana_clock::Clock;
use solana_message::Hash;
use solana_pubkey::Pubkey;
use solana_signature::Signature;
use solana_transaction::versioned::VersionedTransaction;

use crate::cache::{
    pyth_prices::{price_update, PushFeed, PushedPrices},
    Cache,
};
use crate::transaction_limits::{wire_bytes, MAX_BUNDLE_TXS, MAX_SENDER_BUNDLE_TXS};
use crate::utils::{
    helius_sender::{self, HeliusSender, SenderSend},
    jito::{BundleSend, InflightStatus, JitoClient, JitoSlot, TipEstimator},
    jito_grpc::{GrpcSend, JitoGrpc},
    pyth_cranker::price_feed_address,
    pyth_push::{PricePush, PythPusher},
    quick_rpc::{QuickRpc, RpcRefused},
};
use crate::wrappers::liquidator_account::PreparedLiquidatableAccount;
use solana_keypair::Keypair;
use solana_signer::Signer;

use super::{inventory::WalletClaimed, ExecutionPlan, Landing, LiquidationStrategy, Sandwich};

/// How often a watched bundle's status is asked of the block engine, in a spare request slot: a
/// lost bundle is known within a slot or two, and its account may go again at once.
const INFLIGHT_CHECK_INTERVAL: Duration = Duration::from_millis(500);

/// The same, when the block engine admits one request a second: the checks would take most of
/// the sends' windows.
const INFLIGHT_CHECK_INTERVAL_UNAUTHENTICATED: Duration = Duration::from_secs(2);
/// How long a bundle Sender refused waits for a Jito request slot (one rate window).
const SENDER_REFUSED_JITO_WAIT: Duration = Duration::from_secs(1);

/// How long a liquidation shown processed is waited for to confirm, from when it was first seen
/// processed (confirmation takes about a second), before asking whether its fork was abandoned.
const PROCESSED_WAIT: Duration = Duration::from_secs(8);
/// Confirmed this many slots past a processed transaction's slot without it: its fork is gone.
const ABANDONED_FORK_DEPTH: u64 = 32;

/// The block engine's copy of a bundle not reported landed by now is taken as lost, whatever it
/// answers ("pending" included): landed bundles confirm within 3 s of the watch starting.
const JITO_LANDING_WINDOW: Duration = Duration::from_secs(4);
/// Every relay given up and the RPC unreadable this long: taken as lost rather than held.
const UNREADABLE_WHEN_LOST: Duration = Duration::from_secs(5);
/// The blockhash is checked every this many polls.
const BLOCKHASH_CHECK_EVERY: u32 = 8;

/// The most a bundle is watched, whatever the RPC answers.
const WATCH_MAX_WAIT: Duration = Duration::from_secs(45);

/// Polls of the liquidation's signature, after an unconfirmed bundle, this far apart.
const SIGNATURE_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// How long a bundle sent through Helius Sender is given to land: ~0.65 s was seen from sending
/// to confirmed, and it shows processed before that. Sender reports nothing about a bundle, so
/// past this it counts as lost, unless the chain shows its liquidation processed. Kept short: the
/// account can't go again until it is settled, and in a burst a new piece opens every second.
const SENDER_LANDING_WINDOW: Duration = Duration::from_millis(1_000);
/// GBX gets a bundle only when a leader connected to it leads within this many slots (or is
/// leading): runs of such slots are ~37 slots apart (median; 18% of slots, measured), and a copy
/// held for a later run would land long after the watch gave it up.
const GBX_LEAD_SLOTS: u64 = 3;
/// GBX reports nothing: its copy is watched until that leader's run ends, and this long more for
/// the landing to show.
const GBX_LANDING_MARGIN: Duration = Duration::from_secs(1);

/// Whether the RPC simulates a transaction before forwarding it. Every transaction is checked
/// exactly once: one eva already simulated skips it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Preflight {
    Run,
    Skip,
}

/// A price push that couldn't be built, so the liquidation behind it never went out.
#[derive(Debug)]
struct PushFailure(String);

impl std::fmt::Display for PushFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PushFailure {}

/// No relay took the bundle while the block engine is down (Sender refused it or has no copy), so
/// it never went out.
#[derive(Debug)]
struct NoRelay(String);

impl std::fmt::Display for NoRelay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NoRelay {}

/// A bundle that couldn't be built (its tip transaction, say), before any relay saw it.
#[derive(Debug)]
struct BuildFailure(String);

impl std::fmt::Display for BuildFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BuildFailure {}

/// A bundle refused or never delivered, the block engine up: it spent nothing.
#[derive(Debug)]
struct NotSent(String);

impl std::fmt::Display for NotSent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotSent {}

/// A race lost: the bundle was accepted and didn't land, or the chain moved past a price the
/// liquidation was sized on. Nothing changed, so the account may go again at once.
#[derive(Debug)]
pub struct LostRace(String);

impl std::fmt::Display for LostRace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LostRace {}

/// What landing a liquidation as a bundle needs, behind a price push or not.
pub struct BundleLanding {
    pub pusher: Arc<PythPusher>,
    pub jito: JitoClient,
    pub tip_estimator: TipEstimator,
    /// Pays the tip.
    pub signer: Keypair,
    /// Also sends each bundle whose tip meets its minimum, with the same liquidation, so at most
    /// one of the two lands.
    pub sender: Option<HeliusSender>,
    /// Astralane's GBX: also takes the block engine's copy of a bundle, the same transactions, so
    /// at most one copy lands and nothing is paid twice; only when a leader connected to it is
    /// about to lead, as its builders build for no other.
    pub gbx: Option<JitoGrpc>,
}

/// A transaction sent over RPC is re-sent this often until it confirms or its blockhash expires:
/// a single send can be dropped on the way to the leader, which is indistinguishable from a slow
/// confirmation, and the signature makes every re-send idempotent.
const RESEND_INTERVAL: Duration = Duration::from_secs(2);
/// How often the status of an in-flight RPC send is polled.
const STATUS_POLL_INTERVAL: Duration = Duration::from_millis(500);
/// Hard ceiling on waiting for an RPC send, in case the blockhash validity check misbehaves.
const SEND_MAX_WAIT: Duration = Duration::from_secs(90);

/// Reads of the wallet balances made while settling a plan, this far apart, before giving up on
/// a lagging RPC node and releasing the plan's claim on the last read.
const SETTLE_ATTEMPTS: usize = 10;
const SETTLE_RETRY_INTERVAL: Duration = Duration::from_millis(200);
/// The most settling may take, whatever the RPC does.
const SETTLE_MAX_WAIT: Duration = Duration::from_secs(3);

/// Counts bundles built, to make each one's push, refresh and tip transactions unique.
static NEXT_SEND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How long an account is left alone after an attempt found no plan (no wallet repay and no
/// sandwich) because no route was found again. In a
/// burst the rebalancer stays out of the way, so the wallet won't be refilled for a while either;
/// a retry costs a quote.
const NO_PLAN_HOLD: Duration = Duration::from_secs(120);

/// How long an account is left alone when no plan was found because its sandwich was rejected in
/// simulation, too large or failed apart from the venues, or the first time a swap venue failed
/// (a timeout, a rate limit, a route that misfits) or no route was found: the next attempt may
/// meet it working.
const VENUE_FAILURE_HOLD: Duration = Duration::from_secs(5);

/// The longest a venue failure's hold grows to: short enough that an account still liquidatable
/// in a burst, where a venue rate-limits for a while, is retried within it.
const VENUE_FAILURE_MAX_HOLD: Duration = Duration::from_secs(20);

/// A venue failure within this long of the account's last one is a repeat: its hold doubles, up
/// to [`VENUE_FAILURE_MAX_HOLD`]. Longer than the longest hold, so attempts between holds keep the
/// count.
const VENUE_FAILURE_REPEAT_WINDOW: Duration = Duration::from_secs(300);

/// No route found again within this long confirms it, and the account is held [`NO_PLAN_HOLD`].
const NO_ROUTE_CONFIRM_WINDOW: Duration = Duration::from_secs(60);
/// A no route or venue failure less than this long after the account's last one is the same
/// moment's (two attempts on one account), not a repeat.
const SAME_INCIDENT: Duration = Duration::from_secs(2);

/// The venues answering for no account for this long, then for one, is a recovery when at least
/// two accounts failed in between: those failures were the venues', not the accounts', and are
/// forgotten with their holds.
const VENUE_SILENCE: Duration = Duration::from_secs(10);

/// How long an account is left alone after `end_liquidation` rejected the seizure as above the
/// premium cap (6090). Sized on exactly the prices the program reads, a liquidation hits it only
/// when the sizing disagrees with the program's, or when the collateral's price rose past the
/// premium margin before it landed; the hold stays short for the latter.
const PREMIUM_CAP_HOLD: Duration = Duration::from_secs(60);

/// How recent another attempt's landing on the account must be to explain a premium-cap failure.
const LANDED_LATELY: Duration = Duration::from_secs(10);

/// How long an account is left alone after its transaction over RPC (bundles off) failed.
const RPC_FAILURE_HOLD: Duration = Duration::from_secs(5);

/// Whether a failure is `end_liquidation` rejecting the seizure as above the premium cap.
fn is_premium_cap_failure(message: &str) -> bool {
    message.contains("0x17ca") || message.contains("LiquidationPremiumTooHigh")
}

/// The feed of `oracle` when eva prices it ahead of the chain and can push it: only sponsored
/// feeds, since nobody else can push to the others and eva never prices them from Hermes.
pub fn pushable_feed(cache: &Cache, oracle: &Pubkey) -> Option<[u8; 32]> {
    let update = price_update(&cache.oracles.try_get_account(oracle).ok()?)?;
    let feed_id = update.price_message.feed_id;
    let behind = cache
        .pyth_prices
        .onchain(oracle)
        .is_some_and(|onchain| update.price_message.publish_time > onchain);
    (behind && price_feed_address(&feed_id) == *oracle).then_some(feed_id)
}

/// The Scope entry `bank` is priced from, when eva holds a newer Lazer price for it than the chain
/// that Scope would take.
pub fn pushable_scope_entry(cache: &Cache, bank: &Pubkey, clock: &Clock) -> Option<PushFeed> {
    let (prices, entry) = cache.banks.get_scope_source(bank)?;
    let scope = &cache.pyth_prices.scope;
    let feed = scope.feed(&prices, entry)?;
    scope.refresh(&feed, clock)?;
    Some(PushFeed::Scope {
        prices: feed.scope.prices,
        entry: feed.entry,
    })
}

/// Why the wallet-funded plan can't go first.
struct WalletShort {
    reason: String,
    /// The wallet holds the tokens, all claimed by liquidations in flight.
    claimed: bool,
}

/// The bundle for Helius Sender, without its tip transaction when its push carries the tip.
struct SenderBundle {
    txs: Vec<VersionedTransaction>,
    /// A tip transaction goes last.
    tip_tx: bool,
}

/// Whether `e` is a bundle no relay took: nothing went out, so another way may.
fn nothing_sent(e: &anyhow::Error) -> bool {
    e.downcast_ref::<NotSent>().is_some() || e.downcast_ref::<NoRelay>().is_some()
}

/// What Sender answered, without its message.
#[derive(Clone, Copy)]
enum SenderSendKind {
    Accepted,
    Uncertain,
    Refused,
}

/// What the watch knows at one poll, for [`should_settle`].
#[derive(Clone, Copy, Debug, Default)]
struct WatchFacts {
    /// Seen processed, or reported landed by the block engine.
    landing: bool,
    /// Every relay's copy is given up (the block engine's failed, unknown or not landed within
    /// [`JITO_LANDING_WINDOW`]; Sender's and GBX's windows passed).
    relays_gave_up: bool,
    blockhash_valid: bool,
    /// This poll's status read failed.
    rpc_unreadable: bool,
    /// Status reads have failed for [`UNREADABLE_WHEN_LOST`].
    rpc_unreadable_long: bool,
    /// The block engine said its copy failed, and it was the only copy.
    only_jito_dead: bool,
    /// Seen processed for [`PROCESSED_WAIT`] while the chain confirmed well past its slot.
    fork_abandoned: bool,
    past_cap: bool,
}

/// Whether the watch stops to settle: at the cap; when the fork a processed liquidation was on is
/// gone; or, for one not landing, once every relay gave up or the blockhash expired, provided the
/// RPC can be read (or has failed long enough, or nothing it says could matter).
fn should_settle(facts: WatchFacts) -> bool {
    if facts.past_cap || facts.fork_abandoned {
        return true;
    }
    if facts.landing {
        return false;
    }
    (facts.relays_gave_up || !facts.blockhash_valid)
        && (!facts.rpc_unreadable || facts.rpc_unreadable_long || facts.only_jito_dead)
}

/// What the final status read before settling found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recheck {
    Processed,
    Unknown,
    Unreadable,
}

/// Whether the final read means waiting on after all: a liquidation landing (seen processed, or
/// reported landed) keeps waiting until its fork is gone; one not landing keeps waiting on an RPC
/// that just failed, unless it has failed long enough or nothing it says could matter. Never past
/// the cap.
fn recheck_keeps_waiting(found: Recheck, facts: WatchFacts) -> bool {
    if facts.past_cap {
        return false;
    }
    match found {
        Recheck::Processed => !facts.fork_abandoned,
        Recheck::Unknown => facts.landing && !facts.fork_abandoned,
        Recheck::Unreadable => {
            !facts.fork_abandoned
                && (facts.landing || (!facts.rpc_unreadable_long && !facts.only_jito_dead))
        }
    }
}

/// Which bundle landed the liquidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Path {
    Jito,
    Sender,
    /// GBX's copy: the block engine never had one.
    Gbx,
    /// The block engine's copy or GBX's, which are the same transactions: the block engine didn't
    /// report its copy landed.
    JitoOrGbx,
}

impl std::fmt::Display for Path {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Path::Jito => "jito",
            Path::Sender => "sender",
            Path::Gbx => "gbx",
            Path::JitoOrGbx => "jito_or_gbx",
        })
    }
}

/// A signature's state on chain.
enum SignatureState {
    Confirmed(u64),
    /// Processed at this slot, not yet confirmed: it may still land.
    Processed(u64),
    Reverted(anyhow::Error),
    /// Not known to the chain.
    Unknown,
    /// The RPC didn't answer: nothing can be concluded.
    Unreadable,
}

/// The bundles a liquidation went out in, as far as telling whether it landed goes.
struct InFlight<'a> {
    /// The block engine took it; with its id unless already processed.
    jito: Option<Option<(&'a JitoClient, &'a str)>>,
    /// The request to the block engine got no usable answer: the bundle may have arrived, with no
    /// id to ask about, so it gets the [`JITO_LANDING_WINDOW`] an accepted one gets.
    jito_uncertain: bool,
    /// Sender took it: its tip transaction's signature, which lands only with Sender's bundle.
    sender_tip: Option<Signature>,
    /// Sender took it, or may have: watched for [`SENDER_LANDING_WINDOW`] even without a
    /// Sender-only signature to tell its landing apart.
    sender_in_flight: bool,
    /// GBX took it, or may have: watched for this long, to the end of its leader's run.
    gbx_window: Option<Duration>,
}

/// What became of a bundle sent to the block engine and Helius Sender.
enum BundleOutcome {
    /// At this slot.
    Landed(u64),
    /// Accepted for the auction (or possibly so) and didn't land: lost, or failed unseen.
    NotLanded,
    /// Refused or never delivered: it took no part in an auction.
    Refused,
}

/// A wallet repay needs no quote and no route, so it goes before a sandwich on another pair unless
/// that earns more than this share more than the wallet funds.
const WALLET_PROFIT_BOOST: I80F48 = I80F48!(0.30);

/// Whether a wallet repay earning `wallet` goes before the sandwich: it must earn more than
/// `min_share` of its own pair's `full` profit (a sandwich of the whole pair), and, when the
/// sandwich takes another pair earning `other`, at least that over 1 + [`WALLET_PROFIT_BOOST`].
fn wallet_goes_first(
    wallet: I80F48,
    full: I80F48,
    min_share: I80F48,
    other: Option<I80F48>,
) -> bool {
    wallet > full * min_share
        && other.is_none_or(|other| wallet * (I80F48::ONE + WALLET_PROFIT_BOOST) >= other)
}

pub struct Executor {
    /// The reads made while an account is in flight: each fails within 2 s, never retried.
    quick: Arc<QuickRpc>,
    cache: Arc<Cache>,
    /// Liability-mint no-route quarantines and per-liquidatee transient backoffs.
    /// Accounts left alone until the instant given, after an attempt that found no plan or failed.
    backoffs: Mutex<HashMap<Pubkey, Instant>>,
    /// The slot each account's last bundle landed at, for its worker to wait for (`landed_slot`).
    landed_slots: Mutex<HashMap<u64, u64>>,
    /// When an attempt on each account last landed, for a concurrent attempt's failure.
    recent_landings: Mutex<HashMap<Pubkey, Instant>>,
    /// When each account last found no route, held only briefly then.
    no_routes: Mutex<HashMap<Pubkey, Instant>>,
    /// Each account's venue failures in a row, and when the venues last answered.
    venue_failures: Mutex<VenueFailures>,
    /// Lands liquidations as Jito bundles, behind a price push when they need one; `None` when
    /// bundles (and so price pushes) are off.
    bundles: Option<BundleLanding>,
    /// The share of its pair's full profit a wallet-funded plan must earn more than to go first.
    wallet_min_profit_share: I80F48,
}

/// An account's venue failures in a row.
#[derive(Clone, Copy)]
struct VenueFailureCount {
    /// Repeats after the first.
    repeats: u32,
    /// When the last one was counted.
    counted_at: Instant,
    /// Until when the last one held the account.
    held_until: Option<Instant>,
}

#[derive(Default)]
struct VenueFailures {
    accounts: HashMap<Pubkey, VenueFailureCount>,
    /// When the venues last answered for any account.
    answered_at: Option<Instant>,
}

/// Why no sandwich went, for the hold it earns.
#[derive(Clone, Copy)]
enum NoSandwich {
    /// The swap venues' answer held no usable route, and wasn't a "no route" answer.
    VenueFailure,
    /// The venues answered with no route that pays or fits.
    NoRoute,
    /// The venues answered with a route, but the sandwich was too large or rejected in
    /// simulation.
    Answered,
    /// The sandwich failed apart from the venues: building it, or a simulation that couldn't run.
    Unassembled,
}

impl Executor {
    pub fn new(
        rpc_client: RpcClient,
        cache: Arc<Cache>,
        bundles: Option<BundleLanding>,
        wallet_min_profit_share: I80F48,
    ) -> Self {
        let quick = QuickRpc::shared(rpc_client.url());
        Self {
            quick,
            cache,
            backoffs: Mutex::new(HashMap::new()),
            landed_slots: Mutex::new(HashMap::new()),
            recent_landings: Mutex::new(HashMap::new()),
            no_routes: Mutex::new(HashMap::new()),
            venue_failures: Mutex::new(VenueFailures::default()),
            bundles,
            wallet_min_profit_share,
        }
    }

    /// The slot attempt `attempt_id`, which just returned, landed at, when it went as a bundle;
    /// taken, so it is reported once. By attempt: two may be in flight on one account.
    pub fn landed_slot(&self, attempt_id: u64) -> Option<u64> {
        self.landed_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&attempt_id)
    }

    /// Whether `try_execute` would skip `intent` for now: the target failed recently.
    pub fn is_on_hold(&self, intent: &PreparedLiquidatableAccount) -> Result<bool> {
        self.is_backed_off(&intent.liquidatee_account.address)
    }

    /// Assemble, gate, and land a single liquidation, sized on the current state by the caller.
    pub fn try_execute(
        &self,
        strategy: &dyn LiquidationStrategy,
        intent: &PreparedLiquidatableAccount,
    ) -> Result<()> {
        // A target that failed recently (rate limit, no plan, a lost bundle) is backed off before
        // any quote is spent; the backoff expires so a recovering target retries.
        if self.is_backed_off(&intent.liquidatee_account.address)? {
            info!(
                "LIQUIDATION_ATTEMPT_END attempt_id={} account={} outcome=skipped reason=backed_off",
                intent.attempt_id, intent.liquidatee_account.address
            );
            return Ok(());
        }
        if let Some(push) = &intent.push {
            let oracle_state: Vec<String> = push
                .feeds
                .iter()
                .map(|(oracle, signed)| {
                    let cached = self
                        .cache
                        .oracles
                        .try_get_account(oracle)
                        .ok()
                        .and_then(|account| price_update(&account))
                        .map(|update| update.price_message.publish_time);
                    format!(
                        "{}:pushed_time={},cached_time={:?},chain_time={:?},price={}e{},conf={}",
                        oracle,
                        signed.message.publish_time,
                        cached,
                        self.cache.pyth_prices.onchain(oracle),
                        signed.message.price,
                        signed.message.exponent,
                        signed.message.conf
                    )
                })
                .collect();
            info!(
                "LIQUIDATION_ORACLE_STATE attempt_id={} account={} feeds={:?}",
                intent.attempt_id, intent.liquidatee_account.address, oracle_state
            );
        }
        let started = Instant::now();
        let result = self.try_execute_inner(strategy, intent);
        match &result {
            Ok(()) => info!(
                "LIQUIDATION_ATTEMPT_END attempt_id={} account={} outcome=success elapsed_ms={}",
                intent.attempt_id,
                intent.liquidatee_account.address,
                started.elapsed().as_millis()
            ),
            Err(_) => warn!(
                "LIQUIDATION_ATTEMPT_END attempt_id={} account={} outcome=failure elapsed_ms={}",
                intent.attempt_id,
                intent.liquidatee_account.address,
                started.elapsed().as_millis()
            ),
        }
        result
    }

    fn try_execute_inner(
        &self,
        strategy: &dyn LiquidationStrategy,
        intent: &PreparedLiquidatableAccount,
    ) -> Result<()> {
        let liab_mint = self.intent_liab_mint(intent)?;

        // The evaluation sized the liquidation on the prices its push posts, which go out first.
        let push = if self.bundles.is_some() {
            intent.push.as_ref()
        } else {
            None
        };
        let must_push = push.is_some();

        let Some(bundles) = &self.bundles else {
            return self.execute_over_rpc(strategy, intent, liab_mint);
        };
        // While the block engine is down, what needs no push goes over RPC. A push never goes out
        // without its bundle, so a liquidation that needs one goes through Sender alone when Sender
        // takes it (its tip meets the minimum, the push fits), and otherwise gives way to the
        // smaller liquidation the chain's prices allow, or waits.
        if bundles.jito.is_down() {
            // Over RPC: Sender relays bundles partly through the block engine, so alone it may not
            // land them while that is down.
            if !must_push {
                return self.execute_over_rpc(strategy, intent, liab_mint);
            }
            if bundles
                .sender
                .as_ref()
                .is_some_and(|sender| !sender.is_down())
            {
                let result = self.execute_as_bundle(strategy, intent, liab_mint, push);
                // Nothing went out (`NotSent` too: the block engine came back up mid-attempt and
                // refused it).
                let no_relay = result.as_ref().is_err_and(|e| {
                    e.downcast_ref::<NoRelay>().is_some()
                        || e.downcast_ref::<NotSent>().is_some()
                        || e.downcast_ref::<PushFailure>().is_some()
                });
                if !no_relay {
                    return result;
                }
            }
            if let Some(unpushed) = intent.without_push.as_deref() {
                let liab_mint = self.intent_liab_mint(unpushed)?;
                return self.execute_over_rpc(strategy, unpushed, liab_mint);
            }
            return Err(anyhow!(
                "the block engine is down and the liquidation needs a price push"
            ));
        }
        // Every liquidation goes as a bundle. A slot is all but always free at the key's rate,
        // and a wait for one is a few milliseconds.
        if let Some(push) = push {
            // A push that can't go gives way to the smaller liquidation the chain's prices already
            // allow, when there is one.
            let result = self.execute_as_bundle(strategy, intent, liab_mint, Some(push));
            if let (Err(e), Some(unpushed)) = (&result, intent.without_push.as_deref()) {
                if e.downcast_ref::<PushFailure>().is_some() {
                    let result = self.execute_without_push(strategy, unpushed);
                    if result.as_ref().is_err_and(nothing_sent) {
                        let liab_mint = self.intent_liab_mint(unpushed)?;
                        return self.execute_over_rpc(strategy, unpushed, liab_mint);
                    }
                    return result;
                }
                // No relay took it (the block engine refusing, as when congested, and no Sender
                // copy): the unpushed liquidation goes over RPC rather than nowhere.
                if nothing_sent(e) {
                    let liab_mint = self.intent_liab_mint(unpushed)?;
                    return self.execute_over_rpc(strategy, unpushed, liab_mint);
                }
            }
            return result;
        }
        let result = self.execute_as_bundle(strategy, intent, liab_mint, None);
        if result.as_ref().is_err_and(nothing_sent) {
            return self.execute_over_rpc(strategy, intent, liab_mint);
        }
        result
    }

    /// Whether a wallet-funded plan goes before the sandwich (`wallet_goes_first`).
    fn wallet_plan_suffices(
        &self,
        plan: &ExecutionPlan,
        intent: &PreparedLiquidatableAccount,
    ) -> bool {
        wallet_goes_first(
            plan.profit,
            intent.expected_profit(),
            self.wallet_min_profit_share,
            // On the same prices as the wallet's.
            intent
                .sandwich_pair
                .as_ref()
                .map(|pair| pair.profit.min(pair.real_time_profit)),
        )
    }

    /// The wallet-funded plan, when it earns enough to go before the sandwich.
    fn sufficient_wallet_plan(
        &self,
        strategy: &dyn LiquidationStrategy,
        intent: &PreparedLiquidatableAccount,
        landing: Landing,
    ) -> std::result::Result<ExecutionPlan, WalletShort> {
        let liquidatee = intent.liquidatee_account.address;
        let short = match strategy.assemble_with_inventory(intent, landing) {
            Ok(plan) if self.wallet_plan_suffices(&plan, intent) => return Ok(plan),
            // Dropped, releasing its claim while the sandwich is quoted.
            Ok(plan) => WalletShort {
                reason: format!(
                    "the wallet funds only ${:.4} of the ${:.4} profit",
                    plan.profit.to_num::<f64>(),
                    intent.expected_profit().to_num::<f64>()
                ),
                claimed: false,
            },
            Err(e) => WalletShort {
                reason: e.to_string(),
                claimed: e.downcast_ref::<WalletClaimed>().is_some(),
            },
        };
        debug!("No wallet-funded plan for {liquidatee}: {}", short.reason);
        Err(short)
    }

    /// Single transactions over RPC, with bundles off: the wallet-funded plan when it earns
    /// enough (checked by the send's preflight), then the sandwich (simulated while built).
    fn execute_over_rpc(
        &self,
        strategy: &dyn LiquidationStrategy,
        intent: &PreparedLiquidatableAccount,
        liab_mint: Pubkey,
    ) -> Result<()> {
        let liquidatee = intent.liquidatee_account.address;
        let wallet_short = match self.sufficient_wallet_plan(strategy, intent, Landing::Rpc) {
            Ok(plan) => {
                return self.land_wallet_plan(&liquidatee, intent.attempt_id, plan, Preflight::Run)
            }
            Err(short) => short,
        };

        // A sandwich funds itself from the seized collateral and touches no wallet inventory.
        match strategy.assemble_sandwich(&intent.for_sandwich(), Landing::Rpc) {
            Ok(Sandwich::Plan(ExecutionPlan { tx, .. })) => {
                self.venues_answered(&liquidatee);
                // Simulated while it was built: no second check on the way out.
                // It claims no wallet tokens, so nothing waits for the balances to be re-read.
                info!(
                    "LIQUIDATION_RPC_SUBMIT attempt_id={} account={} signature={:?}",
                    intent.attempt_id,
                    liquidatee,
                    tx.signatures.first().map(ToString::to_string)
                );
                let result = self.send_over_rpc(&tx, "Sandwich", Preflight::Skip);
                self.note_result(&liquidatee, &result);
                result
            }
            no_sandwich => {
                self.note_venue_answer(&liquidatee, &no_sandwich);
                // What the wallet funds is better than nothing when no sandwich can go.
                if let Some(plan) = self.partial_wallet_plan(strategy, intent, Landing::Rpc) {
                    return self.land_wallet_plan(
                        &liquidatee,
                        intent.attempt_id,
                        plan,
                        Preflight::Run,
                    );
                }
                self.no_plan(&liquidatee, liab_mint, &wallet_short, no_sandwich)
            }
        }
    }

    /// `unpushed`, a liquidation the chain's prices allow, in a bundle without a push.
    fn execute_without_push(
        &self,
        strategy: &dyn LiquidationStrategy,
        unpushed: &PreparedLiquidatableAccount,
    ) -> Result<()> {
        let liquidatee = unpushed.liquidatee_account.address;
        let liab_mint = self.intent_liab_mint(unpushed)?;
        info!("Liquidating {liquidatee} without a push, on the chain's prices: the push can't go");
        self.execute_as_bundle(strategy, unpushed, liab_mint, None)
    }

    /// A wallet-funded plan for whatever share of `intent` the wallet funds, even below the share
    /// that lets it go first: when no sandwich can go, it is the only plan. `None` when the wallet
    /// funds less than the minimum profit.
    fn partial_wallet_plan(
        &self,
        strategy: &dyn LiquidationStrategy,
        intent: &PreparedLiquidatableAccount,
        landing: Landing,
    ) -> Option<ExecutionPlan> {
        let plan = strategy.assemble_with_inventory(intent, landing).ok()?;
        info!(
            "{}: no sandwich; repaying the share the wallet funds, for ${:.4}",
            intent.liquidatee_account.address,
            plan.profit.to_num::<f64>()
        );
        Some(plan)
    }

    /// Neither plan: the wallet funds too little and no sandwich fits (`no_sandwich`, an error when
    /// it failed outright). The account is held, unless the wallet's tokens are only claimed by
    /// liquidations in flight.
    fn no_plan(
        &self,
        liquidatee: &Pubkey,
        liab_mint: Pubkey,
        wallet_short: &WalletShort,
        no_sandwich: Result<Sandwich>,
    ) -> Result<()> {
        let short = &wallet_short.reason;
        // A sandwich the venues have no route for is held long; one they fail on, longer each
        // time; any other briefly, as the next attempt may build it.
        let (e, kind) = match no_sandwich {
            Err(e) => (
                anyhow!("no plan for {liquidatee} (debt {liab_mint}): {short}, and the sandwich failed: {e}"),
                NoSandwich::Unassembled,
            ),
            Ok(Sandwich::Unavailable { no_route: true }) => (
                anyhow!("no plan for {liquidatee} (debt {liab_mint}): {short}, and no sandwich route pays or fits"),
                NoSandwich::NoRoute,
            ),
            Ok(Sandwich::Rejected) => (
                anyhow!("no plan for {liquidatee} (debt {liab_mint}): {short}, and the sandwich was rejected in simulation"),
                NoSandwich::Answered,
            ),
            Ok(Sandwich::TooLarge) => (
                anyhow!("no plan for {liquidatee} (debt {liab_mint}): {short}, and every sandwich route is too large"),
                NoSandwich::Answered,
            ),
            Ok(Sandwich::Unavailable { no_route: false }) => (
                anyhow!("no plan for {liquidatee} (debt {liab_mint}): {short}, and the sandwich can't go (venue failure)"),
                NoSandwich::VenueFailure,
            ),
            Ok(Sandwich::Plan(_)) => (
                anyhow!("no plan for {liquidatee} (debt {liab_mint}): {short}, and the sandwich built was not taken"),
                NoSandwich::Answered,
            ),
        };
        if matches!(kind, NoSandwich::Answered | NoSandwich::NoRoute) {
            self.venues_answered(liquidatee);
        }
        // Tokens only claimed by liquidations in flight are free again in seconds: no hold, and
        // nothing counted towards one.
        if !wallet_short.claimed {
            let hold = match kind {
                NoSandwich::VenueFailure => self.venue_failure_hold(liquidatee),
                NoSandwich::NoRoute => self.no_route_hold(liquidatee),
                NoSandwich::Answered | NoSandwich::Unassembled => VENUE_FAILURE_HOLD,
            };
            let until = self.hold(liquidatee, hold, &format!("{e}"));
            if matches!(kind, NoSandwich::VenueFailure) {
                self.note_venue_failure_hold(liquidatee, until);
            }
        }
        Err(e)
    }

    /// Forgets `liquidatee`'s venue failures once it landed.
    fn forget_venue_failures(&self, liquidatee: &Pubkey) {
        self.venue_failures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .accounts
            .remove(liquidatee);
    }

    /// The venues answered for `liquidatee`: its venue failures, and the hold they set, are over.
    /// After [`VENUE_SILENCE`] the venues answered for no account while several failed, those
    /// failures were the venues': they are forgotten, and the holds they set lifted.
    fn venues_answered(&self, liquidatee: &Pubkey) {
        let now = Instant::now();
        let lifted: Vec<(Pubkey, Instant)> = {
            let mut failures = self
                .venue_failures
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let own = failures.accounts.remove(liquidatee);
            // The venues answer for the account: its own venue-failure hold is over too.
            let mut lifted: Vec<(Pubkey, Instant)> = own
                .and_then(|count| count.held_until)
                .map(|until| (*liquidatee, until))
                .into_iter()
                .collect();
            let last_answer = failures.answered_at.replace(now);
            let silence =
                last_answer.is_none_or(|at| now.saturating_duration_since(at) >= VENUE_SILENCE);
            let in_silence =
                |count: &VenueFailureCount| last_answer.is_none_or(|at| count.counted_at > at);
            // An outage fails many accounts; one account failing alone is its own failure.
            let failed_in_silence = failures.accounts.values().filter(|c| in_silence(c)).count()
                + usize::from(own.is_some_and(|count| in_silence(&count)));
            if silence && failed_in_silence >= 2 {
                failures.accounts.retain(|account, count| {
                    let counted_in_silence = in_silence(count);
                    if counted_in_silence {
                        lifted.extend(count.held_until.map(|until| (*account, until)));
                    }
                    !counted_in_silence
                });
            }
            lifted
        };
        if lifted.is_empty() {
            return;
        }
        let mut backoffs = self.backoffs.lock().unwrap_or_else(|e| e.into_inner());
        for (account, until) in lifted {
            if backoffs.get(&account) == Some(&until) {
                backoffs.remove(&account);
            }
        }
    }

    /// Records that the venues answered for `liquidatee` when the sandwich didn't go but they did
    /// answer (no route, or a route rejected or too large), before a partial wallet plan may go
    /// instead and skip [`Self::no_plan`].
    fn note_venue_answer(&self, liquidatee: &Pubkey, no_sandwich: &Result<Sandwich>) {
        if matches!(
            no_sandwich,
            Ok(Sandwich::Rejected | Sandwich::TooLarge | Sandwich::Unavailable { no_route: true })
        ) {
            self.venues_answered(liquidatee);
        }
    }

    /// The hold for an account whose sandwich a venue failed: [`VENUE_FAILURE_HOLD`],
    /// doubled for each repeat, up to [`VENUE_FAILURE_MAX_HOLD`]. A failure that persists (routes over the
    /// liquidation's account limit or calling a program it can't, a rate limit) otherwise costs
    /// a quote every few seconds.
    fn venue_failure_hold(&self, liquidatee: &Pubkey) -> Duration {
        let now = Instant::now();
        let mut failures = self
            .venue_failures
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        failures.accounts.retain(|_, count| {
            now.saturating_duration_since(count.counted_at) < VENUE_FAILURE_REPEAT_WINDOW
        });
        let repeats = match failures.accounts.get_mut(liquidatee) {
            // Another attempt on the account at the same moment met the same venue answers.
            Some(count) if now.saturating_duration_since(count.counted_at) < SAME_INCIDENT => {
                count.repeats
            }
            Some(count) => {
                count.repeats = count.repeats.saturating_add(1);
                count.counted_at = now;
                count.repeats
            }
            None => {
                failures.accounts.insert(
                    *liquidatee,
                    VenueFailureCount {
                        repeats: 0,
                        counted_at: now,
                        held_until: None,
                    },
                );
                0
            }
        };
        VENUE_FAILURE_HOLD
            .saturating_mul(1u32.checked_shl(repeats).unwrap_or(u32::MAX))
            .min(VENUE_FAILURE_MAX_HOLD)
    }

    /// Records the hold `liquidatee`'s venue failure set, for a recovery to lift.
    fn note_venue_failure_hold(&self, liquidatee: &Pubkey, until: Instant) {
        if let Some(count) = self
            .venue_failures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .accounts
            .get_mut(liquidatee)
        {
            // Two attempts at once may record theirs in either order: the later end is the hold.
            count.held_until = count.held_until.max(Some(until));
        }
    }

    /// The hold for an account that found no route: brief the first time, as a venue that failed
    /// while the others answered short looks the same; [`NO_PLAN_HOLD`] once a retry confirms it.
    fn no_route_hold(&self, liquidatee: &Pubkey) -> Duration {
        let now = Instant::now();
        let mut no_routes = self.no_routes.lock().unwrap_or_else(|e| e.into_inner());
        no_routes.retain(|_, at| now.saturating_duration_since(*at) < NO_ROUTE_CONFIRM_WINDOW);
        match no_routes.get(liquidatee).copied() {
            // Another attempt on the account at the same moment saw the same venue answers: that
            // isn't a retry confirming it.
            Some(first) if now.saturating_duration_since(first) < SAME_INCIDENT => {
                VENUE_FAILURE_HOLD
            }
            Some(_) => {
                no_routes.remove(liquidatee);
                NO_PLAN_HOLD
            }
            None => {
                no_routes.insert(*liquidatee, now);
                VENUE_FAILURE_HOLD
            }
        }
    }

    /// Brings the cached wallet balances up to the moment of the call, after a liquidation or sell
    /// that may have changed them; the Geyser updates reporting that are only applied when the
    /// liquidator loop drains them.
    ///
    /// The balances are re-read until the read is at or past the slot the RPC was at when this was
    /// called, which is at or past the slot of any transaction the caller saw confirm. The token
    /// cache never lets an older read replace a newer one, so once this returns, the tokens the
    /// caller spent can no longer look free, and its claim on them can be released.
    pub fn refresh_wallet_balances(&self) {
        let started = Instant::now();
        let settled_at = match self.quick.processed_slot() {
            Ok(slot) => slot,
            Err(e) => {
                warn!("Failed to read the slot before refreshing the wallet balances: {e}");
                0
            }
        };
        for _ in 0..SETTLE_ATTEMPTS {
            // The account and its claim wait on this: `SETTLE_MAX_WAIT`, plus one read at most.
            if started.elapsed() >= SETTLE_MAX_WAIT {
                break;
            }
            // Every read checks the deadline, so it holds within one call's timeout.
            match self.cache.refresh_wallet_tokens_with(|chunk| {
                if started.elapsed() >= SETTLE_MAX_WAIT {
                    return Err(anyhow!("out of time"));
                }
                self.quick.multiple_accounts(chunk)
            }) {
                Ok(read_at) if read_at >= settled_at => return,
                Ok(read_at) => debug!(
                    "Wallet balances read at slot {read_at}, short of {settled_at}; reading again"
                ),
                Err(e) => warn!("Failed to refresh the wallet balances: {e}"),
            }
            thread::sleep(SETTLE_RETRY_INTERVAL);
        }
        warn!(
            "The wallet balances could not be read at or past slot {settled_at}; releasing the claim on the last read"
        );
    }

    /// Lands a plan that spends wallet inventory, then re-reads the wallet balances before
    /// releasing the tokens it claimed, so the spent tokens never look free.
    fn land_wallet_plan(
        &self,
        liquidatee: &Pubkey,
        attempt_id: u64,
        plan: ExecutionPlan,
        preflight: Preflight,
    ) -> Result<()> {
        let ExecutionPlan { tx, claim, .. } = plan;
        info!(
            "LIQUIDATION_RPC_SUBMIT attempt_id={} account={} signature={:?}",
            attempt_id,
            liquidatee,
            tx.signatures.first().map(ToString::to_string)
        );
        let result = self.send_over_rpc(&tx, "Wallet-funded", preflight);
        self.note_result(liquidatee, &result);
        self.refresh_wallet_balances();
        drop(claim);
        result
    }

    /// Simulates `tx` against the chain's current state; a failure carries the program's last logs.
    fn simulate(&self, tx: &VersionedTransaction) -> Result<()> {
        match self.quick.simulate(tx)? {
            None => Ok(()),
            Some((err, logs)) => Err(anyhow!("simulation failed: {err}; full_logs: {logs:?}")),
        }
    }

    /// Why a bundle that didn't land didn't, as far as simulating its liquidation alone now tells
    /// (after the fact, off the landing path): only for a liquidation that went alone, since one
    /// behind a push or a refresh would fail the solo simulation for their absence.
    fn why_not_landed(&self, bundle: &[VersionedTransaction], behind_others: bool) -> String {
        if behind_others {
            return "lost or dropped (behind a push or a refresh, so not simulated alone)"
                .to_string();
        }
        match bundle.last().map(|tx| self.simulate(tx)) {
            Some(Ok(())) => "its liquidation passes simulation now, so it lost or expired".into(),
            Some(Err(e)) => format!("its liquidation fails: {e}"),
            None => "empty bundle".into(),
        }
    }

    /// Lands the liquidation as an unsimulated bundle (Jito, and Sender when it takes it), behind
    /// `push` when it was sized on one:
    /// the wallet-funded plan when it earns enough, otherwise the sandwich.
    fn execute_as_bundle(
        &self,
        strategy: &dyn LiquidationStrategy,
        intent: &PreparedLiquidatableAccount,
        liab_mint: Pubkey,
        push: Option<&PushedPrices>,
    ) -> Result<()> {
        let liquidatee = intent.liquidatee_account.address;
        let bundles = self
            .bundles
            .as_ref()
            .ok_or_else(|| anyhow!("bundles are off"))?;
        // Makes this bundle's push, refresh and tip transactions its own.
        let send = NEXT_SEND.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // The Kamino and JupLend refreshes go ahead of the liquidation when the bundle has room:
        // with the push, or in a transaction of their own. The liquidation's route gets their
        // accounts. Otherwise the liquidation keeps them.
        let refresh = strategy.refresh_ixs(intent).unwrap_or_else(|e| {
            debug!("{liquidatee}: refreshes kept in the liquidation ({e})");
            Vec::new()
        });
        let mut landing = Landing::Bundle;
        // The push first: without it there is nothing to bundle, and no quote is spent.
        let prices = push;
        let push = match prices {
            None => None,
            Some(prices) => {
                // The chain moved past a price the liquidation was sized on: the program would
                // read the newer one, and the unpushed sizing is as stale. The next evaluation
                // sizes on the chain as it is.
                if let Some((oracle, _)) = prices.feeds.iter().find(|(oracle, signed)| {
                    self.cache
                        .pyth_prices
                        .onchain(oracle)
                        .is_some_and(|chain| chain > signed.publish_time())
                }) {
                    return Err(LostRace(format!(
                        "the chain moved past the price of {oracle} it was sized on"
                    ))
                    .into());
                }
                if let Some(refresh) = prices
                    .scope
                    .iter()
                    .find(|refresh| self.cache.pyth_prices.scope.chain_moved_past(refresh))
                {
                    return Err(LostRace(format!(
                        "the chain moved past the price of Scope entry {} of {} it was sized on",
                        refresh.feed.entry, refresh.feed.scope.prices
                    ))
                    .into());
                }
                let now = solana_clock::Clock {
                    unix_timestamp: std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(i64::MAX, |since| since.as_secs() as i64),
                    ..Default::default()
                };
                if let Some(refresh) = prices
                    .scope
                    .iter()
                    .find(|refresh| !self.cache.pyth_prices.scope.still_posts(refresh, &now))
                {
                    // Frozen or remapped since, Scope would skip the refresh without failing; with
                    // the treasury or the signer's trust changed, the Lazer program fails it.
                    return Err(LostRace(format!(
                        "Scope entry {} of {} is no longer refreshed as it was sized on",
                        refresh.feed.entry, refresh.feed.scope.prices
                    ))
                    .into());
                }
                let carrying = if refresh.is_empty() {
                    None
                } else {
                    bundles
                        .pusher
                        .push_transactions(prices, &refresh, None, send)
                        .ok()
                };
                if carrying.is_some() {
                    landing = Landing::BundleRefreshed;
                }
                match carrying.map_or_else(
                    || bundles.pusher.push_transactions(prices, &[], None, send),
                    Ok,
                ) {
                    Ok(push) => Some(push),
                    Err(e) => {
                        // Not held: the next evaluation sizes on what can be pushed then.
                        let e = PushFailure(format!(
                            "can't push the {} price(s) it needs: {e}",
                            prices.len()
                        ));
                        return Err(e.into());
                    }
                }
            }
        };
        if let Some(prices) = prices {
            info!(
                "LIQUIDATION_PRICE_PUSH attempt_id={} account={} feed_ids={:?} publish_times={:?} scope_entries={:?} push_tx_count={}",
                intent.attempt_id,
                liquidatee,
                prices
                    .feeds
                    .iter()
                    .map(|(_, signed)| bs58::encode(signed.message.feed_id).into_string())
                    .collect::<Vec<_>>(),
                prices
                    .feeds
                    .iter()
                    .map(|(_, signed)| signed.publish_time())
                    .collect::<Vec<_>>(),
                prices
                    .scope
                    .iter()
                    .map(|r| (r.feed.entry, r.update.feed_id, r.price.unix_timestamp))
                    .collect::<Vec<_>>(),
                push.as_ref().map_or(0, |push| push.txs.len())
            );
        }
        // Push, refresh, liquidation and tip.
        let push_txs = push.as_ref().map_or(0, |push| push.txs.len());
        let mut refresh_tx = None;
        if !refresh.is_empty() && landing == Landing::Bundle && push_txs + 3 <= MAX_BUNDLE_TXS {
            match bundles.pusher.transaction(&refresh, send) {
                Ok(Some(tx)) => {
                    refresh_tx = Some(tx);
                    landing = Landing::BundleRefreshed;
                }
                Ok(None) => debug!("{liquidatee}: its refreshes don't fit a transaction"),
                Err(e) => debug!("{liquidatee}: refreshes kept in the liquidation ({e})"),
            }
        }

        let wallet_short = match self.sufficient_wallet_plan(strategy, intent, landing) {
            Ok(plan) => {
                return self.land_bundle(
                    strategy,
                    bundles,
                    intent,
                    push.as_ref(),
                    refresh_tx,
                    plan,
                    "wallet-funded",
                    send,
                )
            }
            Err(short) => short,
        };
        match strategy.assemble_sandwich(&intent.for_sandwich(), landing) {
            Ok(Sandwich::Plan(plan)) => {
                self.venues_answered(&intent.liquidatee_account.address);
                self.land_bundle(
                    strategy,
                    bundles,
                    intent,
                    push.as_ref(),
                    refresh_tx,
                    plan,
                    "sandwich",
                    send,
                )
            }
            no_sandwich => {
                self.note_venue_answer(&intent.liquidatee_account.address, &no_sandwich);
                // What the wallet funds is better than nothing when no sandwich can go.
                if let Some(plan) = self.partial_wallet_plan(strategy, intent, landing) {
                    return self.land_bundle(
                        strategy,
                        bundles,
                        intent,
                        push.as_ref(),
                        refresh_tx,
                        plan,
                        "wallet-funded (partial)",
                        send,
                    );
                }
                self.no_plan(&liquidatee, liab_mint, &wallet_short, no_sandwich)
            }
        }
    }

    /// Sends `[push..] [refresh] [liquidation] [tip]`, the tip a share of the plan's profit, and
    /// settles it.
    #[allow(clippy::too_many_arguments)]
    fn land_bundle(
        &self,
        strategy: &dyn LiquidationStrategy,
        bundles: &BundleLanding,
        intent: &PreparedLiquidatableAccount,
        push: Option<&PricePush>,
        refresh_tx: Option<VersionedTransaction>,
        plan: ExecutionPlan,
        kind: &str,
        send: u64,
    ) -> Result<()> {
        let liquidatee = intent.liquidatee_account.address;
        let ExecutionPlan { tx, claim, profit } = plan;
        let profit_lamports = strategy.lamports_for_value(profit).unwrap_or_else(|e| {
            warn!("Can't price the profit of {liquidatee} in SOL ({e}); tipping the floor");
            0
        });
        // A few lamports off or on per send, so two bundles' tip transactions are never the same,
        // within the cap.
        let tip = bundles.tip_estimator.tip_for(profit_lamports, send % 1_000);
        // Sender's copy, at most four transactions: the same refresh and liquidation, behind the
        // push built again with Sender's tip inside, or followed by a tip transaction.
        let sender_bundle = match (&bundles.sender, push) {
            (Some(sender), _) if tip < helius_sender::MIN_TIP_LAMPORTS || sender.is_down() => None,
            // Without the block engine, a bundle with no push goes over RPC instead (the caller's
            // fallback for a bundle nothing took): Sender alone may not land it then.
            (Some(_), None) if bundles.jito.is_down() => None,
            (Some(_), Some(push)) => self.sender_push(bundles, push, tip, send).and_then(|txs| {
                let mut txs = txs;
                txs.extend(refresh_tx.clone());
                txs.push(tx.clone());
                (txs.len() <= MAX_SENDER_BUNDLE_TXS).then_some(SenderBundle { txs, tip_tx: false })
            }),
            (Some(_), None) => Some(SenderBundle {
                txs: refresh_tx.iter().cloned().chain([tx.clone()]).collect(),
                tip_tx: true,
            }),
            (None, _) => None,
        };
        let mut bundle = push.map(|push| push.txs.clone()).unwrap_or_default();
        let push_signatures: Vec<String> = bundle
            .iter()
            .filter_map(|tx| tx.signatures.first().map(ToString::to_string))
            .collect();
        let behind_refresh = refresh_tx.is_some();
        bundle.extend(refresh_tx);
        bundle.push(tx);
        let alone = bundle.len() == 1;
        // Whether the block engine was skipped as down, decided once, for what a refusal means.
        let jito_down = bundles.jito.is_down();
        // GBX takes the block engine's copy, when one of its leaders is about to lead.
        let gbx = bundles
            .gbx
            .as_ref()
            .filter(|_| !jito_down)
            .and_then(|gbx| Some((gbx, gbx.gbx_window(GBX_LEAD_SLOTS)?)));
        info!(
            "LIQUIDATION_BUNDLE attempt_id={} account={} plan={} estimated_profit_usd={:.6} tip_lamports={} push_tx_count={} push_signatures={:?} sender={} gbx={}",
            intent.attempt_id,
            liquidatee,
            kind,
            profit.to_num::<f64>(),
            tip,
            push.map_or(0, |push| push.txs.len()),
            push_signatures,
            sender_bundle.is_some(),
            gbx.is_some()
        );

        // The request slot is taken only now, everything built, so none is held while quoting.
        // With Sender taking the bundle too, it doesn't wait for one (unless Sender refuses).
        let slot = if jito_down {
            None
        } else if sender_bundle.is_some() {
            bundles.jito.try_reserve()
        } else {
            Some(bundles.jito.reserve())
        };
        let result = match self.send_bundle(
            intent.attempt_id,
            bundles,
            &bundle,
            sender_bundle.as_ref(),
            gbx,
            tip,
            slot,
            jito_down,
        ) {
            Ok(BundleOutcome::Landed(slot)) => {
                self.landed_slots
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(intent.attempt_id, slot);
                Ok(())
            }
            // Why is asked after the claim is released, below: it costs a simulation.
            Ok(BundleOutcome::NotLanded) => Err(LostRace(String::new()).into()),
            Ok(BundleOutcome::Refused) if jito_down => Err(NoRelay(format!(
                "the bundle for {liquidatee} wasn't sent: the block engine is down and neither Sender nor GBX took it"
            ))
            .into()),
            Ok(BundleOutcome::Refused) => {
                Err(NotSent(format!("the bundle for {liquidatee} wasn't sent")).into())
            }
            Err(e) if e.downcast_ref::<BuildFailure>().is_some() => {
                Err(NotSent(format!("the bundle for {liquidatee} wasn't sent: {e}")).into())
            }
            Err(e) => Err(e),
        };
        // A sandwich claims no wallet tokens, and a bundle that never went out spent none: nothing
        // waits for the balances to be re-read.
        let sent = !result.as_ref().is_err_and(|e| {
            e.downcast_ref::<NoRelay>().is_some() || e.downcast_ref::<NotSent>().is_some()
        });
        if claim.is_some() && sent {
            self.refresh_wallet_balances();
        }
        drop(claim);
        let result = match result {
            Err(e) if e.downcast_ref::<LostRace>().is_some() => Err(LostRace(format!(
                "the bundle for {liquidatee} didn't land: {}",
                self.why_not_landed(&bundle, push.is_some() || behind_refresh)
            ))
            .into()),
            result => result,
        };
        // A bundle that didn't land costs nothing and holds nothing back: the account is evaluated
        // afresh. Only the premium cap holds it, as retrying the same sizing fails the same way.
        match &result {
            Ok(()) => {
                self.clear_target_backoff(&liquidatee);
                self.recent_landings
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(liquidatee, Instant::now());
            }
            // Only when the liquidation went alone does its simulation tell; and not just after
            // another attempt on the account landed, which restarts its premium's growth: this
            // one was sized on the grown premium, the next is sized on the new one.
            Err(e)
                if alone
                    && is_premium_cap_failure(&e.to_string())
                    && !self.landed_lately(&liquidatee) =>
            {
                self.hold(&liquidatee, PREMIUM_CAP_HOLD, "premium cap");
            }
            Err(_) => {}
        }
        result
    }

    /// `push` built again with Sender's tip in one of its transactions, so Sender's bundle has
    /// room for the liquidation within its four.
    fn sender_push(
        &self,
        bundles: &BundleLanding,
        push: &PricePush,
        tip: u64,
        send: u64,
    ) -> Option<Vec<VersionedTransaction>> {
        let tip = helius_sender::tip_instruction(&bundles.signer.pubkey(), tip)
            .map_err(|e| warn!("No Sender tip: {e}"))
            .ok()?;
        bundles
            .pusher
            .push_transactions(&push.prices, &push.trailing, Some(&tip), send)
            .map(|push| push.txs)
            .map_err(|e| debug!("No Sender bundle: the push with its tip doesn't fit ({e})"))
            .ok()
    }

    /// Sends `bundle` to the block engine in `slot` with a Jito tip transaction appended, the same
    /// to `gbx` (with how long its copy has to land) when the block engine gets it, and
    /// `sender_bundle` to Helius Sender, all at once. All end in the same liquidation, so at most
    /// one lands. Returns whether it landed.
    #[allow(clippy::too_many_arguments)]
    fn send_bundle(
        &self,
        attempt_id: u64,
        bundles: &BundleLanding,
        bundle: &[VersionedTransaction],
        sender_bundle: Option<&SenderBundle>,
        gbx: Option<(&JitoGrpc, Duration)>,
        tip: u64,
        slot: Option<JitoSlot<'_>>,
        jito_down: bool,
    ) -> Result<BundleOutcome> {
        let built = |e: anyhow::Error| anyhow::Error::from(BuildFailure(e.to_string()));
        let liquidation = bundle
            .last()
            .ok_or_else(|| built(anyhow!("empty bundle")))?;
        let liquidation_sig = *liquidation
            .signatures
            .first()
            .ok_or_else(|| built(anyhow!("unsigned liquidation")))?;
        // The tips go out with the liquidation's blockhash, so they expire with it.
        let blockhash = *liquidation.message.recent_blockhash();
        let mut jito_txs = bundle.to_vec();
        jito_txs.push(
            bundles
                .tip_estimator
                .build_tip_transaction(&bundles.signer, blockhash, tip)
                .map_err(built)?,
        );
        let sender_txs = match (&bundles.sender, sender_bundle) {
            (Some(sender), Some(sender_bundle)) => {
                let mut txs = sender_bundle.txs.clone();
                if sender_bundle.tip_tx {
                    txs.push(
                        helius_sender::build_tip_transaction(&bundles.signer, blockhash, tip)
                            .map_err(built)?,
                    );
                }
                Some((sender, txs))
            }
            _ => None,
        };
        // Never alone: with the block engine's copy only.
        let gbx_packets = match gbx.filter(|_| slot.is_some()) {
            Some((gbx, _)) => Some((
                gbx,
                jito_txs
                    .iter()
                    .map(wire_bytes)
                    .collect::<Result<Vec<_>>>()
                    .map_err(built)?,
            )),
            None => None,
        };
        if slot.is_none() && sender_txs.is_none() {
            warn!(
                "LIQUIDATION_BUNDLE_REJECTED attempt_id={attempt_id} liquidation_signature={liquidation_sig} reason=no Jito request (down or no free slot) and no Sender bundle"
            );
            return Ok(BundleOutcome::Refused);
        }
        let (jito_send, sender_send, gbx_send) = thread::scope(|scope| {
            let sender_send = sender_txs
                .as_ref()
                .map(|(sender, txs)| scope.spawn(|| sender.send_bundle(txs)));
            let gbx_send =
                gbx_packets.map(|(gbx, packets)| scope.spawn(move || gbx.send_bundle(packets)));
            let jito_send = slot.map(|slot| slot.send_bundle(&jito_txs));
            (
                jito_send,
                sender_send.map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| SenderSend::Refused("send panicked".to_string()))
                }),
                gbx_send.map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| GrpcSend::NotSent("send panicked".to_string()))
                }),
            )
        });
        let gbx_id = match gbx_send {
            Some(GrpcSend::Accepted(id)) => Some(id),
            // It may have arrived: watched like an accepted one.
            Some(GrpcSend::Uncertain(reason)) => {
                warn!(
                    "LIQUIDATION_GBX_UNCERTAIN attempt_id={attempt_id} liquidation_signature={liquidation_sig} reason={reason}"
                );
                Some("-".to_string())
            }
            Some(GrpcSend::Rejected(reason)) => {
                warn!(
                    "LIQUIDATION_GBX_REJECTED attempt_id={attempt_id} liquidation_signature={liquidation_sig} reason={reason}"
                );
                None
            }
            // Not sent: the rate limit, say, or no connection.
            Some(GrpcSend::NotSent(reason)) => {
                debug!("LIQUIDATION_GBX_NOT_SENT attempt_id={attempt_id} liquidation_signature={liquidation_sig} reason={reason}");
                None
            }
            Some(GrpcSend::NoSession) => {
                debug!("LIQUIDATION_GBX_NOT_SENT attempt_id={attempt_id} liquidation_signature={liquidation_sig} reason=no session");
                None
            }
            None => None,
        };
        let gbx_window = gbx_id.as_ref().and(gbx).map(|(_, window)| window);
        let gbx_in_flight = gbx_window.is_some();

        // Sender refused and no Jito request slot was free: wait for one after all.
        let sender_refused = matches!(sender_send, Some(SenderSend::Refused(_)));
        let jito_send = match jito_send {
            None if sender_refused && !jito_down => bundles
                .jito
                .reserve_within(SENDER_REFUSED_JITO_WAIT)
                .map(|slot| slot.send_bundle(&jito_txs)),
            jito_send => jito_send,
        };
        // "0x0" (already processed) has no id to ask about: watched like an uncertain answer.
        let jito_uncertain = matches!(&jito_send, Some(Ok(BundleSend::Uncertain(_))))
            || matches!(&jito_send, Some(Ok(BundleSend::Accepted(id))) if id == "0x0");
        let jito_id = match jito_send {
            Some(Ok(BundleSend::Accepted(id))) => Some(id),
            Some(Ok(BundleSend::Rejected(reason))) => {
                warn!(
                    "LIQUIDATION_BUNDLE_REJECTED attempt_id={attempt_id} liquidation_signature={liquidation_sig} reason={reason}"
                );
                None
            }
            Some(Ok(BundleSend::Uncertain(reason))) => {
                warn!(
                    "LIQUIDATION_BUNDLE_UNCERTAIN attempt_id={attempt_id} liquidation_signature={liquidation_sig} reason={reason}"
                );
                None
            }
            // Taken as not sent.
            Some(Ok(BundleSend::Unavailable(reason))) => {
                warn!(
                    "LIQUIDATION_BUNDLE_UNAVAILABLE attempt_id={attempt_id} liquidation_signature={liquidation_sig} reason={reason}"
                );
                None
            }
            // Never sent: the bundle couldn't be encoded.
            Some(Err(e)) => {
                warn!(
                    "LIQUIDATION_BUNDLE_SEND_ERROR attempt_id={attempt_id} liquidation_signature={liquidation_sig} error={e}"
                );
                None
            }
            None => None,
        };
        // A transaction only Sender's bundle has tells which copy landed.
        let sender_only = |txs: &[VersionedTransaction]| {
            txs.iter()
                .filter_map(|tx| tx.signatures.first().copied())
                .find(|sig| !bundle.iter().any(|tx| tx.signatures.first() == Some(sig)))
        };
        let sender_send_kind = sender_send.as_ref().map(|send| match send {
            SenderSend::Accepted => SenderSendKind::Accepted,
            SenderSend::Uncertain(_) => SenderSendKind::Uncertain,
            SenderSend::Refused(_) => SenderSendKind::Refused,
        });
        let sender_tip = match (sender_send, &sender_txs) {
            (Some(SenderSend::Accepted), Some((_, txs))) => sender_only(txs),
            // It may have arrived: watched like an accepted one.
            (Some(SenderSend::Uncertain(reason)), Some((_, txs))) => {
                warn!(
                    "LIQUIDATION_SENDER_UNCERTAIN attempt_id={attempt_id} liquidation_signature={liquidation_sig} reason={reason}"
                );
                sender_only(txs)
            }
            (Some(SenderSend::Refused(reason)), _) => {
                warn!(
                    "LIQUIDATION_SENDER_REJECTED attempt_id={attempt_id} liquidation_signature={liquidation_sig} reason={reason}"
                );
                None
            }
            _ => None,
        };
        let sender_in_flight = matches!(
            &sender_send_kind,
            Some(SenderSendKind::Accepted | SenderSendKind::Uncertain)
        );
        if jito_id.is_none() && !jito_uncertain && !sender_in_flight && !gbx_in_flight {
            return Ok(BundleOutcome::Refused);
        }
        info!(
            "LIQUIDATION_BUNDLE_ACCEPTED attempt_id={} bundle_id={} sender={} gbx_bundle_id={} liquidation_signature={} txs_before_liquidation={}",
            attempt_id,
            jito_id.as_deref().unwrap_or("-"),
            sender_in_flight,
            gbx_id.as_deref().unwrap_or("-"),
            liquidation_sig,
            bundle.len().saturating_sub(1)
        );
        let in_flight = InFlight {
            // "0x0": already processed, so there's no bundle to ask about; the liquidation's
            // signature settles it.
            jito: jito_id
                .as_deref()
                .map(|id| (id != "0x0").then_some((&bundles.jito, id))),
            jito_uncertain,
            sender_tip,
            sender_in_flight,
            gbx_window,
        };
        Ok(
            match self.landed_before_expiry(attempt_id, &liquidation_sig, &blockhash, in_flight)? {
                Some(slot) => BundleOutcome::Landed(slot),
                None => BundleOutcome::NotLanded,
            },
        )
    }

    /// The slot `sig` lands at while its `blockhash` is valid, if it does. Until settled, the caller
    /// keeps its claim and reports no failure, since the bundle may still land. It is lost early
    /// once every bundle carrying it is: the block engine reports its copy failed or unknown, as
    /// most lost auctions are, or hasn't reported it landed within [`JITO_LANDING_WINDOW`], and
    /// Sender's had [`SENDER_LANDING_WINDOW`]. A liquidation the chain shows processed is waited
    /// for until it confirms.
    fn landed_before_expiry(
        &self,
        attempt_id: u64,
        sig: &Signature,
        blockhash: &Hash,
        in_flight: InFlight<'_>,
    ) -> Result<Option<u64>> {
        let started = Instant::now();
        let mut last_inflight_check = Instant::now();
        let check_interval = match in_flight.jito {
            Some(Some((jito, _))) if jito.capacity() < 2 => INFLIGHT_CHECK_INTERVAL_UNAUTHENTICATED,
            _ => INFLIGHT_CHECK_INTERVAL,
        };
        // The block engine's copy can't land: never sent, or reported failed.
        let mut jito_lost = in_flight.jito.is_none() && !in_flight.jito_uncertain;
        // When the liquidation was first seen processed, and at which slot last: once seen, it is
        // landing until its fork is shown gone, whatever a lagging node answers next.
        let mut seen_processed: Option<(Instant, u64)> = None;
        let mut jito_reported_dead = false;
        let mut jito_landed: Option<Option<u64>> = None;
        let mut jito_landed_at: Option<Instant> = None;
        // The chain's confirmed slot once the block engine reported a landing with no slot: the
        // point its fork is judged from.
        let mut slotless_landing_from: Option<u64> = None;
        let mut unreadable_since: Option<Instant> = None;
        let mut polls: u32 = 0;
        let mut valid = true;
        let mut watched = vec![*sig];
        watched.extend(in_flight.sender_tip);
        let landed = |slot: u64, via: Path| {
            info!(
                "LIQUIDATION_BUNDLE_LANDED attempt_id={attempt_id} liquidation_signature={sig} slot={slot} via={via} elapsed_ms={}",
                started.elapsed().as_millis()
            );
            Some(slot)
        };
        // Which copy landed: Sender's has a transaction of its own; the block engine's and GBX's are
        // told apart only by the block engine's report.
        let jito_had_it = in_flight.jito.is_some() || in_flight.jito_uncertain;
        let via = |via_sender: bool, jito_reported: bool| {
            if via_sender {
                Path::Sender
            } else if jito_reported || in_flight.gbx_window.is_none() {
                Path::Jito
            } else if !jito_had_it {
                Path::Gbx
            } else {
                Path::JitoOrGbx
            }
        };
        loop {
            let (state, via_sender) = self.signature_states(&watched);
            match state {
                SignatureState::Confirmed(slot) => {
                    return Ok(landed(slot, via(via_sender, jito_landed.is_some())))
                }
                SignatureState::Reverted(reverted) => return Err(reverted),
                SignatureState::Processed(slot) => {
                    let since = seen_processed.map_or_else(Instant::now, |(at, _)| at);
                    seen_processed = Some((since, slot));
                }
                SignatureState::Unknown | SignatureState::Unreadable => {}
            }
            let rpc_unreadable = matches!(state, SignatureState::Unreadable);
            if !rpc_unreadable {
                unreadable_since = None;
            } else if unreadable_since.is_none() {
                unreadable_since = Some(Instant::now());
            }
            if let Some(Some((jito, id))) = in_flight.jito {
                // Sent over gRPC: its stream's word alone, as JSON-RPC may not know the bundle.
                // Otherwise the block engine is asked over JSON-RPC, in a spare slot (sends need
                // them more), and not while taken as down, which would only cost the timeout.
                let status = match jito.streamed_status(id) {
                    Some(streamed) => streamed,
                    None if !jito_lost
                        && !jito.json_rpc_down()
                        && last_inflight_check.elapsed() >= check_interval
                        && started.elapsed() < WATCH_MAX_WAIT =>
                    {
                        last_inflight_check = Instant::now();
                        jito.try_reserve_spare()
                            .and_then(|slot| slot.inflight_bundle_status(id).ok().flatten())
                    }
                    None => None,
                };
                // A landing counts whenever it is told; anything else only while the copy is live.
                if let Some(status) = status
                    .filter(|status| !jito_lost || matches!(status, InflightStatus::Landed(_)))
                {
                    jito_lost = status.is_dead();
                    jito_reported_dead = status.is_dead();
                    if let InflightStatus::Landed(slot) = status {
                        jito_landed = Some(slot);
                        jito_landed_at.get_or_insert_with(Instant::now);
                    }
                }
                // Not reported landed in time (pending, unasked, or the block engine down).
                if jito_landed.is_none() && started.elapsed() >= JITO_LANDING_WINDOW {
                    jito_lost = true;
                }
            }
            if in_flight.jito_uncertain && started.elapsed() >= JITO_LANDING_WINDOW {
                jito_lost = true;
            }
            let sender_lost =
                !in_flight.sender_in_flight || started.elapsed() >= SENDER_LANDING_WINDOW;
            let gbx_lost = in_flight
                .gbx_window
                .is_none_or(|window| started.elapsed() >= window + GBX_LANDING_MARGIN);
            // The blockhash is checked every few polls (it lives ~32 s), not before every one.
            polls += 1;
            if polls.is_multiple_of(BLOCKHASH_CHECK_EVERY) && started.elapsed() < WATCH_MAX_WAIT {
                valid = self
                    .quick
                    .is_blockhash_valid(blockhash)
                    .unwrap_or_else(|_| !self.cache.blockhash.assumed_expired(blockhash, started));
            }
            if matches!(jito_landed, Some(None)) && slotless_landing_from.is_none() {
                slotless_landing_from = self.quick.confirmed_slot().ok();
            }
            let mut facts = WatchFacts {
                landing: seen_processed.is_some() || jito_landed.is_some(),
                relays_gave_up: jito_lost && sender_lost && gbx_lost,
                blockhash_valid: valid,
                rpc_unreadable,
                rpc_unreadable_long: unreadable_since
                    .is_some_and(|at| at.elapsed() >= UNREADABLE_WHEN_LOST),
                only_jito_dead: jito_reported_dead
                    && !in_flight.sender_in_flight
                    && in_flight.gbx_window.is_none()
                    && !in_flight.jito_uncertain,
                // The fork of what the chain showed processed, or else of the slot the block
                // engine reported it landed at.
                fork_abandoned: match (seen_processed, jito_landed, jito_landed_at) {
                    (Some((at, slot)), _, _) => {
                        at.elapsed() >= PROCESSED_WAIT && self.fork_abandoned(slot)
                    }
                    (None, Some(Some(slot)), Some(at)) => {
                        at.elapsed() >= PROCESSED_WAIT && self.fork_abandoned(slot)
                    }
                    // Reported landed at no slot and never seen on chain since, while the chain
                    // confirmed well past the report.
                    (None, Some(None), Some(at)) => {
                        at.elapsed() >= PROCESSED_WAIT
                            && slotless_landing_from.is_some_and(|from| self.fork_abandoned(from))
                    }
                    _ => false,
                },
                past_cap: started.elapsed() > WATCH_MAX_WAIT,
            };
            if should_settle(facts) {
                // It may have been confirmed in the meantime.
                let found = match self.signature_states(&watched) {
                    (SignatureState::Confirmed(slot), via_sender) => {
                        return Ok(landed(slot, via(via_sender, jito_landed.is_some())))
                    }
                    (SignatureState::Reverted(reverted), _) => return Err(reverted),
                    (SignatureState::Processed(slot), _) => {
                        // Processed at another slot than the one whose fork was judged gone (a
                        // node behind, or the other copy on the fork that won): judged afresh.
                        // First seen now: waited for afresh.
                        if seen_processed.is_none() {
                            facts.fork_abandoned = false;
                        } else if facts.fork_abandoned
                            && seen_processed.is_some_and(|(_, checked)| checked != slot)
                        {
                            facts.fork_abandoned = self.fork_abandoned(slot);
                        }
                        let since = seen_processed.map_or_else(Instant::now, |(at, _)| at);
                        seen_processed = Some((since, slot));
                        facts.landing = true;
                        Recheck::Processed
                    }
                    (SignatureState::Unknown, _) => Recheck::Unknown,
                    (SignatureState::Unreadable, _) => Recheck::Unreadable,
                };
                if recheck_keeps_waiting(found, facts) {
                    thread::sleep(SIGNATURE_POLL_INTERVAL);
                    continue;
                }
                // At the cap with the RPC unable to say, the block engine's word that it landed
                // stands.
                if found == Recheck::Unreadable && !facts.fork_abandoned {
                    if let Some(Some(slot)) = jito_landed {
                        return Ok(landed(slot, Path::Jito));
                    }
                }
                warn!(
                    "LIQUIDATION_BUNDLE_LOST attempt_id={attempt_id} liquidation_signature={sig} elapsed_ms={} reason={}",
                    started.elapsed().as_millis(),
                    if facts.fork_abandoned
                        && seen_processed.is_none()
                        && matches!(jito_landed, Some(None))
                    {
                        "reported landed with no slot, never seen on chain"
                    } else if facts.fork_abandoned && seen_processed.is_none() {
                        "reported landed on an abandoned fork, never seen on chain"
                    } else if facts.fork_abandoned {
                        "processed on an abandoned fork"
                    } else if facts.past_cap {
                        "timed out"
                    } else if !valid {
                        "blockhash expired"
                    } else {
                        "every relay gave up"
                    }
                );
                return Ok(None);
            }
            thread::sleep(SIGNATURE_POLL_INTERVAL);
        }
    }

    /// Whether the chain confirmed well past `slot`, so a transaction processed there and still
    /// unconfirmed was on an abandoned fork. Not when the RPC can't say.
    fn fork_abandoned(&self, slot: u64) -> bool {
        self.quick
            .confirmed_slot()
            .is_ok_and(|confirmed| confirmed > slot + ABANDONED_FORK_DEPTH)
    }

    /// The state of `sigs[0]`, and whether `sigs[1]`, when given, is on chain too.
    fn signature_states(&self, sigs: &[Signature]) -> (SignatureState, bool) {
        let Ok(statuses) = self.quick.signature_statuses(sigs) else {
            return (SignatureState::Unreadable, false);
        };
        let mut statuses = statuses.into_iter();
        let state = match statuses.next().flatten() {
            None => SignatureState::Unknown,
            Some(status) => match status.err {
                Some(err) => {
                    SignatureState::Reverted(anyhow!("{} reverted on-chain: {err}", sigs[0]))
                }
                None if status.confirmed => SignatureState::Confirmed(status.slot),
                None => SignatureState::Processed(status.slot),
            },
        };
        (state, statuses.next().flatten().is_some())
    }

    /// After a transaction over RPC (bundles off): clears the account's hold when it landed,
    /// otherwise holds it briefly, or longer for the premium cap.
    fn note_result(&self, liquidatee: &Pubkey, result: &Result<()>) {
        match result {
            Ok(()) => self.clear_target_backoff(liquidatee),
            Err(_) => {
                self.hold(liquidatee, RPC_FAILURE_HOLD, "RPC failure");
            }
        }
    }

    /// The liability mint for an intent, looked up via the bank cache.
    fn intent_liab_mint(&self, intent: &PreparedLiquidatableAccount) -> Result<Pubkey> {
        Ok(self.cache.banks.try_get_bank(&intent.liab_bank)?.bank.mint)
    }

    /// Whether the account `key` is held after a recent attempt.
    fn is_backed_off(&self, key: &Pubkey) -> Result<bool> {
        let now = Instant::now();
        let mut guard = self
            .backoffs
            .lock()
            .map_err(|_| anyhow!("execution backoffs mutex poisoned"))?;
        guard.retain(|_, until| now < *until);
        Ok(guard.contains_key(key))
    }

    /// Leaves `target` alone for `hold`, or longer when a longer hold is already set (two
    /// attempts on one account may both set one). Returns when this hold ends, even when a longer
    /// one is kept.
    fn hold(&self, target: &Pubkey, hold: Duration, why: &str) -> Instant {
        let mut guard = self.backoffs.lock().unwrap_or_else(|e| e.into_inner());
        let until = Instant::now() + hold;
        let held = guard.entry(*target).or_insert(until);
        *held = (*held).max(until);
        debug!("Holding {target} for {}s ({why})", hold.as_secs());
        until
    }

    /// Whether an attempt on `target` landed in the last [`LANDED_LATELY`].
    fn landed_lately(&self, target: &Pubkey) -> bool {
        let now = Instant::now();
        let mut landings = self
            .recent_landings
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        landings.retain(|_, at| now.saturating_duration_since(*at) < LANDED_LATELY);
        landings.contains_key(target)
    }

    /// Clears a target's hold, and its count of venue failures, once it lands.
    fn clear_target_backoff(&self, target: &Pubkey) {
        self.backoffs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(target);
        self.forget_venue_failures(target);
    }

    /// Sends the liquidation over RPC and waits for it to confirm or fail.
    fn send_over_rpc(
        &self,
        tx: &VersionedTransaction,
        label: &str,
        preflight: Preflight,
    ) -> Result<()> {
        let sig = self
            .send_with_resend(tx, preflight)
            .map_err(|e| anyhow!("{label} send failed: {e}"))?;
        info!("{label} tx confirmed: {sig}");
        Ok(())
    }

    /// Sends `tx`, with the RPC's preflight simulation unless eva already simulated it, then
    /// re-sends it every [`RESEND_INTERVAL`] (without preflight) while polling its status, until it
    /// is confirmed, reverts, or its blockhash expires. Only this one transaction is waited on:
    /// every liquidation runs on its own worker.
    fn send_with_resend(
        &self,
        tx: &VersionedTransaction,
        preflight: Preflight,
    ) -> Result<Signature> {
        let blockhash = *tx.message.recent_blockhash();
        let sig = match self
            .quick
            .send_transaction(tx, preflight == Preflight::Skip)
        {
            Ok(sig) => sig,
            // The node refused it (a failed preflight, or one that already landed, from a bundle
            // that landed late for instance): the chain says whether that is a success.
            // Processed but not yet confirmed (or the status unreadable) is watched below.
            Err(e) if e.downcast_ref::<RpcRefused>().is_some() => {
                let sig = tx
                    .signatures
                    .first()
                    .copied()
                    .ok_or_else(|| anyhow!("unsigned transaction"))?;
                let already_processed = e.to_string().contains("AlreadyProcessed")
                    || e.to_string().contains("already been processed");
                match self.quick.signature_statuses(&[sig]).as_deref() {
                    Ok([Some(status)]) if status.err.is_some() => {
                        return Err(anyhow!(
                            "{sig} reverted on-chain: {}",
                            status.err.as_deref().unwrap_or_default()
                        ))
                    }
                    Ok([Some(status)]) if status.confirmed => return Ok(sig),
                    // A node behind the one that refused it may not know it yet.
                    Ok([None]) if !already_processed => return Err(e),
                    _ => sig,
                }
            }
            // No answer (a slow preflight, a dropped connection): it may have gone out, so it is
            // watched and re-sent like a sent one.
            Err(e) => {
                debug!("send got no answer ({e}); watching the signature");
                tx.signatures
                    .first()
                    .copied()
                    .ok_or_else(|| anyhow!("unsigned transaction"))?
            }
        };

        let started = Instant::now();
        let mut last_sent = Instant::now();
        let mut resends = 0u32;
        let mut preflight_failures = 0u32;
        let mut seen_processed: Option<u64> = None;
        loop {
            thread::sleep(STATUS_POLL_INTERVAL);

            match self.quick.signature_statuses(&[sig]) {
                Ok(statuses) => {
                    if let Some(Some(status)) = statuses.into_iter().next() {
                        if let Some(err) = status.err {
                            return Err(anyhow!("{sig} reverted on-chain: {err}"));
                        }
                        seen_processed = Some(status.slot);
                        if status.confirmed {
                            if resends > 0 {
                                debug!("{sig} confirmed after {resends} re-send(s)");
                            }
                            return Ok(sig);
                        }
                    }
                }
                Err(e) => debug!("status poll for {sig} failed: {e}"),
            }

            let blockhash_valid = self
                .quick
                .is_blockhash_valid(&blockhash)
                .unwrap_or_else(|_| !self.cache.blockhash.assumed_expired(&blockhash, started));
            if !blockhash_valid || started.elapsed() > SEND_MAX_WAIT {
                // Processed in the blockhash's last slots, it confirms after the hash expired:
                // waited for, within the cap, unless its fork is gone.
                match self.quick.signature_statuses(&[sig]).as_deref() {
                    Ok([Some(status)]) if status.err.is_some() => {
                        return Err(anyhow!(
                            "{sig} reverted on-chain: {}",
                            status.err.as_deref().unwrap_or_default()
                        ))
                    }
                    Ok([Some(status)]) if status.confirmed => return Ok(sig),
                    Ok([Some(status)])
                        if started.elapsed() <= SEND_MAX_WAIT
                            && !self.fork_abandoned(status.slot) =>
                    {
                        continue;
                    }
                    // Seen processed before: an empty or failed read from a node behind doesn't
                    // undo that; only its fork being gone, or the cap, does.
                    Ok([None]) | Err(_)
                        if seen_processed.is_some_and(|slot| {
                            started.elapsed() <= SEND_MAX_WAIT && !self.fork_abandoned(slot)
                        }) =>
                    {
                        continue;
                    }
                    _ => {}
                }
                return Err(anyhow!(
                    "{sig} not confirmed after {}s and {resends} re-send(s) (blockhash valid: {blockhash_valid})",
                    started.elapsed().as_secs()
                ));
            }

            if last_sent.elapsed() >= RESEND_INTERVAL {
                // With the preflight it was meant to have: a re-send never skips the only check a
                // wallet-funded plan gets. Already-processed and similar rejections mean it landed
                // or is landing, which the status poll settles; a preflight that fails while the
                // chain doesn't know it means it won't land.
                if let Err(e) = self
                    .quick
                    .send_transaction(tx, preflight == Preflight::Skip)
                {
                    // A failed preflight while the chain answers that it doesn't know the
                    // transaction at all means it won't land. Processed (its own effects fail the
                    // re-run), or a status that can't be read, keeps it watched.
                    // Twice in a row, so one transient state (a price at processed commitment)
                    // doesn't abandon a copy still in flight.
                    let preflight_failed = e
                        .downcast_ref::<RpcRefused>()
                        .is_some_and(RpcRefused::is_preflight_failure);
                    preflight_failures = if preflight_failed {
                        preflight_failures + 1
                    } else {
                        0
                    };
                    if preflight_failures >= 2
                        && matches!(self.quick.signature_statuses(&[sig]).as_deref(), Ok([None]))
                    {
                        return Err(e);
                    }
                    debug!("re-send of {sig} rejected: {e}");
                } else {
                    preflight_failures = 0;
                }
                last_sent = Instant::now();
                resends += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::pyth_prices::test_price_update_account;
    use std::collections::HashSet;

    #[test]
    fn a_wallet_repay_goes_first_on_its_share_and_within_30_percent_of_another_pair() {
        let usd = |v: f64| I80F48::from_num(v);
        let share = usd(0.1);
        // 50 USDC in the wallet repays the whole 50 USDC debt for $10; a USDG sandwich earns $15.
        assert!(!wallet_goes_first(
            usd(10.0),
            usd(10.0),
            share,
            Some(usd(15.0))
        ));
        // ... or $12.9, within 30%: the wallet.
        assert!(wallet_goes_first(
            usd(10.0),
            usd(10.0),
            share,
            Some(usd(12.9))
        ));
        // The USDC debt is 500, ten times the wallet: $10 of $100 is not more than 10%, so the
        // whole USDC debt is sandwiched.
        assert!(!wallet_goes_first(usd(10.0), usd(100.0), share, None));
        assert!(wallet_goes_first(usd(10.1), usd(100.0), share, None));
    }

    #[test]
    fn only_sponsored_feeds_ahead_of_the_chain_are_pushed() {
        let mut cache = Cache::new(
            Pubkey::new_unique(),
            Pubkey::new_unique(),
            Arc::new(Mutex::new(Clock::default())),
            HashSet::new(),
        );
        let (ahead, synced, unknown) = ([1u8; 32], [2u8; 32], [3u8; 32]);
        let mut add = |feed: [u8; 32], address: Pubkey, cached: i64, onchain: Option<i64>| {
            cache
                .oracles
                .try_insert(address, test_price_update_account(feed, cached, 1))
                .unwrap();
            if let Some(onchain) = onchain {
                cache.pyth_prices.record_onchain(
                    address,
                    &test_price_update_account(feed, onchain, 1),
                    0,
                );
            }
            address
        };
        let ahead_feed = add(ahead, price_feed_address(&ahead), 110, Some(100));
        let synced_feed = add(synced, price_feed_address(&synced), 100, Some(100));
        // Not the sponsored PDA: nobody can push it, and Hermes never overwrites it.
        let unsponsored = add(ahead, Pubkey::new_unique(), 110, Some(100));
        // The chain's publish time was never seen: nothing to compare against.
        let never_seen = add(unknown, price_feed_address(&unknown), 110, None);

        assert_eq!(pushable_feed(&cache, &ahead_feed), Some(ahead));
        for oracle in [synced_feed, unsponsored, never_seen] {
            assert_eq!(pushable_feed(&cache, &oracle), None);
        }
    }

    fn executor() -> Executor {
        Executor::new(
            RpcClient::new("http://127.0.0.1:1".to_string()),
            Arc::new(Cache::new(
                Pubkey::new_unique(),
                Pubkey::new_unique(),
                Arc::new(Mutex::new(Clock::default())),
                HashSet::new(),
            )),
            None,
            I80F48::ZERO,
        )
    }

    #[test]
    fn holds_are_only_for_failures_that_would_repeat() {
        let executor = executor();
        let account = Pubkey::new_unique();

        let held_for = |account: &Pubkey| {
            executor.backoffs.lock().unwrap()[account].saturating_duration_since(Instant::now())
        };
        let short = |claimed: bool| WalletShort {
            reason: "short".to_string(),
            claimed,
        };
        let no_route = || Ok(Sandwich::Unavailable { no_route: true });

        // No route: held briefly the first time, long once a retry confirms it.
        assert!(executor
            .no_plan(&account, Pubkey::new_unique(), &short(false), no_route())
            .is_err());
        assert!(held_for(&account) <= VENUE_FAILURE_HOLD);
        // A second attempt on the account at the same moment isn't a confirmation.
        assert!(executor
            .no_plan(&account, Pubkey::new_unique(), &short(false), no_route())
            .is_err());
        assert!(held_for(&account) <= VENUE_FAILURE_HOLD);
        // A retry seconds later is.
        *executor
            .no_routes
            .lock()
            .unwrap()
            .get_mut(&account)
            .unwrap() -= SAME_INCIDENT;
        assert!(executor
            .no_plan(&account, Pubkey::new_unique(), &short(false), no_route())
            .is_err());
        let held = held_for(&account);
        assert!(held > VENUE_FAILURE_HOLD && held <= NO_PLAN_HOLD);

        // A venue that failed may answer next time: held briefly.
        let flaky = Pubkey::new_unique();
        let failed = || Ok(Sandwich::Unavailable { no_route: false });
        assert!(executor
            .no_plan(&flaky, Pubkey::new_unique(), &short(false), failed())
            .is_err());
        assert!(held_for(&flaky) <= VENUE_FAILURE_HOLD);

        // Tokens only claimed by liquidations in flight are free again in seconds: no hold.
        let claimed = Pubkey::new_unique();
        assert!(executor
            .no_plan(&claimed, Pubkey::new_unique(), &short(true), no_route())
            .is_err());
        assert!(!executor.is_backed_off(&claimed).unwrap());

        // Landing clears it.
        executor.note_result(&account, &Ok(()));
        assert!(!executor.is_backed_off(&account).unwrap());

        // Over RPC every failure holds briefly, the premium cap included.
        executor.note_result(&account, &Err(anyhow!("custom program error: 0x17ca")));
        let until = executor.backoffs.lock().unwrap()[&account];
        assert!(until.saturating_duration_since(Instant::now()) <= RPC_FAILURE_HOLD);
    }

    #[test]
    fn repeated_venue_failures_hold_longer_until_a_landing() {
        let executor = executor();
        let account = Pubkey::new_unique();
        let no_plan = |claimed: bool, sandwich: Sandwich| {
            let short = WalletShort {
                reason: "short".to_string(),
                claimed,
            };
            assert!(executor
                .no_plan(&account, Pubkey::new_unique(), &short, Ok(sandwich))
                .is_err());
        };
        let fail = || no_plan(false, Sandwich::Unavailable { no_route: false });
        let set_hold = || {
            executor.backoffs.lock().unwrap()[&account].saturating_duration_since(Instant::now())
        };
        // Moves the account's last counted failure `ago` into the past and lifts its hold.
        let age = |ago: Duration| {
            executor.backoffs.lock().unwrap().remove(&account);
            if let Some(count) = executor
                .venue_failures
                .lock()
                .unwrap()
                .accounts
                .get_mut(&account)
            {
                count.counted_at = count
                    .counted_at
                    .checked_sub(ago)
                    .expect("a monotonic clock older than the age");
            }
        };
        let held_about = |secs: u64| {
            let held = set_hold();
            assert!(
                held > Duration::from_secs(secs - 1) && held <= Duration::from_secs(secs),
                "{held:?} vs {secs}s"
            );
        };

        fail();
        held_about(5);
        // A second attempt at the same moment is the same failure.
        fail();
        held_about(5);
        // Each repeat doubles the hold, up to the no-plan hold.
        for secs in [10, 20, 20, 20] {
            age(SAME_INCIDENT);
            fail();
            held_about(secs);
        }

        // A landing starts the count over.
        executor.note_result(&account, &Ok(()));
        fail();
        held_about(5);

        // So does a sandwich built, which shows the venues answer.
        age(SAME_INCIDENT);
        fail();
        held_about(10);
        executor.venues_answered(&account);
        age(SAME_INCIDENT);
        fail();
        held_about(5);

        // A count left alone past the window is forgotten.
        age(VENUE_FAILURE_REPEAT_WINDOW);
        fail();
        held_about(5);

        // Failures while the wallet's tokens are only claimed set no hold and aren't counted.
        for _ in 0..3 {
            age(SAME_INCIDENT);
            no_plan(true, Sandwich::Unavailable { no_route: false });
            assert!(!executor.backoffs.lock().unwrap().contains_key(&account));
        }
        age(SAME_INCIDENT);
        fail();
        held_about(10);

        // A rejected or too large sandwich, which the venues answered, holds briefly and starts
        // the count over.
        let answers: [(fn() -> Sandwich, u64); 2] =
            [(|| Sandwich::Rejected, 20), (|| Sandwich::TooLarge, 10)];
        for (answered, counted) in answers {
            age(SAME_INCIDENT);
            fail();
            held_about(counted);
            age(SAME_INCIDENT);
            no_plan(false, answered());
            held_about(5);
            age(SAME_INCIDENT);
            fail();
            held_about(5);
        }

        // The venues answering forgets the count even while the wallet's tokens are claimed.
        age(SAME_INCIDENT);
        fail();
        held_about(10);
        age(SAME_INCIDENT);
        no_plan(true, Sandwich::TooLarge);
        assert!(!executor.backoffs.lock().unwrap().contains_key(&account));
        age(SAME_INCIDENT);
        fail();
        held_about(5);

        // So does a "no route" answer.
        age(SAME_INCIDENT);
        fail();
        held_about(10);
        age(SAME_INCIDENT);
        no_plan(false, Sandwich::Unavailable { no_route: true });
        held_about(5);
        executor.no_routes.lock().unwrap().clear();
        age(SAME_INCIDENT);
        fail();
        held_about(5);

        // A sandwich that failed apart from the venues holds briefly and leaves the count alone.
        age(SAME_INCIDENT);
        fail();
        held_about(10);
        age(SAME_INCIDENT);
        assert!(executor
            .no_plan(
                &account,
                Pubkey::new_unique(),
                &WalletShort {
                    reason: "short".to_string(),
                    claimed: false,
                },
                Err(anyhow!("bank missing")),
            )
            .is_err());
        held_about(5);
        age(SAME_INCIDENT);
        fail();
        held_about(20);
    }

    #[test]
    fn venues_answering_after_a_silence_lifts_the_holds_their_failures_set() {
        let executor = executor();
        let short = WalletShort {
            reason: "short".to_string(),
            claimed: false,
        };
        let fail = |account: &Pubkey| {
            assert!(executor
                .no_plan(
                    account,
                    Pubkey::new_unique(),
                    &short,
                    Ok(Sandwich::Unavailable { no_route: false }),
                )
                .is_err());
        };
        // Moves every recorded instant `ago` into the past, holds kept as they are.
        let age = |ago: Duration| {
            let mut failures = executor.venue_failures.lock().unwrap();
            let back = |at: Instant| {
                at.checked_sub(ago)
                    .expect("a monotonic clock older than the age")
            };
            failures.answered_at = failures.answered_at.map(back);
            for count in failures.accounts.values_mut() {
                count.counted_at = back(count.counted_at);
            }
        };
        let repeats = |account: &Pubkey| {
            executor
                .venue_failures
                .lock()
                .unwrap()
                .accounts
                .get(account)
                .map(|count| count.repeats)
        };
        let (stuck, outage, other) = (
            Pubkey::new_unique(),
            Pubkey::new_unique(),
            Pubkey::new_unique(),
        );

        // The venues answer for one account, then fail for another while still answering
        // elsewhere: its failures are its own and keep their count and hold.
        executor.venues_answered(&other);
        fail(&stuck);
        age(SAME_INCIDENT);
        fail(&stuck);
        assert_eq!(repeats(&stuck), Some(1));
        executor.venues_answered(&other);
        assert_eq!(repeats(&stuck), Some(1));
        assert!(executor.is_backed_off(&stuck).unwrap());

        // A quiet market: one account fails alone, and another's answer much later is no
        // recovery for it.
        age(VENUE_SILENCE);
        let lone = Pubkey::new_unique();
        fail(&lone);
        age(VENUE_SILENCE);
        executor.venues_answered(&other);
        assert_eq!(repeats(&lone), Some(0));
        assert!(executor.is_backed_off(&lone).unwrap());

        // A silence: the venues fail two accounts and answer for none.
        age(VENUE_SILENCE);
        let outage2 = Pubkey::new_unique();
        fail(&outage);
        fail(&outage2);
        age(SAME_INCIDENT);
        fail(&outage);
        assert_eq!(repeats(&outage), Some(1));

        // The venues answer again: the failures counted in the silence are forgotten and their
        // holds lifted; one counted before it keeps its count and hold.
        executor.venues_answered(&other);
        assert_eq!(repeats(&outage), None);
        assert_eq!(repeats(&outage2), None);
        assert!(!executor.is_backed_off(&outage).unwrap());
        assert!(!executor.is_backed_off(&outage2).unwrap());
        assert_eq!(repeats(&stuck), Some(1));
        assert!(executor.is_backed_off(&stuck).unwrap());

        // An answer for an account lifts its own venue-failure hold, whatever the silence.
        assert!(executor.is_backed_off(&lone).unwrap());
        executor.venues_answered(&lone);
        assert_eq!(repeats(&lone), None);
        assert!(!executor.is_backed_off(&lone).unwrap());

        // A longer hold set otherwise since a venue failure's isn't lifted with it.
        age(VENUE_SILENCE);
        fail(&outage);
        fail(&outage2);
        executor.hold(&outage, NO_PLAN_HOLD, "another reason");
        age(VENUE_SILENCE);
        executor.venues_answered(&other);
        assert_eq!(repeats(&outage), None);
        assert!(executor.is_backed_off(&outage).unwrap());
        assert!(!executor.is_backed_off(&outage2).unwrap());
    }

    #[test]
    fn the_watch_settles_only_when_nothing_can_still_land() {
        let base = WatchFacts {
            blockhash_valid: true,
            ..WatchFacts::default()
        };
        // Relays still out: keep watching.
        assert!(!should_settle(base));
        // Every relay gave up, the RPC readable: lost.
        let gave_up = WatchFacts {
            relays_gave_up: true,
            ..base
        };
        assert!(should_settle(gave_up));
        // ... but the RPC just failed to answer: not yet; after long enough, yes.
        let unreadable = WatchFacts {
            rpc_unreadable: true,
            ..gave_up
        };
        assert!(!should_settle(unreadable));
        assert!(should_settle(WatchFacts {
            rpc_unreadable_long: true,
            ..unreadable
        }));
        assert!(should_settle(WatchFacts {
            only_jito_dead: true,
            ..unreadable
        }));
        // An expired blockhash ends it too.
        assert!(should_settle(WatchFacts {
            blockhash_valid: false,
            ..base
        }));
        // Seen processed (or reported landed): the relays and the blockhash no longer decide.
        let landing = WatchFacts {
            landing: true,
            relays_gave_up: true,
            blockhash_valid: false,
            ..base
        };
        assert!(!should_settle(landing));
        // Only its fork being gone, or the cap, does.
        assert!(should_settle(WatchFacts {
            fork_abandoned: true,
            ..landing
        }));
        assert!(should_settle(WatchFacts {
            past_cap: true,
            ..landing
        }));
    }

    #[test]
    fn a_final_read_keeps_a_landing_liquidation_watched() {
        let landing = WatchFacts {
            landing: true,
            relays_gave_up: true,
            blockhash_valid: true,
            ..WatchFacts::default()
        };
        // A lagging node answering "unknown" after it was seen processed: keep waiting.
        assert!(recheck_keeps_waiting(Recheck::Unknown, landing));
        assert!(recheck_keeps_waiting(Recheck::Processed, landing));
        assert!(recheck_keeps_waiting(Recheck::Unreadable, landing));
        // Its fork gone, or the cap: stop.
        let gone = WatchFacts {
            fork_abandoned: true,
            ..landing
        };
        for found in [Recheck::Unknown, Recheck::Processed, Recheck::Unreadable] {
            assert!(!recheck_keeps_waiting(found, gone), "{found:?}");
            assert!(!recheck_keeps_waiting(
                found,
                WatchFacts {
                    past_cap: true,
                    ..landing
                }
            ));
        }
        // Not landing: unknown means lost; processed now means landing after all.
        let lost = WatchFacts {
            landing: false,
            ..landing
        };
        assert!(!recheck_keeps_waiting(Recheck::Unknown, lost));
        assert!(recheck_keeps_waiting(
            Recheck::Processed,
            WatchFacts {
                landing: true,
                ..lost
            }
        ));
        // An RPC that just failed is given time, unless it has failed long enough.
        assert!(recheck_keeps_waiting(Recheck::Unreadable, lost));
        assert!(!recheck_keeps_waiting(
            Recheck::Unreadable,
            WatchFacts {
                rpc_unreadable_long: true,
                ..lost
            }
        ));
    }

    #[test]
    fn recognizes_the_premium_cap_error() {
        assert!(is_premium_cap_failure(
            "Error processing Instruction 4: custom program error: 0x17ca"
        ));
        assert!(is_premium_cap_failure(
            "Error Code: LiquidationPremiumTooHigh. Error Number: 6090."
        ));
        assert!(!is_premium_cap_failure("custom program error: 0x17b4"));
    }
}
