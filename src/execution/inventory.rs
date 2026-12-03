//! Liquidation strategy: every liquidation is one transaction.
//!
//! Preferred plan: start the receivership, withdraw the seized collateral, sell it for the
//! liability on a DEX, repay, end. The swap must guarantee enough liability to cover the whole
//! repay plus `min_profit` from the seized collateral alone, and the transaction must fit and
//! simulate. It touches no wallet inventory. The liability left over is the profit.
//!
//! Fallback, when no swap fits or quotes: repay from the liability the wallet already holds. The
//! rebalancer keeps a working balance of the common debt tokens for this. When the wallet holds
//! less than the repay, the liquidation shrinks to what it holds. The plan claims the tokens it
//! repays with, so concurrent plans never count the same tokens. The seized collateral stays in
//! the wallet for the rebalancer.

use std::sync::Arc;

use anyhow::{anyhow, Result};
use fixed::types::I80F48;
use log::{debug, info};
use solana_dex_superagg::{DexSuperAggClient, RouteRequest};
use solana_pubkey::Pubkey;
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use tokio::runtime::{Builder, Runtime};

use crate::clock_manager;
use crate::rebalancer::DexGate;
use crate::transaction_limits::{DoesNotFit, MAX_TX_ACCOUNT_LOCKS};
use crate::wrappers::{
    liquidator_account::{
        locked_accounts, LiquidatorAccount, PreparedLiquidatableAccount, SimulationFailed,
    },
    oracle::OracleWrapper,
    token_account::TokenAccountWrapper,
};

use super::{
    reservations::TokenReservations, ExecutionPlan, Landing, LiquidationStrategy, Sandwich,
};

/// A liquidation that was built but failed its simulation, as opposed to one that could not be
/// built at all.
#[derive(Debug)]
struct SimulationRejected(anyhow::Error);

impl std::fmt::Display for SimulationRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for SimulationRejected {}

/// The swap venues' answer when it held no usable route: a failure, or no route that pays or
/// fits.
#[derive(Debug)]
struct VenueAnswer(anyhow::Error);

impl std::fmt::Display for VenueAnswer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for VenueAnswer {}

/// Every route the venues answered with was too large for the transaction.
#[derive(Debug)]
struct RoutesTooLarge(String);

impl std::fmt::Display for RoutesTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "every route is too large ({})", self.0)
    }
}

impl std::error::Error for RoutesTooLarge {}

/// The wallet holds the debt's token, but liquidations in flight have claimed all of it: free
/// again once they settle, in seconds.
#[derive(Debug)]
pub struct WalletClaimed(String);

impl std::fmt::Display for WalletClaimed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for WalletClaimed {}

/// Whether the swap venues' answer was that no route pays or fits ("No route pays …", "No route
/// fits …"), rather than a failure to answer. A venue that failed while the others answered short
/// looks the same, so the executor holds long only once a retry finds no route again. A single
/// venue's misfit comes wrapped ("No aggregator returned a quote (Titan: No route fits …)") and
/// is a venue failure.
fn is_no_route(e: &anyhow::Error) -> bool {
    let outermost = e.to_string();
    outermost.starts_with("No route pays") || outermost.starts_with("No route fits")
}

/// What a sandwich is expected to earn, which its tip is a share of: the liability its route
/// guarantees beyond the repay (`guaranteed`, USD) or, when that is less, the profit at real-time
/// prices, never more than the profit at equity prices and never below zero. After a fast move the equity-price
/// profit overstates what the swap earns, and a tip on it can cost more than the liquidation pays.
fn sandwich_profit(equity: I80F48, real_time: I80F48, guaranteed: Option<I80F48>) -> I80F48 {
    let market = guaranteed.map_or(real_time, |guaranteed| real_time.max(guaranteed));
    I80F48::max(I80F48::ZERO, equity.min(market))
}

/// The share of a `repay_units` repay that `held` free wallet tokens cover, at most 1, or `None`
/// when they cover nothing.
fn wallet_share(repay_units: u64, held: u64) -> Option<I80F48> {
    if held == 0 || repay_units == 0 {
        return None;
    }
    Some(I80F48::from_num(held.min(repay_units)) / I80F48::from_num(repay_units))
}

/// Programs marginfi lets a swap call between the start and end of a receivership: the venues'
/// routers. The ATA program is whitelisted there too, but marginfi's instruction check rejects
/// any instruction with fewer than 8 bytes of data (`StartNotFirst`), which an ATA creation is,
/// so a route that creates an intermediate token account can never land; leaving the ATA program
/// out makes the aggregator pick a route without one instead.
const RECEIVERSHIP_SWAP_PROGRAMS: [Pubkey; 3] = [
    Pubkey::from_str_const("JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4"),
    Pubkey::from_str_const("T1TANpTeScyeqVzzgNViGDNrkQ6qHz9KrSBS4aNXvGT"),
    Pubkey::from_str_const("DF1ow4tspfHX9JwWJsAb9epbkA8hmpSEAtxXy1V27QBH"),
];

pub struct InventoryStrategy {
    liquidator_account: Arc<LiquidatorAccount>,
    dex_client: Arc<DexSuperAggClient>,
    dex_gate: Arc<DexGate>,
    tokio_rt: Runtime,
    slippage_bps: u16,
    min_profit: f64,
    reservations: Arc<TokenReservations>,
}

impl InventoryStrategy {
    pub fn new(
        liquidator_account: Arc<LiquidatorAccount>,
        dex_client: Arc<DexSuperAggClient>,
        dex_gate: Arc<DexGate>,
        slippage_bps: u16,
        min_profit: f64,
        reservations: Arc<TokenReservations>,
    ) -> Result<Self> {
        // Multi-threaded so concurrent liquidations can `block_on` DEX quotes at the same time —
        // a current-thread runtime only supports one `block_on` at a time. A couple of worker
        // threads is plenty for the HTTP-bound DEX calls; parallelism comes from the callers.
        let tokio_rt = Builder::new_multi_thread()
            .thread_name("inventory-dex")
            .worker_threads(2)
            .enable_all()
            .build()?;

        Ok(Self {
            liquidator_account,
            dex_gate,
            dex_client,
            tokio_rt,
            slippage_bps,
            min_profit,
            reservations,
        })
    }

    /// A price-only token wrapper (balance 0) for `mint`, used solely for the oracle-price <-> token
    /// amount conversions when sizing the swap input. Avoids depending on a wallet token account for
    /// a liability the wallet may hold none of.
    fn value_wrapper(&self, mint: &Pubkey) -> Result<TokenAccountWrapper<OracleWrapper>> {
        let cache = &self.liquidator_account.cache;
        let bank_address = cache.banks.try_get_account_for_mint(mint)?;
        let bank_wrapper = cache.banks.try_get_bank(&bank_address)?;
        let clock = clock_manager::get_clock(&cache.clock)?;
        let oracle_wrapper = OracleWrapper::build_lenient(cache, &clock, &bank_address)?;
        Ok(TokenAccountWrapper {
            balance: 0,
            bank_wrapper,
            oracle_wrapper,
        })
    }

    /// Builds and simulates the one-transaction plan: the liquidation with the seized collateral
    /// sold for the liability inside it. The swap must guarantee the repay plus `min_profit` for
    /// at most the seized amount, and may only add as many accounts as the liquidation leaves
    /// under the account-lock limit, so the route is rejected by the aggregator rather than by
    /// the chain.
    fn build_sandwich_tx(
        &self,
        intent: &PreparedLiquidatableAccount,
        asset_mint: Pubkey,
        liab_mint: Pubkey,
        landing: Landing,
    ) -> Result<(VersionedTransaction, u64)> {
        // What the withdraw hands the wallet, which is what the swap can sell.
        let asset_bank = self
            .liquidator_account
            .cache
            .banks
            .try_get_bank(&intent.asset_bank)?;
        let asset_amount: u64 = self
            .liquidator_account
            .seized_underlying_amount(&asset_bank, intent.asset_amount)?;
        let repay_amount: u64 = intent.liab_amount.to_num();
        let min_profit: u64 = self
            .value_wrapper(&liab_mint)?
            .get_amount_from_value(I80F48::from_num(self.min_profit))?
            .to_num();

        let liquidation_ixs = self.liquidator_account.liquidation_ixs(
            intent,
            intent.asset_amount,
            intent.liab_amount,
            None,
            landing.refreshes_in_tx(),
        )?;
        let transaction_accounts: Vec<Pubkey> =
            locked_accounts(&self.liquidator_account.signer.pubkey(), &liquidation_ixs)
                .into_iter()
                .collect();
        let max_accounts = MAX_TX_ACCOUNT_LOCKS.saturating_sub(transaction_accounts.len());

        let request = RouteRequest {
            allowed_programs: Some(RECEIVERSHIP_SWAP_PROGRAMS.to_vec()),
            max_accounts,
            transaction_accounts,
            ..RouteRequest::new(
                self.liquidator_account.signer.pubkey(),
                asset_mint,
                liab_mint,
                asset_amount,
                repay_amount.saturating_add(min_profit),
                self.slippage_bps,
            )
        };
        let routes = self
            .tokio_rt
            .block_on(async {
                let _permit = self.dex_gate.acquire().await?;
                self.dex_client.build_swap_instructions(&request).await
            })
            .map_err(VenueAnswer)?;
        // Best first. The aggregators bound a route's accounts, not its bytes: one too large for
        // the transaction gives way to the next.
        let mut too_large = Vec::new();
        let mut built = None;
        for swap in &routes {
            match self.liquidator_account.build_liquidate_tx(
                intent,
                intent.asset_amount,
                intent.liab_amount,
                Some(swap),
                landing,
            ) {
                Ok(tx) => {
                    info!(
                        "InventoryStrategy: selling {} {} for at least {} {} in-tx via {:?} (repaying {})",
                        asset_amount, asset_mint, swap.min_out_amount, liab_mint, swap.aggregator, repay_amount
                    );
                    built = Some((tx, swap.min_out_amount.saturating_sub(repay_amount)));
                    break;
                }
                Err(e) if e.is::<DoesNotFit>() => {
                    debug!(
                        "InventoryStrategy: the {:?} route doesn't fit: {e}",
                        swap.aggregator
                    );
                    too_large.push(format!("{:?}: {e}", swap.aggregator));
                }
                Err(e) => return Err(e),
            }
        }
        let (tx, guaranteed) = built.ok_or_else(|| RoutesTooLarge(too_large.join("; ")))?;
        // Over RPC this is its only check: the executor sends it without preflight. A bundled one
        // isn't simulated at all: a bundle that fails doesn't land, and one behind a push relies
        // on prices the chain doesn't hold yet.
        if landing == Landing::Rpc {
            // Only a simulation that ran and failed rejects it; one that couldn't run (the RPC
            // timing out) is a failure apart from the venues.
            self.liquidator_account.simulate_tx(&tx).map_err(|e| {
                if e.downcast_ref::<SimulationFailed>().is_some() {
                    anyhow::Error::from(SimulationRejected(e))
                } else {
                    e
                }
            })?;
        }
        Ok((tx, guaranteed))
    }

    /// Builds the fallback plan: the liquidation repaid from the liability the wallet holds and no
    /// other plan has claimed. When that is less than the repay, the liquidation shrinks to it:
    /// the repay, and with it the seized collateral, since `end_liquidation` caps the latter at the
    /// repay plus the premium.
    ///
    /// The seized collateral stays in the wallet for the rebalancer to sell, except staked
    /// collateral, which is kept. Accounts holding staked collateral can only borrow SOL, which the
    /// wallet keeps a working balance of.
    fn build_wallet_plan(
        &self,
        intent: &PreparedLiquidatableAccount,
        liab_mint: Pubkey,
        landing: Landing,
    ) -> Result<ExecutionPlan> {
        let mut claim = self.reservations.new_claim();
        let wallet_balance = self
            .liquidator_account
            .get_token_balance_for_mint(&liab_mint)
            .unwrap_or(0);
        let repay_units: u64 = intent.liab_amount.to_num();
        let held =
            self.reservations
                .claim_available(&mut claim, liab_mint, repay_units, wallet_balance);
        let Some(share) = wallet_share(repay_units, held) else {
            if wallet_balance == 0 {
                return Err(anyhow!("the wallet holds no {liab_mint} to repay with"));
            }
            return Err(WalletClaimed(format!(
                "the wallet holds no free {liab_mint} to repay with ({wallet_balance} held, all claimed)"
            ))
            .into());
        };

        let profit = intent.expected_profit() * share;
        if profit < I80F48::from_num(self.min_profit) {
            return Err(anyhow!(
                "the wallet's free {} {} covers {:.4} of the repay, for ${:.6} profit (${:.6} at real-time prices, ${:.6} at equity prices)",
                held,
                liab_mint,
                share.to_num::<f64>(),
                profit.to_num::<f64>(),
                intent.real_time_profit.to_num::<f64>(),
                intent.profit.to_num::<f64>()
            ));
        }
        let (asset_amount, repay_amount) = if share < I80F48::ONE {
            info!(
                "InventoryStrategy: repaying {} of {} {} from the wallet; liquidating {:.4} of the plan",
                held,
                repay_units,
                liab_mint,
                share.to_num::<f64>()
            );
            (intent.asset_amount * share, I80F48::from_num(held))
        } else {
            debug!(
                "InventoryStrategy: the wallet covers the repay of {} {}",
                repay_units, liab_mint
            );
            (intent.asset_amount, intent.liab_amount)
        };

        let tx = self.liquidator_account.build_liquidate_tx(
            intent,
            asset_amount,
            repay_amount,
            None,
            landing,
        )?;
        Ok(ExecutionPlan {
            tx,
            claim: Some(claim),
            profit,
        })
    }
}

impl LiquidationStrategy for InventoryStrategy {
    fn assemble_sandwich(
        &self,
        intent: &PreparedLiquidatableAccount,
        landing: Landing,
    ) -> Result<Sandwich> {
        let cache = &self.liquidator_account.cache;
        let liab_mint = cache.banks.try_get_bank(&intent.liab_bank)?.bank.mint;
        let asset_mint = cache.banks.try_get_bank(&intent.asset_bank)?.bank.mint;

        match self.build_sandwich_tx(intent, asset_mint, liab_mint, landing) {
            Ok((tx, guaranteed)) => {
                let guaranteed = self
                    .value_wrapper(&liab_mint)
                    .and_then(|liab| liab.get_value_for_amount(I80F48::from_num(guaranteed)))
                    .map_err(|e| debug!("InventoryStrategy: can't value the route's profit: {e}"))
                    .ok();
                Ok(Sandwich::Plan(ExecutionPlan {
                    tx,
                    claim: None,
                    profit: sandwich_profit(intent.profit, intent.real_time_profit, guaranteed),
                }))
            }
            Err(e) => {
                info!(
                    "InventoryStrategy: not selling the collateral in-tx for {} ({}); repaying from the wallet instead",
                    intent.liquidatee_account.address, e
                );
                if e.downcast_ref::<SimulationRejected>().is_some() {
                    Ok(Sandwich::Rejected)
                } else if e.downcast_ref::<RoutesTooLarge>().is_some() {
                    Ok(Sandwich::TooLarge)
                } else if e.downcast_ref::<VenueAnswer>().is_some() {
                    Ok(Sandwich::Unavailable {
                        no_route: is_no_route(&e),
                    })
                } else {
                    // Failed apart from the venues: building it, or a simulation that couldn't run.
                    Err(e)
                }
            }
        }
    }

    fn lamports_for_value(&self, usd: I80F48) -> Result<u64> {
        Ok(self
            .value_wrapper(&spl_token::native_mint::ID)?
            .get_amount_from_value(I80F48::max(I80F48::ZERO, usd))?
            .to_num())
    }

    fn refresh_ixs(
        &self,
        intent: &PreparedLiquidatableAccount,
    ) -> Result<Vec<solana_instruction::Instruction>> {
        self.liquidator_account.refresh_ixs(intent)
    }

    fn assemble_with_inventory(
        &self,
        intent: &PreparedLiquidatableAccount,
        landing: Landing,
    ) -> Result<ExecutionPlan> {
        let cache = &self.liquidator_account.cache;
        let liab_mint = cache.banks.try_get_bank(&intent.liab_bank)?.bank.mint;
        self.build_wallet_plan(intent, liab_mint, landing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wrapped_venue_answer_keeps_its_no_route() {
        let answer = |message: &str| anyhow::Error::from(VenueAnswer(anyhow!(message.to_string())));
        assert!(is_no_route(&answer("No route pays 5 for at most 9")));
        let misfit = answer("No aggregator returned a quote (Titan: No route fits (adds 54))");
        assert!(misfit.downcast_ref::<VenueAnswer>().is_some());
        assert!(!is_no_route(&misfit));
    }

    #[test]
    fn only_a_venue_answer_of_no_route_counts_as_no_route() {
        assert!(is_no_route(&anyhow!(
            "No route pays 1430810 Es9 for at most 13734804 J1to"
        )));
        assert!(is_no_route(&anyhow!(
            "No route fits (Titan: adds 54 accounts)"
        )));
        // Every venue failed, one of them saying its route doesn't fit: not an answer.
        assert!(!is_no_route(&anyhow!(
            "No aggregator returned a quote (Titan: No route fits (adds 54); Jupiter: HTTP 429)"
        )));
        assert!(!is_no_route(&anyhow!("Titan quote timed out")));
        assert!(!is_no_route(&anyhow!("HTTP 429 Too Many Requests")));
    }

    use fixed_macro::types::I80F48;

    #[test]
    fn a_sandwich_tips_on_what_its_swap_earns() {
        let profit = sandwich_profit;
        // At rest: the equity-price profit, as before.
        assert_eq!(
            profit(I80F48!(20), I80F48!(20.4), Some(I80F48!(0.05))),
            I80F48!(20)
        );
        // After a crash: what the market pays, not the equity-price profit.
        assert_eq!(
            profit(I80F48!(20), I80F48!(1), Some(I80F48!(0.05))),
            I80F48!(1)
        );
        // A lagging DEX guarantees more than the oracle suggests.
        assert_eq!(
            profit(I80F48!(20), I80F48!(1), Some(I80F48!(6))),
            I80F48!(6)
        );
        assert_eq!(
            profit(I80F48!(20), I80F48!(-3), Some(I80F48!(0.05))),
            I80F48!(0.05)
        );
        // Never above the equity-price profit.
        assert_eq!(
            profit(I80F48!(20), I80F48!(1), Some(I80F48!(30))),
            I80F48!(20)
        );
        // The route unvalued: the real-time profit, and nothing for a loss.
        assert_eq!(profit(I80F48!(20), I80F48!(1), None), I80F48!(1));
        assert_eq!(profit(I80F48!(20), I80F48!(-3), None), I80F48::ZERO);
    }

    #[test]
    fn a_failed_simulation_is_told_apart_from_a_missing_route() {
        let rejected: anyhow::Error = SimulationRejected(anyhow!("account is healthy")).into();
        assert!(rejected.downcast_ref::<SimulationRejected>().is_some());
        let no_route = anyhow!("No aggregator returned a quote");
        assert!(no_route.downcast_ref::<SimulationRejected>().is_none());
    }

    #[test]
    fn the_wallet_covers_a_share_of_the_repay() {
        assert_eq!(wallet_share(1000, 1000), Some(I80F48!(1)));
        assert_eq!(wallet_share(1000, 5000), Some(I80F48!(1)));
        assert_eq!(wallet_share(1000, 250), Some(I80F48!(0.25)));
    }

    #[test]
    fn an_empty_wallet_covers_nothing() {
        assert_eq!(wallet_share(1000, 0), None);
        assert_eq!(wallet_share(0, 1000), None);
    }
}
