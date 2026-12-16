use crate::{
    cache::Cache,
    cache_loader::{get_accounts_to_track, CacheLoader},
    clock_manager::{self, ClockManager},
    config::Eva01Config,
    geyser::{GeyserService, GeyserUpdate},
    liquidator::Liquidator,
    utils::{
        hermes_stream::HermesStream, integration_account_fetcher::IntegrationAccountFetcher,
        lazer_stream::LazerStream, pyth_cranker::PythCranker, scope_config::ScopeConfigFetcher,
    },
    wrappers::liquidator_account::LiquidatorAccount,
};
use log::{error, info, warn};
use solana_client::rpc_client::RpcClient;
use solana_commitment_config::CommitmentConfig;
use solana_keypair::Keypair;
use solana_signer::Signer;
use std::{
    sync::{atomic::AtomicBool, Arc, Mutex},
    thread,
};

pub fn run_liquidator(config: Eva01Config, stop_liquidator: Arc<AtomicBool>) -> anyhow::Result<()> {
    info!(
        "Starting liquidator for group: {:?}",
        config.marginfi_group_key
    );

    let wallet_pubkey = Keypair::try_from(config.wallet_keypair.as_slice())?.pubkey();
    info!("Liquidator public key: {}", wallet_pubkey);

    let clock = {
        let rpc_client = RpcClient::new(config.rpc_url.clone());
        // Before anything prices staked collateral, which reads the Rent sysvar.
        crate::utils::rent_sysvar::install_rent_sysvar(&rpc_client)?;
        Arc::new(Mutex::new(clock_manager::fetch_clock(&rpc_client)?))
    };
    let mut clock_manager = ClockManager::new(clock.clone(), config.rpc_url.clone())?;

    info!("Loading Cache...");
    let mut cache = Cache::new(
        wallet_pubkey,
        config.marginfi_group_key,
        clock.clone(),
        config.excluded_liquidation_mints.iter().copied().collect(),
    );

    let cache_loader = CacheLoader::new(&config.wallet_keypair, config.rpc_url.clone())?;
    cache_loader.load_cache(&mut cache)?;

    let accounts_to_track = get_accounts_to_track(&cache)?;
    let integration_fetcher_rpc_url = config.rpc_url.clone();

    info!("Initializing services...");

    let (geyser_tx, geyser_rx) = crossbeam::channel::unbounded::<GeyserUpdate>();
    let cache = Arc::new(cache);

    // Every transaction eva builds takes its blockhash from here instead of asking the RPC.
    let blockhash_cache = cache.clone();
    let blockhash_rpc =
        RpcClient::new_with_commitment(config.rpc_url.clone(), CommitmentConfig::confirmed());
    let blockhash_stop = stop_liquidator.clone();
    thread::spawn(move || {
        blockhash_cache
            .blockhash
            .refresh(&blockhash_rpc, &blockhash_stop)
    });

    // The liquidation fee the program allows can change; liquidations are sized on it.
    let fee_cache = cache.clone();
    let fee_rpc =
        RpcClient::new_with_commitment(config.rpc_url.clone(), CommitmentConfig::confirmed());
    let fee_stop = stop_liquidator.clone();
    thread::spawn(move || {
        while !fee_stop.load(std::sync::atomic::Ordering::Relaxed) {
            thread::sleep(std::time::Duration::from_secs(15));
            match crate::cache_loader::read_liquidation_max_fee(
                &fee_rpc,
                &fee_cache.global_fee_state_key,
            ) {
                Ok(fee) if fee != fee_cache.liquidation_max_fee() => {
                    log::info!("Liquidation max fee (FeeState) changed to {fee}");
                    fee_cache.set_liquidation_max_fee(fee);
                }
                Ok(_) => {}
                Err(e) => log::warn!("Failed to re-read the liquidation max fee: {e}"),
            }
        }
    });

    let liquidator_account = Arc::new(LiquidatorAccount::new(
        &config.clone(),
        config.marginfi_group_key,
        cache.clone(),
    )?);

    let mut liquidator = Liquidator::new(
        config.clone(),
        liquidator_account.clone(),
        geyser_rx,
        stop_liquidator.clone(),
        cache.clone(),
    )?;

    let pyth_cranker = if config.pyth_cranker_enabled {
        Some(PythCranker::new(
            &config,
            cache.clone(),
            stop_liquidator.clone(),
        )?)
    } else {
        info!("The Pyth cranker is disabled (set PYTH_CRANKER_ENABLED=true to enable it).");
        None
    };

    let integration_fetcher_tx = geyser_tx.clone();
    let hermes_stream = if config.price_push_enabled {
        Some(HermesStream::new(
            &config,
            cache.clone(),
            geyser_tx.clone(),
            stop_liquidator.clone(),
        )?)
    } else {
        info!("Price pushing is disabled: pricing on the chain's Pyth feeds only.");
        None
    };

    let lazer_stream = config.price_push_enabled.then(|| {
        (
            LazerStream::new(
                &config,
                cache.clone(),
                geyser_tx.clone(),
                stop_liquidator.clone(),
            ),
            ScopeConfigFetcher::new(
                config.rpc_url.clone(),
                cache.clone(),
                geyser_tx.clone(),
                stop_liquidator.clone(),
            ),
        )
    });

    let geyser_service = GeyserService::new(
        config,
        accounts_to_track,
        geyser_tx,
        stop_liquidator.clone(),
    )?;

    let integration_fetcher = IntegrationAccountFetcher::new(
        integration_fetcher_rpc_url,
        cache.clone(),
        integration_fetcher_tx,
        stop_liquidator.clone(),
    );

    // Prime the fetcher before any service runs: the accounts it owns are loaded from chain in a
    // state marginfi rejects as stale (Kamino reserves, JupLend lending states), so anything
    // pricing a bank before its first cycle — the Liquidator's initial scan above all — fails on
    // staleness instead of evaluating the account.
    info!("Priming the fetcher-owned accounts...");
    if let Err(e) = integration_fetcher.fetch_and_update() {
        warn!("Failed to prime the integration accounts: {:?}", e);
    }

    info!("Starting services...");

    if let Some(pyth_cranker) = pyth_cranker {
        thread::spawn(move || pyth_cranker.start());
    }
    if let Some(hermes_stream) = hermes_stream {
        thread::spawn(move || hermes_stream.start());
    }
    if let Some((lazer_stream, scope_config)) = lazer_stream {
        // Without them Scope entries are priced on the chain's, as without a Lazer key.
        if let Err(e) = thread::Builder::new()
            .name("scope-config".into())
            .spawn(move || scope_config.start())
        {
            error!("Can't start the ScopeConfigFetcher: {e}");
        }
        if let Err(e) = thread::Builder::new()
            .name("lazer".into())
            .spawn(move || lazer_stream.start())
        {
            error!("Can't start the LazerStream: {e}");
        }
    }
    thread::spawn(move || integration_fetcher.start());

    let cloned_stop = stop_liquidator.clone();
    thread::spawn(move || clock_manager.start(cloned_stop));

    thread::spawn(move || {
        if let Err(e) = liquidator.start() {
            exit_on_fatal("The Liquidator service", e);
        }
    });

    thread::spawn(move || {
        if let Err(e) = geyser_service.start() {
            exit_on_fatal("GeyserService", e);
        }
    });

    info!("Entering the Main loop.");
    while !stop_liquidator.load(std::sync::atomic::Ordering::SeqCst) {
        thread::sleep(std::time::Duration::from_secs(30));
    }
    info!("The Main loop stopped.");

    Ok(())
}

/// A service thread that dies leaves the process up but deaf: panicking would only end that
/// thread. Exit instead, so the supervisor restarts eva with a fresh cache.
fn exit_on_fatal(service: &str, error: anyhow::Error) -> ! {
    error!("{} failed, exiting: {:?}", service, error);
    std::process::exit(1);
}
