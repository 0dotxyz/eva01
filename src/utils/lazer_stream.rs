//! Streams Pyth Lazer prices for the Scope entries marginfi banks read, so eva evaluates accounts on
//! prices Scope's own crank hasn't written yet.
//!
//! Each feed's signed message newer than the one known is kept (`ScopePrices`), and the Scope
//! prices accounts it prices are re-evaluated through the same channel as Geyser updates: the
//! Liquidator writes the entries as Scope would. A liquidation that relies on such a price
//! refreshes the entry in its bundle (`PythPusher`) from the kept message.
//!
//! Two connections, to different Lazer servers, stream the same feeds side by side, so one being
//! cut leaves no gap. Each message is applied once, whichever connection delivers it first.

use std::{
    collections::HashMap,
    net::{TcpStream, ToSocketAddrs},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{anyhow, bail, Result};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use crossbeam::channel::Sender;
use log::{debug, error, info, warn};
use serde::Deserialize;
use serde_json::json;
use solana_account::Account;
use solana_pubkey::Pubkey;
use tungstenite::{client::IntoClientRequest, http::HeaderValue, Message};

use crate::{
    cache::Cache,
    config::Eva01Config,
    geyser::{AccountType, GeyserUpdate},
    utils::{
        pyth_lazer::{companion_feed, LazerUpdate},
        INITIAL_RECONNECT_BACKOFF, MAX_RECONNECT_BACKOFF,
    },
};

/// One per connection, so the two don't share a server.
const LAZER_URLS: [&str; 2] = [
    "wss://pyth-lazer-0.dourolabs.app/v1/stream",
    "wss://pyth-lazer-1.dourolabs.app/v1/stream",
];

/// The channel the API key is entitled to.
const CHANNEL: &str = "fixed_rate@1000ms";

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Resolver threads running.
static RESOLVING: AtomicUsize = AtomicUsize::new(0);

/// Every feed sends once a second; a connection silent this long is dead.
const READ_TIMEOUT: Duration = Duration::from_secs(5);

/// A connection that delivers no price this long (pings alone keep the socket readable) is
/// reconnected.
const UPDATE_TIMEOUT: Duration = Duration::from_secs(10);

/// A connection that streamed at least this long counts as healthy, resetting the backoff.
const HEALTHY_CONNECTION: Duration = Duration::from_secs(60);

/// How long after Lazer refuses the key a connection is retried.
const REFUSED_RETRY: Duration = Duration::from_secs(600);

/// The longest a silent feed waits between re-subscriptions, doubling from `UPDATE_TIMEOUT`.
const MAX_RESUBSCRIBE: Duration = Duration::from_secs(300);

/// At most one warning this often for messages a connection can't read.
const UNREAD_LOG_INTERVAL: Duration = Duration::from_secs(60);

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Response {
    #[serde(rename = "type")]
    kind: String,
    /// The subscription's, which is its feed's id.
    #[serde(default)]
    subscription_id: Option<u32>,
    #[serde(default)]
    solana: Option<Binary>,
}

#[derive(Deserialize)]
struct Binary {
    data: String,
}

pub struct LazerStream {
    api_key: Option<String>,
    cache: Arc<Cache>,
    updates: Sender<GeyserUpdate>,
    stop: Arc<AtomicBool>,
}

impl LazerStream {
    pub fn new(
        config: &Eva01Config,
        cache: Arc<Cache>,
        updates: Sender<GeyserUpdate>,
        stop: Arc<AtomicBool>,
    ) -> Self {
        Self {
            api_key: config.pyth_api_key.clone(),
            cache,
            updates,
            stop,
        }
    }

    pub fn start(&self) {
        if self.cache.pyth_prices.scope.mappings_accounts().is_empty() {
            info!("LazerStream: no Scope entry to price from Pyth Lazer");
            return;
        }
        if self.api_key.is_none() {
            error!(
                "LazerStream: PYTH_API_KEY is not set; Scope entries are priced on the chain's \
                 and none can be refreshed"
            );
            return;
        }
        thread::scope(|scope| {
            for url in LAZER_URLS {
                if let Err(e) = thread::Builder::new()
                    .name("lazer-stream".into())
                    .spawn_scoped(scope, move || self.keep_streaming(url))
                {
                    error!("LazerStream {url}: can't start its thread: {e}");
                }
            }
        });
    }

    /// Streams from `url`, reconnecting whenever it ends, until `stop` is set.
    fn keep_streaming(&self, url: &str) {
        let mut backoff = INITIAL_RECONNECT_BACKOFF;
        while !self.stop.load(Ordering::Relaxed) {
            let connected = Instant::now();
            match self.stream(url) {
                // No feed was left: stream them once there are.
                Ok(()) => continue,
                // A refused key is unlikely to pass soon: retried rarely.
                Err(e)
                    if ["HTTP 401", "HTTP 403"]
                        .iter()
                        .any(|s| e.to_string().contains(s)) =>
                {
                    error!("LazerStream {url}: PYTH_API_KEY refused ({e}); retrying in {REFUSED_RETRY:?}");
                    backoff = REFUSED_RETRY;
                }
                Err(e) => warn!("LazerStream {url}: the stream ended ({e}); reconnecting"),
            }
            if connected.elapsed() >= HEALTHY_CONNECTION {
                backoff = INITIAL_RECONNECT_BACKOFF;
            }
            let waiting = Instant::now();
            while waiting.elapsed() < backoff && !self.stop.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(100));
            }
            backoff = (backoff * 2).min(MAX_RECONNECT_BACKOFF);
        }
    }

    /// Streams the feeds as they stand, following their changes, until the connection ends (an
    /// error), no feed is left, or `stop` is set.
    fn stream(&self, url: &str) -> Result<()> {
        let scope = &self.cache.pyth_prices.scope;
        let mut generation = scope.generation();
        let mut feed_ids = self.feed_ids();
        if feed_ids.is_empty() {
            while scope.generation() == generation && !self.stop.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_secs(1));
            }
            return Ok(());
        }
        let mut request = url.into_client_request()?;
        let api_key = self.api_key.as_deref().unwrap_or_default();
        request.headers_mut().insert(
            "Authorization",
            HeaderValue::from_str(&format!("Bearer {api_key}"))?,
        );
        let host = request
            .uri()
            .host()
            .map(str::to_owned)
            .ok_or_else(|| anyhow!("no host in {url}"))?;
        // Resolved aside: the system resolver has no timeout of its own. A hung one keeps its
        // thread, so as many are left as there are connections.
        if RESOLVING.fetch_add(1, Ordering::AcqRel) >= LAZER_URLS.len() {
            RESOLVING.fetch_sub(1, Ordering::AcqRel);
            bail!("the resolver still hangs");
        }
        let (resolved, addresses) = crossbeam::channel::bounded(1);
        let name = host.clone();
        thread::Builder::new()
            .name("lazer-dns".to_string())
            .spawn(move || {
                let _ = resolved.send((name.as_str(), 443).to_socket_addrs());
                RESOLVING.fetch_sub(1, Ordering::AcqRel);
            })
            .inspect_err(|_| {
                RESOLVING.fetch_sub(1, Ordering::AcqRel);
            })?;
        let addresses = addresses
            .recv_timeout(CONNECT_TIMEOUT)
            .map_err(|_| anyhow!("{host} doesn't resolve in {CONNECT_TIMEOUT:?}"))??;
        let mut tcp = Err(anyhow!("{host} doesn't resolve"));
        for address in addresses {
            tcp = TcpStream::connect_timeout(&address, CONNECT_TIMEOUT).map_err(Into::into);
            if tcp.is_ok() {
                break;
            }
        }
        let tcp = tcp?;
        tcp.set_read_timeout(Some(READ_TIMEOUT))?;
        tcp.set_write_timeout(Some(READ_TIMEOUT))?;
        tcp.set_nodelay(true)?;
        let tls = tls(&host, tcp)?;
        // The error would otherwise carry the response, headers included.
        let (mut socket, _) = tungstenite::client(request, tls)
            .map_err(|e| anyhow!("can't connect: {}", brief_handshake(e)))?;
        for &feed_id in &feed_ids {
            socket.send(Message::text(subscription(feed_id).to_string()))?;
        }
        info!("LazerStream {url}: streaming Lazer feeds {feed_ids:?}");
        let mut priced = Instant::now();
        // When each feed was last priced or (re)subscribed, and how long it may stay silent.
        let mut fed: HashMap<u32, (Instant, Duration)> = feed_ids
            .iter()
            .map(|id| (*id, (priced, UPDATE_TIMEOUT)))
            .collect();
        // Messages not read since the last warning, and when that was.
        let mut unread = 0u64;
        let mut unread_logged: Option<Instant> = None;
        while !self.stop.load(Ordering::Relaxed) {
            if scope.generation() != generation {
                // On this connection, so the other one isn't cut at the same moment.
                generation = scope.generation();
                let now = self.feed_ids();
                if now.is_empty() {
                    return Ok(());
                }
                for gone in feed_ids.iter().filter(|id| !now.contains(id)) {
                    socket.send(Message::text(
                        json!({"type": "unsubscribe", "subscriptionId": gone}).to_string(),
                    ))?;
                }
                for added in now.iter().filter(|id| !feed_ids.contains(id)) {
                    socket.send(Message::text(subscription(*added).to_string()))?;
                }
                fed = now
                    .iter()
                    .map(|id| {
                        let known = fed.get(id).copied();
                        (*id, known.unwrap_or((Instant::now(), UPDATE_TIMEOUT)))
                    })
                    .collect();
                feed_ids = now;
                info!("LazerStream {url}: streaming Lazer feeds {feed_ids:?}");
            }
            if priced.elapsed() > UPDATE_TIMEOUT {
                bail!("no price in {UPDATE_TIMEOUT:?}");
            }
            // A feed silent while others stream (its subscription refused, say) is asked again,
            // less often each time it stays silent.
            for (feed_id, (at, wait)) in fed.iter_mut() {
                if at.elapsed() > *wait {
                    if *wait == UPDATE_TIMEOUT {
                        warn!(
                            "LazerStream {url}: no price of feed {feed_id} in {UPDATE_TIMEOUT:?}"
                        );
                    }
                    socket.send(Message::text(
                        json!({"type": "unsubscribe", "subscriptionId": feed_id}).to_string(),
                    ))?;
                    socket.send(Message::text(subscription(*feed_id).to_string()))?;
                    *at = Instant::now();
                    *wait = (*wait * 2).min(MAX_RESUBSCRIBE);
                }
            }
            let text = match socket.read().map_err(|e| anyhow!(brief(&e)))? {
                Message::Text(text) => text,
                Message::Close(_) => bail!("Lazer closed the stream"),
                _ => continue,
            };
            match read_update(&text) {
                Ok(Some(update)) => {
                    priced = Instant::now();
                    if let Some((at, wait)) = fed.get_mut(&update.feed_id) {
                        if *wait > UPDATE_TIMEOUT {
                            info!("LazerStream {url}: feed {} priced again", update.feed_id);
                        }
                        *at = priced;
                        *wait = UPDATE_TIMEOUT;
                    }
                    self.apply(update)?
                }
                Ok(None) => {}
                Err(e) => {
                    unread += 1;
                    if unread_logged.is_none_or(|at| at.elapsed() >= UNREAD_LOG_INTERVAL) {
                        warn!("LazerStream {url}: {unread} message(s) unread, the last: {e}");
                        unread = 0;
                        unread_logged = Some(Instant::now());
                    }
                }
            }
        }
        Ok(())
    }

    /// The Lazer feeds eva prices Scope entries from, as the config stands.
    fn feed_ids(&self) -> Vec<u32> {
        let mut feed_ids: Vec<u32> = self
            .cache
            .pyth_prices
            .scope
            .feeds()
            .iter()
            .map(|f| f.lazer.feed_id)
            .collect();
        feed_ids.sort_unstable();
        feed_ids.dedup();
        feed_ids
    }

    /// Keeps `update` if it is newer than its feed's known one, and has the Scope prices accounts
    /// on the feeds whose update changed re-evaluated.
    fn apply(&self, update: LazerUpdate) -> Result<()> {
        let scope = &self.cache.pyth_prices.scope;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| {
                u64::try_from(since.as_micros()).unwrap_or(u64::MAX)
            });
        let changed = scope.record_update(update, now);
        let mut accounts: Vec<Pubkey> = scope
            .feeds()
            .iter()
            .filter(|feed| changed.contains(&feed.lazer.feed_id))
            .map(|feed| feed.scope.prices)
            .collect();
        accounts.sort_unstable();
        accounts.dedup();
        for address in accounts {
            self.updates
                .send(GeyserUpdate {
                    account_type: AccountType::LazerPrice,
                    address,
                    account: Account::default(),
                    slot: 0,
                })
                .map_err(|e| anyhow!("failed to publish the {address} prices: {e}"))?;
        }
        Ok(())
    }
}

/// The update a message from Lazer carries, if any.
fn read_update(text: &str) -> Result<Option<LazerUpdate>> {
    let response: Response = serde_json::from_str(text)?;
    match (
        response.kind.as_str(),
        response.subscription_id,
        response.solana,
    ) {
        ("streamUpdated", Some(feed_id), Some(binary)) => Ok(Some(LazerUpdate::parse(
            BASE64.decode(binary.data.as_bytes())?,
            feed_id,
        )?)),
        ("subscribed", ..) => Ok(None),
        ("error" | "subscriptionError", ..) => {
            bail!("{}", text.chars().take(300).collect::<String>())
        }
        (kind, ..) => {
            debug!("LazerStream: unhandled {kind} message");
            Ok(None)
        }
    }
}

/// One feed's subscription, its id the feed's. Each message carries the feed and its companion,
/// so the refresh it posts passes Scope more than one token (`companion_feed`).
fn subscription(feed_id: u32) -> serde_json::Value {
    json!({
        "type": "subscribe",
        "subscriptionId": feed_id,
        "priceFeedIds": [feed_id, companion_feed(feed_id)],
        "properties": ["price", "bestBidPrice", "bestAskPrice", "exponent", "confidence", "feedUpdateTimestamp"],
        "formats": ["solana"],
        "deliveryFormat": "json",
        "channel": CHANNEL,
        "jsonBinaryEncoding": "base64",
        "parsed": false,
    })
}

/// TLS over `tcp` by hand: tungstenite's own panics when a handshake read times out.
fn tls(host: &str, tcp: TcpStream) -> Result<native_tls::TlsStream<TcpStream>> {
    match native_tls::TlsConnector::new()?.connect(host, tcp) {
        Ok(tls) => Ok(tls),
        Err(native_tls::HandshakeError::Failure(e)) => bail!("TLS failed: {e}"),
        Err(native_tls::HandshakeError::WouldBlock(_)) => bail!("the TLS handshake timed out"),
    }
}

fn brief_handshake(
    e: tungstenite::HandshakeError<tungstenite::ClientHandshake<native_tls::TlsStream<TcpStream>>>,
) -> String {
    match e {
        tungstenite::HandshakeError::Failure(e) => brief(&e),
        tungstenite::HandshakeError::Interrupted(_) => "the handshake timed out".to_string(),
    }
}

/// The error without the HTTP response a refused handshake carries.
fn brief(e: &tungstenite::Error) -> String {
    match e {
        tungstenite::Error::Http(response) => format!("HTTP {}", response.status()),
        e => e.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cache::scope_prices::{test_support::scope_prices_account, ScopeSource},
        utils::pyth_lazer::{
            test_support::{self, ETH},
            LazerEntry,
        },
    };

    /// Streams ETH from both Lazer servers, and writes the first update into a Scope account.
    /// `PYTH_API_KEY`.
    #[test]
    #[ignore = "reads Pyth Lazer"]
    fn a_live_stream_prices_a_scope_entry() {
        let prices = Pubkey::new_unique();
        let mut cache = Cache::new(
            Pubkey::new_unique(),
            Pubkey::new_unique(),
            Arc::new(std::sync::Mutex::new(solana_clock::Clock::default())),
            std::collections::HashSet::new(),
        );
        let mappings = Pubkey::new_unique();
        let scope = &mut cache.pyth_prices.scope;
        scope.set_sources(vec![ScopeSource {
            prices,
            mappings,
            entries: vec![66],
        }]);
        let eth_entry = LazerEntry {
            spread_factor: 0,
            confidence_factor: 0,
            ..ETH
        };
        scope.update_mappings(&mappings, &test_support::mappings(&[(66, eth_entry)]), 1);
        scope.set_twaps(&prices, Pubkey::new_unique());
        scope.update_lazer_storage(
            &test_support::storage(
                &Pubkey::new_unique(),
                &[(test_support::eth_signer(), i64::MAX)],
            ),
            1,
        );
        let cache = Arc::new(cache);
        let (updates, received) = crossbeam::channel::unbounded();
        let stop = Arc::new(AtomicBool::new(false));
        let stream = Arc::new(LazerStream {
            api_key: std::env::var("PYTH_API_KEY").ok(),
            cache: Arc::clone(&cache),
            updates,
            stop: Arc::clone(&stop),
        });
        for url in LAZER_URLS {
            let stream = Arc::clone(&stream);
            // Ends with an error once the test drops the receiver.
            thread::spawn(move || stream.stream(url));
        }
        for _ in 0..3 {
            let update = received.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(matches!(update.account_type, AccountType::LazerPrice));
            assert_eq!(update.address, prices);
        }
        let clock = solana_clock::Clock {
            unix_timestamp: i64::MAX / 2,
            ..Default::default()
        };
        let price = || {
            let written =
                cache
                    .pyth_prices
                    .scope
                    .with_newest(&prices, &scope_prices_account(&[]), &clock)?;
            crate::cache::scope_prices::entry(&written, 66)
        };
        let eth = price().unwrap();
        println!(
            "ETH {} e-{} at {}",
            eth.price.value, eth.price.exp, eth.unix_timestamp
        );
        assert!(eth.price.value > 0);
        // Remapped to WIF (feed 10): the open connections follow.
        let wif = LazerEntry {
            feed_id: 10,
            ..eth_entry
        };
        cache.pyth_prices.scope.update_mappings(
            &mappings,
            &test_support::mappings(&[(66, wif)]),
            2,
        );
        let started = Instant::now();
        let wif = loop {
            match price() {
                Some(wif) if wif.price.value < 10_000_000_000 => break wif,
                _ => {
                    assert!(started.elapsed() < Duration::from_secs(10), "no WIF price");
                    received.recv_timeout(Duration::from_secs(5)).unwrap();
                }
            }
        };
        println!("WIF {} e-{}", wif.price.value, wif.price.exp);
        stop.store(true, Ordering::Relaxed);
    }

    #[test]
    fn a_stalled_tls_handshake_is_an_error() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || listener.accept().unwrap());
        let tcp = TcpStream::connect(address).unwrap();
        tcp.set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        let error = tls("localhost", tcp).unwrap_err().to_string();
        assert!(error.contains("timed out"), "{error}");
        drop(server.join());
    }
}
