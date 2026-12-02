//! Hugging Face Hub access: repo metadata (`/api/models/{repo}/revision/{rev}?blobs=true`) and
//! file requests. Every request runs on a worker thread so Ctrl-C and stalls are noticed while
//! a socket blocks (ureq's body timeout is a whole-body deadline, so it cannot see a stall).

use std::fmt::Write as _;
use std::io::Read;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::exit::{Exit, PullError};
use crate::signal;

/// The public Hub. `HF_ENDPOINT` overrides it (Hugging Face's own convention; tests use it).
pub const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// One file of a repo revision.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RemoteFile {
    /// Path inside the repo (`/`-separated).
    pub path: String,
    /// Size in bytes.
    pub size: u64,
    /// LFS sha256 (lower-case hex), when the file is in LFS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Git blob sha1 (`blobId`), kept for non-LFS files only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob_id: Option<String>,
}

/// A repo revision: its commit and files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoInfo {
    /// The commit sha the revision resolved to.
    pub sha: String,
    /// The repo's `gated` setting (`None` = not gated).
    pub gated: Option<String>,
    /// The files.
    pub files: Vec<RemoteFile>,
}

/// Parses the model-info JSON.
///
/// # Errors
/// A missing `sha` / `siblings`, or a sibling with no name or size.
pub fn parse_repo_info(v: &Value) -> Result<RepoInfo, String> {
    let sha = v
        .get("sha")
        .and_then(Value::as_str)
        .ok_or("no commit sha in the repo info")?
        .to_owned();
    let gated = match v.get("gated") {
        None | Some(Value::Null | Value::Bool(false)) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => Some(other.to_string()),
    };
    let siblings = v
        .get("siblings")
        .and_then(Value::as_array)
        .ok_or("no file list in the repo info")?;
    let mut files = Vec::with_capacity(siblings.len());
    for s in siblings {
        let path = s
            .get("rfilename")
            .and_then(Value::as_str)
            .ok_or("a file with no name in the repo info")?
            .to_owned();
        let lfs = s.get("lfs");
        let size = s
            .get("size")
            .and_then(Value::as_u64)
            .or_else(|| lfs.and_then(|l| l.get("size")).and_then(Value::as_u64))
            .ok_or_else(|| {
                format!("no size for '{path}' in the repo info (blobs=true missing?)")
            })?;
        let sha256 = lfs
            .and_then(|l| l.get("sha256"))
            .and_then(Value::as_str)
            .map(str::to_lowercase);
        let blob_id = if sha256.is_none() {
            s.get("blobId")
                .and_then(Value::as_str)
                .map(str::to_lowercase)
        } else {
            None
        };
        files.push(RemoteFile {
            path,
            size,
            sha256,
            blob_id,
        });
    }
    Ok(RepoInfo { sha, gated, files })
}

/// Percent-encodes a URL path segment (RFC 3986 unreserved characters pass through).
#[must_use]
pub fn encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(b));
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// An endpoint URL split for messages and comparison: the scheme (if any), the host with its
/// port but without `user:password@`, and the path (`""` or starting with `/`).
fn endpoint_parts(endpoint: &str) -> (Option<&str>, &str, &str) {
    let (scheme, rest) = match endpoint.split_once("://") {
        Some((s, r)) => (Some(s), r),
        None => (None, endpoint),
    };
    let (authority, path) = rest.find('/').map_or((rest, ""), |i| rest.split_at(i));
    let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    (scheme, host, path)
}

/// An endpoint in a comparable form: scheme and host lower-cased, no `user:password@`, no
/// default port (443 for https, 80 for http), no trailing `/`.
fn normalized(endpoint: &str) -> String {
    let (scheme, host, path) = endpoint_parts(endpoint.trim_end_matches('/'));
    let scheme = scheme.unwrap_or("https").to_ascii_lowercase();
    let mut host = host.to_ascii_lowercase();
    let default_port = match scheme.as_str() {
        "https" => ":443",
        "http" => ":80",
        _ => "",
    };
    if !default_port.is_empty() && host.ends_with(default_port) {
        host.truncate(host.len() - default_port.len());
    }
    format!("{scheme}://{host}{path}")
}

/// Why [`Hub::repo_info`] has no file list.
#[derive(Debug)]
pub enum InfoError {
    /// HTTP 404. Not a [`PullError`] yet: the message depends on where the revision came from.
    Missing {
        /// Whether the server said the revision is what is missing (`X-Error-Code:
        /// RevisionNotFound`); otherwise it may be the repo (a mirror answers 404 for that).
        revision: bool,
        /// The server's own words (`X-Error-Message`), made safe to print.
        detail: String,
    },
    /// Any other failure, already worded.
    Failed(PullError),
}

impl From<PullError> for InfoError {
    fn from(e: PullError) -> Self {
        Self::Failed(e)
    }
}

/// What the response head said.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Head {
    /// HTTP status.
    pub status: u16,
    /// Start offset from `Content-Range: bytes START-END/TOTAL`.
    pub range_start: Option<u64>,
    /// `Retry-After` seconds.
    pub retry_after: Option<u64>,
    /// Hugging Face's `X-Error-Message`.
    pub error_message: Option<String>,
    /// Hugging Face's `X-Error-Code` (`RevisionNotFound`, `EntryNotFound`, …).
    pub error_code: Option<String>,
}

/// One message from a request's worker thread.
#[derive(Debug)]
pub enum Msg {
    /// The response head.
    Head(Head),
    /// A body chunk.
    Data(Vec<u8>),
    /// The body ended.
    End,
    /// A transport error (before or during the body).
    Fail(NetFail),
}

/// A transport error: a plain phrase for the retry lines, and the error as the library said it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetFail {
    /// What the retry lines print, e.g. "no network (DNS lookup failed)".
    pub plain: String,
    /// The original error text (the same as `plain` when there is no plainer phrase).
    pub raw: String,
}

impl NetFail {
    /// A failure that has no plainer phrase than its own text.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        let text = text.into();
        Self {
            plain: text.clone(),
            raw: text,
        }
    }

    /// `plain`, plus `; the last error: <raw>` when the two differ (for a final message).
    #[must_use]
    pub fn detailed(&self) -> String {
        if self.plain == self.raw {
            self.plain.clone()
        } else {
            format!("{}; the last error: {}", self.plain, self.raw)
        }
    }

    fn from_ureq(e: &ureq::Error) -> Self {
        Self {
            plain: plain_ureq(e).map_or_else(|| e.to_string(), str::to_owned),
            raw: e.to_string(),
        }
    }

    fn from_io(e: &std::io::Error) -> Self {
        Self {
            plain: plain_io(e).map_or_else(|| e.to_string(), str::to_owned),
            raw: e.to_string(),
        }
    }
}

/// The phrase for a host name that does not resolve.
pub const DNS_FAILED: &str = "no network (DNS lookup failed)";

/// A plain phrase for the network errors people meet (no network, nothing listening, a dropped
/// link, TLS), or `None` to print the library's own text.
fn plain_ureq(e: &ureq::Error) -> Option<&'static str> {
    match e {
        ureq::Error::HostNotFound => Some(DNS_FAILED),
        ureq::Error::Io(io) => plain_io(io),
        ureq::Error::ConnectionFailed => Some("could not connect"),
        ureq::Error::Tls(_) | ureq::Error::Rustls(_) => Some("TLS handshake failed"),
        _ => None,
    }
}

fn plain_io(e: &std::io::Error) -> Option<&'static str> {
    use std::io::ErrorKind as K;
    // ureq hands body-read errors back as io errors wrapping its own error.
    if let Some(inner) = e.get_ref().and_then(|i| i.downcast_ref::<ureq::Error>()) {
        return plain_ureq(inner);
    }
    match e.kind() {
        K::ConnectionRefused => Some("connection refused (nothing listening)"),
        K::NetworkUnreachable | K::HostUnreachable => Some("network unreachable"),
        K::ConnectionReset | K::ConnectionAborted => Some("connection reset"),
        // ureq's "Peer disconnected": the server closed the connection mid-reply.
        K::UnexpectedEof => Some("connection dropped"),
        _ => {
            // getaddrinfo failures carry no ErrorKind of their own; std words them this way
            // on Unix, Windows says "No such host is known".
            let s = e.to_string();
            (s.contains("failed to lookup address information")
                || s.contains("No such host is known"))
            .then_some(DNS_FAILED)
        }
    }
}

/// Parses the start of a `Content-Range: bytes START-END/TOTAL` value.
#[must_use]
pub fn content_range_start(v: &str) -> Option<u64> {
    let rest = v.trim().strip_prefix("bytes")?.trim_start();
    rest.split('-').next()?.trim().parse().ok()
}

/// Tunables (env-overridable so the tests can run a stall in a second, not 30).
#[derive(Debug, Clone, Copy)]
pub struct Tuning {
    /// No data for this long = a stall.
    pub stall: Duration,
    /// Retries per file (and per metadata call) for transient errors.
    pub retries: u32,
    /// First backoff; doubles per retry.
    pub backoff: Duration,
    /// How often a wait for data looks at the stop flag (a clean stop starts within this).
    pub poll: Duration,
}

impl Tuning {
    /// Defaults (30 s stall, 5 retries, 1 s backoff, 200 ms stop poll), overridden by
    /// `RV_PULL_STALL_SECS`, `RV_PULL_RETRIES`, `RV_PULL_BACKOFF_MS`, `RV_PULL_POLL_MS`.
    #[must_use]
    pub fn from_env() -> Self {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
        Self {
            stall: Duration::from_secs(num("RV_PULL_STALL_SECS").unwrap_or(30).max(1)),
            retries: num("RV_PULL_RETRIES")
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(5),
            backoff: Duration::from_millis(num("RV_PULL_BACKOFF_MS").unwrap_or(1000)),
            poll: Duration::from_millis(num("RV_PULL_POLL_MS").unwrap_or(200).clamp(10, 60_000)),
        }
    }
}

/// The Hub client.
#[derive(Clone)]
pub struct Hub {
    agent: ureq::Agent,
    endpoint: String,
    /// Retry/stall settings.
    pub tuning: Tuning,
}

/// Live request worker threads (including ones abandoned after a stall).
static WORKERS: AtomicUsize = AtomicUsize::new(0);

/// The cap on live worker threads: more than this many hanging connections is a network failure.
pub const MAX_WORKERS: usize = 8;

/// How often a waiting loop checks for Ctrl-C.
const TICK: Duration = Duration::from_millis(200);

impl Hub {
    /// A client for `HF_ENDPOINT` (default the public Hub).
    #[must_use]
    pub fn from_env() -> Self {
        let endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_ENDPOINT.to_owned());
        Self::new(&endpoint, Tuning::from_env())
    }

    /// A client for `endpoint`.
    #[must_use]
    pub fn new(endpoint: &str, tuning: Tuning) -> Self {
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .user_agent(concat!("rv-pull/", env!("CARGO_PKG_VERSION")))
            .timeout_connect(Some(Duration::from_secs(20)))
            // No recv_response timeout: ureq measures it from the start of the response phase
            // and keeps checking it during body reads, so it would cut every long download.
            // recv_body is the opposite: ureq measures it from *now* on every read, so it is a
            // per-read inactivity timeout — it lets an abandoned worker thread end on its own.
            .timeout_recv_body(Some(tuning.stall + Duration::from_secs(5)))
            .build()
            .new_agent();
        Self {
            agent,
            endpoint: endpoint.trim_end_matches('/').to_owned(),
            tuning,
        }
    }

    /// The endpoint's host (and port), for messages: never the `user:password@` part of an
    /// `HF_ENDPOINT` that carries one.
    #[must_use]
    pub fn host(&self) -> &str {
        endpoint_parts(&self.endpoint).1
    }

    /// The endpoint for messages: scheme, host and path, without any `user:password@`.
    #[must_use]
    pub fn shown_endpoint(&self) -> String {
        let (scheme, host, path) = endpoint_parts(&self.endpoint);
        match scheme {
            Some(s) => format!("{s}://{host}{path}"),
            None => format!("{host}{path}"),
        }
    }

    /// Whether the endpoint is the public Hub ([`DEFAULT_ENDPOINT`]), compared without case in
    /// the scheme and host, without the default port and without a trailing `/`: anything else
    /// is a mirror.
    #[must_use]
    pub fn is_public_hub(&self) -> bool {
        normalized(&self.endpoint) == normalized(DEFAULT_ENDPOINT)
    }

    /// The `resolve` URL of `path` at commit `sha`.
    #[must_use]
    pub fn file_url(&self, repo: &str, sha: &str, path: &str) -> String {
        let p: Vec<String> = path.split('/').map(encode_segment).collect();
        format!(
            "{}/{repo}/resolve/{}/{}",
            self.endpoint,
            encode_segment(sha),
            p.join("/")
        )
    }

    /// Starts `GET url` (with `Range: bytes=from-` when `from > 0`) on a worker thread. A
    /// worker the caller gave up on (a stall) ends by itself once its socket read times out
    /// (body) or the server closes (head); while [`MAX_WORKERS`] are still alive the request is
    /// refused as a network failure instead of piling up more.
    #[must_use]
    pub fn start_get(&self, url: &str, from: u64) -> Receiver<Msg> {
        let (tx, rx) = sync_channel(8);
        if WORKERS.load(Ordering::Relaxed) >= MAX_WORKERS {
            let _ = tx.send(Msg::Fail(NetFail::new(format!(
                "{MAX_WORKERS} earlier connections are still hanging"
            ))));
            return rx;
        }
        WORKERS.fetch_add(1, Ordering::Relaxed);
        let agent = self.agent.clone();
        let url = url.to_owned();
        std::thread::spawn(move || {
            get_worker(&agent, &url, from, &tx);
            WORKERS.fetch_sub(1, Ordering::Relaxed);
        });
        rx
    }

    /// Fetches the repo info, retrying transient failures.
    ///
    /// # Errors
    /// [`InfoError::Missing`] on HTTP 404 (no such revision, or on a mirror no such repo; the
    /// caller words it by where the revision came from), else [`InfoError::Failed`]: [`Exit::NotFound`]
    /// (missing / private / gated), [`Exit::Network`], [`Exit::Interrupted`].
    pub fn repo_info(&self, repo: &str, revision: &str) -> Result<RepoInfo, InfoError> {
        let url = format!(
            "{}/api/models/{repo}/revision/{}?blobs=true",
            self.endpoint,
            encode_segment(revision)
        );
        let (head, body) = self.get_small(&url)?;
        match head.status {
            200 => {}
            401 | 403 => {
                return Err(InfoError::Failed(PullError::new(
                    Exit::NotFound,
                    format!(
                        "{repo} was not found on {}, or it is private or gated (Hugging Face \
                         does not say which without a token); check the name at {}/{repo}",
                        self.host(),
                        self.shown_endpoint()
                    ),
                )));
            }
            404 => {
                return Err(InfoError::Missing {
                    revision: head.error_code.as_deref() == Some("RevisionNotFound"),
                    detail: head
                        .error_message
                        .map_or_else(|| "not found".to_owned(), |m| crate::ui::clean(&m)),
                });
            }
            s => {
                return Err(InfoError::Failed(PullError::new(
                    Exit::Network,
                    format!(
                        "{} answered HTTP {s} for the file list of {repo}; try again later",
                        self.host()
                    ),
                )));
            }
        }
        let v: Value = serde_json::from_slice(&body).map_err(|e| {
            PullError::new(
                Exit::Network,
                format!("the file list of {repo} is not JSON: {e}"),
            )
        })?;
        parse_repo_info(&v)
            .map_err(|e| InfoError::Failed(PullError::new(Exit::Network, format!("{repo}: {e}"))))
    }

    /// The endpoint (`HF_ENDPOINT`, else [`DEFAULT_ENDPOINT`]), without a trailing `/`.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// GETs a small document (metadata, a catalog) fully, retrying transient failures.
    ///
    /// # Errors
    /// [`Exit::Network`] after the retries, [`Exit::Interrupted`].
    pub fn get_small(&self, url: &str) -> Result<(Head, Vec<u8>), PullError> {
        let mut last = NetFail::new("");
        for attempt in 0..=self.tuning.retries {
            if attempt > 0 {
                eprintln!(
                    "  retry  {} ({}), attempt {} of {}",
                    self.host(),
                    crate::ui::clean(&last.plain),
                    attempt + 1,
                    self.tuning.retries + 1
                );
                backoff(self.tuning.backoff, attempt)?;
            }
            match self.get_small_once(url) {
                Ok((h, _)) if h.status == 429 || h.status >= 500 => {
                    last = NetFail::new(format!("HTTP {}", h.status));
                }
                Ok(r) => return Ok(r),
                Err(SmallFail::Stop(e)) => return Err(e),
                Err(SmallFail::Net(f)) => last = f,
            }
        }
        Err(PullError::new(
            Exit::Network,
            format!(
                "could not reach {} ({}); check the network or proxy and try again",
                self.host(),
                crate::ui::clean(&last.detailed())
            ),
        ))
    }

    fn get_small_once(&self, url: &str) -> Result<(Head, Vec<u8>), SmallFail> {
        let net = |m: &str| SmallFail::Net(NetFail::new(m));
        let rx = self.start_get(url, 0);
        let mut head = None;
        let mut body = Vec::new();
        let mut last = Instant::now();
        loop {
            match rx.recv_timeout(TICK) {
                Ok(Msg::Head(h)) => head = Some(h),
                Ok(Msg::Data(d)) => {
                    if body.len() + d.len() > 64 << 20 {
                        return Err(net("metadata reply over 64 MiB"));
                    }
                    body.extend_from_slice(&d);
                }
                Ok(Msg::End) | Err(RecvTimeoutError::Disconnected) => break,
                Ok(Msg::Fail(f)) => return Err(SmallFail::Net(f)),
                Err(RecvTimeoutError::Timeout) => {
                    if signal::stop_requested() {
                        return Err(SmallFail::Stop(PullError::new(
                            Exit::Interrupted,
                            "interrupted",
                        )));
                    }
                    if last.elapsed() > self.tuning.stall {
                        return Err(net("no answer (stalled)"));
                    }
                    continue;
                }
            }
            last = Instant::now();
        }
        let head = head.ok_or_else(|| net("no response"))?;
        Ok((head, body))
    }
}

/// How one small GET failed: a stop (Ctrl-C) ends at once, a network failure is retried.
enum SmallFail {
    Stop(PullError),
    Net(NetFail),
}

/// Sleeps `base * 2^(attempt-1)` (capped at 30 s), waking for Ctrl-C.
///
/// # Errors
/// [`Exit::Interrupted`] when a stop is requested during the wait.
pub fn backoff(base: Duration, attempt: u32) -> Result<(), PullError> {
    let factor = 1u32 << attempt.saturating_sub(1).min(5);
    sleep_interruptible((base * factor).min(Duration::from_secs(30)))
}

/// Sleeps, waking early (with an error) on Ctrl-C.
///
/// # Errors
/// [`Exit::Interrupted`].
pub fn sleep_interruptible(d: Duration) -> Result<(), PullError> {
    let end = Instant::now() + d;
    while Instant::now() < end {
        if signal::stop_requested() {
            return Err(PullError::new(Exit::Interrupted, "interrupted"));
        }
        std::thread::sleep(TICK.min(end.saturating_duration_since(Instant::now())));
    }
    Ok(())
}

fn get_worker(agent: &ureq::Agent, url: &str, from: u64, tx: &SyncSender<Msg>) {
    let mut req = agent.get(url);
    if from > 0 {
        req = req.header("Range", format!("bytes={from}-"));
    }
    let resp = match req.call() {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(Msg::Fail(NetFail::from_ureq(&e)));
            return;
        }
    };
    let hdr = |k: &str| {
        resp.headers()
            .get(k)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
    };
    let status = resp.status().as_u16();
    let head = Head {
        status,
        range_start: hdr("content-range")
            .as_deref()
            .and_then(content_range_start),
        retry_after: hdr("retry-after").and_then(|v| v.trim().parse().ok()),
        error_message: hdr("x-error-message"),
        error_code: hdr("x-error-code"),
    };
    if tx.send(Msg::Head(head)).is_err() {
        return;
    }
    let mut reader = resp.into_body().into_reader();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => {
                let _ = tx.send(Msg::End);
                return;
            }
            Ok(n) => {
                if tx.send(Msg::Data(buf[..n].to_vec())).is_err() {
                    return;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => {
                let _ = tx.send(Msg::Fail(NetFail::from_io(&e)));
                return;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn network_errors_get_plain_phrases_and_keep_their_own_words() {
        use std::io::{Error as Io, ErrorKind as K};
        let dns =
            Io::other("failed to lookup address information: Temporary failure in name resolution");
        let f = NetFail::from_io(&dns);
        assert_eq!(f.plain, DNS_FAILED);
        assert_eq!(
            f.detailed(),
            "no network (DNS lookup failed); the last error: failed to lookup address \
             information: Temporary failure in name resolution"
        );
        let f = NetFail::from_ureq(&ureq::Error::Io(dns));
        assert_eq!(f.plain, DNS_FAILED);
        assert!(f.raw.starts_with("io: failed to lookup"), "{}", f.raw);
        assert_eq!(
            NetFail::from_ureq(&ureq::Error::HostNotFound).plain,
            DNS_FAILED
        );
        for (kind, want) in [
            (
                K::ConnectionRefused,
                "connection refused (nothing listening)",
            ),
            (K::NetworkUnreachable, "network unreachable"),
            (K::HostUnreachable, "network unreachable"),
            (K::ConnectionReset, "connection reset"),
            (K::ConnectionAborted, "connection reset"),
            (K::UnexpectedEof, "connection dropped"),
        ] {
            assert_eq!(
                NetFail::from_io(&Io::new(kind, "x")).plain,
                want,
                "{kind:?}"
            );
        }
        // ureq's own error inside an io error (a body read).
        let wrapped = Io::other(ureq::Error::ConnectionFailed);
        assert_eq!(NetFail::from_io(&wrapped).plain, "could not connect");
        assert_eq!(
            NetFail::from_ureq(&ureq::Error::Tls("x")).plain,
            "TLS handshake failed"
        );
        // Anything else keeps its own text, and `detailed` does not repeat it.
        let other = NetFail::from_io(&Io::other("weird"));
        assert_eq!(
            (other.plain.as_str(), other.detailed()),
            ("weird", "weird".to_owned())
        );
    }

    #[test]
    fn repo_info_reads_lfs_sha256_and_sizes() {
        let v = json!({
            "sha": "abc123",
            "gated": false,
            "siblings": [
                {"rfilename": "config.json", "size": 766, "blobId": "x"},
                {"rfilename": "sub/openvino_model.bin", "size": 10,
                 "lfs": {"sha256": "ABCDEF", "size": 10, "pointerSize": 134}}
            ]
        });
        let r = parse_repo_info(&v).expect("parse");
        assert_eq!(r.sha, "abc123");
        assert_eq!(r.gated, None);
        assert_eq!(r.files[0].sha256, None);
        assert_eq!(r.files[1].sha256.as_deref(), Some("abcdef"));
        assert_eq!(r.files[1].path, "sub/openvino_model.bin");
    }

    #[test]
    fn gated_and_size_less_repo_info_are_told_apart() {
        let v = json!({"sha": "a", "gated": "manual", "siblings": []});
        assert_eq!(
            parse_repo_info(&v).unwrap().gated.as_deref(),
            Some("manual")
        );
        let v = json!({"sha": "a", "siblings": [{"rfilename": "x"}]});
        assert!(parse_repo_info(&v).unwrap_err().contains("blobs=true"));
    }

    #[test]
    fn urls_are_percent_encoded_per_segment() {
        let h = Hub::new("http://h:1/", Tuning::from_env());
        assert_eq!(
            h.file_url("o/r", "abc", "dir/a b+c.bin"),
            "http://h:1/o/r/resolve/abc/dir/a%20b%2Bc.bin"
        );
        assert_eq!(encode_segment("refs/pr/1"), "refs%2Fpr%2F1");
        assert_eq!(h.host(), "h:1");
    }

    #[test]
    fn the_public_hub_is_told_from_a_mirror_and_credentials_are_never_shown() {
        let hub = |e: &str| Hub::new(e, Tuning::from_env());
        for same in [
            "https://huggingface.co",
            "https://huggingface.co/",
            "HTTPS://HuggingFace.co:443",
            "https://huggingface.co:443/",
        ] {
            assert!(hub(same).is_public_hub(), "{same}");
        }
        for other in [
            "http://huggingface.co",
            "https://huggingface.co:8443",
            "https://hf-mirror.com",
            "https://huggingface.co/mirror",
        ] {
            assert!(!hub(other).is_public_hub(), "{other}");
        }
        let h = hub("https://me:s3cret@mirror.example:8080/hf/");
        assert_eq!(h.host(), "mirror.example:8080");
        assert_eq!(h.shown_endpoint(), "https://mirror.example:8080/hf");
        assert!(!h.shown_endpoint().contains("s3cret"));
    }

    #[test]
    fn content_range_start_is_parsed() {
        assert_eq!(content_range_start("bytes 1000-1999/4281"), Some(1000));
        assert_eq!(content_range_start("bytes */4281"), None);
        assert_eq!(content_range_start("items 1-2/3"), None);
    }
}
