//! A small Hugging Face Hub stand-in on a std `TcpListener`: the model-info API and `resolve`
//! URLs that redirect (302) to a "CDN" path, like the real Hub. Each file has a scripted
//! behaviour list — one entry per request, the last one repeating — so a test can say "drop the
//! connection twice, then serve normally".

// Test harness: plain over clever; pedantic style lints are relaxed here only.
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::many_single_char_names,
    clippy::format_collect,
    clippy::assigning_clones,
    clippy::format_push_string,
    clippy::too_many_lines,
    clippy::collapsible_if
)]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sha2::{Digest, Sha256};

/// What the server does with one request for a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Do {
    /// Serve it, honouring `Range`.
    Serve,
    /// Serve it whole with `200`, ignoring `Range`.
    IgnoreRange,
    /// Send the head for the full (remaining) length, then only this many bytes, then close.
    DropAfter(usize),
    /// Send this many bytes, then go silent for the duration, then close.
    StallAfter(usize, Duration),
    /// Answer with this status and no body (plus `Retry-After: 1` for 429).
    Status(u16),
    /// Serve bytes of the right length but the wrong content.
    Corrupt,
    /// Serve the file plus extra bytes beyond its listed size.
    TooLong,
    /// Send `n` chunks of `size` bytes, one every `every`, then the rest at full speed.
    Trickle(usize, usize, Duration),
    /// Answer a Range request with 206 starting 1000 bytes too early.
    WrongOffset,
}

/// One logged request.
#[derive(Debug, Clone)]
pub struct Hit {
    /// Request path (with query).
    pub path: String,
    /// The `Range` header, if any.
    pub range: Option<String>,
}

/// A file of the fake repo.
#[derive(Debug, Clone)]
pub struct MockFile {
    /// Repo path.
    pub path: String,
    /// Content.
    pub data: Vec<u8>,
    /// Listed with an LFS sha256.
    pub lfs: bool,
}

/// Deterministic content of `n` bytes, varied by `seed`.
pub fn content(n: usize, seed: u8) -> Vec<u8> {
    (0..n)
        .map(|i| u8::try_from((i * 31 + usize::from(seed) * 7) % 251).unwrap())
        .collect()
}

/// Git blob sha1 hex (`git hash-object`).
pub fn git_sha1(b: &[u8]) -> String {
    use sha1::Digest as _;
    let mut h = sha1::Sha1::new();
    h.update(format!("blob {}\0", b.len()).as_bytes());
    h.update(b);
    h.finalize().iter().map(|x| format!("{x:02x}")).collect()
}

/// sha256 hex.
pub fn sha_hex(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

#[derive(Default)]
struct State {
    files: Vec<MockFile>,
    script: HashMap<String, Vec<Do>>,
    served: HashMap<String, usize>,
    api_status: Option<u16>,
    gated: Option<String>,
    sha: String,
    known_shas: Vec<String>,
    extra_listing: Vec<(String, u64)>,
    hits: Vec<Hit>,
    answer_sha: Option<String>,
    pages: HashMap<String, Vec<u8>>,
}

/// The running mock.
#[derive(Clone)]
pub struct Mock {
    /// `http://127.0.0.1:PORT`.
    pub endpoint: String,
    state: Arc<Mutex<State>>,
}

impl Mock {
    /// Starts a mock serving `files` at commit `sha`.
    pub fn start(files: Vec<MockFile>, sha: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let state = Arc::new(Mutex::new(State {
            files,
            sha: sha.to_owned(),
            known_shas: vec![sha.to_owned()],
            ..State::default()
        }));
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            for conn in listener.incoming().flatten() {
                let st = Arc::clone(&st);
                std::thread::spawn(move || handle(conn, &st));
            }
        });
        Self {
            endpoint: format!("http://127.0.0.1:{port}"),
            state,
        }
    }

    /// Scripts the responses for `path`, one per request (the last repeats).
    pub fn script(&self, path: &str, steps: Vec<Do>) {
        let mut s = self.state.lock().unwrap();
        s.script.insert(path.to_owned(), steps);
        s.served.remove(path);
    }

    /// Makes the model-info API answer `status` (None = 200).
    pub fn api_status(&self, status: Option<u16>) {
        self.state.lock().unwrap().api_status = status;
    }

    /// Sets the repo's `gated` value.
    pub fn gated(&self, g: Option<&str>) {
        self.state.lock().unwrap().gated = g.map(str::to_owned);
    }

    /// Moves "main" to another commit.
    pub fn set_sha(&self, sha: &str) {
        let mut s = self.state.lock().unwrap();
        s.sha = sha.to_owned();
        s.known_shas.push(sha.to_owned());
    }

    /// Forgets commit `sha` (a rewritten history): asking for it is a 404 from then on.
    pub fn forget_sha(&self, sha: &str) {
        self.state.lock().unwrap().known_shas.retain(|k| k != sha);
    }

    /// Makes the model-info API answer every revision with commit `sha` (a broken mirror).
    pub fn answer_sha(&self, sha: &str) {
        self.state.lock().unwrap().answer_sha = Some(sha.to_owned());
    }

    /// Serves `body` with HTTP 200 at `path` (e.g. a catalog for `--catalog-url`).
    pub fn page(&self, path: &str, body: &str) {
        self.state
            .lock()
            .unwrap()
            .pages
            .insert(path.to_owned(), body.as_bytes().to_vec());
    }

    /// Lists an extra (name, size) in the API that has no content.
    pub fn list_extra(&self, name: &str, size: u64) {
        self.state
            .lock()
            .unwrap()
            .extra_listing
            .push((name.to_owned(), size));
    }

    /// Drops the extra listing entries ([`Mock::list_extra`]).
    pub fn clear_extra(&self) {
        self.state.lock().unwrap().extra_listing.clear();
    }

    /// Every request so far.
    pub fn hits(&self) -> Vec<Hit> {
        self.state.lock().unwrap().hits.clone()
    }

    /// The `Range` headers of the CDN requests for `path`, in order.
    pub fn ranges(&self, path: &str) -> Vec<Option<String>> {
        let suffix = format!("/cdn/{path}");
        self.hits()
            .into_iter()
            .filter(|h| h.path.ends_with(&suffix))
            .map(|h| h.range)
            .collect()
    }
}

fn listing(s: &State) -> String {
    let mut sib: Vec<serde_json::Value> = s
        .files
        .iter()
        .map(|f| {
            let mut v = serde_json::json!({"rfilename": f.path, "size": f.data.len(), "blobId": git_sha1(&f.data)});
            if f.lfs {
                v["lfs"] = serde_json::json!({"sha256": sha_hex(&f.data), "size": f.data.len(), "pointerSize": 130});
            }
            v
        })
        .collect();
    for (n, size) in &s.extra_listing {
        sib.push(serde_json::json!({"rfilename": n, "size": size}));
    }
    serde_json::json!({
        "id": "o/r",
        "sha": s.sha,
        "gated": s.gated.clone().map_or(serde_json::Value::Bool(false), serde_json::Value::String),
        "siblings": sib,
    })
    .to_string()
}

fn respond(conn: &mut TcpStream, status: u16, headers: &[(&str, String)], body: &[u8]) {
    let mut head = format!("HTTP/1.1 {status} X\r\nConnection: close\r\n");
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    if !headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-length"))
    {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("\r\n");
    let _ = conn.write_all(head.as_bytes());
    let _ = conn.write_all(body);
    let _ = conn.flush();
}

fn handle(mut conn: TcpStream, st: &Arc<Mutex<State>>) {
    let mut reader = BufReader::new(conn.try_clone().expect("clone"));
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() {
        return;
    }
    let path = line.split_whitespace().nth(1).unwrap_or("/").to_owned();
    let mut range = None;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).is_err() || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("range") {
                range = Some(v.trim().to_owned());
            }
        }
    }
    let mut s = st.lock().unwrap();
    s.hits.push(Hit {
        path: path.clone(),
        range: range.clone(),
    });
    if let Some(body) = s.pages.get(&path).cloned() {
        drop(s);
        respond(&mut conn, 200, &[], &body);
        return;
    }
    if path.starts_with("/api/models/") {
        if let Some(code) = s.api_status {
            drop(s);
            respond(
                &mut conn,
                code,
                &[("X-Error-Message", "mock error".into())],
                b"{}",
            );
            return;
        }
        // A revision other than "main" or the current sha is unknown, like the real Hub.
        let rev = path
            .split("/revision/")
            .nth(1)
            .and_then(|r| r.split('?').next())
            .unwrap_or("");
        // The real Hub's answer (checked 2026-11-20): code, message echoing the revision, body.
        if rev != "main" && !s.known_shas.iter().any(|k| k == rev) {
            drop(s);
            let said = format!("Invalid rev id: {rev}");
            respond(
                &mut conn,
                404,
                &[
                    ("X-Error-Code", "RevisionNotFound".into()),
                    ("X-Error-Message", said.clone()),
                    ("Content-Type", "application/json".into()),
                ],
                serde_json::json!({ "error": said }).to_string().as_bytes(),
            );
            return;
        }
        // Like the real Hub, an old commit stays listable (same files in this mock).
        let at = if let Some(lie) = &s.answer_sha {
            lie.clone()
        } else if rev == "main" {
            s.sha.clone()
        } else {
            rev.to_owned()
        };
        let body = listing(&s).replace(
            &format!("\"sha\":\"{}\"", s.sha),
            &format!("\"sha\":\"{at}\""),
        );
        drop(s);
        respond(
            &mut conn,
            200,
            &[("Content-Type", "application/json".into())],
            body.as_bytes(),
        );
        return;
    }
    // /o/r/resolve/<sha>/<path> → 302 /cdn/<path> (keeps the client honest about redirects).
    if let Some(rest) = path.strip_prefix("/o/r/resolve/") {
        let file = rest.split_once('/').map_or("", |(_, f)| f).to_owned();
        drop(s);
        respond(&mut conn, 302, &[("Location", format!("/cdn/{file}"))], b"");
        return;
    }
    let Some(file) = path.strip_prefix("/cdn/").map(str::to_owned) else {
        drop(s);
        respond(&mut conn, 404, &[], b"");
        return;
    };
    let Some(f) = s.files.iter().find(|f| f.path == file).cloned() else {
        drop(s);
        respond(
            &mut conn,
            404,
            &[
                ("X-Error-Code", "EntryNotFound".into()),
                ("X-Error-Message", "Entry not found".into()),
            ],
            b"",
        );
        return;
    };
    let n = s.served.entry(file.clone()).or_insert(0);
    let idx = *n;
    *n += 1;
    let step = s
        .script
        .get(&file)
        .and_then(|v| v.get(idx).or_else(|| v.last()).cloned())
        .unwrap_or(Do::Serve);
    drop(s);
    let start = range
        .as_deref()
        .and_then(|r| r.strip_prefix("bytes="))
        .and_then(|r| r.split('-').next())
        .and_then(|r| r.parse::<usize>().ok())
        .unwrap_or(0);
    let total = f.data.len();
    let ranged = |conn: &mut TcpStream, body: &[u8], send: usize| {
        let (status, hdrs) = if start > 0 {
            (
                206,
                vec![
                    (
                        "Content-Range",
                        format!("bytes {start}-{}/{total}", total - 1),
                    ),
                    ("Content-Length", body.len().to_string()),
                ],
            )
        } else {
            (200, vec![("Content-Length", body.len().to_string())])
        };
        respond(conn, status, &hdrs, &body[..send.min(body.len())]);
    };
    if start > total {
        respond(&mut conn, 416, &[], b"");
        return;
    }
    match step {
        Do::Serve => ranged(&mut conn, &f.data[start..], usize::MAX),
        Do::IgnoreRange => respond(&mut conn, 200, &[], &f.data),
        Do::DropAfter(k) => {
            ranged(&mut conn, &f.data[start..], k);
            let _ = conn.shutdown(std::net::Shutdown::Both);
        }
        Do::StallAfter(k, d) => {
            ranged(&mut conn, &f.data[start..], k);
            std::thread::sleep(d);
            let _ = conn.shutdown(std::net::Shutdown::Both);
        }
        Do::Status(code) => {
            let hdrs = if code == 429 {
                vec![("Retry-After", "1".to_owned())]
            } else {
                vec![]
            };
            respond(&mut conn, code, &hdrs, b"");
        }
        Do::Corrupt => {
            let mut bad = f.data.clone();
            for b in &mut bad {
                *b = b.wrapping_add(1);
            }
            ranged(&mut conn, &bad[start..], usize::MAX);
        }
        Do::Trickle(n, size, every) => {
            let body = &f.data[start..];
            let (status, hdrs) = if start > 0 {
                (
                    206,
                    vec![
                        (
                            "Content-Range",
                            format!("bytes {start}-{}/{total}", total - 1),
                        ),
                        ("Content-Length", body.len().to_string()),
                    ],
                )
            } else {
                (200, vec![("Content-Length", body.len().to_string())])
            };
            respond(&mut conn, status, &hdrs, &[]);
            let mut off = 0;
            for _ in 0..n {
                let end = (off + size).min(body.len());
                let _ = conn.write_all(&body[off..end]);
                let _ = conn.flush();
                off = end;
                std::thread::sleep(every);
            }
            let _ = conn.write_all(&body[off..]);
        }
        Do::WrongOffset => {
            let from = start.saturating_sub(1000);
            let body = &f.data[from..];
            respond(
                &mut conn,
                206,
                &[
                    (
                        "Content-Range",
                        format!("bytes {from}-{}/{total}", total - 1),
                    ),
                    ("Content-Length", body.len().to_string()),
                ],
                body,
            );
        }
        Do::TooLong => {
            let mut long = f.data[start..].to_vec();
            long.extend_from_slice(&[0u8; 4096]);
            ranged(&mut conn, &long, usize::MAX);
        }
    }
}
