//! One file: download to `<file>.part`, resume it with `Range`, retry transient trouble,
//! verify (sha256 for LFS files, size for the rest), `fsync`, then rename into place.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use crate::check::Check;
use crate::exit::{Exit, PullError};
use crate::hf::{Head, Hub, Msg, NetFail, RemoteFile, backoff, sleep_interruptible};
use crate::localio::{read_error, write_error};
use crate::manifest::part_path;
use crate::signal;
use crate::ui::Ui;

/// How a file's download went (for the one-line summary).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Report {
    /// Bytes of a `.part` that were kept and continued from (0 = fresh start).
    pub resumed_from: u64,
    /// Bytes transferred in this run.
    pub fetched: u64,
    /// Transient failures that were retried.
    pub retries: u32,
    /// Things worth one note (a stale `.part` discarded, a server that ignored `Range`).
    pub notes: Vec<String>,
}

/// Feeds the first `len` bytes of `path` (`len = None`: the whole file) to `h`. Wakes for Ctrl-C.
///
/// # Errors
/// I/O errors ([`Exit::Disk`]) or [`Exit::Interrupted`].
pub fn hash_prefix(path: &Path, len: Option<u64>, h: &mut Check) -> Result<u64, PullError> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let f: File = opts.open(path).map_err(|e| read_error(path, &e))?;
    let mut r = f.take(len.unwrap_or(u64::MAX));
    let mut buf = vec![0u8; 1 << 20];
    let mut n_total = 0u64;
    loop {
        if signal::stop_requested() {
            return Err(PullError::new(Exit::Interrupted, "interrupted"));
        }
        let n = r.read(&mut buf).map_err(|e| read_error(path, &e))?;
        if n == 0 {
            return Ok(n_total);
        }
        h.update(&buf[..n]);
        n_total += n as u64;
    }
}

/// What one request attempt ended with.
enum Attempt {
    /// The `.part` now holds the whole file.
    Complete,
    /// A transient problem; retry (the string says what).
    Transient(String, Option<u64>),
    /// A transport error; retry (the retry line prints its plain phrase).
    Net(NetFail),
}

/// Downloads `file` from `url` into `final_path` under the model folder `dest` (resuming
/// `final_path.part`), verifies it and renames it into place. `label` names it in progress output.
///
/// # Errors
/// [`Exit::Interrupted`], [`Exit::Network`] after the retries, [`Exit::Verify`] (the bad
/// `.part` is deleted), [`Exit::Disk`], [`Exit::NotFound`] (the file vanished upstream).
#[allow(clippy::too_many_arguments)]
pub fn fetch(
    hub: &Hub,
    url: &str,
    file: &RemoteFile,
    dest: &Path,
    final_path: &Path,
    label: &str,
    ui: &mut Ui,
) -> Result<Report, PullError> {
    let part = part_path(final_path);
    // Again here, not only before the plan: a link may have been planted meanwhile.
    crate::localio::check_no_link(dest, final_path)?;
    if let Some(parent) = final_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| write_error(parent, &e))?;
    }
    // A link at the `.part` or the final name is only ever removed, never written through.
    crate::localio::clear_non_file(&part)?;
    let mut rep = Report::default();
    let mut have = crate::localio::regular_len(&part).unwrap_or(0);
    if have > file.size {
        rep.notes.push(format!(
            "a stale .part ({}) was larger than the file; started over",
            crate::ui::bytes(have)
        ));
        have = 0;
    }
    let mut out = crate::localio::open_rw_nofollow(&part).map_err(|e| write_error(&part, &e))?;
    out.set_len(have).map_err(|e| write_error(&part, &e))?;
    let mut hasher = Check::for_file(file);
    if have > 0 && hasher.needs_bytes() {
        hash_prefix(&part, Some(have), &mut hasher)?;
    }
    out.seek(SeekFrom::Start(have))
        .map_err(|e| write_error(&part, &e))?;
    rep.resumed_from = have;

    let mut failures = 0u32;
    while have < file.size {
        let before = have;
        let attempt = one_attempt(
            hub,
            url,
            file,
            &part,
            &mut out,
            &mut hasher,
            &mut have,
            &mut rep,
            label,
            ui,
        )?;
        let (why, detailed, retry_after) = match attempt {
            Attempt::Complete => break,
            Attempt::Transient(why, retry_after) => (why.clone(), why, retry_after),
            Attempt::Net(f) => (f.plain.clone(), f.detailed(), None),
        };
        if have > before {
            failures = 0; // it made progress: the budget is for a stuck file
        }
        failures += 1;
        rep.retries += 1;
        if failures > hub.tuning.retries {
            return Err(PullError::new(
                Exit::Network,
                format!(
                    "gave up on {label} after {failures} tries ({})",
                    crate::ui::clean(&detailed)
                ),
            ));
        }
        ui.line(&format!("  retry  {label}: {}", crate::ui::clean(&why)));
        match retry_after {
            Some(s) => sleep_interruptible(Duration::from_secs(s.min(60)))?,
            None => backoff(hub.tuning.backoff, failures)?,
        }
    }
    out.sync_all().map_err(|e| write_error(&part, &e))?;
    drop(out);
    if let Err(m) = hasher.finish(file) {
        let _ = std::fs::remove_file(&part);
        return Err(PullError::new(
            Exit::Verify,
            format!(
                "{label} does not match Hugging Face's {} (got {}…, want {}…); the bad copy was \
                 deleted — rerun to download it again",
                m.algo,
                &m.got[..12.min(m.got.len())],
                crate::ui::clean(&m.want[..12.min(m.want.len())])
            ),
        ));
    }
    // A link at the final name is replaced by the rename itself (only the link goes); a linked
    // directory on the way is checked once more right before it. The verified bytes are not
    // lost: the open .part stays where it was written.
    crate::localio::check_no_link(dest, final_path).map_err(|e| {
        PullError::new(
            e.exit,
            format!(
                "{}; the downloaded {label} is kept as a .part file in the directory it was \
                 written to: put that directory back in place of the link and the same command \
                 resumes",
                e.msg
            ),
        )
    })?;
    std::fs::rename(&part, final_path).map_err(|e| write_error(final_path, &e))?;
    Ok(rep)
}

/// Waits for the next message, watching for Ctrl-C and stalls.
fn next_msg(rx: &Receiver<Msg>, stall: Duration, poll: Duration) -> Result<Option<Msg>, PullError> {
    let since = Instant::now();
    loop {
        match rx.recv_timeout(poll) {
            Ok(m) => return Ok(Some(m)),
            Err(RecvTimeoutError::Timeout) => {
                if signal::stop_requested() {
                    return Err(PullError::new(Exit::Interrupted, "interrupted"));
                }
                if since.elapsed() >= stall {
                    return Ok(None);
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Ok(Some(Msg::Fail(NetFail::new("connection closed"))));
            }
        }
    }
}

/// `": <server message>"`, made safe to print, or nothing.
fn server_detail(h: &Head) -> String {
    h.error_message
        .as_deref()
        .map(|m| format!(": {}", crate::ui::clean(m)))
        .unwrap_or_default()
}

/// Classifies the response head. `Ok(None)` = stream the body; `Ok(Some(a))` = end this attempt
/// with `a` (a reset `.part` retries at once).
fn accept_head(
    h: &Head,
    have: &mut u64,
    out: &mut File,
    hasher: &mut Check,
    (part, file): (&Path, &RemoteFile),
    rep: &mut Report,
    label: &str,
) -> Result<Option<Attempt>, PullError> {
    let reset = |out: &mut File, hasher: &mut Check, have: &mut u64| -> Result<(), PullError> {
        out.set_len(0).map_err(|e| write_error(part, &e))?;
        out.seek(SeekFrom::Start(0))
            .map_err(|e| write_error(part, &e))?;
        *hasher = Check::for_file(file);
        *have = 0;
        Ok(())
    };
    match h.status {
        206 if h.range_start == Some(*have) => Ok(None),
        206 => {
            rep.notes
                .push("the server resumed at the wrong offset; started over".into());
            reset(out, hasher, have)?;
            Ok(Some(Attempt::Transient(
                "wrong resume offset".into(),
                Some(0),
            )))
        }
        200 => {
            if *have > 0 {
                rep.notes
                    .push("the server ignored the resume request; started over".into());
                reset(out, hasher, have)?;
            }
            Ok(None)
        }
        416 => {
            rep.notes
                .push("the server refused the resume range; started over".into());
            reset(out, hasher, have)?;
            Ok(Some(Attempt::Transient(
                "range not satisfiable".into(),
                Some(0),
            )))
        }
        401 | 403 => Err(PullError::new(
            Exit::NotFound,
            format!(
                "access to {label} was refused (HTTP {}{}); the repo may have become private or \
                 gated — check it on Hugging Face (rv-pull uses no token)",
                h.status,
                server_detail(h)
            ),
        )),
        // The pull rewords this by where the commit came from (`file_gone`): pulling again
        // asks for the same commit.
        404 => Err(PullError {
            file_gone: Some(server_detail(h)),
            ..PullError::new(
                Exit::NotFound,
                format!(
                    "{label} is no longer in the repo (HTTP 404{}); remove the folder and pull \
                     again to get the current files",
                    server_detail(h)
                ),
            )
        }),
        429 => Ok(Some(Attempt::Transient(
            "rate limited by the server (HTTP 429)".into(),
            Some(h.retry_after.unwrap_or(10)),
        ))),
        s if s >= 500 => Ok(Some(Attempt::Transient(
            format!("server error HTTP {s}"),
            h.retry_after,
        ))),
        s => Err(PullError::new(
            Exit::Network,
            format!("unexpected HTTP {s} for {label}"),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn one_attempt(
    hub: &Hub,
    url: &str,
    file: &RemoteFile,
    part: &Path,
    out: &mut File,
    hasher: &mut Check,
    have: &mut u64,
    rep: &mut Report,
    label: &str,
    ui: &mut Ui,
) -> Result<Attempt, PullError> {
    let rx = hub.start_get(url, *have);
    let stall = hub.tuning.stall;
    let stalled = || Attempt::Transient(format!("no data for {}s", stall.as_secs()), None);
    let head = match next_msg(&rx, stall, hub.tuning.poll)? {
        Some(Msg::Head(h)) => h,
        Some(Msg::Fail(e)) => return Ok(Attempt::Net(e)),
        Some(_) => return Ok(Attempt::Transient("no response head".into(), None)),
        None => return Ok(stalled()),
    };
    if let Some(a) = accept_head(&head, have, out, hasher, (part, file), rep, label)? {
        return Ok(a);
    }
    // Rate and ETA count this attempt only, so a restart from zero or a resume reads right.
    let (started, base) = (Instant::now(), *have);
    loop {
        match next_msg(&rx, stall, hub.tuning.poll)? {
            Some(Msg::Data(d)) => {
                let n = d.len() as u64;
                if *have + n > file.size {
                    drop(rx);
                    let _ = std::fs::remove_file(part);
                    return Err(PullError::new(
                        Exit::Verify,
                        format!(
                            "the server sent more than the {} Hugging Face lists for {label}; \
                             the copy was deleted — rerun to try again",
                            crate::ui::bytes(file.size)
                        ),
                    ));
                }
                out.write_all(&d).map_err(|e| write_error(part, &e))?;
                hasher.update(&d);
                *have += n;
                rep.fetched += n;
                ui.progress(label, *have, file.size, started, base);
                if signal::stop_requested() {
                    return Err(PullError::new(Exit::Interrupted, "interrupted"));
                }
            }
            Some(Msg::End) => {
                return Ok(if *have == file.size {
                    Attempt::Complete
                } else {
                    Attempt::Transient(
                        format!(
                            "connection closed at {} of {}",
                            crate::ui::bytes(*have),
                            crate::ui::bytes(file.size)
                        ),
                        None,
                    )
                });
            }
            Some(Msg::Fail(e)) => return Ok(Attempt::Net(e)),
            Some(Msg::Head(_)) => return Ok(Attempt::Transient("protocol error".into(), None)),
            None => return Ok(stalled()),
        }
    }
}
