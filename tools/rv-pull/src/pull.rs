//! A whole pull: check the destination, pin the revision, plan (what is done, what resumes),
//! check free space, fetch each file, record progress in the manifest after every file.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::catalog::Resolution;
use crate::check::Check;
use crate::exit::{Exit, PullError};
use crate::fetch::{self, hash_prefix};
use crate::hf::{Hub, InfoError, RemoteFile};
use crate::localio::{check_no_link, write_error};
use crate::manifest::{self, Manifest, local_path, part_path};
use crate::takeover;
use crate::ui::{Ui, bytes, clean, duration, escape};

/// Space kept free on top of the download, so a pull never fills the disk to the last byte.
pub const DISK_MARGIN: u64 = 256 << 20;

/// What to pull, and where.
#[derive(Debug, Clone)]
pub struct Request {
    /// The resolved name.
    pub res: Resolution,
    /// The destination directory (the model folder itself).
    pub dest: PathBuf,
    /// `--revision`, when typed. Without it, the catalog entry's pinned commit (`res.revision`)
    /// is pulled, else `main` (see [`Request::wanted`]).
    pub revision: Option<String>,
    /// `--force`: take over a folder rv-pull did not make without asking (still refused when
    /// none of its files match).
    pub force: bool,
    /// The catalog flags as given (`--catalog-url U`, `--catalog-file F`), one argument each,
    /// unquoted: a suggested stand-alone command repeats them so it resolves the same entry.
    /// The user catalog found next to `$RUSTEDVINO_CONFIG` is not among them: a command run
    /// from the same shell finds it again through the same environment.
    pub catalog_args: Vec<String>,
    /// Whether the base catalog came from `--catalog-url` (not the one built into rv-pull).
    pub from_catalog_url: bool,
}

impl Request {
    /// The revision asked for: `--revision`, else the catalog entry's pinned commit; `None`
    /// means `main`.
    #[must_use]
    pub fn wanted(&self) -> Option<&str> {
        self.revision.as_deref().or(self.res.revision.as_deref())
    }

    /// Whether the entry (and so its pin) comes from the catalog built into rv-pull, not from
    /// a `--catalog-url` or a user catalog file.
    #[must_use]
    pub fn builtin_entry(&self) -> bool {
        !self.res.user && !self.from_catalog_url
    }
}

/// Running totals, kept up to date so an error can say how much is on disk.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Totals {
    /// Bytes of the whole revision.
    pub total: u64,
    /// Bytes on disk (complete files plus `.part`s).
    pub kept: u64,
    /// Files in the revision.
    pub files: usize,
}

/// A file's state before this run touches it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileState {
    /// Present and recorded as verified.
    Done,
    /// Present with the right size but not recorded as verified: re-checked.
    Unverified,
    /// A `.part` of this many bytes (≤ size).
    Partial(u64),
    /// Nothing yet (or a stale `.part` bigger than the file, which is discarded).
    Missing,
    /// Present with the right size, known not to match (a takeover's survey): downloaded again
    /// while the old copy stays until the new one is renamed over it.
    Mismatch,
}

/// The space plan: bytes of the pull already on disk, and bytes still to download. A
/// [`FileState::Mismatch`] copy counts as not on disk and its whole size as needed (the old
/// copy stays until its replacement is renamed over it). An unverified copy counts as there
/// (if it turns out different, the disk check while writing catches a shortfall).
#[must_use]
pub fn plan(files: &[RemoteFile], states: &[FileState]) -> (u64, u64) {
    files
        .iter()
        .zip(states)
        .fold((0, 0), |(kept, need), (f, s)| match s {
            FileState::Done | FileState::Unverified => (kept + f.size, need),
            FileState::Partial(n) => (kept + n, need + (f.size - n)),
            FileState::Missing | FileState::Mismatch => (kept, need + f.size),
        })
}

/// Works out a file's state from what is on disk.
#[must_use]
pub fn file_state(m: &Manifest, f: &RemoteFile, final_path: &Path) -> FileState {
    // Regular files only: a link at either name is never read or resumed through.
    let len = |p: &Path| crate::localio::regular_len(p);
    match len(final_path) {
        Some(n) if n == f.size && m.is_verified(f) => FileState::Done,
        Some(n) if n == f.size => FileState::Unverified,
        _ => match len(&part_path(final_path)) {
            Some(n) if n > 0 && n <= f.size => FileState::Partial(n),
            _ => FileState::Missing,
        },
    }
}

/// Free bytes on the filesystem holding `path` (its nearest existing ancestor). `None` when it
/// cannot be told (the pull then goes ahead; a full disk is still caught while writing).
#[must_use]
pub fn free_space(path: &Path) -> Option<u64> {
    let mut p = path.to_path_buf();
    while !p.exists() {
        p = p.parent()?.to_path_buf();
    }
    let p = p.canonicalize().ok()?;
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks
        .list()
        .iter()
        .filter(|d| p.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(sysinfo::Disk::available_space)
}

/// What the destination holds before this run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dest {
    /// Absent, or an empty directory.
    New,
    /// A pull of this repo (its manifest).
    Ours(Manifest),
    /// Ours, but the manifest is damaged, empty, or was never renamed into place: nothing is
    /// known to be verified, so everything on disk is re-checked and `.part`s are resumed.
    Damaged(String),
    /// A non-empty directory rv-pull did not make: refused unless taken over.
    Foreign,
}

/// Advice for a folder rv-pull will not fill. Under `rv pull` (which picks the folder itself)
/// the way out is to clear the folder; standalone, another `--dest` works too.
#[must_use]
pub fn other_folder_advice(req: &Request, rerun: &crate::ui::Rerun) -> String {
    if rerun.under_rv {
        "remove or rename that folder, then run the same command again".to_owned()
    } else {
        format!(
            "remove it, or pull into another folder ({})",
            another_folder_command(req)
        )
    }
}

/// The stand-alone command that pulls what `req` pulls into another folder: the name as
/// typed, the typed `--revision`, and the catalog flags given, so an entry that only a
/// `--catalog-url` or `--catalog-file` catalog lists resolves again, with its pin. Escaped for
/// printing.
#[must_use]
pub fn another_folder_command(req: &Request) -> String {
    use crate::ui::shell_quote;
    let mut words = vec!["rv-pull".to_owned(), shell_quote(&req.res.name)];
    if let Some(r) = &req.revision {
        words.extend(["--revision".to_owned(), shell_quote(r)]);
    }
    words.extend(req.catalog_args.iter().map(|a| shell_quote(a)));
    words.push("--dest <folder>".to_owned());
    escape(&words.join(" "))
}

/// Files that mark a folder as rv-pull's even without a readable manifest.
fn has_our_marks(dest: &Path) -> bool {
    [
        manifest::FILE_NAME.to_owned(),
        format!("{}.tmp", manifest::FILE_NAME),
        LOCK_FILE.to_owned(),
    ]
    .iter()
    .any(|n| dest.join(n).exists())
}

/// Checks the destination: absent, an empty directory, one that is rv-pull's for this repo, or
/// a [`Dest::Foreign`] folder (the caller refuses it unless it is taken over). `advice` ends the
/// refusal of another repo's pull ([`other_folder_advice`]).
///
/// # Errors
/// [`Exit::Usage`] for a file or a pull of another repo.
pub fn check_dest(dest: &Path, repo: &str, advice: &str) -> Result<Dest, PullError> {
    let shown = escape(&dest.display().to_string());
    if !dest.exists() {
        return Ok(Dest::New);
    }
    if !dest.is_dir() {
        return Err(PullError::new(
            Exit::Usage,
            format!("{shown} exists and is not a directory; choose another folder"),
        ));
    }
    match Manifest::load(dest) {
        Ok(Some(m)) if m.repo.eq_ignore_ascii_case(repo) => Ok(Dest::Ours(m)),
        Ok(Some(m)) => Err(PullError::new(
            Exit::Usage,
            format!(
                "{shown} holds a pull of {}, not {repo}; {advice}",
                escape(&m.repo)
            ),
        )),
        Err(why) => Ok(Dest::Damaged(why)),
        Ok(None) if has_our_marks(dest) => {
            Ok(Dest::Damaged("its .rv-pull.json is missing".to_owned()))
        }
        Ok(None) => {
            let empty = std::fs::read_dir(dest).is_ok_and(|mut d| d.next().is_none());
            Ok(if empty { Dest::New } else { Dest::Foreign })
        }
    }
}

/// The revision to ask the Hub for: the pinned commit of an earlier run of the same request,
/// else the requested revision (`--revision`, else the catalog's pin), else `main`.
#[must_use]
pub fn revision_to_query(m: Option<&Manifest>, revision: Option<&str>) -> String {
    match (m, revision) {
        (Some(m), None) => m.sha.clone(),
        (Some(m), Some(r)) if r == m.requested_revision || r == m.sha => m.sha.clone(),
        (_, Some(r)) => r.to_owned(),
        (None, None) => "main".to_owned(),
    }
}

/// The note when a curated entry's pinned commit was overridden by a typed `--revision` and
/// `sha`, the commit this pull gets, is not the pinned one; `None` otherwise.
#[must_use]
pub fn override_note(req: &Request, sha: &str) -> Option<String> {
    let typed = req.revision.as_deref()?;
    let pin = req.res.revision.as_deref().filter(|p| *p != sha)?;
    Some(format!(
        "note: --revision {} is commit {}, not the commit {} the catalog pins for {}: this \
         download is not the curated one",
        escape(typed),
        short(sha),
        short(pin),
        escape(&req.res.name)
    ))
}

/// Where the revision asked of the Hub came from. A refusal is worded by it, so it never names
/// a `--revision` the user did not type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Asked {
    /// The `--revision` the user typed.
    Typed,
    /// The catalog entry's pinned commit (nothing typed).
    Pin,
    /// The commit the folder's earlier pull is at (a resume; it stands in for a typed `main`
    /// or branch, or for no revision at all).
    Folder,
    /// `main`: nothing typed, nothing pinned, no earlier pull.
    Main,
}

impl Asked {
    /// Classifies `rev`, the revision asked of the Hub (see [`revision_to_query`]).
    #[must_use]
    pub fn of(req: &Request, folder: Option<&Manifest>, rev: &str) -> Self {
        if req.revision.as_deref() == Some(rev) {
            Self::Typed
        } else if req.revision.is_none() && req.res.revision.as_deref() == Some(rev) {
            Self::Pin
        } else if folder.is_some_and(|m| m.sha == rev) {
            Self::Folder
        } else if req.revision.is_some() {
            Self::Typed
        } else {
            Self::Main
        }
    }
}

/// What a refusal of the Hub's answer needs to name the command that solves it.
#[derive(Clone, Copy)]
pub struct Context<'a> {
    /// The pull.
    pub req: &'a Request,
    /// The folder's earlier pull, if any.
    pub folder: Option<&'a Manifest>,
    /// The command the user is running.
    pub rerun: &'a crate::ui::Rerun,
    /// The Hub client (its endpoint: the Hub, or a mirror set by `HF_ENDPOINT`).
    pub hub: &'a Hub,
}

impl Context<'_> {
    /// Whether `HF_ENDPOINT` points somewhere other than the public Hub.
    fn mirror(&self) -> bool {
        !self.hub.is_public_hub()
    }

    /// The Hub's host (`huggingface.co`), or `the mirror at <host> (HF_ENDPOINT)`: the host
    /// only, so credentials in `HF_ENDPOINT` are never printed.
    fn server(&self) -> String {
        let host = escape(self.hub.host());
        if self.mirror() {
            format!("the mirror at {host} (HF_ENDPOINT)")
        } else {
            host
        }
    }

    /// `<endpoint>/<repo>` for "check it there" advice (without credentials).
    fn repo_url(&self) -> String {
        format!(
            "{}/{}",
            escape(&self.hub.shown_endpoint()),
            self.req.res.repo
        )
    }

    /// Whether the folder holds a pull at commit `rev`.
    fn folder_at(&self, rev: &str) -> bool {
        self.folder.is_some_and(|m| m.sha == rev)
    }

    /// The way to the repo's current main instead of a curated commit that cannot be had. Any
    /// earlier pull in the folder must go first: `--revision main` would continue that pull's
    /// own commit (started from `main`) or be refused as another commit. A folder at another
    /// commit than `rev` can instead be kept, left in place, with the revision it was started
    /// with (which may be `main` too: the folder makes the difference).
    fn main_instead(&self, rev: &str) -> String {
        let cmd = escape(&self.rerun.command);
        let what = "to download the repo's current main instead (not the curated commit)";
        let Some(m) = self.folder else {
            return format!("run `{cmd} --revision main` {what}");
        };
        let shown = escape(&self.req.dest.display().to_string());
        if self.folder_at(rev) {
            format!(
                "remove or rename {shown} (it holds this pull at that commit), then run `{cmd} \
                 --revision main` {what}"
            )
        } else {
            let held = escape(short(&m.sha));
            format!(
                "remove or rename {shown} (it holds this pull at commit {held}), then run `{cmd} \
                 --revision main` {what}; or leave the folder in place and run `{cmd} --revision \
                 {}` to keep it at commit {held}",
                escape(&crate::ui::shell_quote(&m.requested_revision))
            )
        }
    }

    /// The fix when a file of the commit asked for is gone from the server, by where that
    /// commit came from. The folder (whose manifest names that commit) always goes first.
    fn file_gone_fix(&self, asked: Asked) -> String {
        let shown = escape(&self.req.dest.display().to_string());
        let cmd = escape(&self.rerun.command);
        match asked {
            Asked::Pin => {
                let main = format!(
                    "remove or rename {shown}, then run `{cmd} --revision main` to download the \
                     repo's current main instead (not the curated commit)"
                );
                if self.mirror() {
                    format!("{UNSET_MIRROR}, or {main}")
                } else {
                    format!("{main}, or {}", self.new_pin())
                }
            }
            // A full sha always names the same commit; a branch or tag may have moved on.
            Asked::Typed
                if self
                    .req
                    .revision
                    .as_deref()
                    .is_some_and(crate::catalog::valid_commit) =>
            {
                self.typed_sha_gone_fix(&shown)
            }
            Asked::Typed => format!(
                "remove or rename {shown}, then run `{cmd}` to get that revision's current files, \
                 or pull another --revision"
            ),
            Asked::Main | Asked::Folder => format!(
                "remove or rename {shown}, then run `{cmd}` to get the repo's current files"
            ),
        }
    }

    /// The fix when a file of a typed full commit sha is gone: that commit can never be had
    /// whole, so another revision is needed. The command is the user's own with `main` in
    /// place of the sha (a second `--revision` would be a usage error), when the sha appears in
    /// it exactly once; otherwise the sentence says what to change.
    fn typed_sha_gone_fix(&self, shown: &str) -> String {
        let sha = self.req.revision.as_deref().unwrap_or_default();
        let raw = &self.rerun.command;
        if !sha.is_empty() && raw.matches(sha).count() == 1 {
            format!(
                "remove or rename {shown}, then run `{}` to download the repo's current main \
                 instead (not that commit)",
                escape(&raw.replace(sha, "main"))
            )
        } else {
            format!(
                "remove or rename {shown}, then run `{}` with another --revision in place of \
                 {sha} (e.g. --revision main, the repo's current main, not that commit)",
                escape(raw)
            )
        }
    }

    /// Where a newer pin comes from.
    fn new_pin(&self) -> &'static str {
        if self.req.builtin_entry() {
            "update rv-pull to a version with a newer pin"
        } else {
            "update the pin in the catalog"
        }
    }

    /// The fix when the catalog's pin cannot be had: from a mirror, the Hub itself; else the
    /// repo's main (not curated) or a newer pin.
    fn pin_fix(&self, rev: &str) -> String {
        if self.mirror() {
            format!("{UNSET_MIRROR}, or {}", self.main_instead(rev))
        } else {
            format!("{}, or {}", self.main_instead(rev), self.new_pin())
        }
    }

    /// The fix when the folder's own commit cannot be had: from a mirror, the Hub itself;
    /// else start over with the same command.
    fn folder_fix(&self) -> String {
        let cmd = escape(&self.rerun.command);
        let over = format!("remove or rename the folder, then run `{cmd}` to start over");
        if self.mirror() {
            format!("{UNSET_MIRROR} and run `{cmd}` to continue it, or {over}")
        } else {
            over
        }
    }
}

/// The refusal when the file-list API answers HTTP 404 for `rev`, worded by where `rev` came
/// from: a typed `--revision`, the catalog's pin, the folder's commit, or `main`. `revision`:
/// the server said the revision is what is missing (`RevisionNotFound`); otherwise the repo
/// itself may be (a mirror answers 404 for that), and no other revision is suggested. The
/// server's words (`detail`) are repeated only for a typed revision or `main`: for a pin or the
/// folder's commit they would echo a 40-hex the user never typed, and the sentence already
/// says what is missing.
#[must_use]
pub fn missing_revision(ctx: &Context<'_>, rev: &str, revision: bool, detail: &str) -> PullError {
    let req = ctx.req;
    let repo = &req.res.repo;
    let at = ctx.repo_url();
    let server = ctx.server();
    // On the Hub, a commit that was there goes only with a rewritten history; a mirror may
    // simply not have it.
    let why = if ctx.mirror() {
        ""
    } else {
        " (the repo's history may have been rewritten)"
    };
    let asked = Asked::of(req, ctx.folder, rev);
    let msg = match asked {
        Asked::Typed => format!(
            "{repo} at revision '{}': {detail}; check the repo and the --revision at {at}",
            clean(rev)
        ),
        Asked::Main => format!("{repo} at revision 'main': {detail}; check the repo at {at}"),
        Asked::Pin | Asked::Folder if !revision => {
            let fix = match (ctx.mirror(), asked) {
                (true, _) => format!("{UNSET_MIRROR_REPO}, or check {at}"),
                (false, Asked::Pin) => format!("check {at}, or {}", ctx.new_pin()),
                (false, _) => format!("check {at}"),
            };
            format!(
                "{repo} (the repo {}) is not on {server}, which answered HTTP 404 for its file \
                 list — {fix}",
                if asked == Asked::Pin {
                    format!("the catalog names for {}", escape(&req.res.name))
                } else {
                    format!(
                        "{} holds a pull of",
                        escape(&req.dest.display().to_string())
                    )
                }
            )
        }
        Asked::Pin => format!(
            "{repo}: the catalog's curated commit {} for {} is not on {server}{why} — {}",
            short(rev),
            escape(&req.res.name),
            ctx.pin_fix(rev)
        ),
        Asked::Folder => format!(
            "{} holds a pull of {repo} at commit {}, which is not on {server}{why}, so it \
             cannot be continued there — {}",
            escape(&req.dest.display().to_string()),
            short(rev),
            ctx.folder_fix()
        ),
    };
    PullError::new(Exit::NotFound, msg)
}

/// The refusal when a file of the commit being pulled is gone from the server (HTTP 404 on
/// the file itself, the server's words in `detail`), worded by where that commit came from
/// (`asked`, see [`Asked::of`]): rerunning the same command asks for the same commit again.
#[must_use]
pub fn vanished_file(
    ctx: &Context<'_>,
    asked: Asked,
    file: &str,
    sha: &str,
    detail: &str,
) -> PullError {
    let req = ctx.req;
    let server = ctx.server();
    let what = match asked {
        Asked::Pin => format!(
            "{file} is listed in the catalog's curated commit {} for {}, but {server} no longer \
             serves it (HTTP 404{detail}), so that commit cannot be downloaded whole",
            short(sha),
            escape(&req.res.name)
        ),
        _ => format!(
            "{file} is listed in commit {} of {}, but {server} no longer serves it (HTTP \
             404{detail}), so that commit cannot be downloaded whole",
            escape(short(sha)),
            req.res.repo
        ),
    };
    PullError::new(
        Exit::NotFound,
        format!("{what} — {}", ctx.file_gone_fix(asked)),
    )
}

/// The way out when a mirror set by `HF_ENDPOINT` does not serve a commit (platform-neutral:
/// `unset` is a POSIX shell word, Windows clears it otherwise).
const UNSET_MIRROR: &str =
    "clear the HF_ENDPOINT setting (or point it at a mirror that serves that commit)";

/// The same way out when the mirror does not have the repo at all (its file list is a 404 that
/// does not say the revision is missing): the sentence names no commit.
const UNSET_MIRROR_REPO: &str =
    "clear the HF_ENDPOINT setting (or point it at a mirror that has the repo)";

/// Refuses a Hub answer for a full commit sha (a catalog pin, a typed sha, a folder's pinned
/// commit) that names another commit: that is not the commit asked for, whatever the files say.
/// The message names the fix by where `rev` came from, and names a mirror set by
/// `HF_ENDPOINT` (the usual cause).
///
/// # Errors
/// [`Exit::NotFound`]: the commit asked for cannot be had from this endpoint (rerunning does
/// not help, so it is not one of the resumable codes).
pub fn check_answered_commit(ctx: &Context<'_>, rev: &str, sha: &str) -> Result<(), PullError> {
    if rev == sha || !crate::catalog::valid_commit(rev) {
        return Ok(());
    }
    let req = ctx.req;
    let repo = &req.res.repo;
    let server = ctx.server();
    let answered = clean(sha);
    let msg = match Asked::of(req, ctx.folder, rev) {
        Asked::Pin => format!(
            "{repo}: the catalog's curated commit {} for {} was asked for, but {server} answered \
             with commit {}, so it does not serve that commit; refusing to download any other — \
             {}",
            short(rev),
            escape(&req.res.name),
            short(&answered),
            ctx.pin_fix(rev)
        ),
        Asked::Folder => format!(
            "{repo}: {} holds this pull at commit {}, but {server} answered with commit {}; \
             refusing to mix commits — {}",
            escape(&req.dest.display().to_string()),
            short(rev),
            short(&answered),
            ctx.folder_fix()
        ),
        Asked::Typed | Asked::Main => {
            let fix = if ctx.mirror() {
                format!("check that sha, or {UNSET_MIRROR}")
            } else {
                "check that sha".to_owned()
            };
            format!(
                "{repo}: asked for commit {rev}, {server} answered with commit {answered}; \
                 refusing to download a commit other than the one named — {fix}"
            )
        }
    };
    Err(PullError::new(Exit::NotFound, msg))
}

/// Refuses to fill a folder pinned to one commit with files of another: the result would be a
/// mix that every per-file check passes. The message says how to continue the folder's own pull
/// (`--revision` with what the folder was started with) before how to start over, and words the
/// revision by where it came from: typed, or the catalog's pin.
///
/// # Errors
/// [`Exit::Usage`] naming both commits.
pub fn check_same_commit(
    m: &Manifest,
    sha: &str,
    req: &Request,
    dest: &Path,
    rerun: &crate::ui::Rerun,
) -> Result<(), PullError> {
    if m.sha == sha {
        return Ok(());
    }
    let under_rv = rerun.under_rv;
    let cmd = escape(&rerun.command);
    let shown = escape(&dest.display().to_string());
    let keep = format!(
        "--revision {}",
        escape(&crate::ui::shell_quote(&m.requested_revision))
    );
    let msg = if let (None, Some(pin)) = (req.revision.as_deref(), req.res.revision.as_deref()) {
        let started = if m.requested_revision != "main" && m.requested_revision != m.sha {
            format!(
                " (started with --revision {})",
                escape(&m.requested_revision)
            )
        } else {
            String::new()
        };
        // The same command without --revision gets the pin.
        let over = if under_rv {
            format!(
                "remove or rename the folder, then rerun `{cmd}` to start over at the pinned commit"
            )
        } else {
            // The catalog flags given are repeated: an id (or a repo) that only a --catalog-url
            // or --catalog-file catalog lists resolves, and gets its pin, only with them.
            format!(
                "remove the folder, then rerun `{cmd}` to start over at the pinned commit, or pull \
                 that into another folder ({})",
                another_folder_command(req)
            )
        };
        format!(
            "{shown} holds {} at commit {}{started}, but the catalog pins commit {} for {}; \
             mixing them would corrupt the model — rerun `{cmd} {keep}` to continue it, or {over}",
            m.repo,
            short(&m.sha),
            short(pin),
            escape(&req.res.name),
        )
    } else {
        let typed = req.revision.as_deref().unwrap_or("main");
        // The same command (with its --revision) gets that commit.
        let over = if under_rv {
            format!("remove or rename the folder, then rerun `{cmd}` to start over")
        } else {
            format!(
                "remove the folder, then rerun `{cmd}` to start over, or pull into another folder \
                 ({})",
                another_folder_command(req)
            )
        };
        format!(
            "{shown} holds {} at commit {}, but revision '{}' is commit {}; mixing them would \
             corrupt the model — to continue this folder's pull, use {keep} instead; to get \
             commit {}, {over}",
            m.repo,
            short(&m.sha),
            escape(typed),
            short(sha),
            short(sha)
        )
    };
    Err(PullError::new(Exit::Usage, msg))
}

/// The lock file inside the destination (left in place; it is only ever locked, never trusted
/// for content).
pub const LOCK_FILE: &str = ".rv-pull.lock";

/// The run's hold on the destination.
#[derive(Debug)]
pub enum Lock {
    /// The exclusive lock, released when this is dropped.
    Held(std::fs::File),
    /// The filesystem has no file locks (some NFS/FUSE mounts): the pull goes on unprotected.
    Unsupported,
}

/// Whether a `try_lock` error means "this filesystem cannot lock" rather than a real failure:
/// `Unsupported`, `ENOLCK` (NFS without a lock daemon), `EOPNOTSUPP`/`ENOTSUP`.
#[must_use]
pub fn lock_unsupported(e: &std::io::Error) -> bool {
    if e.kind() == std::io::ErrorKind::Unsupported {
        return true;
    }
    #[cfg(unix)]
    {
        matches!(e.raw_os_error(), Some(c) if c == libc::ENOLCK || c == libc::EOPNOTSUPP || c == libc::ENOTSUP)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Takes the exclusive lock on `dest` for this run, creating `dest` if needed.
///
/// # Errors
/// [`Exit::Usage`] when another rv-pull holds it; a write error when the folder or lock file
/// cannot be created, or locking fails for another reason.
pub fn lock_dest(dest: &Path) -> Result<Lock, PullError> {
    std::fs::create_dir_all(dest).map_err(|e| write_error(dest, &e))?;
    let path = dest.join(LOCK_FILE);
    crate::localio::clear_non_file(&path)?;
    let f = crate::localio::open_rw_nofollow(&path).map_err(|e| write_error(&path, &e))?;
    match f.try_lock() {
        Ok(()) => Ok(Lock::Held(f)),
        Err(std::fs::TryLockError::Error(e)) if lock_unsupported(&e) => Ok(Lock::Unsupported),
        Err(std::fs::TryLockError::WouldBlock) => Err(PullError::new(
            Exit::Usage,
            format!(
                "another rv-pull is filling {}; wait for it to finish (or stop it) and run this \
                 again",
                escape(&dest.display().to_string())
            ),
        )),
        Err(std::fs::TryLockError::Error(e)) => Err(write_error(&path, &e)),
    }
}

/// Files under this size share one summary line instead of one line each.
pub const SMALL_FILE: u64 = 1 << 20;

fn flush_small(ui: &mut Ui, small: &mut (usize, u64)) {
    if small.0 > 0 {
        let s = if small.0 == 1 { "" } else { "s" };
        ui.line(&format!(
            "  ok  {} small file{s}  {}  verified",
            small.0,
            bytes(small.1)
        ));
        *small = (0, 0);
    }
}

/// The first 7 characters (a sha from the network is not checked to be hex: never cut inside a
/// character).
fn short(sha: &str) -> &str {
    sha.char_indices().nth(7).map_or(sha, |(i, _)| &sha[..i])
}

/// How many files were verified by which check.
#[derive(Debug, Default)]
struct ByCheck {
    sha256: usize,
    sha1: usize,
    size: usize,
}

impl ByCheck {
    fn count(&mut self, f: &RemoteFile) {
        match Check::ok_label(f) {
            "sha256 ok" => self.sha256 += 1,
            "git sha1 ok" => self.sha1 += 1,
            _ => self.size += 1,
        }
    }

    fn text(&self) -> String {
        [
            (self.sha256, "by sha256"),
            (self.sha1, "by git sha1"),
            (self.size, "by size"),
        ]
        .iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, w)| format!("{n} {w}"))
        .collect::<Vec<_>>()
        .join(", ")
    }
}

/// Runs the pull. `totals` is kept current so the caller can report what is on disk after an
/// error.
///
/// # Errors
/// Any [`PullError`]; see [`Exit`].
#[allow(clippy::too_many_lines)]
pub fn run(
    hub: &Hub,
    req: &Request,
    ui: &mut Ui,
    totals: &mut Totals,
    ask: takeover::Ask<'_>,
) -> Result<(), PullError> {
    let t0 = Instant::now();
    // The command the user is running (under rv, the one rv passes): every refusal that names
    // a fix names it.
    let rerun = crate::ui::Rerun::from_env();
    let repo = &req.res.repo;
    let dest = &req.dest;
    let shown = escape(&dest.display().to_string());
    let mut foreign = false;
    let advice = other_folder_advice(req, &rerun);
    let old = match check_dest(dest, repo, &advice)? {
        Dest::New => None,
        Dest::Ours(m) => Some(m),
        Dest::Damaged(why) => {
            ui.line(&format!(
                "  note: {} ({why}); re-checking every file on disk",
                escape(&dest.join(manifest::FILE_NAME).display().to_string())
            ));
            None
        }
        // Decided once the listing is known (the question carries the counts).
        Dest::Foreign => {
            foreign = true;
            None
        }
    };

    // A finished pull of the same request: say so without touching the network.
    let wanted = req.wanted();
    if let Some(m) = old
        .as_ref()
        .filter(|m| m.complete && wanted.is_none_or(|r| r == m.requested_revision || r == m.sha))
    {
        let all_there = m.files.iter().all(|f| {
            local_path(dest, &f.path).is_some_and(|p| file_state(m, f, &p) == FileState::Done)
        });
        if all_there {
            if let Some(n) = override_note(req, &m.sha) {
                ui.line(&n);
            }
            totals.files = m.files.len();
            totals.total = m.files.iter().map(|f| f.size).sum();
            totals.kept = totals.total;
            ui.line(&format!(
                "{repo} @ {} is already complete in {shown} ({} files, {}) — nothing to do",
                short(&m.sha),
                totals.files,
                bytes(totals.total)
            ));
            return Ok(());
        }
    }

    let rev = revision_to_query(old.as_ref(), wanted);
    let ctx = Context {
        req,
        folder: old.as_ref(),
        rerun: &rerun,
        hub,
    };
    let info = match hub.repo_info(repo, &rev) {
        Ok(info) => info,
        Err(InfoError::Failed(e)) => return Err(e),
        Err(InfoError::Missing { revision, detail }) => {
            return Err(missing_revision(&ctx, &rev, revision, &detail));
        }
    };
    check_answered_commit(&ctx, &rev, &info.sha)?;
    if let Some(g) = &info.gated {
        return Err(PullError::new(
            Exit::NotFound,
            format!(
                "{repo} is gated on Hugging Face ({}: you must accept its terms there); rv-pull \
                 does not use tokens, so it cannot download it",
                clean(g)
            ),
        ));
    }
    if let Some(m) = &old {
        check_same_commit(m, &info.sha, req, dest, &rerun)?;
    }
    if let Some(n) = override_note(req, &info.sha) {
        ui.line(&n);
    }
    let mut paths = Vec::with_capacity(info.files.len());
    for f in &info.files {
        let p = local_path(dest, &f.path).ok_or_else(|| {
            PullError::new(
                Exit::Usage,
                format!(
                    "{repo} holds a file name rv-pull will not write ('{}'); refusing",
                    clean(&f.path)
                ),
            )
        })?;
        paths.push(p);
    }

    // Nothing is ever written through a link inside the model folder (fresh, damaged or taken
    // over alike); `fetch` checks again right before it creates or renames anything.
    for p in &paths {
        check_no_link(dest, p)?;
    }
    let survey = if foreign {
        takeover::decide(req, &advice, &info.files, &paths, ask, ui)?
    } else {
        takeover::Survey::default()
    };

    // Where the commit being pulled came from, for a file that turns out gone mid-pull.
    let asked = Asked::of(req, old.as_ref(), &rev);
    let requested = wanted
        .map(str::to_owned)
        .or_else(|| old.as_ref().map(|m| m.requested_revision.clone()))
        .unwrap_or_else(|| "main".to_owned());
    let mut m = match old {
        Some(m) => Manifest {
            files: info.files.clone(),
            ..m
        },
        None => Manifest {
            version: 1,
            repo: repo.clone(),
            requested_revision: requested,
            sha: info.sha.clone(),
            files: info.files.clone(),
            verified: survey.matched.clone(),
            complete: false,
        },
    };

    // Plan (read-only: nothing is created before the free-space check).
    let states: Vec<FileState> = info
        .files
        .iter()
        .zip(&paths)
        .map(|(f, p)| match file_state(&m, f, p) {
            // The takeover survey already found this copy different: no second hash.
            FileState::Unverified if survey.replace.contains(&f.path) => FileState::Mismatch,
            s => s,
        })
        .collect();
    totals.files = info.files.len();
    totals.total = info.files.iter().map(|f| f.size).sum();
    let (kept, need) = plan(&info.files, &states);
    totals.kept = kept;
    if let Some(free) = free_space(dest).filter(|f| need.saturating_add(DISK_MARGIN) > *f) {
        return Err(PullError::new(
            Exit::Disk,
            format!(
                "not enough disk space: this pull needs {} more but only {} is free there; free \
                 some space or choose another models_dir",
                bytes(need + DISK_MARGIN),
                bytes(free)
            ),
        ));
    }
    let lock = lock_dest(dest)?;
    if matches!(lock, Lock::Unsupported) {
        ui.line(
            "  note: this filesystem has no file locks; this pull is not protected against a \
             second rv-pull into the same folder",
        );
    }
    m.complete = false;
    m.save(dest)
        .map_err(|e| write_error(&dest.join(manifest::FILE_NAME), &e))?;

    let lfs = info.files.iter().filter(|f| f.sha256.is_some()).count();
    ui.line(&format!(
        "pulling {repo} @ {} into {shown}",
        short(&info.sha)
    ));
    ui.line(&format!(
        "  {} files, {} ({lfs} checked by sha256, the rest by git sha1 or size)",
        totals.files,
        bytes(totals.total)
    ));
    let done = states.iter().filter(|s| **s == FileState::Done).count();
    let partial = info.files.iter().zip(&states).find_map(|(f, s)| match s {
        FileState::Partial(n) => Some((f, *n)),
        _ => None,
    });
    if done > 0 || partial.is_some() {
        let mut s = format!(
            "  resuming: {done} of {} files already complete",
            totals.files
        );
        match partial {
            // Killed after the last byte, before the rename: only the check is left.
            Some((f, n)) if n == f.size => {
                let _ = write!(s, "; {} is fully downloaded, verifying", clean(&f.path));
            }
            Some((f, n)) => {
                let _ = write!(
                    s,
                    "; {} continues at {} of {}",
                    clean(&f.path),
                    bytes(n),
                    bytes(f.size)
                );
            }
            None => {}
        }
        ui.line(&s);
    }

    let mut by = ByCheck::default();
    // Smallest first: the config and tokenizer files land in seconds, and they share one line.
    let mut order: Vec<usize> = (0..info.files.len()).collect();
    order.sort_by_key(|&i| info.files[i].size);
    let mut small = (0usize, 0u64);
    for i in order {
        let (f, p, state) = (&info.files[i], &paths[i], &states[i]);
        if f.size >= SMALL_FILE {
            flush_small(ui, &mut small);
        }
        let label = clean(&f.path);
        let check = Check::ok_label(f);
        match state {
            FileState::Done => {
                by.count(f);
                continue;
            }
            FileState::Unverified => {
                let mut c = Check::for_file(f);
                if c.needs_bytes() {
                    hash_prefix(p, None, &mut c)?;
                }
                if c.finish(f).is_ok() {
                    m.mark_verified(&f.path);
                    m.save(dest).map_err(|e| write_error(dest, &e))?;
                    by.count(f);
                    ui.line(&format!(
                        "  ok  {label}  {}  already there, {check}",
                        bytes(f.size)
                    ));
                    continue;
                }
                // Kept until the verified download is renamed over it.
                ui.line(&format!(
                    "  {label}: the copy on disk does not match; downloading it again"
                ));
                totals.kept -= f.size;
            }
            FileState::Mismatch => ui.line(&format!(
                "  {label}: the copy on disk does not match; downloading it again"
            )),
            FileState::Partial(_) | FileState::Missing => {}
        }
        // What the plan counted as on disk for this file (an oversized .part counted 0).
        let before = match state {
            FileState::Partial(n) => *n,
            _ => 0,
        };
        let url = hub.file_url(repo, &info.sha, &f.path);
        let r = fetch::fetch(hub, &url, f, dest, p, &label, ui)
            .inspect_err(|_| {
                let now = std::fs::metadata(part_path(p)).map_or(0, |x| x.len());
                totals.kept = totals.kept.saturating_sub(before) + now.min(f.size);
            })
            .map_err(|e| match &e.file_gone {
                Some(detail) => {
                    let ctx = Context {
                        req,
                        folder: None,
                        rerun: &rerun,
                        hub,
                    };
                    vanished_file(&ctx, asked, &label, &info.sha, detail)
                }
                None => e,
            })?;
        totals.kept = totals.kept.saturating_sub(before) + f.size;
        m.mark_verified(&f.path);
        m.save(dest).map_err(|e| write_error(dest, &e))?;
        by.count(f);
        if f.size < SMALL_FILE && r.notes.is_empty() && r.resumed_from == 0 {
            small.0 += 1;
            small.1 += f.size;
            continue;
        }
        let resumed = if r.resumed_from > 0 && r.resumed_from == f.size && r.notes.is_empty() {
            " (was fully downloaded)".to_owned()
        } else if r.resumed_from > 0 && r.notes.is_empty() {
            format!(", resumed at {}", bytes(r.resumed_from))
        } else {
            String::new()
        };
        ui.line(&format!(
            "  ok  {label}  {}  {check}{resumed}",
            bytes(f.size)
        ));
        for n in &r.notes {
            ui.line(&format!("      note: {n}"));
        }
    }
    flush_small(ui, &mut small);
    m.complete = true;
    m.save(dest).map_err(|e| write_error(dest, &e))?;
    ui.line(&format!(
        "done: {} files, {} in {shown}, all verified ({}), {}",
        totals.files,
        bytes(totals.total),
        by.text(),
        duration(t0.elapsed())
    ));
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

    fn manifest(files: Vec<RemoteFile>) -> Manifest {
        Manifest {
            version: 1,
            repo: "o/r".into(),
            requested_revision: "main".into(),
            sha: "c0ffee".into(),
            files,
            verified: vec![],
            complete: false,
        }
    }

    #[test]
    fn an_overridden_catalog_pin_is_noted_only_when_the_commit_differs() {
        let pin = "f864c6106efb6c7f7b4ef274a78a98e37210dddd";
        let other = "0123456789abcdef0123456789abcdef01234567";
        let cat = crate::catalog::Catalog::parse(&format!(
            r#"{{"version":1,"models":[{{"id":"q","repo":"o/r","revision":"{pin}","kind":"t",
            "size_gb":1,"licence":"mit"}}]}}"#
        ))
        .expect("catalog");
        let req = |name: &str, revision: Option<&str>| Request {
            res: cat.resolve(name).expect("resolve"),
            dest: PathBuf::from("/m/r"),
            revision: revision.map(str::to_owned),
            force: false,
            catalog_args: vec![],
            from_catalog_url: false,
        };
        // The pin itself, or --revision main while main is the pin: the curated commit.
        assert_eq!(override_note(&req("q", Some(pin)), pin), None);
        assert_eq!(override_note(&req("q", Some("main")), pin), None);
        let n = override_note(&req("q", Some("main")), other).expect("noted");
        assert_eq!(
            n,
            "note: --revision main is commit 0123456, not the commit f864c61 the catalog pins \
             for q: this download is not the curated one"
        );
        // Not curated (no pin): nothing to note.
        assert_eq!(override_note(&req("x/y", Some("v2")), other), None);
        // Nothing typed: never a "--revision" note (a pin answered with another commit is
        // refused by check_answered_commit instead).
        assert_eq!(override_note(&req("q", None), other), None);
        assert_eq!(req("q", None).wanted(), Some(pin));
        assert_eq!(req("q", Some("v2")).wanted(), Some("v2"));
        assert_eq!(req("x/y", None).wanted(), None);
    }

    const PIN: &str = "f864c6106efb6c7f7b4ef274a78a98e37210dddd";
    const OTHER: &str = "0123456789abcdef0123456789abcdef01234567";

    /// `q` -> `o/r`, pinned to [`PIN`], into `/m/r`, with `revision` typed (or not).
    fn pinned(revision: Option<&str>) -> Request {
        let cat = crate::catalog::Catalog::parse(&format!(
            r#"{{"version":1,"models":[{{"id":"q","repo":"o/r","revision":"{PIN}","kind":"t",
            "size_gb":1,"licence":"mit"}}]}}"#
        ))
        .unwrap();
        Request {
            res: cat.resolve("q").unwrap(),
            dest: PathBuf::from("/m/r"),
            revision: revision.map(str::to_owned),
            force: false,
            catalog_args: vec![],
            from_catalog_url: false,
        }
    }

    fn unpinned(revision: Option<&str>) -> Request {
        let mut r = pinned(revision);
        r.res.revision = None;
        r
    }

    fn rerun(command: &str, under_rv: bool) -> crate::ui::Rerun {
        crate::ui::Rerun {
            command: command.into(),
            under_rv,
        }
    }

    fn hub(endpoint: &str) -> Hub {
        Hub::new(
            endpoint,
            crate::hf::Tuning {
                stall: std::time::Duration::from_secs(1),
                retries: 0,
                backoff: std::time::Duration::ZERO,
                poll: std::time::Duration::from_millis(10),
            },
        )
    }

    fn ctx<'a>(
        req: &'a Request,
        folder: Option<&'a Manifest>,
        rerun: &'a crate::ui::Rerun,
        hub: &'a Hub,
    ) -> Context<'a> {
        Context {
            req,
            folder,
            rerun,
            hub,
        }
    }

    fn at(sha: &str) -> Manifest {
        Manifest {
            sha: sha.into(),
            ..manifest(vec![])
        }
    }

    #[test]
    fn the_source_of_the_revision_asked_is_what_went_into_the_query() {
        let m = at("c0ffee");
        assert_eq!(Asked::of(&pinned(None), None, PIN), Asked::Pin);
        assert_eq!(Asked::of(&pinned(None), Some(&at(PIN)), PIN), Asked::Pin);
        assert_eq!(Asked::of(&pinned(Some("v2")), None, "v2"), Asked::Typed);
        assert_eq!(Asked::of(&unpinned(None), None, "main"), Asked::Main);
        // A resume asks for the folder's commit, whatever was typed (`main`, a branch) or not.
        assert_eq!(
            Asked::of(&unpinned(None), Some(&m), "c0ffee"),
            Asked::Folder
        );
        assert_eq!(
            Asked::of(&pinned(Some("main")), Some(&m), "c0ffee"),
            Asked::Folder
        );
        assert_eq!(
            Asked::of(&pinned(Some("c0ffee")), Some(&m), "c0ffee"),
            Asked::Typed
        );
    }

    #[test]
    fn a_pinned_commit_missing_on_the_hub_names_the_command_that_gets_main() {
        let hf = hub("https://huggingface.co");
        let alone = rerun("rv-pull q --dest /m/r", false);
        let rv = rerun("rv pull q", true);
        let ctx = |req, folder, rerun| ctx(req, folder, rerun, &hf);
        let req = pinned(None);
        // The real Hub's words echo the full sha; they are not repeated for a pin.
        let said = format!("Invalid rev id: {PIN}");
        let e = missing_revision(&ctx(&req, None, &alone), PIN, true, &said);
        assert_eq!(e.exit, Exit::NotFound);
        assert!(!e.rerun, "rerunning the same command does not help");
        assert_eq!(
            e.msg,
            "o/r: the catalog's curated commit f864c61 for q is not on huggingface.co (the repo's \
             history may have been rewritten) — run `rv-pull q --dest /m/r --revision main` to \
             download the repo's current main instead (not the curated commit), or update rv-pull \
             to a version with a newer pin"
        );
        assert!(!e.msg.contains(PIN), "no 40-hex the user never typed");
        // Under rv, from a user catalog: the rv command, and the catalog's pin to update.
        let mut user = pinned(None);
        user.res.user = true;
        let e = missing_revision(&ctx(&user, None, &rv), PIN, true, &said);
        assert!(
            e.msg.ends_with(
                "— run `rv pull q --revision main` to download the repo's current main instead \
                 (not the curated commit), or update the pin in the catalog"
            ),
            "{}",
            e.msg
        );
        let mut url = pinned(None);
        url.from_catalog_url = true;
        assert!(!url.builtin_entry());
    }

    #[test]
    fn a_404_that_is_not_a_missing_revision_names_the_repo_not_another_revision() {
        let hf = hub("https://huggingface.co");
        let alone = rerun("rv-pull q --dest /m/r", false);
        let req = pinned(None);
        // A 404 that does not say the revision is missing (a mirror's missing repo): no
        // "history rewritten", no --revision main.
        let e = missing_revision(&ctx(&req, None, &alone, &hf), PIN, false, "not found");
        assert_eq!(
            e.msg,
            "o/r (the repo the catalog names for q) is not on huggingface.co, which answered HTTP \
             404 for its file list — check https://huggingface.co/o/r, or update rv-pull to a \
             version with a newer pin"
        );
        let mirror = hub("https://me:s3cret@mirror.local:8080/");
        let e = missing_revision(&ctx(&req, None, &alone, &mirror), PIN, false, "not found");
        assert_eq!(
            e.msg,
            "o/r (the repo the catalog names for q) is not on the mirror at mirror.local:8080 \
             (HF_ENDPOINT), which answered HTTP 404 for its file list — clear the HF_ENDPOINT \
             setting (or point it at a mirror that has the repo), or check \
             https://mirror.local:8080/o/r"
        );
        assert!(!e.msg.contains("s3cret"), "no credentials: {}", e.msg);
        let plain = unpinned(None);
        let m = at("c0ffee");
        let e = missing_revision(&ctx(&plain, Some(&m), &alone, &hf), "c0ffee", false, "x");
        assert_eq!(
            e.msg,
            "o/r (the repo /m/r holds a pull of) is not on huggingface.co, which answered HTTP 404 \
             for its file list — check https://huggingface.co/o/r"
        );
    }

    #[test]
    fn a_missing_revision_with_an_earlier_pull_in_the_folder_is_worded_by_its_source() {
        let hf = hub("https://huggingface.co");
        let alone = rerun("rv-pull q --dest /m/r", false);
        let rv = rerun("rv pull q", true);
        let ctx = |req, folder, rerun| ctx(req, folder, rerun, &hf);
        let req = pinned(None);
        let said = format!("Invalid rev id: {PIN}");
        // A folder holding this pull at that commit must go first (else --revision main is
        // refused as another commit).
        let m = at(PIN);
        let e = missing_revision(&ctx(&req, Some(&m), &alone), PIN, true, &said);
        assert!(
            e.msg.ends_with(
                "— remove or rename /m/r (it holds this pull at that commit), then run `rv-pull \
                 q --dest /m/r --revision main` to download the repo's current main instead (not \
                 the curated commit), or update rv-pull to a version with a newer pin"
            ),
            "{}",
            e.msg
        );
        // A folder at another commit (an older pin): it goes first too, or it is kept with the
        // revision it was started with.
        let mut old_pin = at("c0ffee");
        old_pin.requested_revision = "c0ffee".into();
        let e = missing_revision(&ctx(&req, Some(&old_pin), &rv), PIN, true, &said);
        assert!(
            e.msg.ends_with(
                "— remove or rename /m/r (it holds this pull at commit c0ffee), then run `rv pull \
                 q --revision main` to download the repo's current main instead (not the curated \
                 commit); or leave the folder in place and run `rv pull q --revision c0ffee` to \
                 keep it at commit c0ffee, or update rv-pull to a version with a newer pin"
            ),
            "{}",
            e.msg
        );
        // Typed: as before. Main: no --revision named. The folder's commit: start over.
        let typed = pinned(Some("v2"));
        let e = missing_revision(&ctx(&typed, None, &alone), "v2", true, "Invalid rev id: v2");
        assert_eq!(
            e.msg,
            "o/r at revision 'v2': Invalid rev id: v2; check the repo and the --revision at \
             https://huggingface.co/o/r"
        );
        let plain = unpinned(None);
        let e = missing_revision(&ctx(&plain, None, &alone), "main", false, "not found");
        assert_eq!(
            e.msg,
            "o/r at revision 'main': not found; check the repo at https://huggingface.co/o/r"
        );
        let m = at("c0ffee");
        let e = missing_revision(
            &ctx(&plain, Some(&m), &alone),
            "c0ffee",
            true,
            "Invalid rev id: c0ffee",
        );
        assert_eq!(
            e.msg,
            "/m/r holds a pull of o/r at commit c0ffee, which is not on huggingface.co (the \
             repo's history may have been rewritten), so it cannot be continued there — remove \
             or rename the folder, then run `rv-pull q --dest /m/r` to start over"
        );
    }

    #[test]
    fn a_file_gone_from_the_commit_names_a_fix_that_does_not_ask_for_it_again() {
        let hf = hub("https://huggingface.co");
        let alone = rerun("rv-pull q --dest /m/r", false);
        let req = pinned(None);
        let c = ctx(&req, None, &alone, &hf);
        let e = vanished_file(&c, Asked::Pin, "a.bin", PIN, ": Entry not found");
        assert_eq!(e.exit, Exit::NotFound);
        assert!(!e.rerun);
        assert_eq!(
            e.msg,
            "a.bin is listed in the catalog's curated commit f864c61 for q, but huggingface.co no \
             longer serves it (HTTP 404: Entry not found), so that commit cannot be downloaded \
             whole — remove or rename /m/r, then run `rv-pull q --dest /m/r --revision main` to \
             download the repo's current main instead (not the curated commit), or update rv-pull \
             to a version with a newer pin"
        );
        let typed = pinned(Some(PIN));
        // The sha the user typed is swapped for main in their own command (a second
        // --revision would be a usage error).
        for (cmd, under_rv) in [
            (format!("rv-pull q --dest /m/r --revision {PIN}"), false),
            (format!("rv pull q --revision={PIN}"), true),
        ] {
            let typed_rerun = rerun(&cmd, under_rv);
            let c = ctx(&typed, None, &typed_rerun, &hf);
            let e = vanished_file(&c, Asked::Typed, "a.bin", PIN, "");
            let want = cmd.replace(PIN, "main");
            assert!(
                e.msg.ends_with(&format!(
                    "so that commit cannot be downloaded whole — remove or rename /m/r, then run \
                     `{want}` to download the repo's current main instead (not that commit)"
                )),
                "{}",
                e.msg
            );
            assert_eq!(e.msg.matches(PIN).count(), 0, "{}", e.msg);
        }
        // The sha not (or more than once) in the command: what to change, in words.
        for cmd in [
            "rv-pull q --dest /m/r".to_owned(),
            format!("rv-pull {PIN} {PIN}"),
        ] {
            let odd = rerun(&cmd, false);
            let c = ctx(&typed, None, &odd, &hf);
            let e = vanished_file(&c, Asked::Typed, "a.bin", PIN, "");
            assert!(
                e.msg.ends_with(&format!(
                    "— remove or rename /m/r, then run `{cmd}` with another --revision in place \
                     of {PIN} (e.g. --revision main, the repo's current main, not that commit)"
                )),
                "{}",
                e.msg
            );
        }
        let branch = pinned(Some("v2"));
        let c = ctx(&branch, None, &alone, &hf);
        let e = vanished_file(&c, Asked::Typed, "a.bin", PIN, "");
        assert!(
            e.msg.ends_with(
                "— remove or rename /m/r, then run `rv-pull q --dest /m/r` to get that \
                 revision's current files, or pull another --revision"
            ),
            "{}",
            e.msg
        );
        let plain = unpinned(None);
        let c = ctx(&plain, None, &alone, &hf);
        let e = vanished_file(&c, Asked::Main, "a.bin", "c0ffee", "");
        assert_eq!(
            e.msg,
            "a.bin is listed in commit c0ffee of o/r, but huggingface.co no longer serves it \
             (HTTP 404), so that commit cannot be downloaded whole — remove or rename /m/r, then \
             run `rv-pull q --dest /m/r` to get the repo's current files"
        );
    }

    #[test]
    fn a_full_sha_answered_with_another_commit_is_refused_naming_the_fix() {
        let hf = hub("https://huggingface.co");
        let mirror = hub("http://mirror.local:8080/");
        let alone = rerun("rv-pull q --dest /m/r", false);
        let rv = rerun("rv pull q", true);
        let req = pinned(None);
        let c = ctx(&req, None, &alone, &hf);
        assert!(check_answered_commit(&c, PIN, PIN).is_ok());
        // Branches, tags and short shas resolve to whatever commit they name.
        assert!(check_answered_commit(&c, "main", OTHER).is_ok());
        assert!(check_answered_commit(&c, "f864c61", OTHER).is_ok());
        let e = check_answered_commit(&ctx(&req, None, &alone, &mirror), PIN, OTHER).unwrap_err();
        assert_eq!(e.exit, Exit::NotFound);
        assert!(!e.rerun, "rerunning does not help");
        assert_eq!(
            e.msg,
            "o/r: the catalog's curated commit f864c61 for q was asked for, but the mirror at \
             mirror.local:8080 (HF_ENDPOINT) answered with commit 0123456, so it does not serve \
             that commit; refusing to download any other — clear the HF_ENDPOINT setting (or \
             point it at a mirror that serves that commit), or run `rv-pull q --dest /m/r \
             --revision main` to download the repo's current main instead (not the curated \
             commit)"
        );
        let e = check_answered_commit(&ctx(&req, None, &rv, &hf), PIN, OTHER).unwrap_err();
        assert_eq!(
            e.msg,
            "o/r: the catalog's curated commit f864c61 for q was asked for, but \
             huggingface.co answered with commit 0123456, so it does not serve that commit; \
             refusing to download any other — run `rv pull q --revision main` to download the \
             repo's current main instead (not the curated commit), or update rv-pull to a \
             version with a newer pin"
        );
        // A typed full sha: check it (and the mirror).
        let typed = pinned(Some(PIN));
        let e = check_answered_commit(&ctx(&typed, None, &alone, &mirror), PIN, OTHER).unwrap_err();
        assert_eq!(
            e.msg,
            format!(
                "o/r: asked for commit {PIN}, the mirror at mirror.local:8080 (HF_ENDPOINT) \
                 answered with commit {OTHER}; refusing to download a commit other than the one \
                 named — check that sha, or clear the HF_ENDPOINT setting (or point it at a \
                 mirror that serves that commit)"
            )
        );
        let e = check_answered_commit(&ctx(&typed, None, &alone, &hf), PIN, OTHER).unwrap_err();
        assert!(
            e.msg.ends_with(
                "huggingface.co answered with \
                 commit 0123456789abcdef0123456789abcdef01234567; refusing to download a commit \
                 other than the one named — check that sha"
            ),
            "{}",
            e.msg
        );
        // The folder's own commit (a resume of an unpinned pull).
        let plain = unpinned(None);
        let m = at(PIN);
        let e =
            check_answered_commit(&ctx(&plain, Some(&m), &alone, &mirror), PIN, OTHER).unwrap_err();
        assert_eq!(
            e.msg,
            "o/r: /m/r holds this pull at commit f864c61, but the mirror at mirror.local:8080 \
             (HF_ENDPOINT) answered with commit 0123456; refusing to mix commits — clear the \
             HF_ENDPOINT setting (or point it at a mirror that serves that commit) and run \
             `rv-pull q --dest /m/r` to continue it, or remove or rename the folder, then run \
             `rv-pull q --dest /m/r` to start over"
        );
        assert!(!e.msg.contains("--revision"), "{}", e.msg);
    }

    #[test]
    fn the_pinned_commit_wins_unless_another_revision_is_asked_for() {
        let m = manifest(vec![]);
        assert_eq!(revision_to_query(None, None), "main");
        assert_eq!(revision_to_query(None, Some("v2")), "v2");
        assert_eq!(revision_to_query(Some(&m), None), "c0ffee");
        assert_eq!(revision_to_query(Some(&m), Some("main")), "c0ffee");
        assert_eq!(revision_to_query(Some(&m), Some("c0ffee")), "c0ffee");
        assert_eq!(revision_to_query(Some(&m), Some("v2")), "v2");
    }

    #[test]
    fn file_states_follow_the_disk_and_the_manifest() {
        let d = tempfile::tempdir().unwrap();
        let f = RemoteFile {
            blob_id: None,
            path: "a.bin".into(),
            size: 4,
            sha256: None,
        };
        let mut m = manifest(vec![f.clone()]);
        let p = d.path().join("a.bin");
        assert_eq!(file_state(&m, &f, &p), FileState::Missing);
        std::fs::write(part_path(&p), b"ab").unwrap();
        assert_eq!(file_state(&m, &f, &p), FileState::Partial(2));
        std::fs::write(part_path(&p), b"abcdef").unwrap();
        assert_eq!(
            file_state(&m, &f, &p),
            FileState::Missing,
            "an oversized .part is stale"
        );
        std::fs::write(&p, b"abcd").unwrap();
        assert_eq!(file_state(&m, &f, &p), FileState::Unverified);
        m.mark_verified("a.bin");
        assert_eq!(file_state(&m, &f, &p), FileState::Done);
        std::fs::write(&p, b"abc").unwrap();
        assert_ne!(
            file_state(&m, &f, &p),
            FileState::Done,
            "wrong size is never done"
        );
    }

    #[test]
    fn a_destination_not_made_by_rv_pull_is_left_alone() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path().join("model");
        assert_eq!(check_dest(&dest, "o/r", "ADVICE").unwrap(), Dest::New);
        std::fs::create_dir(&dest).unwrap();
        assert_eq!(
            check_dest(&dest, "o/r", "ADVICE").unwrap(),
            Dest::New,
            "empty is fine"
        );
        std::fs::write(dest.join("config.json"), b"{}").unwrap();
        assert_eq!(check_dest(&dest, "o/r", "ADVICE").unwrap(), Dest::Foreign);
        manifest(vec![]).save(&dest).unwrap();
        assert!(matches!(
            check_dest(&dest, "O/R", "ADVICE").unwrap(),
            Dest::Ours(_)
        ));
        let e = check_dest(&dest, "other/repo", "ADVICE").unwrap_err();
        assert!(e.msg.contains("holds a pull of o/r"), "{}", e.msg);
        assert!(e.msg.ends_with("; ADVICE"), "{}", e.msg);
        // A damaged or empty manifest still marks the folder as ours (nothing verified).
        std::fs::write(dest.join(manifest::FILE_NAME), b"").unwrap();
        assert!(matches!(
            check_dest(&dest, "o/r", "ADVICE").unwrap(),
            Dest::Damaged(_)
        ));
        std::fs::remove_file(dest.join(manifest::FILE_NAME)).unwrap();
        std::fs::write(dest.join(LOCK_FILE), b"").unwrap();
        assert!(matches!(
            check_dest(&dest, "o/r", "ADVICE").unwrap(),
            Dest::Damaged(_)
        ));
        let file = d.path().join("f");
        std::fs::write(&file, b"").unwrap();
        assert_eq!(
            check_dest(&file, "o/r", "ADVICE").unwrap_err().exit,
            Exit::Usage
        );
    }

    #[test]
    fn a_different_commit_into_a_pinned_folder_is_refused_naming_both() {
        let m = manifest(vec![]);
        let req = Request {
            res: crate::catalog::Catalog::builtin()
                .unwrap()
                .resolve("o/r")
                .unwrap(),
            dest: PathBuf::from("/m/r"),
            revision: Some("v2".into()),
            force: false,
            catalog_args: vec![],
            from_catalog_url: false,
        };
        let alone = crate::ui::Rerun {
            command: "rv-pull o/r --revision v2".into(),
            under_rv: false,
        };
        let p = Path::new("/m/r");
        assert!(check_same_commit(&m, "c0ffee", &req, p, &alone).is_ok());
        let e = check_same_commit(&m, "deadbeef99", &req, p, &alone).unwrap_err();
        assert_eq!(e.exit, Exit::Usage);
        assert_eq!(
            e.msg,
            "/m/r holds o/r at commit c0ffee, but revision 'v2' is commit deadbee; mixing them \
             would corrupt the model — to continue this folder's pull, use --revision main \
             instead; to get commit deadbee, remove the folder, then rerun `rv-pull o/r \
             --revision v2` to start over, or pull into another folder (rv-pull o/r --revision \
             v2 --dest <folder>)"
        );
        // A typed revision that needs quoting is quoted in the command it suggests.
        let spaced = Request {
            revision: Some("v 2".into()),
            ..req.clone()
        };
        let e = check_same_commit(&m, "deadbeef99", &spaced, p, &alone).unwrap_err();
        assert!(
            e.msg
                .contains("(rv-pull o/r --revision 'v 2' --dest <folder>)"),
            "{}",
            e.msg
        );
        // Under rv: no rv-pull command, only the folder advice.
        let rv = crate::ui::Rerun {
            command: "rv pull o/r --revision v2".into(),
            under_rv: true,
        };
        let e = check_same_commit(&m, "deadbeef99", &req, p, &rv).unwrap_err();
        assert!(
            e.msg.ends_with(
                "use --revision main instead; to get commit deadbee, remove or rename the \
                 folder, then rerun `rv pull o/r --revision v2` to start over"
            ),
            "{}",
            e.msg
        );
    }

    #[test]
    fn a_pin_refusal_names_the_pin_not_a_typed_revision_and_how_the_folder_was_started() {
        let pin = "f864c6106efb6c7f7b4ef274a78a98e37210dddd";
        let cat = crate::catalog::Catalog::parse(&format!(
            r#"{{"version":1,"models":[{{"id":"q","repo":"o/r","revision":"{pin}","kind":"t",
            "size_gb":1,"licence":"mit"}}]}}"#
        ))
        .unwrap();
        let req = Request {
            res: cat.resolve("q").unwrap(),
            dest: PathBuf::from("/m/r"),
            revision: None,
            force: false,
            catalog_args: vec![],
            from_catalog_url: false,
        };
        let mut m = manifest(vec![]);
        m.requested_revision = "v2 beta".into();
        let alone = crate::ui::Rerun {
            command: "rv-pull q --dest /m/r".into(),
            under_rv: false,
        };
        let e = check_same_commit(&m, pin, &req, Path::new("/m/r"), &alone).unwrap_err();
        assert_eq!(e.exit, Exit::Usage);
        assert_eq!(
            e.msg,
            "/m/r holds o/r at commit c0ffee (started with --revision v2 beta), but the catalog \
             pins commit f864c61 for q; mixing them would corrupt the model — rerun `rv-pull q \
             --dest /m/r --revision 'v2 beta'` to continue it, or remove the folder, then rerun \
             `rv-pull q --dest /m/r` to start over at the pinned commit, or pull that into another \
             folder (rv-pull q --dest <folder>)"
        );
        // The catalog flags given are repeated (quoted): the entry resolves, with its pin.
        let from_file = Request {
            catalog_args: vec!["--catalog-file".into(), "/c/my cat.json".into()],
            ..req.clone()
        };
        let e = check_same_commit(&m, pin, &from_file, Path::new("/m/r"), &alone).unwrap_err();
        assert!(
            e.msg
                .ends_with("(rv-pull q --catalog-file '/c/my cat.json' --dest <folder>)"),
            "{}",
            e.msg
        );
        let rv = crate::ui::Rerun {
            command: "rv pull q".into(),
            under_rv: true,
        };
        let e = check_same_commit(&m, pin, &req, Path::new("/m/r"), &rv).unwrap_err();
        assert!(
            e.msg.ends_with(
                "rerun `rv pull q --revision 'v2 beta'` to continue it, or remove or rename the \
                 folder, then rerun `rv pull q` to start over at the pinned commit"
            ),
            "{}",
            e.msg
        );
        assert!(
            !e.msg.contains(pin),
            "no 40-hex the user never typed: {}",
            e.msg
        );
    }

    #[test]
    fn a_second_lock_on_the_same_folder_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path().join("m");
        let held = lock_dest(&dest).unwrap();
        let e = lock_dest(&dest).unwrap_err();
        assert!(e.msg.contains("another rv-pull is filling"), "{}", e.msg);
        drop(held);
        assert!(lock_dest(&dest).is_ok());
    }

    #[test]
    fn filesystems_without_locks_are_told_apart_from_real_lock_errors() {
        use std::io::{Error, ErrorKind};
        assert!(lock_unsupported(&Error::from(ErrorKind::Unsupported)));
        #[cfg(unix)]
        {
            assert!(lock_unsupported(&Error::from_raw_os_error(libc::ENOLCK)));
            assert!(lock_unsupported(&Error::from_raw_os_error(
                libc::EOPNOTSUPP
            )));
            assert!(!lock_unsupported(&Error::from_raw_os_error(libc::EACCES)));
            assert!(!lock_unsupported(&Error::from_raw_os_error(libc::EIO)));
        }
        assert!(!lock_unsupported(&Error::from(ErrorKind::PermissionDenied)));
    }

    #[test]
    fn a_replaced_copy_counts_toward_the_space_needed() {
        let f = |p: &str, size| RemoteFile {
            blob_id: None,
            path: p.into(),
            size,
            sha256: None,
        };
        let files = [
            f("done", 10),
            f("unv", 20),
            f("part", 30),
            f("gone", 40),
            f("bad", 50),
        ];
        let states = [
            FileState::Done,
            FileState::Unverified,
            FileState::Partial(5),
            FileState::Missing,
            FileState::Mismatch,
        ];
        // kept: 10 + 20 + 5; need: 25 + 40 + 50 (the mismatched copy's full size).
        assert_eq!(plan(&files, &states), (35, 115));
        assert_eq!(plan(&files[4..], &[FileState::Unverified]), (50, 0));
    }

    #[test]
    fn free_space_is_known_for_an_existing_tree() {
        let d = tempfile::tempdir().unwrap();
        assert!(free_space(&d.path().join("not/yet/there")).is_some_and(|n| n > 0));
    }
}
