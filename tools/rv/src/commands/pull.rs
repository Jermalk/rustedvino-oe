//! `rv pull <name|org/repo>`: download a model into `models_dir` with the `rv-pull` helper,
//! then offer to register it (`rv add`). `rv` keeps no HTTPS stack of its own; the download,
//! resume and verification all live in `rv-pull` (see `tools/rv-pull/README.md`).

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use clap::Parser;
use serde_json::Value;

use crate::commands::external::{self, HELPER_MISSING};
use crate::commands::lifecycle::{self, AddArgs};
use crate::commands::pull_help::arg as H;
use crate::ctx::Ctx;

/// `rv-pull`'s exit codes (its README table is the contract; a test pins this copy to it).
pub const PULL_EXIT: [(u8, &str); 7] = [
    (0, "ok"),
    (2, "usage"),
    (3, "not-found"),
    (4, "network"),
    (5, "verify"),
    (6, "disk"),
    (7, "interrupted"),
];

/// Whether rerunning the same `rv pull` continues where an `rv-pull` exit `code` stopped.
#[must_use]
pub fn resumable(code: i32) -> bool {
    matches!(code, 4..=7)
}

/// Flags of `rv pull`. Their help text is in [`crate::commands::pull_help::arg`].
#[allow(clippy::struct_excessive_bools)] // one bool per flag
#[derive(clap::Args, Debug, Clone)]
pub struct PullArgs {
    /// NAME.
    #[arg(required_unless_present = "list", help = H::NAME.0, long_help = H::NAME.1)]
    pub name: Option<String>,
    /// `--list`.
    #[arg(
        long,
        conflicts_with_all = ["name", "revision", "yes", "no_add", "force"],
        help = H::LIST.0,
        long_help = H::LIST.1
    )]
    pub list: bool,
    /// `--revision`.
    #[arg(long, help = H::REVISION.0, long_help = H::REVISION.1)]
    pub revision: Option<String>,
    /// `--yes`.
    #[arg(short = 'y', long, help = H::YES.0, long_help = H::YES.1)]
    pub yes: bool,
    /// `--no-add`.
    #[arg(long, conflicts_with = "yes", help = H::NO_ADD.0, long_help = H::NO_ADD.1)]
    pub no_add: bool,
    /// `--force`.
    #[arg(long, help = H::FORCE.0, long_help = H::FORCE.1)]
    pub force: bool,
}

/// What `rv-pull --resolve` said. rv uses only `folder`; the other keys (`repo`, `curated`,
/// `revision`, ...) are the helper's and are ignored here, as is the `add_args` of an older
/// helper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    /// The folder under `models_dir`.
    pub folder: String,
}

/// Parses the `rv-pull --resolve` JSON line.
///
/// # Errors
/// Not JSON, or no usable `folder` (empty, a path, `.`/`..`, or starting with `-`, which
/// rv-pull never makes and `rv add` would read as a flag).
pub fn parse_resolve(stdout: &str) -> Result<Resolved, String> {
    let v: Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("rv-pull --resolve did not answer JSON ({e})"))?;
    let folder = v
        .get("folder")
        .and_then(Value::as_str)
        .filter(|f| {
            !f.is_empty()
                && *f != "."
                && *f != ".."
                && !f.starts_with('-')
                && !f.contains('/')
                && !f.contains('\\')
        })
        .ok_or("rv-pull --resolve gave no usable folder name")?
        .to_owned();
    Ok(Resolved { folder })
}

/// Quotes an argument for a copy-pasteable shell line.
#[must_use]
pub fn shell_quote(a: &str) -> String {
    if !a.is_empty()
        && a.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./=:@+,".contains(&b))
    {
        a.to_owned()
    } else {
        format!("'{}'", a.replace('\'', r"'\''"))
    }
}

/// The `rv add` line for a pulled folder.
#[must_use]
pub fn add_line(r: &Resolved) -> String {
    format!("rv add {}", shell_quote(&r.folder))
}

/// Parses `rv add [--yes] -- <folder>` with the real `rv add` flag definitions, so the step
/// after the download is exactly what `rv add <folder>` would do.
#[derive(Parser)]
#[command(name = "rv add", no_binary_name = true)]
struct AddLine {
    #[command(flatten)]
    args: AddArgs,
}

/// The `AddArgs` for the pulled folder.
///
/// # Errors
/// Only if `rv add` rejects the bare folder name, which [`parse_resolve`] already rules out.
pub fn add_args_for(r: &Resolved, yes: bool) -> Result<AddArgs, String> {
    let mut argv: Vec<&str> = Vec::new();
    if yes {
        argv.push("--yes");
    }
    argv.extend(["--", r.folder.as_str()]);
    AddLine::try_parse_from(argv)
        .map(|a| a.args)
        .map_err(|e| format!("rv add does not take the folder name '{}': {e}", r.folder))
}

/// The helper's pid while it runs (0 = none), for the signal forwarder.
#[cfg(unix)]
static CHILD: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// SIGINT: nothing (the terminal already sent it to the helper too, in the same process group).
/// SIGTERM / SIGHUP: pass it on to the helper, which stops cleanly; rv then waits for it.
#[cfg(unix)]
extern "C" fn on_signal(sig: libc::c_int) {
    let pid = CHILD.load(std::sync::atomic::Ordering::Relaxed);
    if sig != libc::SIGINT && pid > 0 {
        // SAFETY: `kill` is async-signal-safe (POSIX) and has no memory-safety preconditions.
        // `pid` is our child; between `wait` reaping it and `shield(None)` clearing CHILD there
        // is a window of a few instructions in which a signal would go to a reaped pid — only
        // harmful if the kernel reused that pid in between, which needs a full pid wrap-around
        // within that window.
        unsafe {
            libc::kill(pid, sig);
        }
    }
}

/// While the helper runs, `rv` must outlive the signals that stop the download, so the helper
/// can stop cleanly and the user still gets its exit code: Ctrl-C (sent to the whole foreground
/// group) is ignored here, SIGTERM and SIGHUP are forwarded to the helper. A handler, not
/// `SIG_IGN` (which a child would inherit across `exec`); installed after the spawn.
#[cfg(unix)]
fn shield(child: Option<u32>) {
    let pid = child.and_then(|p| i32::try_from(p).ok()).unwrap_or(0);
    CHILD.store(pid, std::sync::atomic::Ordering::Relaxed);
    let handler = if pid > 0 {
        on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t
    } else {
        libc::SIG_DFL
    };
    // SAFETY: `signal` only changes this process's disposition for these three signals. The
    // handler touches an atomic and calls `kill`, both async-signal-safe; it is reset to the
    // default as soon as the child has exited.
    unsafe {
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGHUP, handler);
    }
}

#[cfg(not(unix))]
fn shield(_child: Option<u32>) {}

/// What `rv pull` says when the helper is missing (one sentence; exit [`HELPER_MISSING`]).
pub const HELPER_MISSING_TEXT: &str =
    "`rv pull` needs the rv-pull beta helper next to rv or on PATH; it ships in the Linux bundle";

fn helper() -> Result<PathBuf, i32> {
    external::find_helper(
        "pull",
        external::exe_dir().as_deref(),
        std::env::var_os("PATH").as_deref(),
    )
    .ok_or_else(|| {
        eprintln!("error: {HELPER_MISSING_TEXT}");
        HELPER_MISSING
    })
}

/// The user's catalog file, read by rv-pull from next to the active config (same entry format
/// as rv-pull's built-in catalog). rv only looks whether it exists; rv-pull reads it.
pub const USER_CATALOG: &str = "rv-pull-catalog.json";

/// `--catalog-file <path>` when `rv-pull-catalog.json` sits next to `config_file`, else nothing.
#[must_use]
pub fn catalog_file_args(config_file: &Path) -> Vec<OsString> {
    let p = config_file
        .parent()
        .unwrap_or(Path::new(""))
        .join(USER_CATALOG);
    if p.is_file() {
        vec!["--catalog-file".into(), p.into_os_string()]
    } else {
        Vec::new()
    }
}

/// The command line the user typed, for the "rerun" hint.
fn typed_command() -> String {
    std::iter::once("rv".to_owned())
        .chain(
            std::env::args_os()
                .skip(1)
                .map(|a: OsString| shell_quote(&a.to_string_lossy())),
        )
        .collect::<Vec<_>>()
        .join(" ")
}

/// `rv pull --list`: the helper's catalog listing.
fn list(ctx: &Ctx) -> i32 {
    let helper = match helper() {
        Ok(h) => h,
        Err(code) => return code,
    };
    match Command::new(&helper)
        .arg("--list")
        .args(ctx.json.then_some("--json"))
        .args(catalog_file_args(&ctx.res.config_file))
        .status()
    {
        Ok(s) => external::status_code(s),
        Err(e) => {
            eprintln!(
                "{}",
                ctx.style
                    .red(&format!("error: could not start {}: {e}", helper.display()))
            );
            HELPER_MISSING
        }
    }
}

/// Runs `rv pull`.
#[must_use]
pub fn run(ctx: &Ctx, a: &PullArgs) -> i32 {
    let st = ctx.style;
    if a.list {
        return list(ctx);
    }
    let Some(name) = a.name.as_deref() else {
        eprintln!(
            "{}",
            st.red("error: name a model (see `rv pull --list`) or an org/repo")
        );
        return 2;
    };
    // The helper first: without it (a beta binary beside rv in the Linux bundle, or on PATH)
    // nothing else matters.
    let helper = match helper() {
        Ok(h) => h,
        Err(code) => return code,
    };
    let Some(models_dir) = ctx.res.models_dir.as_deref().filter(|d| !d.is_empty()) else {
        eprintln!(
            "{}",
            st.red(&format!(
                "error: models_dir is unknown (couldn't read it from {}) — fix the config, or run \
                 `rv-pull {} --dest <folder>` directly",
                ctx.res.config_file.display(),
                shell_quote(name)
            ))
        );
        return 2;
    };
    let catalog = catalog_file_args(&ctx.res.config_file);
    let out = match Command::new(&helper)
        .args(["--resolve", name])
        .args(&catalog)
        // Under rv, the helper's messages name rv commands (e.g. `rv pull --list`).
        .env("RV_PULL_RERUN", typed_command())
        .stderr(Stdio::inherit())
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            eprintln!(
                "{}",
                st.red(&format!("error: could not start {}: {e}", helper.display()))
            );
            return HELPER_MISSING;
        }
    };
    if !out.status.success() {
        return external::status_code(out.status);
    }
    // The `rv add` step is checked before the download: a folder name it cannot take is a bad
    // answer from the helper (exit 2), not a failure after gigabytes have arrived.
    let (resolved, add) = match parse_resolve(&String::from_utf8_lossy(&out.stdout))
        .and_then(|r| add_args_for(&r, a.yes).map(|add| (r, add)))
    {
        Ok(x) => x,
        Err(e) => {
            eprintln!("{}", st.red(&format!("error: {e}")));
            return 2;
        }
    };
    let dest = Path::new(models_dir).join(&resolved.folder);
    let mut cmd = Command::new(&helper);
    cmd.arg(name).arg("--dest").arg(&dest);
    if let Some(r) = &a.revision {
        cmd.args(["--revision", r]);
    }
    if a.force {
        cmd.arg("--force");
    }
    cmd.args(&catalog);
    // rv-pull prints the rerun line itself (it knows when rerunning helps), naming this command.
    cmd.env("RV_PULL_RERUN", typed_command());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            eprintln!(
                "{}",
                st.red(&format!("error: could not start {}: {e}", helper.display()))
            );
            return HELPER_MISSING;
        }
    };
    shield(Some(child.id()));
    let status = child.wait();
    shield(None);
    let code = match status {
        Ok(s) => external::status_code(s),
        Err(e) => {
            eprintln!("{}", st.red(&format!("error: waiting for rv-pull: {e}")));
            return 1;
        }
    };
    if code > 128 {
        // Killed by a signal (OOM killer, kill -9): it could say nothing, but the .part files
        // it left are resumable like any interruption.
        eprintln!("rv-pull was killed (signal {})", code - 128);
        eprintln!("rerun `{}` to continue where it stopped", typed_command());
    }
    if code != 0 {
        return code;
    }
    offer_add(ctx, a, &resolved, &add)
}

/// After a successful download: register + load it (asked, or `--yes`), or print the line.
fn offer_add(ctx: &Ctx, a: &PullArgs, r: &Resolved, add: &AddArgs) -> i32 {
    let st = ctx.style;
    let line = add_line(r);
    if a.no_add {
        println!("next: {line}");
        return 0;
    }
    if !a.yes && !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        println!("next: {line}   (or rerun with --yes to register it right away)");
        return 0;
    }
    if !ctx.api.get("/health").is_200() {
        println!(
            "{}",
            st.dim(&format!(
                "the server on port {} is not answering, so the model is not registered yet; \
                 once it runs: {line}",
                ctx.res.port
            ))
        );
        return 0;
    }
    // Rerunning the same `rv pull` after it was added must not end in a 409 error.
    if crate::commands::admin_entry_quiet(ctx, &r.folder).is_some() {
        println!(
            "{}",
            st.dim(&format!(
                "'{}' is already registered — `rv status {}`",
                r.folder,
                shell_quote(&r.folder)
            ))
        );
        return 0;
    }
    println!();
    lifecycle::add(ctx, add)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `| code | name |` rows of rv-pull's README table.
    fn readme_table(readme: &str) -> Vec<(u8, String)> {
        readme
            .lines()
            .filter_map(|l| {
                let mut cells = l.trim().strip_prefix('|')?.split('|').map(str::trim);
                let code = cells.next()?.parse::<u8>().ok()?;
                Some((code, cells.next()?.to_owned()))
            })
            .collect()
    }

    #[test]
    fn the_exit_codes_match_rv_pulls_readme_contract() {
        // Read at run time, not include_str!: rv does not depend on rv-pull and stays buildable
        // without tools/rv-pull, so a missing file must not break that build.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../rv-pull/README.md");
        let Ok(readme) = std::fs::read_to_string(path) else {
            eprintln!("skipped: {path} is not in this tree");
            return;
        };
        let table = readme_table(&readme);
        let ours: Vec<(u8, String)> = PULL_EXIT
            .iter()
            .map(|(c, n)| (*c, (*n).to_owned()))
            .collect();
        assert_eq!(table, ours);
        for (c, n) in PULL_EXIT {
            assert_eq!(
                resumable(i32::from(c)),
                matches!(n, "network" | "verify" | "disk" | "interrupted"),
                "{n}"
            );
        }
    }

    #[test]
    fn the_catalog_file_is_passed_only_when_it_sits_next_to_the_config() {
        let d = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        let cfg = d.path().join("c.config.json");
        assert!(catalog_file_args(&cfg).is_empty());
        let cat = d.path().join(USER_CATALOG);
        std::fs::write(&cat, "{}").unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            catalog_file_args(&cfg),
            vec![OsString::from("--catalog-file"), cat.into_os_string()]
        );
        // A directory of that name is not a catalog file.
        let d2 = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        std::fs::create_dir(d2.path().join(USER_CATALOG)).unwrap_or_else(|e| panic!("{e}"));
        assert!(catalog_file_args(&d2.path().join("config.json")).is_empty());
    }

    #[test]
    fn the_resolve_line_is_parsed_and_unsafe_folders_refused() {
        // Today's keys (revision) and an older helper's (add_args) are both ignored.
        let r = parse_resolve(
            r#"{"name":"x","repo":"o/r","folder":"r-int4","curated":true,"kind":"text_gen",
            "licence":"mit","revision":null,"add_args":["--kind","embedding"]}"#,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(r.folder, "r-int4");
        assert_eq!(add_line(&r), "rv add r-int4");
        for bad in [
            r#"{"folder":"../x"}"#,
            r#"{"folder":""}"#,
            r#"{"folder":".."}"#,
            r#"{"folder":"-x"}"#,
            r#"{"folder":"--yes"}"#,
            "nope",
        ] {
            assert!(parse_resolve(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_add_step_is_rv_add_on_the_bare_folder() {
        let r = Resolved {
            folder: "m.v1_int4".into(),
        };
        let a = add_args_for(&r, true).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(a.model, "m.v1_int4");
        assert!(a.kind.is_none() && a.vram_gb.is_none() && a.device.is_none());
        assert!(a.yes);
        let a = add_args_for(&r, false).unwrap_or_else(|e| panic!("{e}"));
        assert!(!a.yes);
    }
}
