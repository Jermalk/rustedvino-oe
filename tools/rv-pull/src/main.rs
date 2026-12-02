//! `rv-pull` binary: `rv-pull <name|org/repo> [--dest DIR] [--revision R]`, `--list`,
//! `--resolve`. Usually run by `rv pull`, which picks the destination under `models_dir`.

// Doc comments on clap items become `--help` text, where markdown backticks would show
// literally — so doc_markdown is relaxed for this file only.
#![allow(clippy::doc_markdown)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use rv_pull::catalog::{Catalog, Entry, Resolution, USER_FILE};
use rv_pull::exit::{Exit, PullError};
use rv_pull::hf::Hub;
use rv_pull::pull::{self, Request, Totals};
use rv_pull::ui::{Rerun, Ui, bytes, clean, escape};
use rv_pull::{signal, takeover};

mod help;

// rv's `rv pull` help, compiled into this crate's tests only, so `help_drift` can pin the
// facts both helps share. rv does not depend on rv-pull and stays buildable on its own.
#[cfg(test)]
#[allow(dead_code)]
#[path = "../../rv/src/commands/pull_help.rs"]
mod rv_side;

#[cfg(test)]
mod help_drift;

// The help text lives in `help.rs` (hand-wrapped: clap's `wrap_help` is off).
#[derive(Parser)]
#[command(
    name = "rv-pull",
    version,
    about = help::ABOUT,
    long_about = help::LONG_ABOUT,
    after_help = help::AFTER_HELP,
    after_long_help = help::AFTER_LONG_HELP
)]
#[allow(clippy::struct_excessive_bools)] // each bool is one independent command-line flag
struct Cli {
    #[arg(help = help::arg::NAME.0, long_help = help::arg::NAME.1)]
    name: Option<String>,
    #[arg(long, help = help::arg::DEST.0, long_help = help::arg::DEST.1)]
    dest: Option<PathBuf>,
    #[arg(long, help = help::arg::REVISION.0, long_help = help::arg::REVISION.1)]
    revision: Option<String>,
    #[arg(
        long,
        conflicts_with_all = ["name", "dest", "revision", "resolve", "force"],
        help = help::arg::LIST.0,
        long_help = help::arg::LIST.1
    )]
    list: bool,
    #[arg(long, requires = "list", help = help::arg::JSON.0, long_help = help::arg::JSON.1)]
    json: bool,
    #[arg(
        long,
        requires = "name",
        conflicts_with = "force",
        help = help::arg::RESOLVE.0,
        long_help = help::arg::RESOLVE.1
    )]
    resolve: bool,
    #[arg(long, help = help::arg::FORCE.0, long_help = help::arg::FORCE.1)]
    force: bool,
    #[arg(
        long,
        value_name = "URL",
        help = help::arg::CATALOG_URL.0,
        long_help = help::arg::CATALOG_URL.1
    )]
    catalog_url: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        help = help::arg::CATALOG_FILE.0,
        long_help = help::arg::CATALOG_FILE.1
    )]
    catalog_file: Option<PathBuf>,
}

/// The user catalog to read: `--catalog-file`, else `rv-pull-catalog.json` next to
/// `$RUSTEDVINO_CONFIG` when that file exists (the server config itself is never read).
fn user_catalog_path(flag: Option<&Path>, env_config: Option<&str>) -> Option<PathBuf> {
    if let Some(f) = flag {
        return Some(f.to_path_buf());
    }
    let cfg = Path::new(env_config.filter(|s| !s.is_empty())?);
    let p = cfg.parent().unwrap_or(Path::new("")).join(USER_FILE);
    p.is_file().then_some(p)
}

/// Reads and checks the user catalog.
///
/// # Errors
/// [`Exit::Usage`], one sentence naming the file and the problem.
fn load_user_catalog(path: &Path) -> Result<Catalog, PullError> {
    let shown = escape(&path.display().to_string());
    let text = std::fs::read_to_string(path).map_err(|e| {
        PullError::new(
            Exit::Usage,
            format!("cannot read the catalog file {shown}: {e}"),
        )
    })?;
    Catalog::parse(&text).map_err(|e| {
        PullError::new(
            Exit::Usage,
            format!(
                "the catalog file {shown} is not valid ({}); fix it or move it away",
                clean(&e)
            ),
        )
    })
}

/// One `warning:` line on stderr per key of `c` that rv-pull does not know (stdout is rv's
/// machine interface). Not under `--resolve`: `rv pull` asks `--resolve` first and then runs
/// the pull, which warns once.
fn warn_unknown_keys(c: &Catalog, source: &str, quiet: bool) {
    if quiet {
        return;
    }
    for w in c.unknown_keys() {
        eprintln!("warning: {source}: {w}, ignored (this rv-pull does not know it)");
    }
}

fn load_catalog(hub: &Hub, url: Option<&str>, quiet: bool) -> Result<Catalog, PullError> {
    let Some(url) = url else {
        let c = Catalog::builtin().map_err(|e| PullError::new(Exit::Usage, e))?;
        warn_unknown_keys(&c, "the built-in catalog", quiet);
        return Ok(c);
    };
    let (head, body) = hub.get_small(url)?;
    if head.status != 200 {
        return Err(PullError::new(
            Exit::Network,
            format!("the catalog at {url} answered HTTP {}", head.status),
        ));
    }
    let text = String::from_utf8_lossy(&body);
    let c =
        Catalog::parse(&text).map_err(|e| PullError::new(Exit::Usage, format!("{url}: {e}")))?;
    warn_unknown_keys(&c, &format!("the catalog at {}", escape(url)), quiet);
    Ok(c)
}

/// The SIZE cell of `--list`: `0.45 GB`, `19.43 GB`.
fn size_cell(size_gb: f64) -> String {
    format!("{size_gb:.2} GB")
}

fn print_list(c: &Catalog, json: bool, user_file: Option<&Path>) -> Result<(), PullError> {
    if json {
        let s = serde_json::to_string_pretty(c)
            .map_err(|e| PullError::new(Exit::Usage, e.to_string()))?;
        println!("{s}");
        return Ok(());
    }
    // Each column is as wide as its longest cell, never narrower than it has always been.
    let width = |min: usize, cell: &dyn Fn(&Entry) -> usize| {
        c.models.iter().map(cell).max().unwrap_or(min).max(min)
    };
    let w = width(2, &|e| e.id.len());
    let sw = width(7, &|e| size_cell(e.size_gb).chars().count());
    let kw = width(10, &|e| clean(&e.kind).chars().count());
    let lw = width(11, &|e| clean(&e.licence).chars().count());
    println!(
        "{:w$}  {:>sw$}  {:kw$}  {:lw$}  {:8}  REPO",
        "ID", "SIZE", "KIND", "LICENCE", "REVISION"
    );
    for e in &c.models {
        let mark = if c.is_user(&e.id) { "  [user]" } else { "" };
        // The pinned commit, short (parse checked it is 40 hex digits); `-` when unpinned.
        let rev = e
            .revision
            .as_deref()
            .map_or("-", |r| r.get(..8).unwrap_or(r));
        println!(
            "{:w$}  {:>sw$}  {:kw$}  {:lw$}  {rev:8}  {}{mark}",
            clean(&e.id),
            size_cell(e.size_gb),
            clean(&e.kind),
            clean(&e.licence),
            clean(&e.repo)
        );
    }
    if let Some(f) = user_file.filter(|_| !c.user.is_empty()) {
        println!("\n[user] = from {}", escape(&f.display().to_string()));
    }
    println!("\nor any Hugging Face org/repo (not curated: checked against its hashes only)");
    Ok(())
}

/// The catalog to resolve against (built-in or `--catalog-url`, with the user's file on top)
/// and the user file it read, if any.
fn catalogs(hub: &Hub, cli: &Cli) -> Result<(Catalog, Option<PathBuf>), PullError> {
    let mut catalog = load_catalog(hub, cli.catalog_url.as_deref(), cli.resolve)?;
    let user_file = user_catalog_path(
        cli.catalog_file.as_deref(),
        std::env::var("RUSTEDVINO_CONFIG").ok().as_deref(),
    );
    if let Some(f) = &user_file {
        let mine = load_user_catalog(f)?;
        warn_unknown_keys(&mine, &escape(&f.display().to_string()), cli.resolve);
        let replaced = catalog.merge_user(mine);
        // Once per `rv pull` (rv asks --resolve first, then runs the pull): not under --resolve.
        if !replaced.is_empty() && !cli.resolve {
            let base = if cli.catalog_url.is_some() {
                "the --catalog-url"
            } else {
                "the built-in"
            };
            let s = if replaced.len() == 1 { "y" } else { "ies" };
            eprintln!(
                "note: {} overrides {base} catalog entr{s} {}",
                escape(&f.display().to_string()),
                clean(&replaced.join(", "))
            );
        }
    }
    Ok((catalog, user_file))
}

/// Waits until stdin has input. `false` when a stop was requested meanwhile (Ctrl-C, SIGTERM,
/// SIGHUP at the question): polled, because the signal handler restarts a blocked read.
#[cfg(unix)]
fn wait_for_input() -> bool {
    loop {
        if signal::stop_requested() {
            return false;
        }
        let mut fd = libc::pollfd {
            fd: 0,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `poll` reads and writes only the one `pollfd` passed by pointer, which lives on
        // this stack frame for the whole call; nfds = 1 matches it. Errors (EINTR) just loop.
        let r = unsafe { libc::poll(&raw mut fd, 1, 200) };
        if r > 0 {
            return true;
        }
    }
}

#[cfg(not(unix))]
fn wait_for_input() -> bool {
    true
}

/// Asks the takeover question on the terminal; `None` when stdin or stderr is not one. A stop
/// request at the question leaves the folder untouched and exits 2, like a no.
fn ask_on_terminal(q: &str, dest: &Path) -> Option<bool> {
    use std::io::{IsTerminal, Write};
    if !(std::io::stdin().is_terminal() && std::io::stderr().is_terminal()) {
        return None;
    }
    let mut err = std::io::stderr();
    let _ = write!(err, "{q}");
    let _ = err.flush();
    if !wait_for_input() {
        // The same outcome as answering no (exit 2): nothing was written.
        eprintln!(
            "\nerror: {} is left untouched",
            escape(&dest.display().to_string())
        );
        std::process::exit(i32::from(Exit::Usage.code()));
    }
    Some(takeover::ask_on(
        &mut std::io::stdin().lock(),
        &mut std::io::sink(),
        "",
    ))
}

/// The first line of a pull: what the name resolved to and where that came from.
fn announce(ui: &mut Ui, name: &str, res: &Resolution, user_file: Option<&Path>) {
    if res.user {
        ui.line(&format!(
            "{name}: {} (licence {}; your entry in {})",
            res.repo,
            clean(res.licence.as_deref().unwrap_or("?")),
            escape(&user_file.map_or_else(String::new, |f| f.display().to_string()))
        ));
    } else if res.curated {
        ui.line(&format!(
            "{name}: {} (licence {})",
            res.repo,
            clean(res.licence.as_deref().unwrap_or("?"))
        ));
    } else {
        ui.line(&format!(
            "note: {} is not in the curated catalog; its files are checked against Hugging \
             Face's hashes, but nobody has checked that it runs on RustedVINO",
            res.repo
        ));
    }
}

fn real_main() -> Exit {
    let cli = Cli::parse();
    let hub = Hub::from_env();
    let fail = |e: &PullError| {
        eprintln!("error: {e}");
        e.exit
    };
    let (catalog, user_file) = match catalogs(&hub, &cli) {
        Ok(c) => c,
        Err(e) => return fail(&e),
    };
    if cli.list {
        return print_list(&catalog, cli.json, user_file.as_deref())
            .map_or_else(|e| fail(&e), |()| Exit::Ok);
    }
    let Some(name) = cli.name.as_deref() else {
        eprintln!("error: name a model (see `rv-pull --list`) or a Hugging Face org/repo");
        return Exit::Usage;
    };
    let res = match catalog.resolve(name) {
        Ok(r) => r,
        Err(e) => return fail(&e),
    };
    if cli.resolve {
        return match serde_json::to_string(&res) {
            Ok(s) => {
                println!("{s}");
                Exit::Ok
            }
            Err(e) => fail(&PullError::new(Exit::Usage, e.to_string())),
        };
    }
    let dest = cli
        .dest
        .clone()
        .unwrap_or_else(|| PathBuf::from(&res.folder));
    let mut ui = Ui::new();
    announce(&mut ui, name, &res, user_file.as_deref());
    signal::install();
    // Only what was typed: pull::run falls back to the entry's pinned commit (`res.revision`),
    // and words its messages by where the revision came from.
    let mut catalog_args = Vec::new();
    if let Some(u) = &cli.catalog_url {
        catalog_args.extend(["--catalog-url".to_owned(), u.clone()]);
    }
    if let Some(f) = &cli.catalog_file {
        catalog_args.extend(["--catalog-file".to_owned(), f.display().to_string()]);
    }
    let req = Request {
        res,
        dest: dest.clone(),
        revision: cli.revision.clone(),
        force: cli.force,
        catalog_args,
        from_catalog_url: cli.catalog_url.is_some(),
    };
    let mut totals = Totals::default();
    let mut ask = |q: &str| ask_on_terminal(q, &dest);
    let Err(e) = pull::run(&hub, &req, &mut ui, &mut totals, &mut ask) else {
        return Exit::Ok;
    };
    ui.clear();
    let kept = (totals.total > 0).then(|| {
        format!(
            "{} of {} is on disk in {}",
            bytes(totals.kept),
            bytes(totals.total),
            escape(&dest.display().to_string())
        )
    });
    // Under `rv pull`, rv passes the command the user typed; alone, it is rv-pull's own command line.
    let rerun = Rerun::from_env().command;
    match (e.exit, &kept) {
        (Exit::Interrupted, Some(k)) => eprintln!("interrupted: {k}"),
        (Exit::Interrupted, None) => eprintln!("interrupted before any download started"),
        _ => eprintln!("error: {e}"),
    }
    if let Some(k) = kept
        .as_ref()
        .filter(|_| e.exit != Exit::Interrupted && e.rerun)
    {
        eprintln!("  {k}");
    }
    if e.rerun {
        eprintln!("rerun `{}` to continue where it stopped", escape(&rerun));
    }
    e.exit
}

fn main() -> ExitCode {
    ExitCode::from(real_main().code())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rv_pull::ui::shell_quote;

    #[test]
    fn rerun_lines_are_copy_pasteable() {
        assert_eq!(shell_quote("qwen3-0.6b"), "qwen3-0.6b");
        assert_eq!(shell_quote("/m/a b"), "'/m/a b'");
        assert_eq!(shell_quote("it's"), r"'it'\''s'");
        assert_eq!(shell_quote(""), "''");
    }

    #[test]
    fn the_user_catalog_is_the_flag_or_the_file_next_to_rustedvino_config() {
        let d = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        let cfg = d.path().join("config.json");
        let cfg_s = cfg.display().to_string();
        let flag = d.path().join("elsewhere.json");
        assert_eq!(
            user_catalog_path(Some(&flag), Some(&cfg_s)),
            Some(flag.clone()),
            "the flag wins, even when the file is absent (that is then an error)"
        );
        assert_eq!(
            user_catalog_path(None, Some(&cfg_s)),
            None,
            "absent: ignored"
        );
        assert_eq!(user_catalog_path(None, None), None);
        assert_eq!(user_catalog_path(None, Some("")), None);
        std::fs::write(d.path().join(USER_FILE), "{}").unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            user_catalog_path(None, Some(&cfg_s)),
            Some(d.path().join(USER_FILE))
        );
    }

    #[test]
    fn the_help_says_beta() {
        use clap::CommandFactory;
        let short = Cli::command().render_help().to_string();
        assert!(short.contains("(beta)"), "{short}");
        let long = Cli::command().render_long_help().to_string();
        let beta = section(&long, "BETA")
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            beta.contains("ships next to rv in the Linux release bundle"),
            "{beta}"
        );
    }

    #[test]
    fn the_cli_definition_is_consistent() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    fn long_help() -> String {
        use clap::CommandFactory;
        Cli::command().render_long_help().to_string()
    }

    /// The lines of the help section titled `title`, up to the next blank line.
    fn section(help: &str, title: &str) -> Vec<String> {
        help.lines()
            .skip_while(|l| *l != title)
            .skip(1)
            .take_while(|l| !l.is_empty())
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn every_help_line_fits_in_100_columns() {
        use clap::CommandFactory;
        let short = Cli::command().render_help().to_string();
        for (which, text) in [("-h", short), ("--help", long_help())] {
            for l in text.lines() {
                assert!(
                    l.chars().count() <= help::WIDTH,
                    "{which}: {} columns: {l}",
                    l.chars().count()
                );
            }
        }
    }

    #[test]
    fn the_short_help_fits_on_one_screen() {
        use clap::CommandFactory;
        let short = Cli::command().render_help().to_string();
        assert!(short.lines().count() <= 24, "{short}");
    }

    #[test]
    fn list_takes_no_name() {
        let e = Cli::try_parse_from(["rv-pull", "--list", "qwen3-0.6b"]).err();
        assert_eq!(
            e.map(|e| e.kind()),
            Some(clap::error::ErrorKind::ArgumentConflict)
        );
    }

    #[test]
    fn the_long_help_has_every_section() {
        let h = long_help();
        for t in [
            "WHAT IT DOES",
            "WHERE FILES GO",
            "RESUME",
            "VERIFICATION",
            "TAKING OVER A FOLDER",
            "YOUR CATALOG",
            "ENVIRONMENT",
            "EXIT CODES",
            "BETA",
            "EXAMPLES",
        ] {
            assert!(h.lines().any(|l| l == t), "no section {t}");
        }
    }

    #[test]
    fn every_example_parses_and_names_a_real_entry() {
        let mut catalog = Catalog::builtin().unwrap_or_else(|e| panic!("{e}"));
        let mine = Catalog::parse(help::catalog_example!()).unwrap_or_else(|e| panic!("{e}"));
        catalog.merge_user(mine);
        let examples: Vec<String> = section(&long_help(), "EXAMPLES")
            .into_iter()
            .filter(|l| !l.trim_start().starts_with('#'))
            .collect();
        assert!(examples.len() >= 9, "{examples:?}");
        for line in &examples {
            let words: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(words.first(), Some(&"rv-pull"), "{line}");
            assert!(
                !line.contains(['\'', '"', '>', '|']),
                "{line}: keep it plain"
            );
            let cli = Cli::try_parse_from(&words).unwrap_or_else(|e| panic!("{line}: {e}"));
            if let Some(name) = &cli.name {
                catalog
                    .resolve(name)
                    .unwrap_or_else(|e| panic!("{line}: {e}"));
            }
            if cli.catalog_file.is_some() {
                let name = cli.name.as_deref().unwrap_or_default();
                let r = catalog.resolve(name).unwrap_or_else(|e| panic!("{e}"));
                assert!(r.user, "{line}: the id of the YOUR CATALOG entry");
            }
        }
    }

    #[test]
    fn the_catalog_example_is_in_the_help_and_valid() {
        assert!(long_help().contains(help::catalog_example!()));
        let c = Catalog::parse(help::catalog_example!()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(c.models.len(), 1);
    }

    /// The `| code | name | meaning |` rows of the README's exit-code table.
    fn readme_rows() -> Vec<(u8, String, String)> {
        include_str!("../README.md")
            .lines()
            .filter_map(|l| {
                let mut cells = l.trim().strip_prefix('|')?.split('|').map(str::trim);
                let code = cells.next()?.parse::<u8>().ok()?;
                let name = cells.next()?.to_owned();
                Some((code, name, cells.next()?.to_owned()))
            })
            .collect()
    }

    /// `(code, name, meaning)` rows of a help EXIT CODES section: a row starts with a number,
    /// deeper-indented lines continue its meaning; the first line not indented that deep ends
    /// the table.
    fn help_rows(lines: &[String]) -> Vec<(u8, String, String)> {
        let mut rows: Vec<(u8, String, String)> = Vec::new();
        for l in lines {
            let mut w = l.split_whitespace();
            let first = w.next().unwrap_or_default();
            if let Ok(code) = first.parse::<u8>() {
                let name = w.next().unwrap_or_default().to_owned();
                rows.push((code, name, w.collect::<Vec<_>>().join(" ")));
            } else if l.starts_with("          ") {
                let Some(last) = rows.last_mut() else { break };
                last.2.push(' ');
                last.2
                    .push_str(&l.split_whitespace().collect::<Vec<_>>().join(" "));
            } else {
                break;
            }
        }
        rows
    }

    #[test]
    fn the_help_exit_codes_are_the_readme_contract() {
        let lines = section(&long_help(), "EXIT CODES");
        let help = help_rows(&lines);
        let readme = readme_rows();
        assert_eq!(help, readme);
        let ours: Vec<(u8, String)> = Exit::ALL
            .iter()
            .map(|e| (e.code(), e.name().to_owned()))
            .collect();
        let theirs: Vec<(u8, String)> = help.iter().map(|(c, n, _)| (*c, n.clone())).collect();
        assert_eq!(theirs, ours);
        // The resume sentence after the table names exactly the resumable codes.
        let tail = lines
            .iter()
            .filter(|l| {
                l.strip_prefix("  ")
                    .is_some_and(|r| r.starts_with(|c: char| c.is_ascii_alphabetic()))
            })
            .cloned()
            .collect::<Vec<_>>()
            .join(" ");
        let named: Vec<u8> = tail
            .split_whitespace()
            .filter_map(|w| w.trim_matches(|c: char| !c.is_ascii_digit()).parse().ok())
            .collect();
        let resumable: Vec<u8> = Exit::ALL
            .iter()
            .filter(|e| e.resumable())
            .map(|e| e.code())
            .collect();
        assert_eq!(named, resumable, "{tail}");
    }

    #[test]
    fn the_environment_section_names_every_variable_the_code_reads() {
        let env = section(&long_help(), "ENVIRONMENT").join("\n");
        let sources = [
            include_str!("main.rs"),
            include_str!("pull.rs"),
            include_str!("hf.rs"),
        ];
        let mut vars = vec![
            "RUSTEDVINO_CONFIG",
            "HF_ENDPOINT",
            "HTTPS_PROXY",
            "NO_PROXY",
        ];
        for src in sources {
            for (i, _) in src.match_indices("\"RV_PULL_") {
                let v = &src[i + 1..];
                let end = v.find('"').unwrap_or(v.len());
                vars.push(&v[..end]);
            }
        }
        assert!(vars.len() > 6, "{vars:?}");
        for v in vars {
            assert!(env.contains(v), "ENVIRONMENT does not name {v}");
        }
    }
}
