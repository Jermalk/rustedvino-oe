//! `rv` binary entry point: the admin CLI.

// Doc comments on clap items become `--help` text, where markdown backticks
// would show literally — so doc_markdown is relaxed for this file only.
#![allow(clippy::doc_markdown)]

use std::ffi::OsString;
use std::process::ExitCode;

use clap::{CommandFactory, Parser, Subcommand};
use rv::ansi::Style;
use rv::commands::config::{self, PatchArgs, PreloadArgs};
use rv::commands::lifecycle::{self, AddArgs, LoadArgs};
use rv::commands::pull::{self, PullArgs};
use rv::commands::pull_help;
use rv::commands::{check, external, logs, metrics, models, ops, service, status};
use rv::ctx::{Common, Ctx};
use rv::resolve::{Inputs, resolve};

/// RustedVINO management CLI.
#[derive(Parser)]
#[command(name = "rv", version, about = "RustedVINO management CLI")]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// the server binary on disk and the server that is answering
    Version(Common),
    /// start the server from the bundle (detached, log next to config.json)
    Start {
        /// respawn the server after a crash (passes --supervise)
        #[arg(long)]
        supervise: bool,
        #[command(flatten)]
        common: Common,
    },
    /// stop a server started by hand (refuses one that systemd runs)
    Stop {
        /// signal it even though it sits in a systemd service cgroup
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        common: Common,
    },
    /// stop, then start (keeps --supervise if the old server had it)
    Restart {
        /// signal the old server even though it sits in a systemd service cgroup
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        common: Common,
    },
    /// full server report; with a model id, that model's state and sampling profile
    Status {
        /// model id (optional): show only this model, with its sampling profile
        model: Option<String>,
        #[command(flatten)]
        common: Common,
    },
    /// every registered model, any state
    List(Common),
    /// loaded models only, with live load
    Ps(Common),
    /// dry-run admission check for a model
    Check {
        /// model id
        model: String,
        #[command(flatten)]
        common: Common,
    },
    /// the server's /metrics (admin key), with a speed line per loaded model first
    #[command(
        long_about = "Fetches /metrics with rv's admin key. First one line per loaded model:\n\
                      effective prefill p50 (tok/s, from the rustedvino_prefill_tokens_per_second\n\
                      buckets summed over modality; prefix-cache hits included, prompts of 256+\n\
                      tokens only) and decode tok/s; '-' when the model has no sample yet,\n\
                      'unknown' against a server older than 0.9.1. Then the raw samples,\n\
                      unlabelled ones included. key_suffix label values are masked to their\n\
                      last 2 characters. --json prints {models: [...], samples: [{name, labels,\n\
                      value}]}."
    )]
    Metrics {
        /// show only the samples whose line contains this text (plain
        /// substring, not a regex; matched after masking; the per-model
        /// lines are always shown)
        #[arg(long, verbatim_doc_comment)]
        grep: Option<String>,
        #[command(flatten)]
        common: Common,
    },
    /// tail recent server log lines
    Logs {
        /// number of lines
        #[arg(short, default_value_t = 200)]
        n: u32,
        #[command(flatten)]
        common: Common,
    },
    /// register an on-disk model (rv list) and load it
    Add {
        #[command(flatten)]
        args: AddArgs,
        #[command(flatten)]
        common: Common,
    },
    // The help text lives in `commands/pull_help.rs` (hand-wrapped: clap's `wrap_help` is off).
    // `--json`, `--admin-key` and `--port` are shared by every verb; their text here says what
    // they do for `rv pull`.
    #[command(
        about = pull_help::ABOUT,
        long_about = pull_help::LONG_ABOUT,
        after_help = pull_help::AFTER_HELP,
        after_long_help = pull_help::AFTER_LONG_HELP,
        mut_arg("json", |a| a.help(pull_help::arg::JSON.0).long_help(pull_help::arg::JSON.1)),
        mut_arg("admin_key", |a| {
            a.help(pull_help::arg::ADMIN_KEY.0)
                .long_help(pull_help::arg::ADMIN_KEY.1)
        }),
        mut_arg("port", |a| a.help(pull_help::arg::PORT.0).long_help(pull_help::arg::PORT.1))
    )]
    Pull {
        #[command(flatten)]
        args: PullArgs,
        #[command(flatten)]
        common: Common,
    },
    /// load a model into VRAM
    Load {
        #[command(flatten)]
        args: LoadArgs,
        #[command(flatten)]
        common: Common,
    },
    /// evict a model from VRAM (stays registered)
    #[command(
        long_about = "A model with a request running is not evicted: the server refuses (409)\n\
                      and the request finishes undisturbed. --force drains it (up to 2 minutes)\n\
                      and then aborts what is left; rv prints the running requests first, then\n\
                      whether they finished during the drain or were still running at the\n\
                      deadline (\"unknown\" against a server older than 0.9.1)."
    )]
    Unload {
        /// model id
        model: String,
        /// evict even if a request runs (drain, then abort); prints what it did
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        common: Common,
    },
    /// remove a model from the registry + config.json
    #[command(alias = "forget")]
    Deregister {
        /// model id
        model: String,
        /// don't prompt for confirmation
        #[arg(short = 'y', long)]
        yes: bool,
        /// evict even if a request runs (drain, then abort); prints what it did
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        common: Common,
    },
    /// pick up config.json edits: registers new/changed as NotLoaded, loads/evicts nothing
    ReloadConfig(Common),
    /// update fields of an already-registered model
    Patch {
        #[command(flatten)]
        args: PatchArgs,
        #[command(flatten)]
        common: Common,
    },
    /// replace the persisted preload list
    #[command(
        long_about = "Either --from-live (snapshot the currently-loaded set) or an explicit list\n\
                      of model ids. Persists to config.json; takes effect on the next restart,\n\
                      loads/evicts nothing now."
    )]
    Preload {
        #[command(flatten)]
        args: PreloadArgs,
        #[command(flatten)]
        common: Common,
    },
    /// snapshot the loaded models as the new boot default (= `rv preload --from-live`)
    SaveDefaults {
        /// don't prompt for confirmation
        #[arg(short = 'y', long)]
        yes: bool,
        #[command(flatten)]
        common: Common,
    },
    /// evict and reload a loaded model with a new KV-cache size
    Resize {
        /// model id
        model: String,
        /// the new KV-cache pool target in GiB
        #[arg(long, allow_hyphen_values = true)]
        kv_cache_gb: f64,
        /// don't prompt for confirmation
        #[arg(short = 'y', long)]
        yes: bool,
        /// resize even if a request runs (drain, then abort); prints result
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        common: Common,
    },
    /// audit every registered model's file completeness (loads nothing)
    Completeness(Common),
    /// re-read the keys file and hot-swap the API/admin keys
    ReloadKeys(Common),
    /// the realtime voice-flow model pin
    VoicePin(Common),
    /// list live realtime WebSocket sessions
    Sessions(Common),
    /// one realtime session's full snapshot, as JSON
    Session {
        /// session id (UUID, see `rv sessions`)
        id: String,
        #[command(flatten)]
        common: Common,
    },
    /// force-close a live realtime session
    SessionKill {
        /// session id (UUID, see `rv sessions`)
        id: String,
        /// don't prompt for confirmation
        #[arg(short = 'y', long)]
        yes: bool,
        #[command(flatten)]
        common: Common,
    },
    /// what rv would use: config, models_dir, keys file, admin key, server (never the key)
    Resolve {
        /// server port (overrides RV_PORT and the config's "port")
        #[arg(long)]
        port: Option<u16>,
        /// admin key (overrides RV_ADMIN_KEY and the keys file)
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Any other verb `foo` runs the helper `rv-foo` (next to rv, then on PATH).
    #[command(external_subcommand)]
    External(Vec<OsString>),
}

fn print_resolved(port: Option<u16>, admin_key: Option<String>) -> i32 {
    match resolve(&Inputs::from_process(port, admin_key)) {
        Ok(r) => {
            println!(
                "config      : {} ({})",
                r.config_file.display(),
                if r.config_readable {
                    "read"
                } else {
                    "missing or unreadable"
                }
            );
            println!("models_dir  : {}", r.models_dir.as_deref().unwrap_or("-"));
            println!(
                "keys        : {} ({}; {} inference, {} admin)",
                r.keys_file.display(),
                if r.keys_present { "present" } else { "absent" },
                r.api_key_count,
                r.admin_key_count
            );
            println!(
                "admin key   : {}",
                if r.admin_key.is_some() {
                    "available"
                } else if r.keys_file_is_empty() {
                    "none needed - the keys file holds no keys, so the server is OPEN and NOT SECURE"
                } else {
                    "none"
                }
            );
            println!("server      : {}", r.base_url());
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            2
        }
    }
}

/// Runs a verb inside the vertical margin the Python script prints around
/// every command's output (skipped with `--json`, which must stay one clean
/// parseable value).
fn with_margin(common: &Common, f: impl FnOnce(&Ctx) -> i32) -> i32 {
    let style = Style::detect();
    let ctx = match Ctx::new(common, style) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{}", style.red(&format!("error: {e}")));
            return 2;
        }
    };
    if !ctx.json {
        println!();
    }
    let code = f(&ctx);
    if !ctx.json {
        println!();
    }
    code
}

/// The usual clap "unrecognized subcommand" error for `verb` (with clap's "a similar subcommand
/// exists" tip when one is close), exit 2 — as if external verbs did not exist. Built by hand
/// because the external-subcommand catch-all means clap itself never reports one.
fn unknown_verb(verb: &std::ffi::OsStr) -> i32 {
    use clap::error::{ContextKind, ContextValue, ErrorKind};
    let mut cmd = Cli::command();
    let verb = verb.to_string_lossy().into_owned();
    let close = cmd
        .get_subcommands()
        .filter(|c| !c.is_hide_set())
        .map(|c| c.get_name().to_owned())
        .map(|n| (strsim::jaro(&verb, &n), n))
        .filter(|(score, _)| *score > 0.7)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, n)| n);
    let usage = cmd.render_usage();
    let mut err = clap::Error::new(ErrorKind::InvalidSubcommand).with_cmd(&cmd);
    err.insert(ContextKind::InvalidSubcommand, ContextValue::String(verb));
    if let Some(n) = close {
        err.insert(
            ContextKind::SuggestedSubcommand,
            ContextValue::Strings(vec![n]),
        );
    }
    err.insert(ContextKind::Usage, ContextValue::StyledStr(usage));
    err.exit()
}

/// Restores the default SIGPIPE action (Rust's runtime ignores it), so `rv ps | head`
/// ends quietly like any Unix tool instead of panicking on a broken pipe.
#[cfg(unix)]
fn restore_sigpipe() {
    // SAFETY: `signal` with SIG_DFL only resets the disposition for this signal; it runs
    // first thing in `main`, before any thread exists and before any handler is installed.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

fn main() -> ExitCode {
    #[cfg(unix)]
    restore_sigpipe();
    let cli = Cli::parse();
    let code = match cli.cmd {
        // Bare `rv` prints help instead of erroring, like the Python script.
        None => {
            let _ = Cli::command().print_help();
            println!();
            0
        }
        Some(Cmd::Resolve { port, admin_key }) => print_resolved(port, admin_key),
        Some(Cmd::Version(c)) => with_margin(&c, service::version),
        Some(Cmd::Start { supervise, common }) => {
            with_margin(&common, |ctx| service::start(ctx, supervise))
        }
        Some(Cmd::Stop { force, common }) => with_margin(&common, |ctx| service::stop(ctx, force)),
        Some(Cmd::Restart { force, common }) => {
            with_margin(&common, |ctx| service::restart(ctx, force))
        }
        Some(Cmd::Status {
            model: None,
            common,
        }) => with_margin(&common, status::run),
        Some(Cmd::Status {
            model: Some(id),
            common,
        }) => with_margin(&common, |ctx| status::model(ctx, &id)),
        Some(Cmd::List(c)) => with_margin(&c, models::list),
        Some(Cmd::Ps(c)) => with_margin(&c, models::ps),
        Some(Cmd::Check { model, common }) => with_margin(&common, |ctx| check::run(ctx, &model)),
        Some(Cmd::Metrics { grep, common }) => {
            with_margin(&common, |ctx| metrics::run(ctx, grep.as_deref()))
        }
        Some(Cmd::Logs { n, common }) => with_margin(&common, |ctx| logs::run(ctx, n)),
        Some(Cmd::Add { args, common }) => with_margin(&common, |ctx| lifecycle::add(ctx, &args)),
        Some(Cmd::Pull { args, common }) => with_margin(&common, |ctx| pull::run(ctx, &args)),
        Some(Cmd::Load { args, common }) => with_margin(&common, |ctx| lifecycle::load(ctx, &args)),
        Some(Cmd::Unload {
            model,
            force,
            common,
        }) => with_margin(&common, |ctx| lifecycle::unload(ctx, &model, force)),
        Some(Cmd::Deregister {
            model,
            yes,
            force,
            common,
        }) => with_margin(&common, |ctx| {
            lifecycle::deregister(ctx, &model, yes, force)
        }),
        Some(Cmd::ReloadConfig(c)) => with_margin(&c, config::reload_config),
        Some(Cmd::Patch { args, common }) => with_margin(&common, |ctx| config::patch(ctx, &args)),
        Some(Cmd::Preload { args, common }) => {
            with_margin(&common, |ctx| config::preload(ctx, &args))
        }
        Some(Cmd::Resize {
            model,
            kv_cache_gb,
            yes,
            force,
            common,
        }) => with_margin(&common, |ctx| {
            ops::resize(ctx, &model, kv_cache_gb, yes, force)
        }),
        Some(Cmd::Completeness(c)) => with_margin(&c, ops::completeness),
        Some(Cmd::ReloadKeys(c)) => with_margin(&c, ops::reload_keys),
        Some(Cmd::VoicePin(c)) => with_margin(&c, ops::voice_pin),
        Some(Cmd::Sessions(c)) => with_margin(&c, ops::sessions),
        Some(Cmd::Session { id, common }) => with_margin(&common, |ctx| ops::session(ctx, &id)),
        Some(Cmd::SessionKill { id, yes, common }) => {
            with_margin(&common, |ctx| ops::session_kill(ctx, &id, yes))
        }
        Some(Cmd::External(args)) => match external::run(&args) {
            external::Dispatch::Ran(code) => code,
            // No helper either: clap's own unknown-subcommand error, with its "did you mean"
            // suggestion (exit 2), as if external verbs did not exist.
            external::Dispatch::NotFound => args.first().map_or(2, |v| unknown_verb(v)),
        },
        Some(Cmd::SaveDefaults { yes, common }) => {
            with_margin(&common, |ctx| config::save_defaults(ctx, yes))
        }
    };
    ExitCode::from(u8::try_from(code).unwrap_or(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rv::commands::external::HELPER_MISSING;
    use rv::commands::pull::{HELPER_MISSING_TEXT, PULL_EXIT, resumable};

    /// What clap prints for `args` (a help request).
    fn printed(args: &[&str]) -> String {
        match Cli::try_parse_from(args) {
            Ok(_) => panic!("{args:?} parsed instead of printing help"),
            Err(e) => {
                assert_eq!(e.kind(), clap::error::ErrorKind::DisplayHelp, "{args:?}");
                e.to_string()
            }
        }
    }

    fn long_help() -> String {
        printed(&["rv", "pull", "--help"])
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

    /// rv-pull's built-in catalog ids, when its crate is in this tree (rv does not depend on
    /// rv-pull and stays buildable without it).
    fn builtin_ids() -> Option<Vec<String>> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../rv-pull/catalog.json");
        let text = std::fs::read_to_string(path).ok()?;
        let v: serde_json::Value =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
        Some(
            v["models"]
                .as_array()?
                .iter()
                .filter_map(|m| m["id"].as_str().map(str::to_owned))
                .collect(),
        )
    }

    #[test]
    fn rv_help_lists_resolve_without_the_key() {
        let help = printed(&["rv", "--help"]);
        let line = help
            .lines()
            .find(|l| l.trim_start().starts_with("resolve "))
            .unwrap_or_else(|| panic!("no resolve line in rv --help:\n{help}"));
        assert!(line.contains("never the key"), "{line}");
    }

    #[test]
    fn every_rv_help_line_fits_in_100_columns() {
        let wide = |l: &str| l.chars().count() > pull_help::WIDTH;
        let top = printed(&["rv", "--help"]);
        let top_wide: Vec<&str> = top.lines().filter(|l| wide(l)).collect();
        assert!(
            top_wide.is_empty(),
            "rv --help, over 100 columns: {top_wide:#?}"
        );
        let cmd = Cli::command();
        let verbs: Vec<String> = cmd
            .get_subcommands()
            .filter(|c| !c.is_hide_set())
            .map(|c| c.get_name().to_owned())
            .collect();
        assert!(verbs.len() > 20, "{verbs:?}");
        let mut errors = Vec::new();
        for verb in &verbs {
            for flag in ["-h", "--help"] {
                for l in printed(&["rv", verb, flag]).lines().filter(|l| wide(l)) {
                    errors.push(format!(
                        "rv {verb} {flag}: {} columns: {l}",
                        l.chars().count()
                    ));
                }
            }
        }
        assert!(errors.is_empty(), "{}", errors.join("\n"));
    }

    type Verbs = std::collections::BTreeSet<String>;

    /// The verbs of a verb list: `(entries, mentions)`. An entry is the verb a line starts with
    /// (`rv VERB ...`, after indentation; every alternative of `rv a | b | c`); a mention is any
    /// `rv WORD` on any line, comments and prose included (so it may not be a verb at all).
    fn verbs_named(lines: &[&str], rv: &str) -> (Verbs, Verbs) {
        let word = |s: &str| {
            s.chars()
                .take_while(|c| c.is_ascii_lowercase() || *c == '-')
                .collect::<String>()
        };
        let prefix = format!("{rv} ");
        let (mut entries, mut mentions) = (Verbs::new(), Verbs::new());
        for line in lines {
            let code = line.split('#').next().unwrap_or_default().trim();
            if let Some(rest) = code.strip_prefix(&prefix) {
                for alt in rest.split(" | ") {
                    entries.insert(word(alt.trim()));
                }
            }
            for (i, m) in line.match_indices(&prefix) {
                let before = line[..i].chars().last();
                if before.is_none_or(|c| c == ' ' || c == '(' || c == '`') {
                    mentions.insert(word(&line[i + m.len()..]));
                }
            }
        }
        entries.remove("");
        mentions.remove("");
        (entries, mentions)
    }

    /// The listed (non-hidden) verbs of the real command line.
    fn listed_verbs() -> Vec<String> {
        Cli::command()
            .get_subcommands()
            .filter(|c| !c.is_hide_set() && c.get_name() != "help")
            .map(|c| c.get_name().to_owned())
            .collect()
    }

    #[test]
    fn the_readme_verb_block_names_every_listed_verb() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../README.md");
        let readme = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let block: Vec<&str> = readme
            .lines()
            .skip_while(|l| !l.starts_with("### `rv`"))
            .skip_while(|l| *l != "```bash")
            .skip(1)
            .take_while(|l| *l != "```")
            .collect();
        assert!(
            block.len() > 20,
            "README rv verb block not found: {block:?}"
        );
        // A verb counts as named when it has its own line or a mention (e.g. `rv session ID`
        // in the `rv sessions` comment); every line's own verb must exist.
        let (named, mentions) = verbs_named(&block, "rv");
        let verbs = listed_verbs();
        let mut errors = Vec::new();
        for v in &verbs {
            if !named.contains(v) && !mentions.contains(v) {
                errors.push(format!("README rv verb block lacks `rv {v}`"));
            }
        }
        // P50: the pull line says (beta) and, in rv's own words, where the helper must be and
        // that it ships in the Linux bundle.
        let missing = HELPER_MISSING_TEXT
            .split_once("helper ")
            .map_or("", |(_, t)| t);
        assert!(!missing.is_empty(), "{HELPER_MISSING_TEXT}");
        match block.iter().find(|l| l.starts_with("rv pull ")) {
            Some(l) if l.contains("(beta)") && l.contains(missing) => {}
            Some(l) => errors.push(format!(
                "README `rv pull` line must say (beta) and {missing:?}: {l}"
            )),
            None => errors.push("README rv verb block has no `rv pull ...` line".to_owned()),
        }
        for v in &named {
            if !verbs.contains(v) {
                errors.push(format!(
                    "README rv verb block names `rv {v}`, which rv lacks"
                ));
            }
        }
        assert!(errors.is_empty(), "{}", errors.join("\n"));
    }

    /// The release bundle's README lists a chosen few verbs (then `./rv help`): each must be a
    /// real verb, and `resolve` is one of them. The file is not in the public export.
    #[test]
    fn the_bundle_readme_names_only_real_verbs() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../scripts/dist-linux-README.txt"
        );
        let Ok(text) = std::fs::read_to_string(path) else {
            return;
        };
        let lines: Vec<&str> = text.lines().collect();
        let (named, _) = verbs_named(&lines, "./rv");
        assert!(named.len() > 10, "{named:?}");
        let mut verbs = listed_verbs();
        verbs.push("help".to_owned());
        let unknown: Vec<&String> = named.iter().filter(|v| !verbs.contains(v)).collect();
        assert!(
            unknown.is_empty(),
            "bundle README names unknown verbs: {unknown:?}"
        );
        assert!(
            named.contains("resolve"),
            "bundle README lacks ./rv resolve"
        );
        // The Linux bundle ships the rv-pull helper next to rv, so its README offers rv pull.
        assert!(
            named.contains("pull"),
            "bundle README lacks ./rv pull, but the bundle ships the rv-pull helper"
        );
    }

    #[test]
    fn rv_help_pull_is_rv_pull_help() {
        assert_eq!(printed(&["rv", "help", "pull"]), long_help());
    }

    #[test]
    fn every_pull_help_line_fits_in_100_columns() {
        for args in [
            &["rv", "pull", "-h"][..],
            &["rv", "pull", "--help"],
            &["rv", "help", "pull"],
        ] {
            for l in printed(args).lines() {
                assert!(
                    l.chars().count() <= pull_help::WIDTH,
                    "{args:?}: {} columns: {l}",
                    l.chars().count()
                );
            }
        }
    }

    #[test]
    fn the_short_pull_help_fits_on_one_screen() {
        let short = printed(&["rv", "pull", "-h"]);
        assert!(short.lines().count() <= 24, "{short}");
    }

    #[test]
    fn pull_list_takes_no_name_and_json_is_allowed_with_it() {
        let e = Cli::try_parse_from(["rv", "pull", "--list", "qwen3-0.6b"]).err();
        assert_eq!(
            e.map(|e| e.kind()),
            Some(clap::error::ErrorKind::ArgumentConflict)
        );
        assert!(Cli::try_parse_from(["rv", "pull", "--list", "--json"]).is_ok());
    }

    #[test]
    fn the_pull_help_has_every_section() {
        let h = long_help();
        for t in [
            "WHAT IT DOES",
            "WHERE FILES GO",
            "AFTER THE DOWNLOAD",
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
    fn every_pull_example_parses_and_names_a_real_entry() {
        let mine: serde_json::Value = serde_json::from_str(pull_help::CATALOG_EXAMPLE)
            .unwrap_or_else(|e| panic!("the catalog example: {e}"));
        let entry = &mine["models"][0];
        for k in ["id", "repo", "kind", "size_gb", "licence"] {
            assert!(!entry[k].is_null(), "the catalog example lacks {k}");
        }
        let my_id = entry["id"].as_str().unwrap_or_default();
        assert!(long_help().contains(pull_help::CATALOG_EXAMPLE));
        let builtin = builtin_ids();
        let examples: Vec<String> = section(&long_help(), "EXAMPLES")
            .into_iter()
            .filter(|l| !l.trim_start().starts_with('#'))
            .collect();
        assert!(examples.len() >= 9, "{examples:?}");
        let mut used_mine = false;
        for line in &examples {
            let words: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(words.get(..2), Some(&["rv", "pull"][..]), "{line}");
            assert!(
                !line.contains(['\'', '"', '>', '|']),
                "{line}: keep it plain"
            );
            let cli = Cli::try_parse_from(&words).unwrap_or_else(|e| panic!("{line}: {e}"));
            let Some(Cmd::Pull { args, .. }) = cli.cmd else {
                panic!("{line}: not rv pull");
            };
            let Some(name) = args.name else { continue };
            used_mine |= name == my_id;
            if name.contains('/') || name == my_id {
                continue;
            }
            if let Some(ids) = &builtin {
                assert!(ids.contains(&name), "{line}: {name} is not a catalog id");
            }
        }
        assert!(used_mine, "no example uses the YOUR CATALOG entry");
    }

    /// The `| code | name | meaning |` rows of rv-pull's README table, when it is in this tree.
    fn readme_rows() -> Option<Vec<(u8, String, String)>> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../rv-pull/README.md");
        let readme = std::fs::read_to_string(path).ok()?;
        Some(
            readme
                .lines()
                .filter_map(|l| {
                    let mut cells = l.trim().strip_prefix('|')?.split('|').map(str::trim);
                    let code = cells.next()?.parse::<u8>().ok()?;
                    let name = cells.next()?.to_owned();
                    Some((code, name, cells.next()?.to_owned()))
                })
                .collect(),
        )
    }

    /// `(code, name, meaning)` rows of the EXIT CODES table: a row starts with a number,
    /// deeper-indented lines continue its meaning; the first other line ends the table.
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
    fn the_pull_help_exit_codes_are_the_helper_contract_plus_127() {
        let lines = section(&long_help(), "EXIT CODES");
        let rows = help_rows(&lines);
        let (helper, ours): (Vec<_>, Vec<_>) = rows.iter().partition(|(c, _, _)| *c < 100);
        let names: Vec<(u8, &str)> = helper.iter().map(|(c, n, _)| (*c, n.as_str())).collect();
        assert_eq!(names, PULL_EXIT.to_vec());
        if let Some(readme) = readme_rows() {
            let helper: Vec<(u8, String, String)> = helper.into_iter().cloned().collect();
            assert_eq!(helper, readme);
        }
        assert_eq!(ours.len(), 1, "{ours:?}");
        assert_eq!(i32::from(ours[0].0), HELPER_MISSING);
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
        let in_sentence: Vec<u8> = tail
            .split_whitespace()
            .filter_map(|w| w.trim_matches(|c: char| !c.is_ascii_digit()).parse().ok())
            .collect();
        let expected: Vec<u8> = PULL_EXIT
            .iter()
            .map(|(c, _)| *c)
            .filter(|c| resumable(i32::from(*c)))
            .collect();
        assert_eq!(in_sentence, expected, "{tail}");
    }

    #[test]
    fn the_pull_help_names_rv_commands_outside_the_beta_section() {
        let h = long_help();
        let beta = section(&h, "BETA").join("\n");
        let elsewhere = h.replace(&beta, "");
        // Outside BETA the helper is named only as "the rv-pull helper", in its file names
        // (rv-pull-catalog.json, .rv-pull.json, .rv-pull.lock), and in the takeover question it
        // prints (quoted as the user will see it).
        for line in elsewhere.lines() {
            if line.starts_with("    <folder> exists and was not made by rv-pull: ") {
                continue;
            }
            for (i, _) in line.match_indices("rv-pull") {
                let rest = &line[i + "rv-pull".len()..];
                let own_file = line[..i].ends_with('.'); // .rv-pull.json, .rv-pull.lock
                assert!(
                    own_file || rest.starts_with(" helper") || rest.starts_with("-catalog.json"),
                    "rv-pull named outside BETA: {line}"
                );
            }
        }
        assert!(beta.contains("rv-pull --help"), "{beta}");
        let beta = beta.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            beta.contains("ships next to rv in the Linux release bundle"),
            "{beta}"
        );
    }
}
