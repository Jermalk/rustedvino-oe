//! The two pull helps — `rv-pull --help` (`help.rs`) and `rv pull --help` (rv's
//! `commands/pull_help.rs`, compiled into this test build as `crate::rv_side`) — say the same
//! things in their own words. The prose differs on purpose (rv-pull vs rv pull; rv adds AFTER
//! THE DOWNLOAD and exit 127), so these tests pin the shared facts, not the text. Each failure
//! names the fact that drifted and the side that lost it.

use crate::help;
use crate::rv_side;
use rv_pull::catalog::Catalog;

/// The sections both helps have, in this order.
const SHARED_TITLES: [&str; 9] = [
    "WHERE FILES GO",
    "RESUME",
    "VERIFICATION",
    "TAKING OVER A FOLDER",
    "YOUR CATALOG",
    "ENVIRONMENT",
    "EXIT CODES",
    "BETA",
    "EXAMPLES",
];

/// Sections whose `exit N` citations must be the same codes in the same order. WHERE FILES GO
/// is left out: rv's extra exit 2 there (no readable models_dir) is deliberate.
const SAME_EXIT_CITATIONS: [&str; 5] = [
    "RESUME",
    "VERIFICATION",
    "TAKING OVER A FOLDER",
    "YOUR CATALOG",
    "ENVIRONMENT",
];

/// `(section, phrase)`: each phrase must be in that section of both helps, compared after
/// [`norm`] (whitespace collapsed, both tool names mapped to one token).
const FACTS: &[(&str, &str)] = &[
    // WHERE FILES GO
    ("WHERE FILES GO", "the catalog entry's \"folder\""),
    (
        "WHERE FILES GO",
        "(default: the repo's name, the part after the /)",
    ),
    (
        "WHERE FILES GO",
        ".PULL.json (the manifest: repo, pinned commit, file list, \"complete\")",
    ),
    ("WHERE FILES GO", "a second pull into it exits 2"),
    // RESUME
    ("RESUME", "Verified files are skipped"),
    ("RESUME", "<file>.part files continue where they stopped"),
    (
        "RESUME",
        "prints \"nothing to do\" without touching the network",
    ),
    ("RESUME", "The first run pins the commit in .PULL.json"),
    (
        "RESUME",
        "a --revision that is another commit, into the same folder, is refused (exit 2), and so \
         is a catalog pin that names another commit than the folder's.",
    ),
    ("RESUME", "Ctrl-C, SIGTERM and SIGHUP stop cleanly (exit 7)"),
    ("RESUME", "A second Ctrl-C exits at once (still resumable)"),
    ("RESUME", "stalls (no data for 30 s)"),
    ("RESUME", "backoff (1, 2, 4, 8, 16 s)"),
    (
        "RESUME",
        "HTTP 429 waits the server's Retry-After (10 s without one)",
    ),
    ("RESUME", "no wait is longer than 60 s"),
    (
        "RESUME",
        "5 retries per file; the count resets whenever a retry made progress",
    ),
    ("RESUME", "retry 429 and 5xx with the backoff only"),
    ("RESUME", "download size + 256 MiB"),
    (
        "RESUME",
        "every file on disk is re-checked and .part files resume",
    ),
    // VERIFICATION
    (
        "VERIFICATION",
        "large files (Git LFS) against Hugging Face's sha256",
    ),
    ("VERIFICATION", "small files against their git checksum"),
    ("VERIFICATION", "size only when the Hub lists neither"),
    ("VERIFICATION", "A mismatch deletes the bad copy (exit 5;"),
    (
        "VERIFICATION",
        "a linked directory on a listed file's path is refused (exit 2, naming the link)",
    ),
    ("VERIFICATION", "removed (only the link, never its target)"),
    ("VERIFICATION", "The model folder itself may be a link."),
    // TAKING OVER A FOLDER
    (
        "TAKING OVER A FOLDER",
        "<folder> exists and was not made by PULL: N match Hugging Face, M will be replaced, \
         K to download — take over? Files that match Hugging Face are kept, others are \
         replaced. [y/N]",
    ),
    (
        "TAKING OVER A FOLDER",
        "--force answers yes without asking and prints the same counts",
    ),
    (
        "TAKING OVER A FOLDER",
        "Without a terminal and without --force the pull is refused (exit 2)",
    ),
    (
        "TAKING OVER A FOLDER",
        "Ctrl-C at the question is a no (exit 2)",
    ),
    (
        "TAKING OVER A FOLDER",
        "a mismatched copy stays until its verified replacement is renamed over it",
    ),
    (
        "TAKING OVER A FOLDER",
        "never deletes a file the list does not name",
    ),
    (
        "TAKING OVER A FOLDER",
        "Refused even with --force (exit 2):",
    ),
    (
        "TAKING OVER A FOLDER",
        "- no listed file matches: the folder holds something else;",
    ),
    (
        "TAKING OVER A FOLDER",
        "- a <file>.part is already there: it is not PULL's, so it is never resumed or deleted;",
    ),
    (
        "TAKING OVER A FOLDER",
        "of another repo, or of another commit.",
    ),
    // YOUR CATALOG
    ("YOUR CATALOG", "a file named PULL-catalog.json"),
    (
        "YOUR CATALOG",
        "Required: id, repo, kind, size_gb, licence. Optional: folder (default: the repo's \
         name), revision (a full 40-hex commit sha: the commit pulled, unless --revision \
         overrides it; no revision: main), about. Any other key is ignored, with one warning line naming it (so a catalog \
         written for a newer PULL still loads).",
    ),
    ("YOUR CATALOG", "id: letters, digits, - _ .;"),
    (
        "YOUR CATALOG",
        "size_gb: the approximate download size in GB, >= 0 (shown by --list)",
    ),
    (
        "YOUR CATALOG",
        "kind: informational (the server detects it)",
    ),
    (
        "YOUR CATALOG",
        "An entry whose id is also a built-in id replaces it (one note line names the ids it \
         replaced)",
    ),
    ("YOUR CATALOG", "marks your entries [user]"),
    (
        "YOUR CATALOG",
        "when a built-in entry and yours point at that repo, yours wins",
    ),
    (
        "YOUR CATALOG",
        "(bad JSON, a version other than 1, duplicate id, bad repo or folder name, a revision \
         that is not a full commit sha)",
    ),
    ("YOUR CATALOG", "(exit 2, naming the file and the problem)"),
    // ENVIRONMENT
    (
        "ENVIRONMENT",
        "an http:// or https:// proxy for every request; the first of the three that is set \
         and valid is used, whatever the URL's scheme.",
    ),
    (
        "ENVIRONMENT",
        "Socks proxies are not supported: a socks:// value in the first variable that is set \
         is not used, and it hides the later ones.",
    ),
    (
        "ENVIRONMENT",
        "hosts that bypass the proxy (or no_proxy): host, .host, *.host, *",
    ),
    (
        "ENVIRONMENT",
        "the Hub's base URL (default: https://huggingface.co), e.g. a mirror",
    ),
    (
        "ENVIRONMENT",
        "No token is used: private and gated repos are refused (exit 3).",
    ),
    // EXIT CODES
    (
        "EXIT CODES",
        "bad revision (or the Hub answers a commit with another one); a pinned commit the Hub \
         no longer has",
    ),
    (
        "EXIT CODES",
        "Rerunning the same command resumes after 4, 5 (that file starts over), 6 (once space is \
         freed; other disk errors need their cause fixed first) and 7.",
    ),
];

/// Whitespace collapsed to single spaces; `rv-pull` and `rv pull` mapped to `PULL`.
fn norm(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace("rv-pull", "PULL")
        .replace("rv pull", "PULL")
}

/// A section title: a line of capital letters and spaces at column 0.
fn is_title(l: &str) -> bool {
    !l.is_empty() && !l.starts_with(' ') && l.chars().all(|c| c.is_ascii_uppercase() || c == ' ')
}

/// The `(title, body)` sections of a help text, in order; a body runs to the next title.
fn sections(help: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for l in help.lines() {
        if is_title(l) {
            out.push((l.to_owned(), String::new()));
        } else if let Some((_, body)) = out.last_mut() {
            body.push_str(l);
            body.push('\n');
        }
    }
    out
}

fn titles(help: &str) -> Vec<String> {
    sections(help).into_iter().map(|(t, _)| t).collect()
}

fn body(help: &str, title: &str, side: &str) -> String {
    sections(help)
        .into_iter()
        .find(|(t, _)| t == title)
        .map_or_else(
            || panic!("{side}'s help has no section {title}"),
            |(_, b)| b,
        )
}

/// The two sides: `(name, AFTER_LONG_HELP)`.
fn sides() -> [(&'static str, &'static str); 2] {
    [
        ("rv-pull", help::AFTER_LONG_HELP),
        ("rv pull", rv_side::AFTER_LONG_HELP),
    ]
}

/// The codes cited as `exit N` in `text`, in order.
fn exit_citations(text: &str) -> Vec<u8> {
    text.match_indices("exit ")
        .filter_map(|(i, m)| {
            let rest = &text[i + m.len()..];
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            digits.parse().ok()
        })
        .collect()
}

/// `(code, name, meaning)` of the helper's exit codes (below 100): a row starts with a number,
/// deeper-indented lines continue its meaning; the first other line ends the table.
fn exit_rows(exit_codes: &str) -> Vec<(u8, String, String)> {
    let mut rows: Vec<(u8, String, String)> = Vec::new();
    for l in exit_codes.lines() {
        let mut w = l.split_whitespace();
        let first = w.next().unwrap_or_default();
        if let Ok(code) = first.parse::<u8>() {
            let name = w.next().unwrap_or_default().to_owned();
            rows.push((code, name, w.collect::<Vec<_>>().join(" ")));
        } else if l.starts_with("          ") {
            let Some(last) = rows.last_mut() else { break };
            last.2.push(' ');
            last.2.push_str(&norm(l));
        } else {
            break;
        }
    }
    rows.retain(|(c, _, _)| *c < 100);
    rows
}

#[test]
fn both_pull_helps_have_the_shared_sections_in_the_same_order() {
    let pull = titles(help::AFTER_LONG_HELP);
    assert_eq!(
        pull, SHARED_TITLES,
        "drift: rv-pull's section titles changed"
    );
    let rv: Vec<String> = titles(rv_side::AFTER_LONG_HELP)
        .into_iter()
        .filter(|t| SHARED_TITLES.contains(&t.as_str()))
        .collect();
    assert_eq!(
        rv, SHARED_TITLES,
        "drift: rv pull's shared section titles are missing or out of order"
    );
}

#[test]
fn both_pull_helps_show_the_same_catalog_example_and_it_parses() {
    let pull = help::catalog_example!();
    assert_eq!(
        rv_side::CATALOG_EXAMPLE,
        pull,
        "drift: YOUR CATALOG example differs (rv's pull_help::CATALOG_EXAMPLE vs rv-pull's \
         catalog_example!())"
    );
    for (side, text) in sides() {
        assert!(
            body(text, "YOUR CATALOG", side).contains(pull),
            "drift: {side}'s YOUR CATALOG does not show the catalog example"
        );
    }
    let a = Catalog::parse(rv_side::CATALOG_EXAMPLE)
        .unwrap_or_else(|e| panic!("rv pull's catalog example does not parse: {e}"));
    let b = Catalog::parse(pull)
        .unwrap_or_else(|e| panic!("rv-pull's catalog example does not parse: {e}"));
    let ids = |c: &Catalog| c.models.iter().map(|m| m.id.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&a), ids(&b));
}

#[test]
fn both_pull_helps_have_the_same_exit_codes_0_and_2_to_7() {
    let pull = exit_rows(&body(help::AFTER_LONG_HELP, "EXIT CODES", "rv-pull"));
    let rv = exit_rows(&body(rv_side::AFTER_LONG_HELP, "EXIT CODES", "rv pull"));
    let codes: Vec<u8> = pull.iter().map(|(c, _, _)| *c).collect();
    assert_eq!(codes, [0, 2, 3, 4, 5, 6, 7], "rv-pull's exit table");
    for (p, r) in pull.iter().zip(&rv) {
        assert_eq!(p, r, "drift: exit code {} differs between the helps", p.0);
    }
    assert_eq!(
        pull.len(),
        rv.len(),
        "drift: the helps list different helper exit codes"
    );
}

#[test]
fn both_pull_helps_cite_the_same_exit_codes_per_section() {
    for title in SAME_EXIT_CITATIONS {
        let pull = exit_citations(&norm(&body(help::AFTER_LONG_HELP, title, "rv-pull")));
        let rv = exit_citations(&norm(&body(rv_side::AFTER_LONG_HELP, title, "rv pull")));
        assert!(
            !pull.is_empty(),
            "{title}: rv-pull's help cites no exit code"
        );
        assert_eq!(
            pull, rv,
            "drift: {title} cites exit codes {pull:?} in rv-pull's help but {rv:?} in rv pull's"
        );
    }
}

#[test]
fn both_pull_helps_state_the_same_facts() {
    let mut drift: Vec<String> = Vec::new();
    for (title, fact) in FACTS {
        let fact = norm(fact);
        let have: Vec<bool> = sides()
            .iter()
            .map(|(side, text)| norm(&body(text, title, side)).contains(&fact))
            .collect();
        match have[..] {
            [true, true] => {}
            [true, false] => drift.push(format!("{title}: rv pull's help lost {fact:?}")),
            [false, true] => drift.push(format!("{title}: rv-pull's help lost {fact:?}")),
            _ => drift.push(format!(
                "{title}: in neither help (update this test's FACTS): {fact:?}"
            )),
        }
    }
    assert!(drift.is_empty(), "drift:\n{}", drift.join("\n"));
}

#[test]
fn both_pull_helps_name_every_environment_variable_of_the_helper() {
    let pull = body(help::AFTER_LONG_HELP, "ENVIRONMENT", "rv-pull");
    let rv = body(rv_side::AFTER_LONG_HELP, "ENVIRONMENT", "rv pull");
    let names: Vec<&str> = pull
        .split(|c: char| c.is_whitespace() || c == ',' || c == '(' || c == ')')
        .filter(|w| w.contains('_') && w.chars().all(|c| c.is_ascii_uppercase() || c == '_'))
        .collect();
    assert!(names.len() >= 10, "{names:?}");
    for n in names {
        assert!(
            rv.split(|c: char| !(c.is_ascii_uppercase() || c == '_'))
                .any(|w| w == n),
            "drift: ENVIRONMENT: rv pull's help does not name {n}"
        );
    }
}

#[test]
fn both_short_pull_helps_name_the_same_exit_codes_and_resume_rule() {
    for (side, after) in [
        ("rv-pull", help::AFTER_HELP),
        ("rv pull", rv_side::AFTER_HELP),
    ] {
        assert!(
            after.contains("Resume: rerun the same command. Exit codes 0, 2-7"),
            "drift: {side} -h: {after}"
        );
    }
}
