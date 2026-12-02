//! The real `rv-pull` binary against the mock Hub: clean pull, every resume path, every
//! failure class and its exit code, Ctrl-C, the rerun line.

#![allow(clippy::expect_used, clippy::unwrap_used)]

mod mock;

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use mock::{Do, Mock, MockFile, content, sha_hex};

const SHA: &str = "c0mmit1";
const BIG: &str = "openvino_model.bin";
const BIG_LEN: usize = 3 * 1024 * 1024 + 123;

fn files() -> Vec<MockFile> {
    vec![
        MockFile {
            path: "config.json".into(),
            data: br#"{"architectures":["Qwen3ForCausalLM"]}"#.to_vec(),
            lfs: false,
        },
        MockFile {
            path: BIG.into(),
            data: content(BIG_LEN, 1),
            lfs: true,
        },
        MockFile {
            path: "sub/tokenizer.bin".into(),
            data: content(200_000, 2),
            lfs: true,
        },
    ]
}

struct Env {
    mock: Mock,
    dir: tempfile::TempDir,
    dest: PathBuf,
}

fn env() -> Env {
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("models").join("r");
    Env {
        mock: Mock::start(files(), SHA),
        dir,
        dest,
    }
}

fn cmd(e: &Env, extra: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_rv-pull"));
    c.arg("o/r")
        .arg("--dest")
        .arg(&e.dest)
        .args(extra)
        .env("HF_ENDPOINT", &e.mock.endpoint)
        .env("RV_PULL_STALL_SECS", "1")
        .env("RV_PULL_RETRIES", "3")
        .env("RV_PULL_BACKOFF_MS", "10")
        .env_remove("RV_PULL_RERUN")
        .env_remove("HTTPS_PROXY")
        .env_remove("HTTP_PROXY")
        .env_remove("https_proxy")
        .env_remove("http_proxy")
        .env_remove("ALL_PROXY")
        .stdin(Stdio::null());
    c
}

struct Run {
    code: i32,
    err: String,
}

fn run(e: &Env, extra: &[&str]) -> Run {
    let o: Output = cmd(e, extra).output().expect("run rv-pull");
    let r = Run {
        code: o.status.code().unwrap_or(-1),
        err: String::from_utf8_lossy(&o.stderr).into_owned(),
    };
    eprintln!("--- rv-pull exit {} ---\n{}", r.code, r.err);
    r
}

/// Every mock file is in `dest`, byte for byte, and no `.part` is left.
fn assert_complete(dest: &Path) {
    for f in files() {
        let got = std::fs::read(dest.join(&f.path)).unwrap_or_else(|e| panic!("{}: {e}", f.path));
        assert_eq!(sha_hex(&got), sha_hex(&f.data), "{}", f.path);
        assert!(
            !dest.join(format!("{}.part", f.path)).exists(),
            "{}.part left",
            f.path
        );
    }
}

fn part(e: &Env) -> PathBuf {
    e.dest.join(format!("{BIG}.part"))
}

#[test]
fn a_clean_pull_verifies_everything_and_a_rerun_touches_nothing() {
    let e = env();
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert_complete(&e.dest);
    assert!(r.err.contains("not in the curated catalog"), "{}", r.err);
    assert!(
        r.err.contains("all verified (2 by sha256, 1 by git sha1)"),
        "{}",
        r.err
    );
    // The resolve URLs redirect to the "CDN", like the real Hub; Range-less first requests.
    assert_eq!(e.mock.ranges(BIG), vec![None]);
    let before = e.mock.hits().len();
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(r.err.contains("already complete"), "{}", r.err);
    assert_eq!(
        e.mock.hits().len(),
        before,
        "a finished pull needs no network"
    );
}

#[test]
fn a_dropped_connection_is_retried_from_where_it_broke() {
    let e = env();
    e.mock.script(
        BIG,
        vec![
            Do::DropAfter(1_000_000),
            Do::DropAfter(1_000_000),
            Do::Serve,
        ],
    );
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert_complete(&e.dest);
    assert_eq!(
        e.mock.ranges(BIG),
        vec![
            None,
            Some("bytes=1000000-".into()),
            Some("bytes=2000000-".into())
        ]
    );
    assert_eq!(r.err.matches("retry").count(), 2, "{}", r.err);
}

#[test]
fn a_server_that_ignores_range_makes_the_file_start_over_correctly() {
    let e = env();
    e.mock
        .script(BIG, vec![Do::DropAfter(1_000_000), Do::IgnoreRange]);
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert_complete(&e.dest);
    assert!(r.err.contains("ignored the resume request"), "{}", r.err);
}

#[test]
fn a_stall_is_detected_and_retried() {
    let e = env();
    e.mock.script(
        BIG,
        vec![Do::StallAfter(500_000, Duration::from_secs(8)), Do::Serve],
    );
    let t = Instant::now();
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(
        t.elapsed() < Duration::from_secs(7),
        "stall noticed after 1 s, not 8"
    );
    assert!(r.err.contains("no data for 1s"), "{}", r.err);
    assert_eq!(e.mock.ranges(BIG)[1].as_deref(), Some("bytes=500000-"));
    assert_complete(&e.dest);
}

#[test]
fn a_server_that_keeps_failing_ends_with_exit_4_and_the_rerun_line_then_resumes() {
    let e = env();
    e.mock
        .script(BIG, vec![Do::DropAfter(700_000), Do::Status(503)]);
    let r = run(&e, &[]);
    assert_eq!(r.code, 4);
    assert!(
        r.err
            .contains("gave up on openvino_model.bin after 4 tries"),
        "{}",
        r.err
    );
    assert!(r.err.contains("is on disk in"), "{}", r.err);
    assert!(r.err.contains("rerun `rv-pull o/r --dest"), "{}", r.err);
    assert_eq!(std::fs::metadata(part(&e)).unwrap().len(), 700_000);
    // The network comes back: the same command resumes at byte 700000.
    e.mock.script(BIG, vec![Do::Serve]);
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(
        r.err
            .contains("resuming: 2 of 3 files already complete; openvino_model.bin continues at"),
        "{}",
        r.err
    );
    assert_eq!(
        e.mock.ranges(BIG).last().unwrap().as_deref(),
        Some("bytes=700000-")
    );
    assert_complete(&e.dest);
}

#[test]
fn rate_limits_and_server_errors_are_waited_out() {
    let e = env();
    e.mock
        .script(BIG, vec![Do::Status(429), Do::Status(502), Do::Serve]);
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(r.err.contains("rate limited"), "{}", r.err);
    assert_complete(&e.dest);
}

#[test]
fn a_sha256_mismatch_exits_5_deletes_the_copy_and_the_rerun_fetches_it_again() {
    let e = env();
    e.mock.script(BIG, vec![Do::Corrupt]);
    let r = run(&e, &[]);
    assert_eq!(r.code, 5);
    assert!(
        r.err.contains("does not match Hugging Face's sha256"),
        "{}",
        r.err
    );
    assert!(!part(&e).exists() && !e.dest.join(BIG).exists());
    e.mock.script(BIG, vec![Do::Serve]);
    assert_eq!(run(&e, &[]).code, 0);
    assert_complete(&e.dest);
}

#[test]
fn a_server_sending_too_much_is_a_verification_failure() {
    let e = env();
    e.mock.script(BIG, vec![Do::TooLong]);
    let r = run(&e, &[]);
    assert_eq!(r.code, 5);
    assert!(r.err.contains("sent more than"), "{}", r.err);
    assert!(!part(&e).exists());
}

#[test]
fn stale_parts_are_handled_oversized_restarts_and_wrong_bytes_fail_verification() {
    let e = env();
    // First run leaves the manifest and a short .part (network gives up).
    e.mock
        .script(BIG, vec![Do::DropAfter(100_000), Do::Status(500)]);
    assert_eq!(run(&e, &["--revision", "main"]).code, 4);
    // Oversized .part: discarded, the file starts over.
    std::fs::write(part(&e), vec![7u8; BIG_LEN + 10]).unwrap();
    e.mock.script(BIG, vec![Do::Serve]);
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(
        r.err.contains("larger than the file; started over"),
        "{}",
        r.err
    );
    assert_complete(&e.dest);

    // A .part with the right length prefix but the wrong bytes: resumed, then caught by sha256.
    let e = env();
    e.mock
        .script(BIG, vec![Do::DropAfter(100_000), Do::Status(500)]);
    assert_eq!(run(&e, &[]).code, 4);
    std::fs::write(part(&e), vec![0u8; 100_000]).unwrap();
    e.mock.script(BIG, vec![Do::Serve]);
    let r = run(&e, &[]);
    assert_eq!(r.code, 5);
    assert!(!part(&e).exists(), "the bad partial is deleted");
    assert_eq!(run(&e, &[]).code, 0);
    assert_complete(&e.dest);
}

#[test]
fn missing_private_gated_and_bad_revision_repos_exit_3_with_one_sentence() {
    let e = env();
    e.mock.api_status(Some(401));
    let r = run(&e, &[]);
    assert_eq!(r.code, 3);
    assert!(r.err.contains("not found on 127.0.0.1"), "{}", r.err);
    assert!(r.err.contains("private or gated"), "{}", r.err);
    e.mock.api_status(Some(404));
    assert_eq!(run(&e, &[]).code, 3);
    e.mock.api_status(None);
    let r = run(&e, &["--revision", "nosuchbranch"]);
    assert_eq!(r.code, 3);
    assert!(r.err.contains("Invalid rev id"), "{}", r.err);
    e.mock.gated(Some("manual"));
    let r = run(&e, &[]);
    assert_eq!(r.code, 3);
    assert!(r.err.contains("is gated on Hugging Face"), "{}", r.err);
    assert!(!e.dest.exists(), "nothing written for a refused repo");
}

#[test]
fn a_file_that_vanished_upstream_exits_3() {
    let e = env();
    e.mock.list_extra("ghost.bin", 10);
    let r = run(&e, &[]);
    assert_eq!(r.code, 3);
    // Not pinned, nothing typed: the folder (whose manifest names this commit) goes first,
    // then the same command gets main's current files.
    let d = e.dest.display();
    assert!(
        r.err.contains(&format!(
            "ghost.bin is listed in commit c0mmit1 of o/r, but the mirror at {} (HF_ENDPOINT) no \
             longer serves it (HTTP 404: Entry not found), so that commit cannot be downloaded \
             whole — remove or rename {d}, then run `rv-pull o/r --dest {d}` to get the repo's \
             current files\n",
            mirror_host(&e)
        )),
        "{}",
        r.err
    );
}

#[test]
fn an_unsafe_file_name_in_the_listing_is_refused_before_anything_is_written() {
    let e = env();
    e.mock.list_extra("../escape.bin", 10);
    let r = run(&e, &[]);
    assert_eq!(r.code, 2);
    assert!(
        r.err.contains("will not write ('../escape.bin')"),
        "{}",
        r.err
    );
    assert!(!e.dest.exists());
    assert!(!e.dest.parent().unwrap().join("escape.bin").exists());
}

/// Requests for repo files (not the API listing).
fn file_hits(e: &Env) -> usize {
    e.mock
        .hits()
        .iter()
        .filter(|h| !h.path.starts_with("/api/"))
        .count()
}

#[test]
fn a_folder_rv_pull_did_not_make_is_refused_off_a_terminal_naming_force_and_the_counts() {
    let e = env();
    std::fs::create_dir_all(&e.dest).unwrap();
    std::fs::write(e.dest.join("config.json"), &files()[0].data).unwrap();
    std::fs::write(e.dest.join("mine.txt"), b"precious").unwrap();
    let r = run(&e, &[]);
    assert_eq!(r.code, 2);
    assert!(
        r.err.contains(
            "was not made by rv-pull (1 match Hugging Face, 0 will be replaced, 2 to download); it is left \
             untouched — rerun with --force to take it over"
        ),
        "{}",
        r.err
    );
    assert!(
        !r.err.contains("[y/N]"),
        "no question without a terminal: {}",
        r.err
    );
    assert_eq!(std::fs::read(e.dest.join("mine.txt")).unwrap(), b"precious");
    assert_eq!(
        std::fs::read_dir(&e.dest).unwrap().count(),
        2,
        "nothing added"
    );
    assert_eq!(file_hits(&e), 0, "only the listing was fetched");
}

#[test]
fn a_folder_where_nothing_matches_is_refused_even_with_force() {
    let e = env();
    std::fs::create_dir_all(&e.dest).unwrap();
    std::fs::write(e.dest.join("config.json"), b"{\"other\":1}").unwrap();
    std::fs::write(e.dest.join("weights.bin"), b"something else").unwrap();
    let r = run(&e, &["--force"]);
    assert_eq!(r.code, 2, "{}", r.err);
    assert!(
        r.err.contains(
            "holds something else (none of its files match o/r); remove it or choose another folder"
        ),
        "{}",
        r.err
    );
    assert_eq!(
        std::fs::read(e.dest.join("config.json")).unwrap(),
        b"{\"other\":1}"
    );
    assert_eq!(
        std::fs::read_dir(&e.dest).unwrap().count(),
        2,
        "nothing added"
    );
    assert_eq!(file_hits(&e), 0);
}

#[test]
fn force_takes_a_folder_over_keeping_matches_replacing_the_rest_deleting_nothing() {
    let e = env();
    let f = files();
    std::fs::create_dir_all(e.dest.join("sub")).unwrap();
    // config.json matches Hugging Face; BIG has the right size but wrong bytes; the tokenizer
    // has the wrong size; notes.txt is the user's own and is not in the listing.
    std::fs::write(e.dest.join("config.json"), &f[0].data).unwrap();
    std::fs::write(e.dest.join(BIG), vec![7u8; BIG_LEN]).unwrap();
    std::fs::write(e.dest.join("sub/tokenizer.bin"), b"short").unwrap();
    std::fs::write(e.dest.join("notes.txt"), b"precious").unwrap();
    let r = run(&e, &["--force"]);
    assert_eq!(r.code, 0, "{}", r.err);
    assert!(
        r.err.contains(
            ": 1 match Hugging Face, 2 will be replaced, 0 to download; nothing is deleted"
        ),
        "{}",
        r.err
    );
    assert!(
        r.err
            .contains("note: 1 file the listing does not name is left as it is: notes.txt"),
        "{}",
        r.err
    );
    assert!(
        r.err.contains("does not match; downloading it again"),
        "{}",
        r.err
    );
    assert_complete(&e.dest);
    assert_eq!(
        std::fs::read(e.dest.join("notes.txt")).unwrap(),
        b"precious"
    );
    assert!(
        e.mock.ranges("config.json").is_empty(),
        "the matching file was kept"
    );
    assert_eq!(e.mock.ranges(BIG), vec![None]);
    assert_eq!(e.mock.ranges("sub/tokenizer.bin"), vec![None]);
    // Now it is rv-pull's: a plain rerun needs no --force and touches nothing.
    let r = run(&e, &[]);
    assert_eq!(r.code, 0, "{}", r.err);
    assert!(r.err.contains("already complete"), "{}", r.err);
    assert_eq!(
        std::fs::read(e.dest.join("notes.txt")).unwrap(),
        b"precious"
    );
}

#[test]
fn a_takeover_never_resumes_or_deletes_a_users_part_file() {
    let e = env();
    std::fs::create_dir_all(&e.dest).unwrap();
    std::fs::write(e.dest.join("config.json"), &files()[0].data).unwrap();
    let users = e.dest.join(format!("{BIG}.part"));
    std::fs::write(&users, b"a browser's half download").unwrap();
    let r = run(&e, &["--force"]);
    assert_eq!(r.code, 2, "{}", r.err);
    assert!(
        r.err.contains(&format!(
            "{BIG}.part was not made by rv-pull, and a takeover never resumes or deletes it"
        )),
        "{}",
        r.err
    );
    assert_eq!(std::fs::read(&users).unwrap(), b"a browser's half download");
    assert_eq!(file_hits(&e), 0);
}

/// A folder rv-pull already counts as its own (a lone lock file: "damaged", nothing verified),
/// so these run the ordinary (non-takeover) path.
#[cfg(unix)]
fn ours_with(e: &Env) -> PathBuf {
    std::fs::create_dir_all(&e.dest).unwrap();
    std::fs::write(e.dest.join(".rv-pull.lock"), b"").unwrap();
    let outside = e.dir.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    outside
}

#[cfg(unix)]
#[test]
fn a_symlinked_subdirectory_is_never_written_through() {
    use std::os::unix::fs::symlink;
    for force in [false, true] {
        let e = env();
        let outside = ours_with(&e);
        if force {
            // The takeover path too: a folder rv-pull did not make, one matching file.
            std::fs::remove_file(e.dest.join(".rv-pull.lock")).unwrap();
            std::fs::write(e.dest.join("config.json"), &files()[0].data).unwrap();
        }
        std::fs::write(outside.join("tokenizer.bin"), b"keep").unwrap();
        symlink(&outside, e.dest.join("sub")).unwrap();
        let r = run(&e, if force { &["--force"][..] } else { &[] });
        assert_eq!(r.code, 2, "{}", r.err);
        assert!(
            r.err
                .contains("sub is a symbolic link; rv-pull does not write through links"),
            "{}",
            r.err
        );
        assert_eq!(
            std::fs::read(outside.join("tokenizer.bin")).unwrap(),
            b"keep"
        );
        assert_eq!(
            std::fs::read_dir(&outside).unwrap().count(),
            1,
            "nothing added outside"
        );
        assert_eq!(file_hits(&e), 0);
    }
}

/// Starts rv-pull (into a folder that is already rv-pull's), waits until `marker` exists under
/// dest, runs `plant`, and returns the run's exit and stderr.
#[cfg(unix)]
fn plant_while_running(e: &Env, marker: &str, plant: impl FnOnce()) -> (Option<i32>, String) {
    let mut child = cmd(e, &[])
        .env("RV_PULL_STALL_SECS", "30")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let t = Instant::now();
    while !e.dest.join(marker).exists() {
        assert!(child.try_wait().unwrap().is_none(), "rv-pull ended early");
        assert!(
            t.elapsed() < Duration::from_secs(20),
            "{marker} never appeared"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    plant();
    let o = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    eprintln!("--- rv-pull exit {:?} ---\n{err}", o.status.code());
    (o.status.code(), err)
}

/// A directory link planted after the first check (here while an earlier, smaller file
/// downloads) is caught right before the directory would be created.
#[cfg(unix)]
#[test]
fn a_link_planted_during_the_pull_is_caught_before_a_directory_is_created() {
    let e = env();
    let outside = ours_with(&e);
    std::fs::write(outside.join("tokenizer.bin"), b"keep").unwrap();
    // config.json (smallest, first) trickles for ~1 s: time to plant `sub`.
    e.mock.script(
        "config.json",
        vec![Do::Trickle(20, 1, Duration::from_millis(50))],
    );
    let (code, err) = plant_while_running(&e, "config.json.part", || {
        std::os::unix::fs::symlink(&outside, e.dest.join("sub")).unwrap();
    });
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("sub is a symbolic link"), "{err}");
    assert_eq!(
        std::fs::read(outside.join("tokenizer.bin")).unwrap(),
        b"keep"
    );
    assert_eq!(
        std::fs::read_dir(&outside).unwrap().count(),
        1,
        "nothing added outside"
    );
}

/// A link swapped in for a directory while a file in it downloads is caught right before
/// the rename (which would otherwise move a file planted outside over another one there).
#[cfg(unix)]
#[test]
fn a_link_swapped_in_during_a_download_is_caught_before_the_rename() {
    let e = env();
    let outside = ours_with(&e);
    std::fs::write(outside.join("tokenizer.bin"), b"keep").unwrap();
    std::fs::write(outside.join("tokenizer.bin.part"), b"planted").unwrap();
    e.mock.script(
        "sub/tokenizer.bin",
        vec![Do::Trickle(20, 1000, Duration::from_millis(50))],
    );
    let (code, err) = plant_while_running(&e, "sub/tokenizer.bin.part", || {
        std::fs::rename(e.dest.join("sub"), e.dest.join("sub-real")).unwrap();
        std::os::unix::fs::symlink(&outside, e.dest.join("sub")).unwrap();
    });
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("sub is a symbolic link"), "{err}");
    // The verified download is not lost, and the message says how to resume.
    assert!(
        err.contains("is kept as a .part file") && err.contains("the same command resumes"),
        "{err}"
    );
    assert_eq!(
        std::fs::metadata(e.dest.join("sub-real").join("tokenizer.bin.part"))
            .unwrap()
            .len(),
        200_000,
        "the whole, verified file"
    );
    assert_eq!(
        std::fs::read(outside.join("tokenizer.bin")).unwrap(),
        b"keep"
    );
    assert_eq!(
        std::fs::read(outside.join("tokenizer.bin.part")).unwrap(),
        b"planted"
    );
    assert_eq!(
        std::fs::read_dir(&outside).unwrap().count(),
        2,
        "nothing added outside"
    );
}

#[cfg(unix)]
#[test]
fn a_symlinked_part_is_removed_not_written_through() {
    let e = env();
    let outside = ours_with(&e);
    let doc = outside.join("doc.txt");
    std::fs::write(&doc, b"the user's document").unwrap();
    std::os::unix::fs::symlink(&doc, part(&e)).unwrap();
    let r = run(&e, &[]);
    assert_eq!(r.code, 0, "{}", r.err);
    assert_complete(&e.dest);
    assert_eq!(std::fs::read(&doc).unwrap(), b"the user's document");
    assert_eq!(
        e.mock.ranges(BIG),
        vec![None],
        "started from 0, not from the link's length"
    );
}

#[cfg(unix)]
#[test]
fn a_symlinked_final_file_is_replaced_by_a_real_one_and_its_target_left_alone() {
    let e = env();
    let outside = ours_with(&e);
    let target = outside.join("cfg.json");
    // Even with the right content, the link is not trusted.
    std::fs::write(&target, &files()[0].data).unwrap();
    std::os::unix::fs::symlink(&target, e.dest.join("config.json")).unwrap();
    let r = run(&e, &[]);
    assert_eq!(r.code, 0, "{}", r.err);
    assert_complete(&e.dest);
    let m = std::fs::symlink_metadata(e.dest.join("config.json")).unwrap();
    assert!(m.is_file(), "a real file now, not the link");
    assert_eq!(std::fs::read(&target).unwrap(), files()[0].data);
    assert_eq!(e.mock.ranges("config.json").len(), 1);
}

#[test]
fn force_does_not_override_a_folder_holding_another_repos_pull() {
    let e = env();
    std::fs::create_dir_all(&e.dest).unwrap();
    std::fs::write(
        e.dest.join(".rv-pull.json"),
        r#"{"version":1,"repo":"other/repo","requested_revision":"main","sha":"x","files":[],"verified":[],"complete":true}"#,
    )
    .unwrap();
    let r = run(&e, &["--force"]);
    assert_eq!(r.code, 2, "{}", r.err);
    assert!(r.err.contains("holds a pull of other/repo"), "{}", r.err);
    assert!(
        r.err.contains("(rv-pull o/r --dest <folder>)"),
        "standalone advice: {}",
        r.err
    );
    // Under `rv pull` (RV_PULL_RERUN set), advice rv pull users can follow.
    let o = cmd(&e, &["--force"])
        .env("RV_PULL_RERUN", "rv pull o/r")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2));
    assert!(
        err.contains("remove or rename that folder, then run the same command again")
            && !err.contains("--dest"),
        "{err}"
    );
}

#[test]
fn not_enough_disk_space_exits_6_before_downloading() {
    let e = env();
    e.mock.list_extra("huge.bin", 1 << 60);
    let r = run(&e, &[]);
    assert_eq!(r.code, 6);
    assert!(r.err.contains("not enough disk space"), "{}", r.err);
    assert!(e.mock.ranges(BIG).is_empty(), "no download started");
    assert!(!e.dest.exists(), "nothing created before the space check");
}

#[test]
fn a_rerun_keeps_the_commit_the_first_run_pinned() {
    let e = env();
    e.mock
        .script(BIG, vec![Do::DropAfter(100_000), Do::Status(500)]);
    assert_eq!(run(&e, &[]).code, 4);
    e.mock.set_sha("c0mmit2"); // "main" moved overnight
    e.mock.script(BIG, vec![Do::Serve]);
    assert_eq!(run(&e, &[]).code, 0);
    let api: Vec<String> = e
        .mock
        .hits()
        .into_iter()
        .filter(|h| h.path.starts_with("/api/"))
        .map(|h| h.path)
        .collect();
    assert_eq!(api.len(), 2);
    assert!(api[0].contains("/revision/main?"), "{api:?}");
    assert!(api[1].contains(&format!("/revision/{SHA}?")), "{api:?}");
}

fn wait_for_part(e: &Env, child: &mut Child, at_least: u64) {
    let t = Instant::now();
    while std::fs::metadata(part(e)).map_or(0, |m| m.len()) < at_least {
        assert!(child.try_wait().unwrap().is_none(), "rv-pull ended early");
        assert!(t.elapsed() < Duration::from_secs(20), "no progress");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn interrupt(child: &Child) {
    let st = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(st.success());
}

#[cfg(unix)]
#[test]
fn ctrl_c_exits_7_with_the_rerun_line_and_the_rerun_resumes() {
    let e = env();
    // Serve 1 MB, then hold the connection open so the interrupt lands mid-file.
    e.mock.script(
        BIG,
        vec![
            Do::StallAfter(1_000_000, Duration::from_secs(20)),
            Do::Serve,
        ],
    );
    let mut child = cmd(&e, &[])
        .env("RV_PULL_STALL_SECS", "30")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for_part(&e, &mut child, 1_000_000);
    let t = Instant::now();
    interrupt(&child);
    let o = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    eprintln!("{err}");
    assert_eq!(o.status.code(), Some(7));
    assert!(
        t.elapsed() < Duration::from_secs(3),
        "Ctrl-C answered promptly"
    );
    assert!(err.contains("interrupted: "), "{err}");
    assert!(err.contains("rerun `rv-pull o/r --dest"), "{err}");
    let kept = std::fs::metadata(part(&e)).unwrap().len();
    assert_eq!(kept, 1_000_000);
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(r.err.contains("continues at"), "{}", r.err);
    assert_eq!(
        e.mock.ranges(BIG).last().unwrap().as_deref(),
        Some("bytes=1000000-")
    );
    assert_complete(&e.dest);
}

#[cfg(unix)]
#[test]
fn under_rv_the_rerun_line_names_the_command_rv_passed() {
    let e = env();
    e.mock
        .script(BIG, vec![Do::DropAfter(100_000), Do::Status(500)]);
    let o = cmd(&e, &[])
        .env("RV_PULL_RERUN", "rv pull o/r")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(4));
    assert!(err.contains("is on disk in"), "{err}");
    assert!(
        err.contains("rerun `rv pull o/r` to continue where it stopped"),
        "{err}"
    );
    assert_eq!(err.matches("rerun").count(), 1, "{err}");
}

#[cfg(unix)]
#[test]
fn kill_9_mid_file_leaves_a_part_the_rerun_resumes() {
    let e = env();
    e.mock.script(
        BIG,
        vec![
            Do::StallAfter(1_500_000, Duration::from_secs(20)),
            Do::Serve,
        ],
    );
    let mut child = cmd(&e, &[])
        .env("RV_PULL_STALL_SECS", "30")
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    wait_for_part(&e, &mut child, 1_500_000);
    child.kill().unwrap(); // SIGKILL: no handler, no cleanup
    let st = child.wait().unwrap();
    assert_eq!(st.code(), None, "killed by a signal");
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(r.err.contains("continues at 1.4 MiB"), "{}", r.err);
    assert_eq!(
        e.mock.ranges(BIG).last().unwrap().as_deref(),
        Some("bytes=1500000-")
    );
    assert_complete(&e.dest);
}

#[test]
fn a_slow_but_steady_server_is_not_a_stall() {
    let e = env();
    // 25 small chunks 300 ms apart: 7.5 s of body against a 1 s stall limit — never silent 1 s.
    // Also longer than ureq's recv_body timeout (stall + 5 s = 6 s): proves that one is per
    // read, not for the whole body.
    e.mock
        .script(BIG, vec![Do::Trickle(25, 4096, Duration::from_millis(300))]);
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(
        !r.err.contains("retry"),
        "a trickle must not be retried: {}",
        r.err
    );
    assert_eq!(e.mock.ranges(BIG), vec![None]);
    assert_complete(&e.dest);
}

/// Lists of the API requests the mock saw (paths only).
fn api_hits(e: &Env) -> Vec<String> {
    e.mock
        .hits()
        .into_iter()
        .filter(|h| h.path.starts_with("/api/"))
        .map(|h| h.path)
        .collect()
}

#[test]
fn another_revision_into_a_pinned_folder_is_refused_naming_both_commits() {
    let e = env();
    assert_eq!(run(&e, &[]).code, 0);
    e.mock.set_sha("c0mmit2"); // a newer commit exists
    // Asking again for "main" (what the first run asked for) keeps the pinned commit...
    let r = run(&e, &["--revision", "main"]);
    assert_eq!(r.code, 0);
    assert!(r.err.contains("already complete"), "{}", r.err);
    // ...but another revision would mix two commits in one folder: refused.
    let r = run(&e, &["--revision", "c0mmit2"]);
    assert_eq!(r.code, 2);
    assert!(r.err.contains("at commit c0mmit1"), "{}", r.err);
    assert!(r.err.contains("is commit c0mmit2"), "{}", r.err);
    assert!(r.err.contains("remove the folder"), "{}", r.err);
    assert_complete(&e.dest); // untouched
    // Without --revision the pinned commit is kept: nothing to do.
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(r.err.contains("already complete"), "{}", r.err);
}

#[test]
fn a_damaged_or_empty_manifest_is_recovered_by_re_checking_what_is_on_disk() {
    let e = env();
    // First run: two files complete, BIG half done (network gives up).
    e.mock
        .script(BIG, vec![Do::DropAfter(1_000_000), Do::Status(500)]);
    assert_eq!(run(&e, &[]).code, 4);
    // Power cut: an empty manifest; and one finished file was damaged on disk.
    std::fs::write(e.dest.join(".rv-pull.json"), b"").unwrap();
    let cfg = e.dest.join("config.json");
    let mut bad = std::fs::read(&cfg).unwrap();
    bad[0] ^= 1;
    std::fs::write(&cfg, bad).unwrap();
    e.mock.script(BIG, vec![Do::Serve]);
    let before = e.mock.ranges("sub/tokenizer.bin").len();
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(
        r.err.contains("re-checking every file on disk"),
        "{}",
        r.err
    );
    // The intact file is re-hashed, not fetched again; the damaged one is replaced; the
    // .part resumes where it was.
    assert!(
        r.err
            .contains("sub/tokenizer.bin  195.3 KiB  already there, sha256 ok"),
        "{}",
        r.err
    );
    assert_eq!(e.mock.ranges("sub/tokenizer.bin").len(), before);
    assert!(
        r.err
            .contains("config.json: the copy on disk does not match"),
        "{}",
        r.err
    );
    assert_eq!(
        e.mock.ranges(BIG).last().unwrap().as_deref(),
        Some("bytes=1000000-")
    );
    assert_complete(&e.dest);
}

#[test]
fn a_second_pull_into_the_same_folder_is_refused_while_the_first_runs() {
    let e = env();
    std::fs::create_dir_all(&e.dest).unwrap();
    let lock = std::fs::File::create(e.dest.join(".rv-pull.lock")).unwrap();
    lock.lock().unwrap(); // "the first pull"
    let r = run(&e, &[]);
    assert_eq!(r.code, 2);
    assert!(r.err.contains("another rv-pull is filling"), "{}", r.err);
    assert!(e.mock.ranges(BIG).is_empty());
    drop(lock);
    assert_eq!(run(&e, &[]).code, 0);
    assert_complete(&e.dest);
}

#[test]
fn a_416_or_a_206_at_the_wrong_offset_restarts_the_file_correctly() {
    let e = env();
    e.mock.script(
        BIG,
        vec![Do::DropAfter(1_000_000), Do::Status(416), Do::Serve],
    );
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(r.err.contains("refused the resume range"), "{}", r.err);
    assert_complete(&e.dest);

    let e = env();
    e.mock.script(
        BIG,
        vec![Do::DropAfter(1_000_000), Do::WrongOffset, Do::Serve],
    );
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(r.err.contains("resumed at the wrong offset"), "{}", r.err);
    assert_complete(&e.dest);
}

#[test]
fn a_file_level_401_or_403_is_about_access_not_the_folder() {
    for code in [401, 403] {
        let e = env();
        e.mock.script(BIG, vec![Do::Status(code)]);
        let r = run(&e, &[]);
        assert_eq!(r.code, 3, "{code}");
        assert!(
            r.err.contains(&format!(
                "access to openvino_model.bin was refused (HTTP {code}"
            )),
            "{}",
            r.err
        );
        assert!(r.err.contains("private or gated"), "{}", r.err);
        assert!(!r.err.contains("rerun"), "{}", r.err);
    }
}

#[test]
fn a_small_file_with_the_wrong_content_fails_its_git_sha1() {
    let e = env();
    e.mock.script("config.json", vec![Do::Corrupt]);
    let r = run(&e, &[]);
    assert_eq!(r.code, 5);
    assert!(
        r.err
            .contains("config.json does not match Hugging Face's git sha1"),
        "{}",
        r.err
    );
}

#[test]
fn control_characters_from_the_network_are_escaped_before_printing() {
    let e = env();
    e.mock.list_extra("evil\u{1b}[2Jname.bin", 10);
    e.mock.api_status(None);
    let r = run(&e, &[]);
    assert_ne!(r.code, 0);
    assert!(!r.err.contains('\u{1b}'), "raw escape printed: {:?}", r.err);
    assert!(r.err.contains("evil\\u{1b}[2Jname.bin"), "{}", r.err);
}

#[cfg(unix)]
#[test]
fn ctrl_c_while_data_is_flowing_stops_cleanly_and_resumes() {
    let e = env();
    // 2 KiB every 20 ms: data keeps arriving the whole time, no stall.
    e.mock.script(
        BIG,
        vec![
            Do::Trickle(2000, 2048, Duration::from_millis(20)),
            Do::Serve,
        ],
    );
    let mut child = cmd(&e, &[])
        .env("RV_PULL_STALL_SECS", "30")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for_part(&e, &mut child, 100_000);
    interrupt(&child);
    let o = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(7), "{err}");
    assert!(err.contains("interrupted: "), "{err}");
    let kept = std::fs::metadata(part(&e)).unwrap().len();
    assert!(kept >= 100_000 && kept < BIG_LEN as u64);
    assert_eq!(run(&e, &[]).code, 0);
    assert_eq!(
        e.mock.ranges(BIG).last().unwrap().as_deref(),
        Some(format!("bytes={kept}-").as_str())
    );
    assert_complete(&e.dest);
    assert_eq!(api_hits(&e).len(), 2);
}

/// The newest modification time of the `*.rs` files under `dir` (recursively). Only sources
/// count: an editor's swap file or a stray note must not make a fresh rv look stale.
fn newest_mtime(dir: &Path) -> std::time::SystemTime {
    let mut newest = std::time::UNIX_EPOCH;
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let m = e.metadata().unwrap();
        if m.is_dir() {
            newest = newest.max(newest_mtime(&e.path()));
        } else if e.path().extension().is_some_and(|x| x == "rs") {
            newest = newest.max(m.modified().unwrap());
        }
    }
    newest
}

/// The real `rv` next to the real `rv-pull`, copied together into `dir/bin`.
///
/// `rv` comes from the same target directory. In the gate (`cargo test -p rv -p rv-pull`) cargo
/// builds every binary of both packages before any test runs, so it is current. Run alone
/// (`cargo test -p rv-pull`), it may be missing — then this says so on stderr and returns `None`
/// (shown with `--nocapture`; the gate never takes this path) — or older than its sources, which
/// fails the test instead of silently testing a stale rv.
fn real_rv_next_to_rv_pull(dir: &Path) -> Option<PathBuf> {
    let rv = Path::new(env!("CARGO_BIN_EXE_rv-pull"))
        .with_file_name(format!("rv{}", std::env::consts::EXE_SUFFIX));
    if !rv.is_file() {
        eprintln!(
            "SKIPPED real-rv test: {} was not built in this run — run `cargo test -p rv -p rv-pull`",
            rv.display()
        );
        return None;
    }
    let rv_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../rv/src");
    let built = std::fs::metadata(&rv).unwrap().modified().unwrap();
    assert!(
        built >= newest_mtime(&rv_src),
        "{} is older than the newest *.rs under tools/rv/src — stale; run `cargo test -p rv -p rv-pull`",
        rv.display()
    );
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::copy(&rv, bin.join("rv")).unwrap();
    std::fs::copy(env!("CARGO_BIN_EXE_rv-pull"), bin.join("rv-pull")).unwrap();
    Some(bin.join("rv"))
}

/// `rv pull o/r --no-add` (real rv, real rv-pull) against the mock, with a scratch config.
fn rv_pull_cmd(e: &Env, rv: &Path) -> (Command, PathBuf) {
    rv_cmd(e, rv, &["pull", "o/r", "--no-add"])
}

/// The real rv with `args`, the scratch config `dir/c.config.json` and the mock Hub.
fn rv_cmd(e: &Env, rv: &Path, args: &[&str]) -> (Command, PathBuf) {
    let models = e.dir.path().join("models");
    let cfg = e.dir.path().join("c.config.json");
    std::fs::write(
        &cfg,
        serde_json::json!({"port": 1, "models_dir": models}).to_string(),
    )
    .unwrap();
    let mut c = Command::new(rv);
    c.args(args)
        .env("RUSTEDVINO_CONFIG", &cfg)
        .env("NO_COLOR", "1")
        .env("HF_ENDPOINT", &e.mock.endpoint)
        .env("RV_PULL_STALL_SECS", "1")
        .env("RV_PULL_RETRIES", "1")
        .env("RV_PULL_BACKOFF_MS", "10")
        .env_remove("RV_PULL_RERUN")
        .env_remove("HTTPS_PROXY")
        .env_remove("https_proxy")
        .env_remove("ALL_PROXY")
        .stdin(Stdio::null());
    (c, models.join("r"))
}

#[test]
fn real_rv_drives_real_rv_pull_through_resolve_dest_and_the_rerun_line() {
    let e = env();
    let Some(rv) = real_rv_next_to_rv_pull(e.dir.path()) else {
        return;
    };
    let rv_run = || {
        let o = rv_pull_cmd(&e, &rv).0.output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr).into_owned();
        eprintln!("--- rv exit {:?} ---\n{err}", o.status.code());
        (
            o.status.code(),
            err,
            String::from_utf8_lossy(&o.stdout).into_owned(),
        )
    };
    // The network gives up half way: exit 4 and exactly one rerun line, naming `rv pull`.
    e.mock.script(
        BIG,
        vec![Do::DropAfter(1_000_000), Do::Status(500), Do::Status(500)],
    );
    let (code, err, _) = rv_run();
    assert_eq!(code, Some(4));
    assert_eq!(err.matches("rerun").count(), 1, "{err}");
    assert!(
        err.contains("rerun `rv pull o/r --no-add` to continue where it stopped"),
        "{err}"
    );
    // rv asked rv-pull where the folder goes (--resolve) and handed it over with --dest.
    let dest = e.dir.path().join("models").join("r");
    assert!(dest.join(format!("{BIG}.part")).exists());
    // rv list reads rv-pull's real manifest: the half-pulled folder is marked.
    let rv_list = || {
        let o = rv_cmd(&e, &rv, &["list"]).0.output().unwrap();
        String::from_utf8_lossy(&o.stdout).into_owned()
    };
    let listed = rv_list();
    assert!(
        listed.contains("r  incomplete — rerun `rv pull o/r`"),
        "{listed}"
    );
    // The rerun resumes and finishes; rv prints the next step.
    e.mock.script(BIG, vec![Do::Serve]);
    let (code, err, out) = rv_run();
    assert_eq!(code, Some(0), "{err}");
    assert!(err.contains("resuming:"), "{err}");
    assert!(out.contains("next: rv add"), "{out}");
    assert_complete(&dest);
    let listed = rv_list();
    assert!(!listed.contains("incomplete"), "{listed}");
}

/// `timeout`, a systemd stop and a closed terminal signal the whole process group: rv-pull then
/// gets the signal twice (directly and forwarded by rv) and must still stop cleanly, with the
/// interrupted line and the rerun line naming `rv pull`.
#[cfg(unix)]
#[test]
fn a_signal_to_the_whole_rv_pull_group_still_ends_with_the_rerun_line() {
    use std::os::unix::process::CommandExt as _;
    for sig in ["TERM", "HUP"] {
        let e = env();
        let Some(rv) = real_rv_next_to_rv_pull(e.dir.path()) else {
            return;
        };
        e.mock.script(
            BIG,
            vec![
                Do::Trickle(2000, 2048, Duration::from_millis(20)),
                Do::Serve,
            ],
        );
        let (mut c, dest) = rv_pull_cmd(&e, &rv);
        let mut child = c
            .env("RV_PULL_STALL_SECS", "30")
            .process_group(0)
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let t = Instant::now();
        while std::fs::metadata(dest.join(format!("{BIG}.part"))).map_or(0, |m| m.len()) < 100_000 {
            assert!(child.try_wait().unwrap().is_none(), "rv ended early");
            assert!(t.elapsed() < Duration::from_secs(20), "no progress");
            std::thread::sleep(Duration::from_millis(20));
        }
        let st = Command::new("kill")
            .args([&format!("-{sig}"), "--", &format!("-{}", child.id())])
            .status()
            .unwrap();
        assert!(st.success());
        let o = child.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(7), "{sig}: {err}");
        assert!(err.contains("interrupted: "), "{sig}: {err}");
        assert!(
            err.contains("rerun `rv pull o/r --no-add` to continue where it stopped"),
            "{sig}: {err}"
        );
        assert_eq!(err.matches("rerun").count(), 1, "{sig}: {err}");
    }
}

/// Linux: `Some(true)` when every thread of `pid` is asleep (state `S`), `Some(false)` when one is
/// running, runnable or in I/O (or a thread could not be read: it may just have ended); `None`
/// when `/proc` does not describe the process (another Unix).
#[cfg(unix)]
fn all_threads_asleep(pid: u32) -> Option<bool> {
    let tasks = std::fs::read_dir(format!("/proc/{pid}/task")).ok()?;
    let mut seen = false;
    for t in tasks {
        let Some(stat) = t
            .ok()
            .and_then(|t| std::fs::read_to_string(t.path().join("stat")).ok())
        else {
            return Some(false);
        };
        // The state follows the parenthesised command name, which may itself hold spaces.
        let state = stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().next());
        if state != Some("S") {
            return Some(false);
        }
        seen = true;
    }
    Some(seen)
}

/// Linux: whether a SIGINT is still pending for `pid` (shared or for any of its threads), i.e.
/// not yet delivered to a handler. `None` when `/proc` cannot tell.
#[cfg(unix)]
fn sigint_pending(pid: u32) -> Option<bool> {
    const SIGINT_BIT: u64 = 1 << (2 - 1);
    let masks = |status: &str, key: &str| -> Option<u64> {
        let line = status.lines().find(|l| l.starts_with(key))?;
        u64::from_str_radix(line[key.len()..].trim(), 16).ok()
    };
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let mut pending = masks(&status, "ShdPnd:")?;
    for t in std::fs::read_dir(format!("/proc/{pid}/task"))
        .ok()?
        .flatten()
    {
        if let Ok(s) = std::fs::read_to_string(t.path().join("status")) {
            pending |= masks(&s, "SigPnd:").unwrap_or(0);
        }
    }
    Some(pending & SIGINT_BIT != 0)
}

/// Waits (at most 10 s) until `cond` holds on two reads 20 ms apart; `false` when `cond` cannot
/// be read at all (`None`, no `/proc`), so the caller falls back to a fixed pause. `what` names the
/// wait in the panic when it times out.
#[cfg(unix)]
fn settles(what: &str, mut cond: impl FnMut() -> Option<bool>) -> bool {
    let t = Instant::now();
    let mut streak = 0;
    while t.elapsed() < Duration::from_secs(10) {
        match cond() {
            None => return false,
            Some(true) => streak += 1,
            Some(false) => streak = 0,
        }
        if streak >= 2 {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("{what}: did not settle in 10 s");
}

/// A second Ctrl-C means "now": exit 7 at once, without the clean-stop lines; the `.part` it
/// leaves still resumes.
///
/// Two races made this flaky under load (reproduced 1 in 25 with 24 CPU hogs on 8 cores):
/// - The `.part` reaches 1 MB right after rv-pull's last `write`, *before* its stop check for
///   that chunk. A first SIGINT landing in that gap is seen at once and the clean stop runs
///   before the second one is sent. So the first SIGINT waits until every rv-pull thread is
///   asleep (the main thread back in its 10 s stop poll, the reader blocked on the socket).
/// - Two SIGINTs that are both pending before rv-pull is scheduled merge into one (standard
///   signals do not queue). So the second waits until the first is no longer pending.
///
/// Without `/proc` (other Unixes) both waits fall back to a fixed pause.
#[cfg(unix)]
#[test]
fn a_second_ctrl_c_exits_at_once_and_the_part_still_resumes() {
    let e = env();
    // Hold the connection open after 1 MB. With no data flowing, the clean stop waits for the
    // next stop poll — here 10 s (RV_PULL_POLL_MS) instead of 200 ms — so the second SIGINT
    // lands long before it.
    e.mock.script(
        BIG,
        vec![
            Do::StallAfter(1_000_000, Duration::from_secs(20)),
            Do::Serve,
        ],
    );
    let mut child = cmd(&e, &[])
        .env("RV_PULL_STALL_SECS", "30")
        .env("RV_PULL_POLL_MS", "10000")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for_part(&e, &mut child, 1_000_000);
    let pid = child.id();
    if !settles("every rv-pull thread asleep before SIGINT 1", || {
        all_threads_asleep(pid)
    }) {
        std::thread::sleep(Duration::from_millis(300));
    }
    assert!(child.try_wait().unwrap().is_none(), "rv-pull ended early");
    let t0 = Instant::now();
    interrupt(&child);
    if !settles("SIGINT 1 no longer pending before SIGINT 2", || {
        sigint_pending(pid).map(|p| !p)
    }) {
        std::thread::sleep(Duration::from_millis(300));
    }
    interrupt(&child);
    let o = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(7), "{err}");
    assert!(!err.contains("interrupted"), "the clean stop ran: {err}");
    assert!(
        t0.elapsed() < Duration::from_secs(9),
        "exited by the second SIGINT, not at the 10 s poll"
    );
    let kept = std::fs::metadata(part(&e)).unwrap().len();
    assert!(kept > 0, "a .part is left");
    assert_eq!(run(&e, &[]).code, 0);
    assert_eq!(
        e.mock.ranges(BIG).last().unwrap().as_deref(),
        Some(format!("bytes={kept}-").as_str())
    );
    assert_complete(&e.dest);
}

#[cfg(unix)]
#[test]
fn sigterm_or_sighup_while_data_is_flowing_stop_cleanly_like_ctrl_c() {
    for sig in ["TERM", "HUP"] {
        let e = env();
        e.mock.script(
            BIG,
            vec![
                Do::Trickle(2000, 2048, Duration::from_millis(20)),
                Do::Serve,
            ],
        );
        let mut child = cmd(&e, &[])
            .env("RV_PULL_STALL_SECS", "30")
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        wait_for_part(&e, &mut child, 100_000);
        let st = Command::new("kill")
            .args([&format!("-{sig}"), &child.id().to_string()])
            .status()
            .unwrap();
        assert!(st.success());
        let o = child.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(7), "{sig}: {err}");
        assert!(err.contains("interrupted: "), "{sig}: {err}");
        assert!(err.contains("to continue where it stopped"), "{sig}: {err}");
        let kept = std::fs::metadata(part(&e)).unwrap().len();
        assert_eq!(run(&e, &[]).code, 0, "{sig}");
        assert_eq!(
            e.mock.ranges(BIG).last().unwrap().as_deref(),
            Some(format!("bytes={kept}-").as_str())
        );
        assert_complete(&e.dest);
    }
}

// ---- the user catalog (rv-pull-catalog.json next to the config) ----

// `mine` still carries `add_args`, a key the format had until 2026-11-20: an older user file
// must keep loading (one warning), not stop the pull.

const USER_CAT: &str = r#"{"version":1,"models":[
  {"id":"qwen3-0.6b","repo":"o/r","folder":"q","kind":"text_gen","size_gb":0.01,"licence":"mit"},
  {"id":"mine","repo":"o/r","folder":"mine-folder","kind":"text_gen","size_gb":0.01,
   "licence":"apache-2.0","add_args":["--vram-gb","1"]}]}"#;

/// rv-pull alone with `args`, the mock Hub and no `RUSTEDVINO_CONFIG` unless `config` is given.
fn alone(e: &Env, args: &[&str], config: Option<&Path>) -> (i32, String, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_rv-pull"));
    c.args(args)
        .env("HF_ENDPOINT", &e.mock.endpoint)
        .env("RV_PULL_RETRIES", "1")
        .env("RV_PULL_BACKOFF_MS", "10")
        .env_remove("RV_PULL_RERUN")
        .env_remove("RUSTEDVINO_CONFIG")
        .stdin(Stdio::null());
    if let Some(cfg) = config {
        c.env("RUSTEDVINO_CONFIG", cfg);
    }
    let o = c.output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    eprintln!("--- rv-pull {args:?} exit {:?} ---\n{err}", o.status.code());
    (
        o.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        err,
    )
}

#[test]
fn a_user_catalog_entry_is_pulled_and_overrides_a_builtin_one_with_one_note() {
    let e = env();
    let cat = e.dir.path().join("my-catalog.json");
    std::fs::write(&cat, USER_CAT).unwrap();
    let cat_s = cat.display().to_string();
    let dest = e.dest.display().to_string();
    let (code, _, err) = alone(
        &e,
        &["mine", "--dest", &dest, "--catalog-file", &cat_s],
        None,
    );
    assert_eq!(code, 0, "{err}");
    assert!(
        err.contains("mine: o/r (licence apache-2.0; your entry in "),
        "{err}"
    );
    assert_eq!(err.matches("note: ").count(), 1, "{err}");
    assert!(
        err.contains(&format!(
            "note: {cat_s} overrides the built-in catalog entry qwen3-0.6b"
        )),
        "{err}"
    );
    assert_eq!(err.matches("warning: ").count(), 1, "{err}");
    assert!(
        err.contains(&format!(
            "warning: {cat_s}: unknown key 'add_args' in entry 'mine', ignored"
        )),
        "{err}"
    );
    assert_complete(&e.dest);
    // --resolve is rv's machine interface: the user's folder, no note.
    let (code, out, err) = alone(
        &e,
        &["qwen3-0.6b", "--resolve", "--catalog-file", &cat_s],
        None,
    );
    assert_eq!(code, 0, "{err}");
    assert!(err.is_empty(), "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["repo"], "o/r");
    assert_eq!(v["folder"], "q");
    assert!(v.get("user").is_none(), "--resolve JSON unchanged: {out}");
    assert!(
        v.get("add_args").is_none(),
        "add_args left the format: {out}"
    );
}

#[test]
fn list_shows_every_builtin_entry_in_aligned_columns() {
    let e = env();
    let (code, out, err) = alone(&e, &["--list"], None);
    assert_eq!(code, 0, "{err}");
    let c = rv_pull::catalog::Catalog::builtin().unwrap();
    let mut lines = out.lines();
    let header = lines.next().unwrap();
    let col = |name: &str| {
        header
            .find(name)
            .unwrap_or_else(|| panic!("{name}: {header}"))
    };
    let (size_end, kind, licence, revision, repo) = (
        col("SIZE") + "SIZE".len(),
        col("KIND"),
        col("LICENCE"),
        col("REVISION"),
        col("REPO"),
    );
    let rows: Vec<&str> = lines.take(c.models.len()).collect();
    assert_eq!(rows.len(), c.models.len(), "{out}");
    for (row, m) in rows.iter().zip(&c.models) {
        assert!(row.starts_with(&format!("{} ", m.id)), "{row}");
        // SIZE is right-aligned under its header; the others start under theirs.
        assert!(
            row[..size_end].ends_with(&format!(" {:.2} GB", m.size_gb)),
            "{row}\n{header}"
        );
        assert!(
            row[kind..].starts_with(&format!("{} ", m.kind)),
            "{row}\n{header}"
        );
        assert!(
            row[licence..].starts_with(&format!("{} ", m.licence)),
            "{row}\n{header}"
        );
        let pin = m.revision.as_deref().unwrap();
        assert!(row[revision..].starts_with(&pin[..8]), "{row}\n{header}");
        assert_eq!(&row[repo..], m.repo, "{row}\n{header}");
    }
}

#[test]
fn the_file_next_to_rustedvino_config_is_read_and_list_marks_its_entries() {
    let e = env();
    let cfg = e.dir.path().join("config.json");
    // Not a valid server config: rv-pull must never parse it.
    std::fs::write(&cfg, "not json at all").unwrap();
    std::fs::write(e.dir.path().join("rv-pull-catalog.json"), USER_CAT).unwrap();
    let (code, out, err) = alone(&e, &["--list"], Some(&cfg));
    assert_eq!(code, 0, "{err}");
    let line = |id: &str| {
        out.lines()
            .find(|l| l.starts_with(&format!("{id} ")))
            .unwrap_or_else(|| panic!("{id} not listed: {out}"))
            .to_owned()
    };
    assert!(line("qwen3-0.6b").ends_with("o/r  [user]"), "{out}");
    assert!(line("mine").ends_with("[user]"), "{out}");
    assert!(!line("e5-large").contains("[user]"), "{out}");
    assert!(out.contains("[user] = from "), "{out}");
    assert!(
        err.contains("overrides the built-in catalog entry qwen3-0.6b"),
        "{err}"
    );
    // --list --json keeps the catalog format (no marks).
    let (code, out, _) = alone(&e, &["--list", "--json"], Some(&cfg));
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(v.get("user").is_none());
    let builtin = rv_pull::catalog::Catalog::builtin().unwrap().models.len();
    assert_eq!(
        v["models"].as_array().unwrap().len(),
        builtin + 1,
        "{builtin} built-in, 1 replaced, 1 added"
    );
    // No file next to the config: ignored, built-in catalog only.
    let other = e.dir.path().join("elsewhere");
    std::fs::create_dir(&other).unwrap();
    let (code, out, err) = alone(&e, &["--list"], Some(&other.join("config.json")));
    assert_eq!(code, 0, "{err}");
    assert!(!out.contains("[user]") && err.is_empty(), "{out}{err}");
}

#[test]
fn an_invalid_or_missing_catalog_file_is_exit_2_in_one_sentence_naming_it() {
    let e = env();
    let dest = e.dest.display().to_string();
    for (text, why) in [
        ("{", "is not valid (catalog JSON: "),
        (
            r#"{"version":1,"models":[{"id":"x","repo":"o/r"}]}"#,
            "is not valid (catalog JSON: ",
        ),
        (
            r#"{"version":1,"models":[{"id":"x","repo":"o/r/x","kind":"t","size_gb":1,"licence":"m"}]}"#,
            "is not valid (catalog: 'o/r/x' is not an org/repo)",
        ),
        (
            r#"{"version":2,"models":[]}"#,
            "is not valid (catalog version 2",
        ),
    ] {
        let cat = e.dir.path().join("bad.json");
        std::fs::write(&cat, text).unwrap();
        let cat_s = cat.display().to_string();
        let (code, out, err) = alone(
            &e,
            &["mine", "--dest", &dest, "--catalog-file", &cat_s],
            None,
        );
        assert_eq!(code, 2, "{text}: {err}");
        assert!(out.is_empty());
        assert_eq!(err.lines().count(), 1, "one sentence: {err}");
        assert!(
            err.starts_with(&format!("error: the catalog file {cat_s} {why}")),
            "{text}: {err}"
        );
        assert!(
            err.trim_end().ends_with("; fix it or move it away"),
            "{err}"
        );
        // The same for --list and --resolve.
        assert_eq!(alone(&e, &["--list", "--catalog-file", &cat_s], None).0, 2);
        assert!(!e.dest.exists(), "nothing written");
    }
    let gone = e.dir.path().join("gone.json").display().to_string();
    let (code, _, err) = alone(
        &e,
        &["mine", "--dest", &dest, "--catalog-file", &gone],
        None,
    );
    assert_eq!(code, 2);
    assert!(
        err.starts_with(&format!("error: cannot read the catalog file {gone}: ")),
        "{err}"
    );
    assert!(e.mock.hits().is_empty(), "no network for a bad catalog");
}

#[test]
fn real_rv_hands_the_catalog_file_next_to_its_config_to_rv_pull() {
    let e = env();
    let Some(rv) = real_rv_next_to_rv_pull(e.dir.path()) else {
        return;
    };
    // No catalog file: `mine` is unknown (exit 3) — a missing file is simply not passed.
    let (mut c, _) = rv_cmd(&e, &rv, &["pull", "mine", "--no-add"]);
    let o = c.output().unwrap();
    assert_eq!(
        o.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    // With rv-pull-catalog.json next to the config: --resolve, --dest and --list all see it.
    std::fs::write(e.dir.path().join("rv-pull-catalog.json"), USER_CAT).unwrap();
    let (mut c, _) = rv_cmd(&e, &rv, &["pull", "qwen3-0.6b", "--no-add"]);
    let o = c.output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    let out = String::from_utf8_lossy(&o.stdout);
    eprintln!("--- rv pull exit {:?} ---\n{err}", o.status.code());
    assert_eq!(o.status.code(), Some(0), "{err}");
    assert_eq!(
        err.matches("overrides the built-in catalog entry").count(),
        1,
        "{err}"
    );
    assert_complete(&e.dir.path().join("models").join("q"));
    assert!(out.contains("next: rv add q"), "{out}");
    let (mut c, _) = rv_cmd(&e, &rv, &["pull", "mine", "--no-add"]);
    let o = c.output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "{err}");
    // The old `add_args` key: one warning per `rv pull` (the --resolve call stays quiet), and
    // the suggested line is the bare `rv add <folder>`.
    assert_eq!(
        err.matches("unknown key 'add_args' in entry 'mine'")
            .count(),
        1,
        "{err}"
    );
    assert!(
        String::from_utf8_lossy(&o.stdout)
            .lines()
            .any(|l| l == "next: rv add mine-folder"),
        "{}",
        String::from_utf8_lossy(&o.stdout)
    );
    let (mut c, _) = rv_cmd(&e, &rv, &["pull", "--list"]);
    let o = c.output().unwrap();
    assert!(String::from_utf8_lossy(&o.stdout).contains("[user]"));
}

/// The unknown-name hint names `rv-pull --list` alone and `rv pull --list` under rv (which
/// sets `RV_PULL_RERUN` on its `--resolve` call); `--list NAME` is a usage error.
#[test]
fn the_unknown_name_hint_and_list_with_a_name() {
    let run = |rerun: Option<&str>, args: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_rv-pull"));
        c.args(args)
            .env("HF_ENDPOINT", "http://127.0.0.1:9")
            .env_remove("RV_PULL_RERUN")
            .env_remove("RUSTEDVINO_CONFIG")
            .stdin(Stdio::null());
        if let Some(r) = rerun {
            c.env("RV_PULL_RERUN", r);
        }
        let o = c.output().unwrap();
        (
            o.status.code(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        )
    };
    let (code, err) = run(None, &["nosuch"]);
    assert_eq!(code, Some(3), "{err}");
    assert!(
        err.contains(
            "error: 'nosuch' is not in the catalog; `rv-pull --list` shows the curated models, \
             or give any Hugging Face org/repo\n"
        ) && !err.contains("rv pull"),
        "{err}"
    );
    let (code, err) = run(Some("rv pull nosuch"), &["--resolve", "nosuch"]);
    assert_eq!(code, Some(3), "{err}");
    assert!(
        err.contains(
            "error: 'nosuch' is not in the catalog; `rv pull --list` shows the curated models, \
             or give any Hugging Face org/repo\n"
        ) && !err.contains("rv-pull --"),
        "{err}"
    );
    let (code, err) = run(None, &["--list", "qwen3-0.6b"]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("cannot be used with"), "{err}");
}

/// A `.part` already at full size (killed after the last byte, before the rename) is
/// only verified, and both lines say so instead of "continues at X of X" / "resumed at X".
#[test]
fn a_full_size_part_is_only_verified_and_says_so() {
    let e = env();
    e.mock
        .script(BIG, vec![Do::DropAfter(100_000), Do::Status(500)]);
    assert_eq!(run(&e, &[]).code, 4);
    let big = files().into_iter().find(|f| f.path == BIG).unwrap();
    std::fs::write(part(&e), &big.data).unwrap();
    e.mock.script(BIG, vec![Do::Serve]);
    let asked = e.mock.ranges(BIG).len();
    let r = run(&e, &[]);
    assert_eq!(r.code, 0);
    assert!(
        r.err.contains(&format!(
            "resuming: 2 of 3 files already complete; {BIG} is fully downloaded, verifying"
        )),
        "{}",
        r.err
    );
    let ok = r
        .err
        .lines()
        .find(|l| l.starts_with(&format!("  ok  {BIG}  ")))
        .unwrap_or_else(|| panic!("no ok line: {}", r.err));
    assert!(ok.ends_with(" ok (was fully downloaded)"), "{ok}");
    assert!(
        !r.err.contains("continues at") && !r.err.contains("resumed at"),
        "{}",
        r.err
    );
    assert_eq!(
        e.mock.ranges(BIG).len(),
        asked,
        "nothing was downloaded again"
    );
    assert_complete(&e.dest);
}

/// A host name that does not resolve gives a plain retry line, and the final message
/// keeps the resolver's own words after the plain phrase.
#[test]
fn a_dns_failure_retries_with_a_plain_line_and_ends_with_exit_4() {
    let e = env();
    let o = cmd(&e, &[])
        .env("HF_ENDPOINT", "http://rv-pull-test.invalid")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(4), "{err}");
    assert!(
        err.contains("  retry  rv-pull-test.invalid (no network (DNS lookup failed)), attempt 2"),
        "{err}"
    );
    assert!(
        err.contains(
            "could not reach rv-pull-test.invalid (no network (DNS lookup failed); the last error: "
        ),
        "{err}"
    );
    let retries: Vec<&str> = err.lines().filter(|l| l.starts_with("  retry")).collect();
    assert_eq!(retries.len(), 3, "{err}");
    for l in retries {
        assert!(
            !l.contains("lookup address"),
            "the raw error in a retry line: {l}"
        );
    }
}

/// Nothing listening on the port: "connection refused (nothing listening)".
#[test]
fn connection_refused_retries_with_a_plain_line() {
    let e = env();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let o = cmd(&e, &[])
        .env("HF_ENDPOINT", format!("http://127.0.0.1:{port}"))
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(4), "{err}");
    assert!(
        err.contains(&format!(
            "  retry  127.0.0.1:{port} (connection refused (nothing listening)), attempt 2"
        )),
        "{err}"
    );
}

/// A TCP forwarder to `to` that can be closed: after `close`, its port refuses connections.
struct Gate {
    endpoint: String,
    open: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Gate {
    fn start(to: &str) -> Self {
        use std::sync::atomic::Ordering;
        let to = to.trim_start_matches("http://").to_owned();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let open = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let flag = std::sync::Arc::clone(&open);
        std::thread::spawn(move || {
            while flag.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((c, _)) => {
                        c.set_nonblocking(false).unwrap();
                        let s = std::net::TcpStream::connect(&to).unwrap();
                        let (mut c2, mut s2) = (c.try_clone().unwrap(), s.try_clone().unwrap());
                        let (mut c, mut s) = (c, s);
                        std::thread::spawn(move || std::io::copy(&mut c, &mut s));
                        std::thread::spawn(move || std::io::copy(&mut s2, &mut c2));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(10)),
                }
            }
            // The listener drops here: the port now refuses connections.
        });
        Self { endpoint, open }
    }

    fn close(&self) {
        self.open.store(false, std::sync::atomic::Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Plain network errors on the file path: the network goes away mid-file; the file's retry lines are plain and
/// the exit-4 message gives the plain phrase, then the library's words.
#[cfg(unix)]
#[test]
fn a_network_lost_mid_file_gives_plain_retry_lines_and_exit_4() {
    let e = env();
    e.mock.script(
        BIG,
        vec![Do::StallAfter(100_000, Duration::from_secs(5)), Do::Serve],
    );
    let gate = Gate::start(&e.mock.endpoint);
    let mut child = cmd(&e, &[])
        .env("HF_ENDPOINT", &gate.endpoint)
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for_part(&e, &mut child, 100_000);
    gate.close();
    let o = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(4), "{err}");
    let want = format!("  retry  {BIG}: connection refused (nothing listening)");
    assert!(err.lines().any(|l| l == want), "{err}");
    assert!(
        err.contains(&format!(
            "gave up on {BIG} after 4 tries (connection refused (nothing listening); the last \
             error: "
        )),
        "{err}"
    );
}

// ---- the catalog's revision pin (a curated entry pulls the commit it pins) ----

const PIN: &str = "1111111111111111111111111111111111111111";
const NEWER: &str = "2222222222222222222222222222222222222222";

/// An env whose mock serves `o/r` at commit `sha` (40 hex digits, as the pin needs).
fn env_at(sha: &str) -> Env {
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("models").join("r");
    Env {
        mock: Mock::start(files(), sha),
        dir,
        dest,
    }
}

/// Writes a catalog file with one `q` entry for `o/r`, pinned to `pin` (or unpinned).
fn pin_catalog(e: &Env, pin: Option<&str>) -> String {
    let rev = pin.map_or(String::new(), |p| format!(r#""revision":"{p}","#));
    let cat = e.dir.path().join("pins.json");
    std::fs::write(
        &cat,
        format!(
            r#"{{"version":1,"models":[{{"id":"q","repo":"o/r",{rev}"kind":"text_gen",
            "size_gb":0.01,"licence":"mit"}}]}}"#
        ),
    )
    .unwrap();
    cat.display().to_string()
}

/// `rv-pull q --dest <dest> --catalog-file <cat> <extra>`.
fn pull_q(e: &Env, cat: &str, extra: &[&str]) -> (i32, String) {
    let dest = e.dest.display().to_string();
    let mut args = vec!["q", "--dest", &dest, "--catalog-file", cat];
    args.extend_from_slice(extra);
    let (code, _, err) = alone(e, &args, None);
    (code, err)
}

fn manifest_sha(dest: &Path) -> String {
    let m: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dest.join(".rv-pull.json")).unwrap()).unwrap();
    m["sha"].as_str().unwrap().to_owned()
}

#[test]
fn a_pinned_entry_pulls_its_commit_even_after_main_moved_on() {
    let e = env_at(PIN);
    e.mock.set_sha(NEWER); // main moved after the catalog was pinned
    let cat = pin_catalog(&e, Some(PIN));
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 0, "{err}");
    assert_complete(&e.dest);
    assert_eq!(manifest_sha(&e.dest), PIN);
    let api = api_hits(&e);
    assert_eq!(api.len(), 1, "{api:?}");
    assert!(api[0].contains(&format!("/revision/{PIN}?")), "{api:?}");
    assert!(!err.contains("note: --revision"), "{err}");
    // --resolve shows the pin (the full sha), --list the short one.
    let (code, out, _) = alone(&e, &["q", "--resolve", "--catalog-file", &cat], None);
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["revision"], PIN);
    let (code, out, _) = alone(&e, &["--list", "--catalog-file", &cat], None);
    assert_eq!(code, 0);
    let row = out.lines().find(|l| l.starts_with("q ")).unwrap();
    assert!(row.contains("  11111111  o/r  [user]"), "{out}");
    // Rerun: the pinned commit is complete, nothing to do.
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 0, "{err}");
    assert!(err.contains("already complete"), "{err}");
}

#[test]
fn revision_overrides_the_pin_with_a_note() {
    let e = env_at(PIN);
    e.mock.set_sha(NEWER);
    let cat = pin_catalog(&e, Some(PIN));
    let (code, err) = pull_q(&e, &cat, &["--revision", "main"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(manifest_sha(&e.dest), NEWER);
    assert_eq!(
        err.matches(
            "note: --revision main is commit 2222222, not the commit 1111111 the catalog pins for \
             q: this download is not the curated one"
        )
        .count(),
        1,
        "{err}"
    );
    // The rerun of the same command says it again, even with nothing left to download.
    let (code, err) = pull_q(&e, &cat, &["--revision", "main"]);
    assert_eq!(code, 0, "{err}");
    assert!(err.contains("already complete"), "{err}");
    assert!(
        err.contains("note: --revision main is commit 2222222"),
        "{err}"
    );
    // --revision naming the pin itself is the curated commit: no note (another folder).
    let e2 = env_at(PIN);
    let cat2 = pin_catalog(&e2, Some(PIN));
    let (code, err) = pull_q(&e2, &cat2, &["--revision", PIN]);
    assert_eq!(code, 0, "{err}");
    assert!(!err.contains("note: --revision"), "{err}");
}

/// Splits a command line the way a POSIX shell would for what `ui::shell_quote` writes:
/// words separated by spaces, `'…'` quoting (so `'\''` is a quote inside a word), `\x` escapes.
fn shell_words(line: &str) -> Vec<String> {
    let (mut words, mut word, mut started) = (Vec::new(), String::new(), false);
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' => {
                if started {
                    words.push(std::mem::take(&mut word));
                    started = false;
                }
            }
            '\'' => {
                started = true;
                for q in chars.by_ref() {
                    if q == '\'' {
                        break;
                    }
                    word.push(q);
                }
            }
            '\\' => {
                started = true;
                word.extend(chars.next());
            }
            c => {
                started = true;
                word.push(c);
            }
        }
    }
    if started {
        words.push(word);
    }
    words
}

#[test]
fn the_test_shell_splitter_reads_shell_quote_output() {
    assert_eq!(
        shell_words(r"rv-pull q --dest '/t/my models/r' --revision 'it'\''s' ''"),
        [
            "rv-pull",
            "q",
            "--dest",
            "/t/my models/r",
            "--revision",
            "it's",
            ""
        ]
    );
    // Against the real quoting, not only a hand-written line: each awkward word comes back
    // whole, alone and between other words.
    for x in [
        "plain",
        "my models",
        "it's",
        "''",
        "",
        "$HOME",
        r"a\b",
        "~/x",
        "a\tb",
        "Zażółć gęślą",
        "naïve/日本",
        "--revision=main",
        "*?[]",
        "\"q\"",
    ] {
        let q = rv_pull::ui::shell_quote(x);
        assert_eq!(shell_words(&q), [x], "{x:?} quoted as {q}");
        assert_eq!(
            shell_words(&format!("rv-pull {q} --dest {q}")),
            ["rv-pull", x, "--dest", x],
            "{x:?} quoted as {q}"
        );
    }
}

/// A command line as rv-pull arguments: the first word must be `rv-pull`.
fn rv_pull_args(line: &str) -> Vec<String> {
    let mut words = shell_words(line);
    assert_eq!(words.remove(0), "rv-pull", "{line}");
    words
}

/// The refusal's "rerun `…` to continue it" command, as rv-pull arguments.
fn suggested(err: &str) -> Vec<String> {
    let start = err
        .find("rerun `")
        .unwrap_or_else(|| panic!("no rerun command: {err}"))
        + 7;
    let len = err[start..]
        .find("` to continue it")
        .unwrap_or_else(|| panic!("no continue clause: {err}"));
    rv_pull_args(&err[start..start + len])
}

/// The pinned-commit refusal for folder `dest` holding `held`, with the catalog pinning `pin`.
fn pin_refusal(e: &Env, cat: &str, held: &str, pin: &str, keep: &str) -> String {
    let d = e.dest.display();
    format!(
        "{d} holds o/r at commit {held}, but the catalog pins commit {pin} for q; mixing them \
         would corrupt the model — rerun `rv-pull q --dest {d} --catalog-file {cat} --revision \
         {keep}` to continue it, or remove the folder, then rerun `rv-pull q --dest {d} \
         --catalog-file {cat}` to start over at the pinned commit, or pull that into another \
         folder (rv-pull q --catalog-file {cat} --dest <folder>)"
    )
}

#[test]
fn under_rv_a_pin_refusal_names_the_rv_command_and_no_rv_pull_one() {
    // Started at main == PIN with no pin, then the catalog pins NEWER; rerun as rv would.
    let e = env_at(PIN);
    let cat = pin_catalog(&e, None);
    assert_eq!(pull_q(&e, &cat, &[]).0, 0);
    e.mock.set_sha(NEWER);
    let cat = pin_catalog(&e, Some(NEWER));
    let dest = e.dest.display().to_string();
    let o = Command::new(env!("CARGO_BIN_EXE_rv-pull"))
        .args(["q", "--dest", &dest, "--catalog-file", &cat])
        .env("HF_ENDPOINT", &e.mock.endpoint)
        .env("RV_PULL_RERUN", "rv pull q")
        .env_remove("RUSTEDVINO_CONFIG")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(
        err.contains(&format!(
            "{dest} holds o/r at commit 1111111, but the catalog pins commit 2222222 for q; \
             mixing them would corrupt the model — rerun `rv pull q --revision main` to continue \
             it, or remove or rename the folder, then rerun `rv pull q` to start over at the \
             pinned commit\n"
        )),
        "{err}"
    );
    assert!(
        !err.contains("rv-pull "),
        "under rv, no rv-pull command: {err}"
    );
}

#[test]
fn a_folder_at_one_commit_is_refused_when_the_pin_or_revision_names_another() {
    // Started unpinned at main == PIN; the catalog then pins NEWER (a pin bump): refused, not
    // mixed, and the message names the command that keeps using the folder's commit.
    let e = env_at(PIN);
    let cat = pin_catalog(&e, None);
    assert_eq!(pull_q(&e, &cat, &[]).0, 0);
    e.mock.set_sha(NEWER);
    let cat = pin_catalog(&e, Some(NEWER));
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains(&pin_refusal(&e, &cat, "1111111", "2222222", "main")),
        "{err}"
    );
    assert!(
        !err.contains(NEWER),
        "no 40-hex revision the user never typed: {err}"
    );
    assert_eq!(manifest_sha(&e.dest), PIN, "untouched");
    assert_complete(&e.dest);
    // The suggested command works: nothing to do, and a note that it is not the curated commit.
    let args = suggested(&err);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, _, err) = alone(&e, &args, None);
    assert_eq!(code, 0, "{err}");
    assert!(err.contains("already complete"), "{err}");
    assert!(
        err.contains("note: --revision main is commit 1111111"),
        "{err}"
    );
    // Started at the pin PIN; then --revision names NEWER: refused, with the way back first.
    let e = env_at(PIN);
    let cat = pin_catalog(&e, Some(PIN));
    assert_eq!(pull_q(&e, &cat, &[]).0, 0);
    e.mock.set_sha(NEWER);
    let (code, err) = pull_q(&e, &cat, &["--revision", NEWER]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("at commit 1111111"), "{err}");
    assert!(
        err.contains(&format!("but revision '{NEWER}' is commit 2222222")),
        "{err}"
    );
    assert!(
        err.contains(&format!(
            "to continue this folder's pull, use --revision {PIN} instead; to get commit \
             2222222, remove the folder"
        )),
        "{err}"
    );
    assert_eq!(manifest_sha(&e.dest), PIN, "untouched");
}

#[test]
fn a_partial_folder_at_an_older_pin_is_refused_after_a_pin_bump_and_the_hint_resumes_it() {
    // Started at the pin PIN (the manifest's requested revision is PIN itself), interrupted.
    let e = env_at(PIN);
    let cat = pin_catalog(&e, Some(PIN));
    e.mock
        .script(BIG, vec![Do::DropAfter(1_000_000), Do::Status(500)]);
    assert_eq!(pull_q(&e, &cat, &[]).0, 4);
    let kept = std::fs::metadata(part(&e)).unwrap().len();
    // The catalog's pin moves on to NEWER.
    e.mock.set_sha(NEWER);
    e.mock.script(BIG, vec![Do::Serve]);
    let cat = pin_catalog(&e, Some(NEWER));
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains(&pin_refusal(&e, &cat, "1111111", "2222222", PIN)),
        "{err}"
    );
    assert!(
        !err.contains("(started with"),
        "the folder's commit is already named: {err}"
    );
    assert!(part(&e).exists(), "the .part is kept");
    let args = suggested(&err);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, _, err) = alone(&e, &args, None);
    assert_eq!(code, 0, "{err}");
    assert!(err.contains("resuming"), "{err}");
    assert_eq!(
        e.mock.ranges(BIG).last().unwrap().as_deref(),
        Some(format!("bytes={kept}-").as_str())
    );
    assert_complete(&e.dest);
    assert_eq!(manifest_sha(&e.dest), PIN);
}

#[test]
fn a_folder_started_unpinned_at_the_pinned_commit_resumes_under_the_pin() {
    let e = env_at(PIN);
    let cat = pin_catalog(&e, None);
    e.mock
        .script(BIG, vec![Do::DropAfter(1_000_000), Do::Status(500)]);
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 4, "{err}");
    let kept = std::fs::metadata(part(&e)).unwrap().len();
    assert!(kept > 0);
    // The catalog now pins the commit the folder already holds (main == PIN): it resumes.
    e.mock.script(BIG, vec![Do::Serve]);
    let cat = pin_catalog(&e, Some(PIN));
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 0, "{err}");
    assert!(err.contains("resuming"), "{err}");
    assert!(!err.contains("note: --revision"), "{err}");
    assert_eq!(
        e.mock.ranges(BIG).last().unwrap().as_deref(),
        Some(format!("bytes={kept}-").as_str())
    );
    assert_complete(&e.dest);
    assert_eq!(manifest_sha(&e.dest), PIN);
    let api = api_hits(&e);
    assert!(api[0].contains("/revision/main?"), "{api:?}");
    assert!(api[1].contains(&format!("/revision/{PIN}?")), "{api:?}");
}

#[test]
fn an_overridden_pull_resumes_with_the_same_revision_and_is_refused_without_it() {
    // Interrupted while pulling --revision main (main == NEWER, the pin is PIN).
    let e = env_at(PIN);
    e.mock.set_sha(NEWER);
    let cat = pin_catalog(&e, Some(PIN));
    e.mock
        .script(BIG, vec![Do::DropAfter(1_000_000), Do::Status(500)]);
    let (code, err) = pull_q(&e, &cat, &["--revision", "main"]);
    assert_eq!(code, 4, "{err}");
    assert!(
        err.contains("--revision main"),
        "the rerun line keeps the flag: {err}"
    );
    e.mock.script(BIG, vec![Do::Serve]);
    // The bare command asks for the pinned commit, which the folder does not hold: refused,
    // never mixed (this is the commit check, not a new rule).
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains(&pin_refusal(&e, &cat, "2222222", "1111111", "main")),
        "{err}"
    );
    assert!(part(&e).exists(), "the .part is kept");
    // The command the refusal names (the same one as before) resumes.
    let args = suggested(&err);
    assert_eq!(args[args.len() - 2..], ["--revision", "main"]);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, _, err) = alone(&e, &args, None);
    assert_eq!(code, 0, "{err}");
    assert!(err.contains("resuming"), "{err}");
    assert_complete(&e.dest);
    assert_eq!(manifest_sha(&e.dest), NEWER);
}

/// The first command the `error:` line names in backticks, as rv-pull arguments.
fn named_command(err: &str) -> Vec<String> {
    nth_command(err, 0)
}

/// The `n`-th (from 0) command the `error:` line names in backticks, as rv-pull arguments.
fn nth_command(err: &str, n: usize) -> Vec<String> {
    let line = err
        .lines()
        .find(|l| l.starts_with("error: "))
        .unwrap_or_else(|| panic!("no error line: {err}"));
    let cmd = line
        .split('`')
        .nth(2 * n + 1)
        .unwrap_or_else(|| panic!("no command {n} in backticks: {line}"));
    rv_pull_args(cmd)
}

/// The mock's `host:port`, as refusals name a mirror.
fn mirror_host(e: &Env) -> &str {
    e.mock.endpoint.trim_start_matches("http://")
}

/// rv-pull as `rv pull q` runs it: `RV_PULL_RERUN` set, the catalog file passed by rv.
fn under_rv_q(e: &Env, cat: &str) -> (i32, String) {
    let dest = e.dest.display().to_string();
    let o = Command::new(env!("CARGO_BIN_EXE_rv-pull"))
        .args(["q", "--dest", &dest, "--catalog-file", cat])
        .env("HF_ENDPOINT", &e.mock.endpoint)
        .env("RV_PULL_RERUN", "rv pull q")
        .env("RV_PULL_RETRIES", "1")
        .env("RV_PULL_BACKOFF_MS", "10")
        .env_remove("RUSTEDVINO_CONFIG")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    eprintln!("--- rv-pull under rv exit {:?} ---\n{err}", o.status.code());
    (o.status.code().unwrap_or(-1), err)
}

/// The parenthesised "pull … into another folder" command of `err`, with `<folder>` = `to`.
fn another_folder(err: &str, to: &Path) -> Vec<String> {
    let start = err
        .find("folder (rv-pull ")
        .unwrap_or_else(|| panic!("no another-folder command: {err}"))
        + 8;
    let len = err[start..].find(" --dest <folder>)").unwrap();
    let mut words = rv_pull_args(&err[start..start + len]);
    words.extend(["--dest".to_owned(), to.display().to_string()]);
    words
}

#[test]
fn every_other_folder_command_gets_the_pin_of_an_entry_only_a_catalog_file_lists() {
    // `q` is only in the catalog file. The folder holds commit A (pulled unpinned while main
    // was A); the file then pins B; main has moved on to C. Each command named must get B.
    const C: &str = "4444444444444444444444444444444444444444";
    let e = env_at(PIN);
    let cat = pin_catalog(&e, None);
    assert_eq!(pull_q(&e, &cat, &[]).0, 0);
    e.mock.set_sha(NEWER);
    e.mock.set_sha(C);
    let cat = pin_catalog(&e, Some(NEWER));
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains(&format!(
            "or pull that into another folder (rv-pull q --catalog-file {cat} --dest <folder>)"
        )),
        "{err}"
    );
    let other = e.dir.path().join("elsewhere");
    let args = another_folder(&err, &other);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, _, out) = alone(&e, &args, None);
    assert_eq!(code, 0, "{out}");
    assert_eq!(manifest_sha(&other), NEWER, "the pinned commit, not main");
    // The start-over command (the same command, after removing the folder) gets it too.
    let start_over = err
        .split("remove the folder, then rerun `")
        .nth(1)
        .and_then(|r| r.split('`').next())
        .unwrap_or_else(|| panic!("no start-over command: {err}"));
    let words = rv_pull_args(start_over);
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    std::fs::remove_dir_all(&e.dest).unwrap();
    let (code, _, out) = alone(&e, &words, None);
    assert_eq!(code, 0, "{out}");
    assert_eq!(manifest_sha(&e.dest), NEWER);
    // A folder holding another repo's pull: the advice repeats the catalog flag too.
    let busy = e.dir.path().join("busy");
    std::fs::create_dir_all(&busy).unwrap();
    std::fs::write(
        busy.join(".rv-pull.json"),
        r#"{"version":1,"repo":"other/repo","requested_revision":"main","sha":"x","files":[],"verified":[],"complete":true}"#,
    )
    .unwrap();
    let busy_s = busy.display().to_string();
    let (code, _, err) = alone(&e, &["q", "--dest", &busy_s, "--catalog-file", &cat], None);
    assert_eq!(code, 2, "{err}");
    let third = e.dir.path().join("third");
    let args = another_folder(&err, &third);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, _, out) = alone(&e, &args, None);
    assert_eq!(code, 0, "{out}");
    assert_eq!(manifest_sha(&third), NEWER);
}

/// A pinned commit the Hub no longer has (a rewritten history).
const GONE: &str = "3333333333333333333333333333333333333333";

#[test]
fn a_pinned_commit_missing_on_the_hub_names_the_command_that_gets_main() {
    let e = env_at(NEWER);
    let cat = pin_catalog(&e, Some(GONE));
    let (d, host) = (e.dest.display(), mirror_host(&e));
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 3, "{err}");
    // The mock is HF_ENDPOINT, so this is the mirror wording (the Hub's: a unit test).
    assert!(
        err.contains(&format!(
            "error: o/r: the catalog's curated commit 3333333 for q is not on the mirror at \
             {host} (HF_ENDPOINT) — clear the HF_ENDPOINT setting (or point it at a mirror that \
             serves that commit), or run `rv-pull q --dest {d} --catalog-file {cat} --revision \
             main` to download the repo's current main instead (not the curated commit)\n"
        )),
        "{err}"
    );
    // The mock answers like the real Hub, echoing the full sha: it is not repeated.
    assert!(!err.contains(GONE), "no 40-hex the user never typed: {err}");
    assert!(api_hits(&e).iter().any(|h| h.contains(GONE)), "asked");
    assert!(!err.contains("check the repo and the --revision"), "{err}");
    assert!(!err.contains("to continue where it stopped"), "{err}");
    assert!(!e.dest.exists(), "nothing written");
    // Under rv: the rv command, no rv-pull one.
    let (code, err) = under_rv_q(&e, &cat);
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(
            "or run `rv pull q --revision main` to download the repo's current main instead (not \
             the curated commit)\n"
        ),
        "{err}"
    );
    assert!(
        !err.contains("rv-pull "),
        "under rv, no rv-pull command: {err}"
    );
    // The command named does what it says: the repo's main, noted as not the curated commit.
    let args = named_command(&err_alone(&e, &cat));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, _, err) = alone(&e, &args, None);
    assert_eq!(code, 0, "{err}");
    assert_complete(&e.dest);
    assert_eq!(manifest_sha(&e.dest), NEWER);
    assert!(
        err.contains(
            "note: --revision main is commit 2222222, not the commit 3333333 the catalog pins for \
             q: this download is not the curated one"
        ),
        "{err}"
    );
}

/// The stand-alone refusal text for `q` (no extra arguments).
fn err_alone(e: &Env, cat: &str) -> String {
    pull_q(e, cat, &[]).1
}

#[test]
fn a_pinned_commit_that_vanished_mid_pull_says_to_clear_the_folder_first() {
    // Interrupted at the pin PIN; then the Hub's history is rewritten (PIN gone, main NEWER).
    let e = env_at(PIN);
    let cat = pin_catalog(&e, Some(PIN));
    e.mock
        .script(BIG, vec![Do::DropAfter(1_000_000), Do::Status(500)]);
    assert_eq!(pull_q(&e, &cat, &[]).0, 4);
    e.mock.script(BIG, vec![Do::Serve]);
    e.mock.set_sha(NEWER);
    e.mock.forget_sha(PIN);
    let d = e.dest.display();
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(&format!(
            "commit), or remove or rename {d} (it holds this pull at that commit), then run \
             `rv-pull q --dest {d} --catalog-file {cat} --revision main` to download the repo's \
             current main instead (not the curated commit)\n"
        )),
        "{err}"
    );
    assert!(part(&e).exists(), "the folder is left as it was");
    // Following it: clear the folder, run the command.
    let args = named_command(&err);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    std::fs::remove_dir_all(&e.dest).unwrap();
    let (code, _, err) = alone(&e, &args, None);
    assert_eq!(code, 0, "{err}");
    assert_complete(&e.dest);
    assert_eq!(manifest_sha(&e.dest), NEWER);
}

#[test]
fn a_file_gone_from_the_pinned_commit_names_clearing_the_folder_then_main() {
    // The pinned commit lists a file the server no longer has (EntryNotFound); main moved on.
    let e = env_at(PIN);
    let cat = pin_catalog(&e, Some(PIN));
    e.mock.list_extra("ghost.bin", 10);
    let (d, host) = (e.dest.display(), mirror_host(&e));
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(&format!(
            "error: ghost.bin is listed in the catalog's curated commit 1111111 for q, but the \
             mirror at {host} (HF_ENDPOINT) no longer serves it (HTTP 404: Entry not found), so \
             that commit cannot be downloaded whole — clear the HF_ENDPOINT setting (or point it \
             at a mirror that serves that commit), or remove or rename {d}, then run `rv-pull q \
             --dest {d} --catalog-file {cat} --revision main` to download the repo's current main \
             instead (not the curated commit)\n"
        )),
        "{err}"
    );
    assert!(!err.contains(PIN), "no 40-hex the user never typed: {err}");
    assert!(!err.contains("to continue where it stopped"), "{err}");
    let named = named_command(&err);
    // The old advice ("pull again") asks for the same commit: the same 404 again.
    assert_eq!(pull_q(&e, &cat, &[]).0, 3);
    // Under rv: the rv command.
    let (code, err) = under_rv_q(&e, &cat);
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(&format!(
            "or remove or rename {d}, then run `rv pull q --revision main` to download the \
             repo's current main instead (not the curated commit)\n"
        )),
        "{err}"
    );
    // Following it, once main no longer lists the file: clear the folder, run the command.
    e.mock.clear_extra();
    e.mock.set_sha(NEWER);
    let args: Vec<&str> = named.iter().map(String::as_str).collect();
    std::fs::remove_dir_all(&e.dest).unwrap();
    let (code, _, out) = alone(&e, &args, None);
    assert_eq!(code, 0, "{out}");
    assert_complete(&e.dest);
    assert_eq!(manifest_sha(&e.dest), NEWER);
}

#[test]
fn a_file_gone_from_a_typed_sha_names_a_command_that_runs() {
    // `--revision <full sha>` whose commit lists a file the server no longer has. The
    // suggestion is the user's command with main in place of the sha; following it works.
    let e = env_at(PIN);
    let cat = pin_catalog(&e, None);
    e.mock.list_extra("ghost.bin", 10);
    let d = e.dest.display();
    let (code, err) = pull_q(&e, &cat, &["--revision", PIN]);
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(&format!(
            "so that commit cannot be downloaded whole — remove or rename {d}, then run `rv-pull \
             q --dest {d} --catalog-file {cat} --revision main` to download the repo's current \
             main instead (not that commit)\n"
        )),
        "{err}"
    );
    let args = named_command(&err);
    assert!(!args.iter().any(|a| a == PIN), "{args:?}");
    e.mock.clear_extra();
    e.mock.set_sha(NEWER);
    std::fs::remove_dir_all(&e.dest).unwrap();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, _, out) = alone(&e, &args, None);
    assert_eq!(code, 0, "{out}");
    assert_complete(&e.dest);
    assert_eq!(manifest_sha(&e.dest), NEWER);
}

#[test]
fn a_404_that_is_not_a_missing_revision_names_no_other_revision() {
    // A mirror answering 404 without `RevisionNotFound` (e.g. it lacks the repo).
    let e = env_at(PIN);
    let cat = pin_catalog(&e, Some(PIN));
    e.mock.api_status(Some(404));
    let host = mirror_host(&e);
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(&format!(
            "error: o/r (the repo the catalog names for q) is not on the mirror at {host} \
             (HF_ENDPOINT), which answered HTTP 404 for its file list — clear the HF_ENDPOINT \
             setting (or point it at a mirror that has the repo), or check {}/o/r\n",
            e.mock.endpoint
        )),
        "{err}"
    );
    assert!(!err.contains("--revision"), "{err}");
    assert!(!err.contains("rewritten"), "{err}");
    assert!(!err.contains("commit"), "names no commit: {err}");
    // The real Hub's answer for a missing repo is a 401: no revision there either.
    e.mock.api_status(Some(401));
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 3, "{err}");
    assert!(err.contains("o/r was not found on"), "{err}");
    assert!(!err.contains("--revision"), "{err}");
}

#[test]
fn a_named_command_with_a_quoted_dest_runs_as_shown() {
    // A destination with a space: the command is shell-quoted, and it runs as printed.
    let mut e = env_at(NEWER);
    e.dest = e.dir.path().join("my models").join("r");
    let cat = pin_catalog(&e, Some(GONE));
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(&format!("run `rv-pull q --dest '{}' ", e.dest.display())),
        "{err}"
    );
    let args = named_command(&err);
    assert_eq!(args[2], e.dest.display().to_string());
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, _, out) = alone(&e, &args, None);
    assert_eq!(code, 0, "{out}");
    assert_complete(&e.dest);
    assert_eq!(manifest_sha(&e.dest), NEWER);
}

#[test]
fn a_missing_new_pin_with_a_folder_at_the_old_one_names_clearing_it_or_keeping_it() {
    // Pulled at the pin PIN; rv-pull's catalog then pins GONE, which the Hub (a lagging
    // mirror) does not have; main is NEWER.
    let e = env_at(PIN);
    let cat = pin_catalog(&e, Some(PIN));
    assert_eq!(pull_q(&e, &cat, &[]).0, 0);
    e.mock.set_sha(NEWER);
    let cat = pin_catalog(&e, Some(GONE));
    let d = e.dest.display();
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(&format!(
            "or remove or rename {d} (it holds this pull at commit 1111111), then run `rv-pull q \
             --dest {d} --catalog-file {cat} --revision main` to download the repo's current main \
             instead (not the curated commit); or leave the folder in place and run `rv-pull q \
             --dest {d} --catalog-file {cat} --revision {PIN}` to keep it at commit 1111111\n"
        )),
        "{err}"
    );
    // Keeping it: the second command named.
    let keep = nth_command(&err, 1);
    let keep: Vec<&str> = keep.iter().map(String::as_str).collect();
    let (code, _, out) = alone(&e, &keep, None);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("already complete"), "{out}");
    assert_eq!(manifest_sha(&e.dest), PIN);
    // Clearing it: the first command named gets main.
    let args = named_command(&err);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    std::fs::remove_dir_all(&e.dest).unwrap();
    let (code, _, out) = alone(&e, &args, None);
    assert_eq!(code, 0, "{out}");
    assert_complete(&e.dest);
    assert_eq!(manifest_sha(&e.dest), NEWER);
}

#[test]
fn a_hub_that_answers_a_full_sha_with_another_commit_is_refused_with_exit_3() {
    let e = env_at(PIN);
    e.mock.set_sha(NEWER);
    e.mock.answer_sha(NEWER); // a broken mirror: every revision answers NEWER
    let cat = pin_catalog(&e, Some(PIN));
    let (d, host) = (e.dest.display(), mirror_host(&e));
    let (code, err) = pull_q(&e, &cat, &[]);
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(&format!(
            "error: o/r: the catalog's curated commit 1111111 for q was asked for, but the mirror \
             at {host} (HF_ENDPOINT) answered with commit 2222222, so it does not serve that \
             commit; refusing to download any other — clear the HF_ENDPOINT setting (or point it \
             at a mirror that serves that commit), or run `rv-pull q --dest {d} --catalog-file \
             {cat} --revision main` to download the repo's current main instead (not the curated \
             commit)\n"
        )),
        "{err}"
    );
    assert!(!err.contains(PIN), "no 40-hex the user never typed: {err}");
    assert!(!err.contains("note: --revision"), "{err}");
    // Not resumable: main.rs prints no "rerun … to continue where it stopped" line (the fix
    // named above is another command, not a rerun of this one).
    assert!(!err.contains("to continue where it stopped"), "{err}");
    assert!(!e.dest.join(BIG).exists(), "nothing downloaded");
    // Under rv: the rv command.
    let (code, err) = under_rv_q(&e, &cat);
    assert_eq!(code, 3, "{err}");
    assert!(
        err.contains(
            "or run `rv pull q --revision main` to download the repo's current main instead (not \
             the curated commit)\n"
        ),
        "{err}"
    );
    assert!(
        !err.contains("rv-pull "),
        "under rv, no rv-pull command: {err}"
    );
    // A typed full sha: check it, or the mirror.
    let (code, err) = pull_q(&e, &cat, &["--revision", PIN]);
    assert_eq!(code, 3);
    assert!(
        err.contains(&format!(
            "error: o/r: asked for commit {PIN}, the mirror at {host} (HF_ENDPOINT) answered with \
             commit {NEWER}; refusing to download a commit other than the one named — check that \
             sha, or clear the HF_ENDPOINT setting (or point it at a mirror that serves that \
             commit)\n"
        )),
        "{err}"
    );
    // The command the pin refusal names works: a branch still follows the Hub, with the note.
    let args = named_command(&err_alone(&e, &cat));
    assert_eq!(args[args.len() - 2..], ["--revision", "main"]);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, _, err) = alone(&e, &args, None);
    assert_eq!(code, 0, "{err}");
    assert_eq!(manifest_sha(&e.dest), NEWER);
    assert!(
        err.contains("note: --revision main is commit 2222222"),
        "{err}"
    );
}

#[test]
fn a_catalog_url_with_unknown_keys_loads_and_warns_on_stderr_only() {
    let e = env_at(PIN);
    e.mock.page(
        "/cat.json",
        r#"{"version":1,"generated":"today","models":[{"id":"q","repo":"o/r",
        "kind":"text_gen","size_gb":0.01,"licence":"mit","add_args":[]}]}"#,
    );
    let url = format!("{}/cat.json", e.mock.endpoint);
    let (code, out, err) = alone(&e, &["--list", "--catalog-url", &url], None);
    assert_eq!(code, 0, "{err}");
    assert!(
        err.contains(&format!(
            "warning: the catalog at {url}: unknown key 'generated', ignored"
        )),
        "{err}"
    );
    assert!(
        err.contains(&format!(
            "warning: the catalog at {url}: unknown key 'add_args' in entry 'q', ignored"
        )),
        "{err}"
    );
    assert!(
        !out.contains("warning") && !out.contains("unknown"),
        "{out}"
    );
    assert!(out.lines().any(|l| l.starts_with("q ")), "{out}");
    // --list --json stays a clean template: stdout parses, without the unknown keys.
    let (code, out, err) = alone(&e, &["--list", "--json", "--catalog-url", &url], None);
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(v.get("generated").is_none() && v["models"][0].get("add_args").is_none());
    assert_eq!(err.matches("warning: ").count(), 2, "{err}");
}
