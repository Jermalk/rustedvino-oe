//! Taking over a model folder rv-pull did not make: survey it against the listing first, then
//! ask with the counts (or `--force`), refuse when nothing in it matches, and never resume,
//! delete or write through anything the user put there.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use crate::check::Check;
use crate::exit::{Exit, PullError};
use crate::fetch::hash_prefix;
use crate::hf::RemoteFile;
use crate::localio::{present, regular_len};
use crate::manifest::{self, part_path};
use crate::pull::{LOCK_FILE, Request};
use crate::ui::{Ui, clean, escape};

/// Asks the user a yes/no question: `Some(answer)`, or `None` when nobody can be asked (no
/// terminal).
pub type Ask<'a> = &'a mut dyn FnMut(&str) -> Option<bool>;

/// What a takeover would do with the listed files.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    /// Already there and matching Hugging Face: kept.
    pub matched: usize,
    /// There but different (size, content, or not a regular file): replaced.
    pub replace: usize,
    /// Not there: downloaded.
    pub download: usize,
}

impl Counts {
    /// "N match Hugging Face, M will be replaced, K to download".
    #[must_use]
    pub fn text(&self) -> String {
        format!(
            "{} match Hugging Face, {} will be replaced, {} to download",
            self.matched, self.replace, self.download
        )
    }
}

/// The question asked on a terminal before a takeover.
#[must_use]
pub fn question(dest: &Path, c: &Counts) -> String {
    format!(
        "{} exists and was not made by rv-pull: {} — take over? Files that match Hugging Face \
         are kept, others are replaced. [y/N] ",
        escape(&dest.display().to_string()),
        c.text()
    )
}

/// Whether an answer is a yes (`y`/`yes`, any case; Enter, EOF and anything else are no).
#[must_use]
pub fn is_yes(answer: &str) -> bool {
    matches!(answer.trim().to_lowercase().as_str(), "y" | "yes")
}

/// Writes `q` to `w`, reads one line from `r`: whether it is a yes. A read error or EOF is no.
pub fn ask_on(r: &mut dyn BufRead, w: &mut dyn Write, q: &str) -> bool {
    let _ = write!(w, "{q}");
    let _ = w.flush();
    let mut line = String::new();
    r.read_line(&mut line).is_ok_and(|_| is_yes(&line))
}

/// The refusal when nobody can be asked and `--force` was not given; `advice` is
/// [`crate::pull::other_folder_advice`].
#[must_use]
pub fn refusal(dest: &Path, c: &Counts, advice: &str) -> PullError {
    PullError::new(
        Exit::Usage,
        format!(
            "{} already exists and was not made by rv-pull ({}); it is left untouched — rerun \
             with --force to take it over (matching files are kept, others are replaced, \
             nothing is deleted); otherwise {}",
            escape(&dest.display().to_string()),
            c.text(),
            advice
        ),
    )
}

/// Files under `dest` (relative, `/`-separated, sorted) that the listing does not name and that
/// are not rv-pull's own (manifest, lock). Links are listed, never followed.
#[must_use]
pub fn unlisted_files(dest: &Path, listed: &[RemoteFile]) -> Vec<String> {
    let mut ours: std::collections::HashSet<String> =
        listed.iter().map(|f| f.path.clone()).collect();
    for n in [
        manifest::FILE_NAME.to_owned(),
        format!("{}.tmp", manifest::FILE_NAME),
        LOCK_FILE.to_owned(),
    ] {
        ours.insert(n);
    }
    let mut out = Vec::new();
    let mut stack = vec![(dest.to_path_buf(), String::new())];
    while let Some((dir, rel)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let r = if rel.is_empty() {
                name
            } else {
                format!("{rel}/{name}")
            };
            match e.file_type() {
                Ok(ft) if ft.is_dir() => stack.push((e.path(), r)),
                Ok(_) if !ours.contains(&r) => out.push(r),
                _ => {}
            }
        }
    }
    out.sort();
    out
}

/// One line naming the files a takeover leaves alone (at most 8 names, then a count).
#[must_use]
pub fn unlisted_line(files: &[String]) -> Option<String> {
    if files.is_empty() {
        return None;
    }
    let shown: Vec<String> = files.iter().take(8).map(|f| clean(f)).collect();
    let more = files.len().saturating_sub(8);
    let tail = if more > 0 {
        format!(" and {more} more")
    } else {
        String::new()
    };
    let what = if files.len() == 1 {
        "1 file the listing does not name is left as it is".to_owned()
    } else {
        format!(
            "{} files the listing does not name are left as they are",
            files.len()
        )
    };
    Some(format!("  note: {what}: {}{tail}", shown.join(", ")))
}

/// What the survey found, by listed path.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Survey {
    /// Present and matching (recorded as verified).
    pub matched: Vec<String>,
    /// Present with the right size but different content (downloaded again without a second
    /// hash; counted in full toward the space needed).
    pub replace: Vec<String>,
}

/// Checks every listed file already in `dest`: the counts, and what matched or did not.
///
/// # Errors
/// [`Exit::Usage`] for a `.part` of a listed file (the user's, not rv-pull's: never resumed or
/// deleted); read errors; [`Exit::Interrupted`].
pub fn survey(files: &[RemoteFile], paths: &[PathBuf]) -> Result<(Counts, Survey), PullError> {
    let mut c = Counts::default();
    let mut s = Survey::default();
    for (f, p) in files.iter().zip(paths) {
        let part = part_path(p);
        if present(&part) {
            return Err(PullError::new(
                Exit::Usage,
                format!(
                    "{} was not made by rv-pull, and a takeover never resumes or deletes it; \
                     move it away and pull again",
                    escape(&part.display().to_string())
                ),
            ));
        }
        match regular_len(p) {
            Some(n) if n == f.size => {
                let mut ck = Check::for_file(f);
                if ck.needs_bytes() {
                    hash_prefix(p, None, &mut ck)?;
                }
                if ck.finish(f).is_ok() {
                    c.matched += 1;
                    s.matched.push(f.path.clone());
                } else {
                    c.replace += 1;
                    s.replace.push(f.path.clone());
                }
            }
            _ if present(p) => c.replace += 1,
            _ => c.download += 1,
        }
    }
    Ok((c, s))
}

/// Decides a takeover of `req.dest`: refuses when nothing matches (even with `--force`), asks
/// (or takes `--force`) otherwise; `advice` says how to pull elsewhere (see
/// [`crate::pull::other_folder_advice`]). Returns what the survey found.
///
/// # Errors
/// [`Exit::Usage`] for a refusal, a "no", or a foreign `.part`; read errors; interruption.
pub fn decide(
    req: &Request,
    advice: &str,
    files: &[RemoteFile],
    paths: &[PathBuf],
    ask: Ask<'_>,
    ui: &mut Ui,
) -> Result<Survey, PullError> {
    let (dest, repo, force) = (req.dest.as_path(), &req.res.repo, req.force);
    let shown = escape(&dest.display().to_string());
    ui.line(&format!(
        "  {shown} was not made by rv-pull; checking what is in it against Hugging Face"
    ));
    let (c, found) = survey(files, paths)?;
    if c.matched == 0 {
        return Err(PullError::new(
            Exit::Usage,
            format!(
                "{shown} holds something else (none of its files match {repo}); remove it or \
                 choose another folder"
            ),
        ));
    }
    if !force {
        ui.clear();
        match ask(&question(dest, &c)) {
            None => return Err(refusal(dest, &c, advice)),
            Some(false) => {
                return Err(PullError::new(
                    Exit::Usage,
                    format!("{shown} is left untouched"),
                ));
            }
            Some(true) => {}
        }
    }
    ui.line(&format!(
        "  taking over {shown}: {}; nothing is deleted",
        c.text()
    ));
    if let Some(l) = unlisted_line(&unlisted_files(dest, files)) {
        ui.line(&l);
    }
    Ok(found)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn f(p: &str, size: u64) -> RemoteFile {
        RemoteFile {
            blob_id: None,
            path: p.into(),
            size,
            sha256: None,
        }
    }

    #[test]
    fn a_takeover_names_the_files_it_leaves_alone_and_ignores_its_own() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path();
        for p in ["a.bin", "sub/t.json", "sub/notes.txt", "x.txt", LOCK_FILE] {
            let path = dest.join(p);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"1").unwrap();
        }
        std::fs::write(dest.join(manifest::FILE_NAME), b"{}").unwrap();
        let listed = [f("a.bin", 1), f("sub/t.json", 1)];
        assert_eq!(unlisted_files(dest, &listed), ["sub/notes.txt", "x.txt"]);
        assert_eq!(
            unlisted_line(&unlisted_files(dest, &listed)).unwrap(),
            "  note: 2 files the listing does not name are left as they are: sub/notes.txt, x.txt"
        );
        assert_eq!(
            unlisted_line(&["x.txt".into()]).unwrap(),
            "  note: 1 file the listing does not name is left as it is: x.txt"
        );
        assert_eq!(unlisted_line(&[]), None);
        let many: Vec<String> = (0..10).map(|i| format!("f{i}")).collect();
        assert!(unlisted_line(&many).unwrap().ends_with("f7 and 2 more"));
    }

    #[test]
    fn the_question_reads_one_line_and_only_yes_is_yes() {
        let c = Counts {
            matched: 1,
            replace: 2,
            download: 3,
        };
        let q = question(Path::new("/m/x"), &c);
        assert_eq!(
            q,
            "/m/x exists and was not made by rv-pull: 1 match Hugging Face, 2 will be replaced, 3 to \
             download — take over? Files that match Hugging Face are kept, others are replaced. \
             [y/N] "
        );
        for (input, want) in [
            ("y\n", true),
            ("YES\n", true),
            (" yes \n", true),
            ("n\n", false),
            ("\n", false), // Enter
            ("", false),   // EOF
            ("sure\n", false),
            ("yy\n", false),
        ] {
            let mut out = Vec::new();
            let got = ask_on(&mut input.as_bytes(), &mut out, &q);
            assert_eq!(got, want, "{input:?}");
            assert_eq!(
                String::from_utf8(out).unwrap(),
                q,
                "the question is written once"
            );
        }
        let two = Counts {
            matched: 2,
            replace: 0,
            download: 0,
        };
        assert!(two.text().starts_with("2 match Hugging Face, "));
        assert!(refusal(Path::new("/m/x"), &c, "otherwise advice").msg.contains(
            "(1 match Hugging Face, 2 will be replaced, 3 to download); it is left untouched — rerun with --force"
        ));
    }

    #[test]
    fn the_survey_counts_matches_replacements_and_downloads() {
        let d = tempfile::tempdir().unwrap();
        let files = [f("same", 3), f("short", 3), f("gone", 3)];
        std::fs::write(d.path().join("same"), b"abc").unwrap();
        std::fs::write(d.path().join("short"), b"a").unwrap();
        let paths: Vec<PathBuf> = files.iter().map(|x| d.path().join(&x.path)).collect();
        let (c, m) = survey(&files, &paths).unwrap();
        assert_eq!(
            c,
            Counts {
                matched: 1,
                replace: 1,
                download: 1
            }
        );
        assert_eq!(m.matched, ["same"]);
        assert!(
            m.replace.is_empty(),
            "a wrong size is no same-size mismatch: {m:?}"
        );
        std::fs::write(d.path().join("gone.part"), b"x").unwrap();
        let e = survey(&files, &paths).unwrap_err();
        assert_eq!(e.exit, Exit::Usage);
        assert!(
            e.msg.contains("gone.part was not made by rv-pull"),
            "{}",
            e.msg
        );
    }
}
