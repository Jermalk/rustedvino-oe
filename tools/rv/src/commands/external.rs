//! Git-style helper dispatch: `rv foo ARGS` with no built-in `foo` runs the
//! helper binary `rv-foo ARGS`, found next to the `rv` binary first, then on
//! `$PATH`. Helpers keep heavy or optional code (`rv-pull`'s TLS stack) out of
//! `rv` itself.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Exit code when a helper exists but cannot be started (the shell's "cannot execute").
pub const HELPER_MISSING: i32 = 127;

/// What a dispatch attempt did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dispatch {
    /// The helper ran (or could not start); its exit code.
    Ran(i32),
    /// No helper: the caller reports the unknown verb (clap's error, with its suggestion).
    NotFound,
}

/// The helper's file name for a verb: `rv-<verb>` (`rv-<verb>.exe` on Windows).
#[must_use]
pub fn helper_file_name(verb: &str) -> String {
    format!("rv-{verb}{}", std::env::consts::EXE_SUFFIX)
}

/// Whether `verb` can name a helper: ASCII letters, digits and `-`, not starting with `-`.
/// Refuses path tricks (`../x`, `a/b`) before any lookup.
#[must_use]
pub fn valid_verb(verb: &str) -> bool {
    !verb.is_empty()
        && !verb.starts_with('-')
        && verb.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// Finds `rv-<verb>`: in `exe_dir` (the directory of the running `rv`) first, then in each
/// directory of `path_var` (a `$PATH`-style list). `None` when no regular file matches.
#[must_use]
pub fn find_helper(
    verb: &str,
    exe_dir: Option<&Path>,
    path_var: Option<&OsStr>,
) -> Option<PathBuf> {
    if !valid_verb(verb) {
        return None;
    }
    let name = helper_file_name(verb);
    let from_path = path_var
        .map(|p| std::env::split_paths(p).collect::<Vec<_>>())
        .unwrap_or_default();
    exe_dir
        .map(Path::to_path_buf)
        .into_iter()
        .chain(from_path)
        .map(|d| d.join(&name))
        .find(|c| is_executable(c))
}

/// A regular file the OS would run: on Unix, one with an execute bit.
fn is_executable(p: &Path) -> bool {
    let Ok(m) = std::fs::metadata(p) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        m.is_file() && m.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        m.is_file()
    }
}

/// The directory holding the running `rv` binary, if it can be told.
#[must_use]
pub fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
}

/// Runs `rv <verb> <args>` as the helper `rv-<verb> <args>`. [`Dispatch::NotFound`] when there
/// is no such helper; a helper that exists but cannot start prints why and gives
/// [`HELPER_MISSING`].
#[must_use]
pub fn run(args: &[OsString]) -> Dispatch {
    let Some((verb, rest)) = args.split_first() else {
        return Dispatch::NotFound;
    };
    let verb = verb.to_string_lossy();
    let Some(helper) = find_helper(
        &verb,
        exe_dir().as_deref(),
        std::env::var_os("PATH").as_deref(),
    ) else {
        return Dispatch::NotFound;
    };
    match Command::new(&helper).args(rest).status() {
        Ok(st) => Dispatch::Ran(status_code(st)),
        Err(e) => {
            eprintln!("error: could not start {}: {e}", helper.display());
            Dispatch::Ran(HELPER_MISSING)
        }
    }
}

/// A child's exit status as an `rv` exit code: its code, or `128 + signal` when a signal
/// killed it (the shell convention), else 1.
#[must_use]
pub fn status_code(st: std::process::ExitStatus) -> i32 {
    if let Some(c) = st.code() {
        return c;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = st.signal() {
            return 128 + sig;
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(p: &Path) {
        std::fs::write(p, b"#!/bin/sh\n").unwrap_or_else(|e| panic!("write {}: {e}", p.display()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755))
                .unwrap_or_else(|e| panic!("chmod {}: {e}", p.display()));
        }
    }

    #[test]
    fn verbs_that_could_escape_the_directory_are_refused() {
        for bad in ["", "-x", "../pull", "a/b", "a\\b", "pu ll", "pull.exe"] {
            assert!(!valid_verb(bad), "{bad:?}");
        }
        for ok in ["pull", "my-tool", "x2"] {
            assert!(valid_verb(ok), "{ok:?}");
        }
    }

    #[test]
    fn the_helper_next_to_rv_wins_over_path() {
        let exe = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        let on_path = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        let name = helper_file_name("pull");
        touch(&exe.path().join(&name));
        touch(&on_path.path().join(&name));
        let path_var = std::env::join_paths([on_path.path()]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            find_helper("pull", Some(exe.path()), Some(&path_var)),
            Some(exe.path().join(&name))
        );
    }

    #[test]
    fn path_is_searched_in_order_when_nothing_is_next_to_rv() {
        let exe = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        let first = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        let second = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        let name = helper_file_name("pull");
        touch(&second.path().join(&name));
        let path_var =
            std::env::join_paths([first.path(), second.path()]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            find_helper("pull", Some(exe.path()), Some(&path_var)),
            Some(second.path().join(&name))
        );
        assert_eq!(find_helper("nope", Some(exe.path()), Some(&path_var)), None);
        // A directory with the helper's name is not a helper.
        std::fs::create_dir(first.path().join(helper_file_name("dir")))
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(find_helper("dir", None, Some(&path_var)), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_file_without_an_execute_bit_is_not_a_helper() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        let p = d.path().join(helper_file_name("noexec"));
        touch(&p);
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644))
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(find_helper("noexec", Some(d.path()), None), None);
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755))
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(find_helper("noexec", Some(d.path()), None), Some(p));
    }
}
