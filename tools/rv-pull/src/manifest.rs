//! `<dest>/.rv-pull.json`: what a destination directory is being filled with. Written before
//! the first byte, so an interrupted first run still leaves a directory the rerun recognises,
//! and it pins the commit so a moving branch cannot mix two revisions.

use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::hf::RemoteFile;

/// The manifest's file name inside the destination.
pub const FILE_NAME: &str = ".rv-pull.json";

/// The manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// Schema version (1).
    pub version: u32,
    /// Hugging Face `org/repo`.
    pub repo: String,
    /// What was asked for: `--revision`, else the catalog entry's pinned commit, else `main`.
    pub requested_revision: String,
    /// The commit sha it resolved to on the first run.
    pub sha: String,
    /// Every file of that commit.
    pub files: Vec<RemoteFile>,
    /// Paths verified complete (sha256 for LFS files, size for the rest).
    #[serde(default)]
    pub verified: Vec<String>,
    /// All files verified.
    #[serde(default)]
    pub complete: bool,
}

impl Manifest {
    /// Reads `<dest>/.rv-pull.json`; `Ok(None)` when there is none.
    ///
    /// # Errors
    /// A manifest that exists but cannot be read or parsed.
    pub fn load(dest: &Path) -> Result<Option<Self>, String> {
        let p = dest.join(FILE_NAME);
        match std::fs::read(&p) {
            Ok(b) => serde_json::from_slice(&b)
                .map(Some)
                .map_err(|e| format!("{} is damaged ({e})", p.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("cannot read {}: {e}", p.display())),
        }
    }

    /// Writes it atomically: temp file, `fsync`, rename (so a crash or power cut leaves the old
    /// manifest or the new one, never a torn or empty file).
    ///
    /// # Errors
    /// The I/O error.
    pub fn save(&self, dest: &Path) -> std::io::Result<()> {
        use std::io::Write as _;
        let tmp = dest.join(format!("{FILE_NAME}.tmp"));
        let json = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        // Only rv-pull writes this name: whatever is there (a stale copy, a link) is replaced,
        // and a link is never written through.
        if crate::localio::present(&tmp) {
            std::fs::remove_file(&tmp)?;
        }
        let mut f = crate::localio::open_rw_nofollow(&tmp)?;
        f.write_all(&json)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, dest.join(FILE_NAME))
    }

    /// Whether `f` is recorded as verified (same path, and the manifest still lists the same
    /// size and sha256 for it).
    #[must_use]
    pub fn is_verified(&self, f: &RemoteFile) -> bool {
        self.verified.iter().any(|p| p == &f.path) && self.files.iter().any(|m| m == f)
    }

    /// Records `path` as verified.
    pub fn mark_verified(&mut self, path: &str) {
        if !self.verified.iter().any(|p| p == path) {
            self.verified.push(path.to_owned());
        }
    }
}

/// The local path of a repo file under `dest`, refusing anything that could leave `dest`
/// (absolute paths, `..`, empty or `.`-only components, backslashes, the manifest's own name).
#[must_use]
pub fn local_path(dest: &Path, repo_path: &str) -> Option<PathBuf> {
    if repo_path.is_empty()
        || repo_path.contains('\\')
        || repo_path.contains('\0')
        || repo_path.starts_with(FILE_NAME)
        || Path::new(repo_path)
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("part"))
        || repo_path
            .split('/')
            .any(|s| s.is_empty() || s == "." || s == ".." || !windows_safe(s))
    {
        return None;
    }
    let rel = Path::new(repo_path);
    let mut out = dest.to_path_buf();
    for c in rel.components() {
        match c {
            Component::Normal(s) => out.push(s),
            _ => return None,
        }
    }
    (out != dest).then_some(out)
}

/// On Windows, a path segment must not hold `:` (alternate data streams, drive letters) or
/// other characters Windows refuses, nor be a reserved device name (`CON`, `NUL`, `COM1`, …),
/// nor end in a dot or space. Elsewhere every segment passes.
#[must_use]
pub fn windows_safe(seg: &str) -> bool {
    if !cfg!(windows) {
        return true;
    }
    windows_segment_ok(seg)
}

/// The Windows segment rule itself (unit-tested on every platform).
#[must_use]
pub fn windows_segment_ok(seg: &str) -> bool {
    const RESERVED: [&str; 22] = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    let stem = seg.split('.').next().unwrap_or(seg).trim_end();
    !seg.chars()
        .any(|c| matches!(c, ':' | '<' | '>' | '"' | '|' | '?' | '*') || c.is_control())
        && !seg.ends_with('.')
        && !seg.ends_with(' ')
        && !RESERVED.iter().any(|r| r.eq_ignore_ascii_case(stem))
}

/// The `.part` path next to a final path.
#[must_use]
pub fn part_path(final_path: &Path) -> PathBuf {
    let mut s = final_path.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn repo_paths_cannot_escape_the_destination() {
        let d = Path::new("/m/x");
        assert_eq!(
            local_path(d, "a/b.bin"),
            Some(PathBuf::from("/m/x/a/b.bin"))
        );
        for bad in [
            "",
            "/etc/passwd",
            "../x",
            "a/../../x",
            "a/./b",
            ".",
            "a\\b",
            ".rv-pull.json",
            "x.part",
        ] {
            assert_eq!(local_path(d, bad), None, "{bad:?}");
        }
    }

    #[test]
    fn windows_names_that_would_misbehave_are_refused() {
        for bad in ["a:b", "con", "NUL.txt", "com1.bin", "x.", "x ", "a|b", "q?"] {
            assert!(!windows_segment_ok(bad), "{bad}");
        }
        for ok in ["config.json", "console.bin", "nul1", "a b.bin"] {
            assert!(windows_segment_ok(ok), "{ok}");
        }
    }

    #[test]
    fn a_manifest_round_trips_and_tracks_verified_files() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(Manifest::load(d.path()).unwrap(), None);
        let f = RemoteFile {
            blob_id: None,
            path: "a.bin".into(),
            size: 3,
            sha256: Some("ab".into()),
        };
        let mut m = Manifest {
            version: 1,
            repo: "o/r".into(),
            requested_revision: "main".into(),
            sha: "c0".into(),
            files: vec![f.clone()],
            verified: vec![],
            complete: false,
        };
        assert!(!m.is_verified(&f));
        m.mark_verified("a.bin");
        m.mark_verified("a.bin");
        assert_eq!(m.verified.len(), 1);
        assert!(m.is_verified(&f));
        // A file whose sha changed is not "verified" any more.
        let changed = RemoteFile {
            sha256: Some("cd".into()),
            ..f
        };
        assert!(!m.is_verified(&changed));
        m.save(d.path()).unwrap();
        assert_eq!(Manifest::load(d.path()).unwrap(), Some(m));
        std::fs::write(d.path().join(FILE_NAME), b"{").unwrap();
        assert!(Manifest::load(d.path()).unwrap_err().contains("damaged"));
    }
}
