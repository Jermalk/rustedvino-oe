//! Local disk errors, worded for the user. Only "no space" (ENOSPC / EDQUOT) is resumable as is;
//! anything else (permissions, a read-only disk) needs the user to act first, so it carries no
//! rerun hint.

use std::path::Path;

use crate::exit::{Exit, PullError};
use crate::ui::escape;

/// Whether `e` means the disk or the quota is full.
#[must_use]
pub fn is_no_space(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        std::io::ErrorKind::StorageFull | std::io::ErrorKind::QuotaExceeded
    ) || matches!(e.raw_os_error(), Some(28 | 122)) // ENOSPC, EDQUOT (Linux)
}

/// A failed write (create, write, rename, fsync) of `path`.
#[must_use]
pub fn write_error(path: &Path, e: &std::io::Error) -> PullError {
    let p = escape(&path.display().to_string());
    if is_no_space(e) {
        PullError::new(
            Exit::Disk,
            format!("the disk is full while writing {p}; free some space and rerun to continue"),
        )
    } else {
        PullError::new(
            Exit::Disk,
            format!(
                "cannot write {p}: {e}; check that this folder is writable (permissions, \
                 read-only disk) and pull again"
            ),
        )
        .without_rerun()
    }
}

/// A failed read of `path`.
#[must_use]
pub fn read_error(path: &Path, e: &std::io::Error) -> PullError {
    PullError::new(
        Exit::Disk,
        format!(
            "cannot read {}: {e}; check the file's permissions and pull again",
            escape(&path.display().to_string())
        ),
    )
    .without_rerun()
}

/// The length of `p` when it is a regular file — never following a symbolic link (a link, a
/// directory, or nothing there gives `None`).
#[must_use]
pub fn regular_len(p: &Path) -> Option<u64> {
    std::fs::symlink_metadata(p)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|m| m.len())
}

/// Whether something (a file, a directory, a link — even a dangling one) is at `p`.
#[must_use]
pub fn present(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok()
}

/// The first symbolic link among the directories between `dest` (exclusive) and `path`
/// (exclusive): writing `path` would go through it, out of the model folder. `dest` itself may
/// be a link (a `models_dir` on another disk is a normal setup).
#[must_use]
pub fn link_inside(dest: &Path, path: &Path) -> Option<std::path::PathBuf> {
    let rel = path.strip_prefix(dest).ok()?;
    let mut cur = dest.to_path_buf();
    let comps: Vec<_> = rel.components().collect();
    for c in comps.iter().take(comps.len().saturating_sub(1)) {
        cur.push(c);
        match std::fs::symlink_metadata(&cur) {
            Ok(m) if m.file_type().is_symlink() => return Some(cur),
            Ok(_) => {}
            Err(_) => return None, // not there yet: it will be created as a real directory
        }
    }
    None
}

/// Refuses to write `path` when a directory between `dest` and it is a symbolic link. Run before
/// planning and again right before each directory creation and rename, so a link planted while
/// the pull runs is caught too (a race of microseconds between this check and the system call
/// remains).
///
/// # Errors
/// [`Exit::Usage`] naming the link.
pub fn check_no_link(dest: &Path, path: &Path) -> Result<(), PullError> {
    match link_inside(dest, path) {
        None => Ok(()),
        Some(link) => Err(PullError::new(
            Exit::Usage,
            format!(
                "{} is a symbolic link; rv-pull does not write through links inside a model \
                 folder — replace it with a real directory and pull again",
                escape(&link.display().to_string())
            ),
        )),
    }
}

/// Opens (creating if needed) a file rv-pull writes, for read + write, without truncating. On
/// Unix with `O_NOFOLLOW`: a symbolic link at `p` makes the open fail instead of writing
/// through it.
///
/// # Errors
/// The I/O error (`ELOOP` for a link).
pub fn open_rw_nofollow(p: &Path) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.custom_flags(libc::O_NOFOLLOW);
    }
    o.open(p)
}

/// Makes room for rv-pull's own file at `p`: a symbolic link there is removed (only the link,
/// never what it points to); a directory or other non-file is refused.
///
/// # Errors
/// [`Exit::Usage`] for a directory or special file; a write error when the link cannot be
/// removed.
pub fn clear_non_file(p: &Path) -> Result<(), PullError> {
    let Ok(m) = std::fs::symlink_metadata(p) else {
        return Ok(());
    };
    if m.is_file() {
        return Ok(());
    }
    if m.file_type().is_symlink() {
        return std::fs::remove_file(p).map_err(|e| write_error(p, &e));
    }
    Err(PullError::new(
        Exit::Usage,
        format!(
            "{} is in the way and is not a file; move it away and pull again",
            escape(&p.display().to_string())
        ),
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn links_are_seen_not_followed() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path().join("m");
        let outside = d.path().join("outside");
        std::fs::create_dir_all(dest.join("real")).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(outside.join("doc.txt"), b"keep").unwrap();
        std::os::unix::fs::symlink(&outside, dest.join("sub")).unwrap();
        assert_eq!(
            link_inside(&dest, &dest.join("sub/t.bin")),
            Some(dest.join("sub"))
        );
        assert_eq!(
            link_inside(&dest, &dest.join("sub")),
            None,
            "the file itself"
        );
        assert_eq!(link_inside(&dest, &dest.join("real/x/t.bin")), None);
        let link = dest.join("a.part");
        std::os::unix::fs::symlink(outside.join("doc.txt"), &link).unwrap();
        assert_eq!(regular_len(&link), None);
        assert!(present(&link));
        assert!(open_rw_nofollow(&link).is_err(), "never opened through");
        clear_non_file(&link).unwrap();
        assert!(!present(&link));
        assert_eq!(std::fs::read(outside.join("doc.txt")).unwrap(), b"keep");
        assert_eq!(
            clear_non_file(&dest.join("real")).unwrap_err().exit,
            Exit::Usage
        );
    }

    #[test]
    fn only_no_space_keeps_the_rerun_hint() {
        let full = std::io::Error::from_raw_os_error(28);
        let quota = std::io::Error::from_raw_os_error(122);
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        let p = Path::new("/m/x");
        assert!(write_error(p, &full).rerun);
        assert!(write_error(p, &quota).rerun);
        let e = write_error(p, &denied);
        assert!(
            !e.rerun && e.exit == Exit::Disk && e.msg.contains("writable"),
            "{}",
            e.msg
        );
        let e = read_error(p, &denied);
        assert!(
            !e.rerun && e.msg.starts_with("cannot read /m/x"),
            "{}",
            e.msg
        );
    }
}
