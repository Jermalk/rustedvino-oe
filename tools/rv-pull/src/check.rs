//! What a downloaded file is checked against: the LFS sha256 for LFS files, the git blob sha1
//! (`blobId`, `sha1("blob <size>\0" + content)`) for the small ones, size alone when the Hub
//! lists neither.

use sha1::Sha1;
use sha2::{Digest, Sha256};

use crate::hf::RemoteFile;

/// A running check over a file's bytes, in order.
#[derive(Clone)]
pub enum Check {
    /// LFS sha256.
    Sha256(Sha256),
    /// Git blob sha1, header already fed.
    GitSha1(Sha1),
    /// Size only.
    Size,
}

/// A failed check: algorithm, got, want (lower-case hex).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch {
    /// `sha256` or `git sha1`.
    pub algo: &'static str,
    /// What the bytes hash to.
    pub got: String,
    /// What the Hub lists.
    pub want: String,
}

/// Lower-case hex of a digest.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

impl Check {
    /// A fresh check for `f` (no bytes seen).
    #[must_use]
    pub fn for_file(f: &RemoteFile) -> Self {
        if f.sha256.is_some() {
            Self::Sha256(Sha256::new())
        } else if f.blob_id.is_some() {
            let mut h = Sha1::new();
            h.update(format!("blob {}\0", f.size).as_bytes());
            Self::GitSha1(h)
        } else {
            Self::Size
        }
    }

    /// Whether this check reads the bytes at all.
    #[must_use]
    pub fn needs_bytes(&self) -> bool {
        !matches!(self, Self::Size)
    }

    /// Feeds the next bytes.
    pub fn update(&mut self, d: &[u8]) {
        match self {
            Self::Sha256(h) => h.update(d),
            Self::GitSha1(h) => h.update(d),
            Self::Size => {}
        }
    }

    /// Finishes the check against `f` (the caller has already checked the size).
    ///
    /// # Errors
    /// The mismatch.
    pub fn finish(self, f: &RemoteFile) -> Result<(), Mismatch> {
        let (algo, got, want) = match self {
            Self::Sha256(h) => ("sha256", hex(&h.finalize()), f.sha256.clone()),
            Self::GitSha1(h) => ("git sha1", hex(&h.finalize()), f.blob_id.clone()),
            Self::Size => return Ok(()),
        };
        match want {
            Some(w) if w == got => Ok(()),
            Some(want) => Err(Mismatch { algo, got, want }),
            None => Ok(()),
        }
    }

    /// The "ok" word for the summary line of `f`.
    #[must_use]
    pub fn ok_label(f: &RemoteFile) -> &'static str {
        if f.sha256.is_some() {
            "sha256 ok"
        } else if f.blob_id.is_some() {
            "git sha1 ok"
        } else {
            "size ok"
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn file(size: u64, sha256: Option<&str>, blob: Option<&str>) -> RemoteFile {
        RemoteFile {
            path: "x".into(),
            size,
            sha256: sha256.map(str::to_owned),
            blob_id: blob.map(str::to_owned),
        }
    }

    #[test]
    fn git_blob_sha1_matches_git_hash_object() {
        // `printf 'hello\n' | git hash-object --stdin` = ce013625030ba8dba906f756967f9e9ca394464a
        let f = file(6, None, Some("ce013625030ba8dba906f756967f9e9ca394464a"));
        let mut c = Check::for_file(&f);
        c.update(b"hel");
        c.update(b"lo\n");
        assert_eq!(c.finish(&f), Ok(()));
        let mut c = Check::for_file(&f);
        c.update(b"hellO\n");
        assert_eq!(c.finish(&f).unwrap_err().algo, "git sha1");
    }

    #[test]
    fn lfs_files_use_sha256_and_plain_files_without_a_blob_id_size_only() {
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let f = file(3, Some(abc), Some("ignored-for-lfs"));
        let mut c = Check::for_file(&f);
        c.update(b"abc");
        assert_eq!(c.finish(&f), Ok(()));
        assert_eq!(Check::ok_label(&f), "sha256 ok");
        let f = file(3, None, None);
        assert!(!Check::for_file(&f).needs_bytes());
        assert_eq!(Check::ok_label(&f), "size ok");
        assert_eq!(hex(&[0, 0xab]), "00ab");
    }
}
