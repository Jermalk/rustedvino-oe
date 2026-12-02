//! The exit-code contract between `rv-pull` and its caller (`rv pull`). The table in this
//! crate's `README.md` is the contract; a unit test here and one in `rv` pin both sides to it.

use std::fmt;

/// How `rv-pull` ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    /// Every file is present and verified.
    Ok,
    /// Bad arguments, or a destination `rv-pull` will not write into.
    Usage,
    /// Unknown name, repo not found / private / gated, or a revision or file that is not there.
    NotFound,
    /// Network trouble that outlasted the retries; what was downloaded is kept.
    Network,
    /// A file did not match Hugging Face's sha256 (or size); the bad copy was deleted.
    Verify,
    /// Not enough free disk space, before the start or while writing.
    Disk,
    /// Interrupted (Ctrl-C / SIGTERM / SIGHUP); rerunning the same command resumes.
    Interrupted,
}

impl Exit {
    /// Every variant, in code order.
    pub const ALL: [Self; 7] = [
        Self::Ok,
        Self::Usage,
        Self::NotFound,
        Self::Network,
        Self::Verify,
        Self::Disk,
        Self::Interrupted,
    ];

    /// The process exit code.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Ok => 0,
            Self::Usage => 2,
            Self::NotFound => 3,
            Self::Network => 4,
            Self::Verify => 5,
            Self::Disk => 6,
            Self::Interrupted => 7,
        }
    }

    /// The short name used in the README table.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Usage => "usage",
            Self::NotFound => "not-found",
            Self::Network => "network",
            Self::Verify => "verify",
            Self::Disk => "disk",
            Self::Interrupted => "interrupted",
        }
    }

    /// Whether rerunning the same command continues from where this run stopped.
    #[must_use]
    pub const fn resumable(self) -> bool {
        matches!(
            self,
            Self::Network | Self::Verify | Self::Interrupted | Self::Disk
        )
    }
}

/// A failed pull: the exit kind plus one plain sentence (what happened and what to do).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullError {
    /// The exit code class.
    pub exit: Exit,
    /// The message, without the `error:` prefix.
    pub msg: String,
    /// Whether to print "rerun … to continue" (default: the exit class is resumable).
    pub rerun: bool,
    /// Set for a file the server no longer has (HTTP 404 on the file): the server's words, as
    /// `": <message>"` or empty. The pull rewords `msg` by where the commit came from.
    pub file_gone: Option<String>,
}

impl PullError {
    /// A new error of `exit` kind.
    pub fn new(exit: Exit, msg: impl Into<String>) -> Self {
        Self {
            exit,
            msg: msg.into(),
            rerun: exit.resumable(),
            file_gone: None,
        }
    }

    /// The same error without the rerun hint: rerunning will not help until the user acts
    /// (a permission problem, a read-only disk).
    #[must_use]
    pub fn without_rerun(mut self) -> Self {
        self.rerun = false;
        self
    }
}

impl fmt::Display for PullError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for PullError {}

/// Parses the `| code | name | ... |` rows of the README's exit-code table.
#[must_use]
pub fn readme_table(readme: &str) -> Vec<(u8, String)> {
    readme
        .lines()
        .filter_map(|l| {
            let mut cells = l.trim().strip_prefix('|')?.split('|').map(str::trim);
            let code = cells.next()?.parse::<u8>().ok()?;
            let name = cells.next()?.trim_matches('`').to_owned();
            Some((code, name))
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn the_readme_table_is_the_contract() {
        let table = readme_table(include_str!("../README.md"));
        let ours: Vec<(u8, String)> = Exit::ALL
            .iter()
            .map(|e| (e.code(), e.name().to_owned()))
            .collect();
        assert_eq!(table, ours);
    }

    #[test]
    fn rvs_copy_of_the_table_matches() {
        // rv keeps its own copy (it cannot depend on this crate); check it from this side too.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../rv/src/commands/pull.rs");
        let src = std::fs::read_to_string(path).expect("rv's pull.rs");
        let block = src
            .split("pub const PULL_EXIT")
            .nth(1)
            .and_then(|r| r.split("];").next())
            .expect("PULL_EXIT in rv");
        let theirs: Vec<(u8, String)> = block
            .lines()
            .filter_map(|l| {
                let l = l.trim().strip_prefix('(')?.strip_suffix("),")?;
                let (c, n) = l.split_once(',')?;
                Some((
                    c.trim().parse().ok()?,
                    n.trim().trim_matches('"').to_owned(),
                ))
            })
            .collect();
        let ours: Vec<(u8, String)> = Exit::ALL
            .iter()
            .map(|e| (e.code(), e.name().to_owned()))
            .collect();
        assert_eq!(theirs, ours);
    }

    #[test]
    fn codes_are_distinct_and_only_failures_are_nonzero() {
        let mut codes: Vec<u8> = Exit::ALL.iter().map(|e| e.code()).collect();
        codes.dedup();
        assert_eq!(codes.len(), Exit::ALL.len());
        assert_eq!(Exit::Ok.code(), 0);
        assert!(Exit::ALL[1..].iter().all(|e| e.code() != 0));
        // 2 is also what clap uses for a usage error, so a bad flag lands in the same class.
        assert_eq!(Exit::Usage.code(), 2);
    }
}
