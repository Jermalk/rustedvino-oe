//! Terminal output, all on stderr: one line per finished file, and on a terminal one live line
//! (bytes, rate, ETA) for the file in flight, redrawn at most 4 times a second.

use std::io::{IsTerminal, Write};
use std::time::{Duration, Instant};

/// Local text (paths, the rerun command, the revision typed) made safe to print: control
/// characters become `\u{..}` escapes. Never shortened, so a rerun line stays copy-pasteable.
#[must_use]
pub fn escape(s: &str) -> String {
    s.chars()
        .fold(String::with_capacity(s.len()), |mut out, c| {
            if c.is_control() {
                out.extend(c.escape_unicode());
            } else {
                out.push(c);
            }
            out
        })
}

/// Quotes an argument for a copy-pasteable shell line.
#[must_use]
pub fn shell_quote(a: &str) -> String {
    if !a.is_empty()
        && a.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./=:@+,".contains(&b))
    {
        a.to_owned()
    } else {
        format!("'{}'", a.replace('\'', r"'\''"))
    }
}

/// The command a rerun line names, and whether it is rv's (advice is then worded for rv).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rerun {
    /// Under `rv pull`, the command the user typed (rv passes it in `RV_PULL_RERUN`); alone,
    /// rv-pull's own command line, quoted. Not yet escaped for printing.
    pub command: String,
    /// Whether rv-pull runs under `rv pull`.
    pub under_rv: bool,
}

impl Rerun {
    /// From the environment: `RV_PULL_RERUN`, else this process's own arguments.
    #[must_use]
    pub fn from_env() -> Self {
        match std::env::var("RV_PULL_RERUN")
            .ok()
            .filter(|s| !s.is_empty())
        {
            Some(command) => Self {
                command,
                under_rv: true,
            },
            None => Self {
                command: std::iter::once("rv-pull".to_owned())
                    .chain(std::env::args().skip(1).map(|a| shell_quote(&a)))
                    .collect::<Vec<_>>()
                    .join(" "),
                under_rv: false,
            },
        }
    }
}

/// Text from the network (file names, server messages) made safe to print: control characters
/// (ANSI escapes, carriage returns, newlines) become `\u{..}` escapes, and it is cut at 300 chars.
#[must_use]
pub fn clean(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(300));
    for (i, c) in s.chars().enumerate() {
        if i >= 300 {
            out.push('…');
            break;
        }
        if c.is_control() {
            out.extend(c.escape_unicode());
        } else {
            out.push(c);
        }
    }
    out
}

/// `1.5 GiB`, `408.3 MiB`, `12.0 KiB`, `766 B`.
#[must_use]
#[allow(clippy::cast_precision_loss)] // display only
pub fn bytes(n: u64) -> String {
    const K: f64 = 1024.0;
    let f = n as f64;
    if f >= K * K * K {
        format!("{:.2} GiB", f / (K * K * K))
    } else if f >= K * K {
        format!("{:.1} MiB", f / (K * K))
    } else if f >= K {
        format!("{:.1} KiB", f / K)
    } else {
        format!("{n} B")
    }
}

/// `42s`, `3m05s`, `1h02m`.
#[must_use]
pub fn duration(d: Duration) -> String {
    let s = d.as_secs();
    if s >= 3600 {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

/// The output sink.
pub struct Ui {
    tty: bool,
    live: bool,
    last_draw: Option<Instant>,
    /// Not a terminal: (file, last 10 % step printed, when) for the periodic log line.
    log: Option<(String, u64, Instant)>,
}

impl Default for Ui {
    fn default() -> Self {
        Self::new()
    }
}

impl Ui {
    /// Live line only when stderr is a terminal.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tty: std::io::stderr().is_terminal(),
            live: false,
            last_draw: None,
            log: None,
        }
    }

    /// Prints one permanent line (clearing a live line first).
    pub fn line(&mut self, s: &str) {
        self.clear();
        eprintln!("{s}");
    }

    /// Redraws the live line for a file in flight (terminal only; rate-limited).
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn progress(&mut self, name: &str, done: u64, total: u64, started: Instant, base: u64) {
        if !self.tty {
            self.log_line(name, done, total);
            return;
        }
        // Small files finish before a live line could say anything useful.
        if total < 1 << 20 {
            return;
        }
        if self
            .last_draw
            .is_some_and(|t| t.elapsed() < Duration::from_millis(250))
        {
            return;
        }
        self.last_draw = Some(Instant::now());
        let secs = started.elapsed().as_secs_f64().max(0.001);
        let rate = (done.saturating_sub(base)) as f64 / secs;
        let eta = if rate > 0.0 {
            duration(Duration::from_secs_f64(
                (total.saturating_sub(done)) as f64 / rate,
            ))
        } else {
            "-".to_owned()
        };
        let pct = (done * 100).checked_div(total).unwrap_or(100);
        // Rate and ETA only once they mean something: the first second is connection setup
        // and TCP slow start, and an ETA of "1h36m" there is noise.
        let speed = if secs >= 1.5 {
            format!("  {}/s  ETA {eta}", bytes(rate as u64))
        } else {
            String::new()
        };
        let mut err = std::io::stderr().lock();
        let _ = write!(
            err,
            "\r\x1b[2K  {name}  {} / {} ({pct}%){speed}",
            bytes(done),
            bytes(total)
        );
        let _ = err.flush();
        self.live = true;
    }

    /// Not a terminal (a log, a pipe): one plain line per 10 % step or every 30 s, for files
    /// of 16 MiB and more, so a long download shows life without flooding the log.
    fn log_line(&mut self, name: &str, done: u64, total: u64) {
        if total < 16 << 20 {
            return;
        }
        let step = done * 10 / total;
        let fresh = self.log.as_ref().is_none_or(|(n, _, _)| n != name);
        if fresh {
            self.log = Some((name.to_owned(), step, Instant::now()));
            return;
        }
        let Some((_, last_step, at)) = self.log.as_mut() else {
            return;
        };
        if done < total && (step > *last_step || at.elapsed() >= Duration::from_secs(30)) {
            *last_step = step;
            *at = Instant::now();
            eprintln!(
                "  ..  {name}  {} / {} ({}%)",
                bytes(done),
                bytes(total),
                (done * 100).checked_div(total).unwrap_or(100)
            );
        }
    }

    /// Clears the live line, if one is shown.
    pub fn clear(&mut self) {
        if self.live {
            let mut err = std::io::stderr().lock();
            let _ = write!(err, "\r\x1b[2K");
            let _ = err.flush();
            self.live = false;
        }
        self.last_draw = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn network_text_cannot_drive_the_terminal() {
        assert_eq!(clean("a.bin"), "a.bin");
        assert_eq!(clean("x\x1b[2Jy\r\n"), "x\\u{1b}[2Jy\\u{d}\\u{a}");
        assert_eq!(clean(&"z".repeat(400)).chars().count(), 301);
    }

    #[test]
    fn local_text_is_escaped_but_never_shortened() {
        let long = format!("rv-pull o/r --dest /{}", "deep/".repeat(100));
        assert_eq!(
            escape(&long),
            long,
            "a long rerun line stays copy-pasteable"
        );
        assert_eq!(escape("/m/a\x1bb"), "/m/a\\u{1b}b");
    }

    #[test]
    fn sizes_and_durations_read_naturally() {
        assert_eq!(bytes(766), "766 B");
        assert_eq!(bytes(2048), "2.0 KiB");
        assert_eq!(bytes(428_151_524), "408.3 MiB");
        assert_eq!(bytes(3 * 1024 * 1024 * 1024 / 2), "1.50 GiB");
        assert_eq!(duration(Duration::from_secs(42)), "42s");
        assert_eq!(duration(Duration::from_secs(185)), "3m05s");
        assert_eq!(duration(Duration::from_mins(62)), "1h02m");
    }
}
