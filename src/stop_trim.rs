// ============================================================
// src/stop_trim.rs — character-exact client stop strings (0.9.2 r092-rcB, D1)
// ============================================================
// OpenAI semantics for `stop`: the returned text ends right before the first
// occurrence of any stop string, and the stop string itself is never returned.
//
// OpenVINO GenAI matches stop strings on its decoded *token* text, so on its own
// it cannot cut inside a token: a stop that ends inside a token was kept, one
// that starts a token dropped the whole token (PBT PoC-B, D1). The bridge now
// sets `include_stop_str_in_output = true`, so GenAI returns everything up to
// and including the token that completed the match (it still ends generation
// there), and this module makes the cut, character-exact.
//
// CRASH COURSE — why a streaming hold-back:
//   A stop string can arrive split across two chunks ("Hel" + "lo" for stop
//   "llo"). Text that could still be the start of a stop string must not be
//   sent yet; everything before it is safe. The held tail is never longer
//   than the longest stop minus one character, and it is released at the end
//   of the stream when no stop matched.
// ============================================================

use crate::prompt_builder::ThinkPiece;

/// The stop strings a request's trimmer matches, from the request's `stop` list as the
/// bridge receives it: empty strings dropped (an empty stop would end every reply before
/// its first character), strings with a NUL dropped (the bridge cannot pass them to the
/// engine, so they never end generation), duplicates removed, order kept.
#[must_use]
pub fn usable_stops(stops: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(stops.len());
    for s in stops {
        if !s.is_empty() && !s.contains('\0') && !out.contains(s) {
            out.push(s.clone());
        }
    }
    out
}

/// Cuts a reply at the first client stop string, character-exact, fed in chunks.
///
/// "First" is the match that is *completed* earliest in the text; between matches that
/// complete at the same character, the one that starts earlier (the longer one) wins. That
/// is the only rule under which the result does not depend on how the text was chunked, so
/// a streamed reply and the same reply buffered agree.
///
/// r092-rp item 3 (rcB N2): matching runs one Knuth–Morris–Pratt automaton per stop over the
/// bytes as they arrive, its state carried across chunks, so a chunk costs
/// O(chunk bytes × stops) — the earlier scan re-searched the held tail on every chunk
/// (quadratic in a long stop's length). The automaton's state is also the hold-back: the
/// longest suffix of the text that is a proper prefix of a stop. Byte matching is
/// character-exact here: a stop is valid UTF-8, so every byte occurrence of it in valid UTF-8
/// text starts and ends on character boundaries.
#[derive(Debug)]
pub struct StopTrimmer {
    stops: Vec<Kmp>,
    /// Text received but not yet emitted (a possible stop-string start).
    held: String,
    stopped: bool,
}

/// One stop string's KMP automaton over bytes.
#[derive(Debug)]
struct Kmp {
    pat: Vec<u8>,
    /// `fail[i]`: the length of the longest proper prefix of `pat[..=i]` that is also its suffix.
    fail: Vec<usize>,
    /// How many bytes of `pat` the text received so far ends with (always `< pat.len()`).
    state: usize,
}

impl Kmp {
    fn new(stop: &str) -> Self {
        let pat = stop.as_bytes().to_vec();
        let mut fail = vec![0usize; pat.len()];
        let mut k = 0usize;
        for i in 1..pat.len() {
            while k > 0 && pat[i] != pat[k] {
                k = fail[k - 1];
            }
            if pat[i] == pat[k] {
                k += 1;
            }
            fail[i] = k;
        }
        Self {
            pat,
            fail,
            state: 0,
        }
    }

    /// Feed one byte; `true` when the stop is complete with it.
    fn step(&mut self, b: u8) -> bool {
        while self.state > 0 && self.pat[self.state] != b {
            self.state = self.fail[self.state - 1];
        }
        if self.pat[self.state] == b {
            self.state += 1;
        }
        if self.state == self.pat.len() {
            // Never read again: the trimmer stops at its first match.
            self.state = self.fail[self.state - 1];
            return true;
        }
        false
    }
}

impl StopTrimmer {
    /// A trimmer for `stops` (filtered by [`usable_stops`]); `None` when nothing is left, so
    /// a request without stops has no trimmer at all (no hold-back, no per-chunk work).
    #[must_use]
    pub fn new(stops: &[String]) -> Option<Self> {
        let stops: Vec<Kmp> = usable_stops(stops).iter().map(|s| Kmp::new(s)).collect();
        if stops.is_empty() {
            return None;
        }
        Some(Self {
            stops,
            held: String::new(),
            stopped: false,
        })
    }

    /// Whether a stop string has matched; from then on nothing more is emitted.
    #[must_use]
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Feed one decoded chunk; returns the text that is now safe to emit (possibly empty).
    /// On a match: the text before the stop string, and [`stopped`](Self::stopped) turns true.
    pub fn push(&mut self, chunk: &str) -> String {
        if self.stopped {
            return String::new();
        }
        let base = self.held.len();
        self.held.push_str(chunk);
        if let Some(cut) = self.first_match(base) {
            self.stopped = true;
            self.held.truncate(cut);
            return std::mem::take(&mut self.held);
        }
        let keep_from = self.hold_start();
        let tail = self.held.split_off(keep_from);
        std::mem::replace(&mut self.held, tail)
    }

    /// End of the text: the held tail (no stop matched), or nothing after a match.
    ///
    /// The automata forget their partial matches too (r092-rp review M1): text pushed after a
    /// `finish` is a new text — `ChannelStops` finishes a channel at every channel switch, and a
    /// stop must not complete across the gap with text the client already received.
    pub fn finish(&mut self) -> String {
        for k in &mut self.stops {
            k.state = 0;
        }
        std::mem::take(&mut self.held)
    }

    /// A whole (buffered) text through the same rule: `(text before the first stop, matched)`.
    #[must_use]
    pub fn trim_whole(stops: &[String], text: &str) -> (String, bool) {
        match Self::new(stops) {
            Some(mut t) => {
                let mut out = t.push(text);
                out.push_str(&t.finish());
                (out, t.stopped())
            }
            None => (text.to_owned(), false),
        }
    }

    /// Feed the new bytes `held[base..]` to every automaton; the byte index where the first
    /// completed match starts, or `None`.
    ///
    /// The match completed earliest wins (the first byte at which any stop completes); between
    /// stops completing at that byte, the longest (it starts earlier). Every match lies inside
    /// `held`: the emitted text before it can start no stop string (see
    /// [`hold_start`](Self::hold_start)).
    fn first_match(&mut self, base: usize) -> Option<usize> {
        let bytes = self.held.as_bytes();
        for (i, &b) in bytes.iter().enumerate().skip(base) {
            let mut longest: Option<usize> = None;
            for k in &mut self.stops {
                if k.step(b) {
                    longest = longest.max(Some(k.pat.len()));
                }
            }
            if let Some(len) = longest {
                // Invariant: the match starts inside `held` (its first bytes were held back, and
                // `finish` resets the automata). Guarded rather than a bare subtraction: were it
                // ever broken, the cut lands at the start of `held` instead of overflowing.
                let start = (i + 1).checked_sub(len);
                debug_assert!(start.is_some(), "a stop match starts before the held text");
                return Some(start.unwrap_or(0));
            }
        }
        None
    }

    /// Byte index from which `held` must stay held: the start of its longest suffix that is
    /// a proper prefix of some stop string (`held.len()` when there is none) — the largest
    /// automaton state. That suffix lies within `held` (the text before it can start no stop).
    fn hold_start(&self) -> usize {
        let hold = self.stops.iter().map(|k| k.state).max().unwrap_or(0);
        // Invariant (with `finish` resetting the automata): a state is the length of a suffix of
        // the text since the last `finish` that is a proper prefix of a stop; such a suffix was
        // held back, so it lies within `held`. The clamp only keeps a release build safe.
        debug_assert!(
            hold <= self.held.len(),
            "automaton state beyond the held text"
        );
        self.held.len() - hold.min(self.held.len())
    }
}

/// The chat route's stop stage: one [`StopTrimmer`] per output channel (`content`,
/// `reasoning_content`), on the text the client receives — after the reasoning split and the
/// special-token strips, so a stop never matches inside a stripped marker.
///
/// The engine matches stops over everything it generates, reasoning included, and ends the
/// generation at the first match; so a match in either channel ends the reply here too: the
/// channel's text before the stop is emitted, nothing after it (in either channel). A stop
/// cannot span the two channels (the reasoning markup separates them), so when the output
/// switches channel the other channel's held tail is released.
#[derive(Debug)]
pub struct ChannelStops {
    content: StopTrimmer,
    reasoning: StopTrimmer,
    stopped: bool,
}

impl ChannelStops {
    /// The stage for a request's `stop` list; `None` when it has no usable stop (no stage).
    #[must_use]
    pub fn new(stops: &[String]) -> Option<Self> {
        Some(Self {
            content: StopTrimmer::new(stops)?,
            reasoning: StopTrimmer::new(stops)?,
            stopped: false,
        })
    }

    /// Whether a stop string matched in either channel.
    #[must_use]
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Decided pieces in, the pieces safe to emit out (in order, empty ones dropped).
    pub fn pass(&mut self, pieces: Vec<ThinkPiece>) -> Vec<ThinkPiece> {
        let mut out = Vec::with_capacity(pieces.len() + 1);
        for piece in pieces {
            if self.stopped {
                break;
            }
            match piece {
                ThinkPiece::Content(s) => {
                    out.push(ThinkPiece::Reasoning(self.reasoning.finish()));
                    out.push(ThinkPiece::Content(self.content.push(&s)));
                    self.stopped = self.content.stopped();
                }
                ThinkPiece::Reasoning(s) => {
                    out.push(ThinkPiece::Content(self.content.finish()));
                    out.push(ThinkPiece::Reasoning(self.reasoning.push(&s)));
                    self.stopped = self.reasoning.stopped();
                }
            }
        }
        out.retain(
            |p| !matches!(p, ThinkPiece::Content(s) | ThinkPiece::Reasoning(s) if s.is_empty()),
        );
        out
    }

    /// End of the stream: the held tail (at most one channel holds one), or nothing after a
    /// match.
    pub fn flush(&mut self) -> Vec<ThinkPiece> {
        let mut out = vec![
            ThinkPiece::Reasoning(self.reasoning.finish()),
            ThinkPiece::Content(self.content.finish()),
        ];
        out.retain(
            |p| !matches!(p, ThinkPiece::Content(s) | ThinkPiece::Reasoning(s) if s.is_empty()),
        );
        out
    }

    /// A buffered reply through the same rule: the reasoning (which the model wrote first) is
    /// trimmed first; a match there empties `content`. Returns `(reasoning, content, matched)`.
    #[must_use]
    pub fn trim_reply(
        stops: &[String],
        reasoning: Option<String>,
        content: &str,
    ) -> (Option<String>, String, bool) {
        let (reasoning, content, cut) = Self::trim_reply_at(stops, reasoning, content);
        (reasoning, content, cut.is_some())
    }

    /// [`trim_reply`](Self::trim_reply), also saying which channel the stop cut (the channel
    /// whose text now ends at the cut edge), or `None` when no stop matched (r092-rp item 1).
    #[must_use]
    pub fn trim_reply_at(
        stops: &[String],
        reasoning: Option<String>,
        content: &str,
    ) -> (Option<String>, String, Option<CutChannel>) {
        if let Some(r) = &reasoning {
            let (r, matched) = StopTrimmer::trim_whole(stops, r);
            if matched {
                return (Some(r), String::new(), Some(CutChannel::Reasoning));
            }
        }
        let (content, matched) = StopTrimmer::trim_whole(stops, content);
        (reasoning, content, matched.then_some(CutChannel::Content))
    }
}

/// The channel a client stop string cut in a buffered chat reply ([`ChannelStops::trim_reply_at`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutChannel {
    /// The stop matched in `reasoning_content` (`content` is then empty).
    Reasoning,
    /// The stop matched in `content`.
    Content,
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn stops(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    /// Feed `chunks` one by one; the emitted text, joined, and whether it stopped.
    fn feed(list: &[&str], chunks: &[&str]) -> (String, bool, Vec<String>) {
        let mut t = StopTrimmer::new(&stops(list)).unwrap();
        let mut pieces: Vec<String> = chunks.iter().map(|c| t.push(c)).collect();
        pieces.push(t.finish());
        (pieces.concat(), t.stopped(), pieces)
    }

    /// Every split of `text` into two chunks (at char boundaries) and one char per chunk gives
    /// the same result as the buffered whole.
    fn assert_chunking_invariant(list: &[&str], text: &str) {
        let (whole, whole_stopped) = StopTrimmer::trim_whole(&stops(list), text);
        for (i, _) in text.char_indices().skip(1) {
            let (out, s, _) = feed(list, &[&text[..i], &text[i..]]);
            assert_eq!(
                (out.as_str(), s),
                (whole.as_str(), whole_stopped),
                "split at {i}"
            );
        }
        let chars: Vec<String> = text.chars().map(String::from).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let (out, s, _) = feed(list, &refs);
        assert_eq!((out, s), (whole, whole_stopped), "one char per chunk");
    }

    #[test]
    fn no_usable_stop_means_no_trimmer() {
        assert!(StopTrimmer::new(&[]).is_none());
        assert!(StopTrimmer::new(&stops(&["", "a\0b"])).is_none());
        assert_eq!(
            StopTrimmer::trim_whole(&stops(&[""]), "Hello"),
            ("Hello".to_owned(), false)
        );
    }

    #[test]
    fn usable_stops_drops_empty_nul_and_duplicates_keeping_order() {
        assert_eq!(
            usable_stops(&stops(&["b", "", "a", "b", "x\0", "a"])),
            stops(&["b", "a"])
        );
    }

    /// The PBT PoC-B D1 map on "Hello, world": every stop ends the text right before it.
    #[test]
    fn the_poc_b_map_is_character_exact() {
        let tokens = ["Hello", ",", " world"];
        for (stop, want) in [
            ("l", "He"),
            ("lo", "Hel"),
            ("llo", "He"),
            ("d", "Hello, worl"),
            ("wor", "Hello, "),
            ("Hello", ""),
            (" world", "Hello,"),
        ] {
            let (out, stopped, _) = feed(&[stop], &tokens);
            assert_eq!((out.as_str(), stopped), (want, true), "stop {stop:?}");
        }
    }

    #[test]
    fn a_stop_split_across_chunks_is_held_then_cut() {
        let (out, stopped, pieces) = feed(&["END"], &["abc E", "N", "D tail"]);
        assert_eq!((out.as_str(), stopped), ("abc ", true));
        // "E" and "EN" were held, never emitted.
        assert_eq!(pieces[0], "abc ");
        assert_eq!(pieces[1], "");
    }

    #[test]
    fn a_held_tail_that_does_not_complete_is_released_at_once() {
        let (_, _, pieces) = feed(&["END"], &["abc E", "Nx", "y"]);
        assert_eq!(pieces, ["abc ", "ENx", "y", ""]);
    }

    #[test]
    fn no_match_flushes_the_held_tail_at_the_end() {
        let (out, stopped, pieces) = feed(&["END"], &["the E", "N"]);
        assert_eq!((out.as_str(), stopped), ("the EN", false));
        assert_eq!(pieces.last().unwrap(), "EN");
    }

    #[test]
    fn a_stop_at_position_zero_returns_nothing() {
        assert_eq!(feed(&["Hi"], &["Hi there"]).0, "");
        assert_eq!(feed(&["Hi"], &["H", "i there"]).0, "");
        assert!(feed(&["Hi"], &["H", "i there"]).1);
    }

    #[test]
    fn nothing_is_emitted_after_a_match() {
        let mut t = StopTrimmer::new(&stops(&["x"])).unwrap();
        assert_eq!(t.push("abxcd"), "ab");
        assert_eq!(t.push("more x text"), "");
        assert_eq!(t.finish(), "");
        assert!(t.stopped());
    }

    /// Overlapping stops: the earliest *completed* match wins, ties go to the earlier start.
    #[test]
    fn overlapping_prefixes_resolve_by_completion_then_start() {
        // In "xab" both complete at the same char; "ab" starts earlier → cut before it.
        assert_eq!(feed(&["ab", "b"], &["xab"]).0, "x");
        assert_eq!(feed(&["b", "ab"], &["x", "a", "b"]).0, "x");
        // "b" completes (at 2) before "abcd" (at 4): cut before "b", in every chunking.
        assert_eq!(feed(&["abcd", "b"], &["abcd"]).0, "a");
        assert_eq!(feed(&["abcd", "b"], &["ab", "cd"]).0, "a");
        assert_chunking_invariant(&["abcd", "b"], "zzabcdzz");
        assert_chunking_invariant(&["ab", "b", "bab"], "aabbabab");
    }

    #[test]
    fn multibyte_text_and_stops_are_cut_on_char_boundaries() {
        // Polish and Vietnamese, stop split inside a multi-byte run.
        let (out, stopped, _) = feed(&["żółć"], &["Zażó", "łć gęślą"]);
        assert_eq!((out.as_str(), stopped), ("Za", true));
        let (out, stopped, _) = feed(&["Việt"], &["Tiếng Vi", "ệt Nam"]);
        assert_eq!((out.as_str(), stopped), ("Tiếng ", true));
        assert_chunking_invariant(&["ęś", "ą"], "Zażółć gęślą jaźń");
        assert_chunking_invariant(&["Nam"], "Tiếng Việt Nam ơi");
        // The hold-back counts characters: a 2-char stop holds at most 1 char (2 bytes here).
        let mut t = StopTrimmer::new(&stops(&["ąx"])).unwrap();
        assert_eq!(t.push("aąą"), "aą");
        assert_eq!(t.finish(), "ą");
    }

    #[test]
    fn the_hold_back_is_at_most_the_longest_stop_minus_one_char() {
        let mut t = StopTrimmer::new(&stops(&["abcdef", "q"])).unwrap();
        // "abcde" could still start "abcdef" — all 5 chars held, nothing more.
        assert_eq!(t.push("xxabcde"), "xx");
        assert_eq!(t.push("z"), "abcdez");
        // One-char stops never hold anything back.
        let mut t = StopTrimmer::new(&stops(&["q"])).unwrap();
        assert_eq!(t.push("abc"), "abc");
    }

    #[test]
    fn a_very_long_stop_works_and_holds_only_a_real_prefix() {
        let long = "x".repeat(300) + "END";
        let mut t = StopTrimmer::new(&stops(&[&long])).unwrap();
        // Text that cannot start the stop is not held, however long the stop is.
        assert_eq!(t.push("hello"), "hello");
        let text = format!("pre {long} post");
        assert_eq!(StopTrimmer::trim_whole(&stops(&[&long]), &text).0, "pre ");
        assert_chunking_invariant(&[&long, "y"], &format!("ab{long}cd"));
    }

    #[test]
    fn duplicate_stops_behave_as_one() {
        assert_eq!(feed(&["o", "o"], &["Hello"]).0, "Hell");
    }

    fn c(s: &str) -> ThinkPiece {
        ThinkPiece::Content(s.to_owned())
    }
    fn r(s: &str) -> ThinkPiece {
        ThinkPiece::Reasoning(s.to_owned())
    }

    #[test]
    fn channel_stops_absent_without_a_usable_stop() {
        assert!(ChannelStops::new(&stops(&[""])).is_none());
    }

    #[test]
    fn a_channel_switch_releases_the_other_channels_tail() {
        let mut st = ChannelStops::new(&stops(&["END"])).unwrap();
        // "E" is held in reasoning; the switch to content releases it there.
        assert_eq!(st.pass(vec![r("think E")]), vec![r("think ")]);
        assert_eq!(st.pass(vec![c("Nanswer")]), vec![r("E"), c("Nanswer")]);
        assert!(st.flush().is_empty());
        assert!(!st.stopped());
    }

    #[test]
    fn a_match_in_reasoning_ends_both_channels() {
        let mut st = ChannelStops::new(&stops(&["STOP"])).unwrap();
        assert_eq!(
            st.pass(vec![r("a ST"), r("OP b"), c("answer")]),
            vec![r("a ")]
        );
        assert!(st.stopped());
        assert!(st.pass(vec![c("more")]).is_empty());
        assert!(st.flush().is_empty());
    }

    #[test]
    fn a_match_in_content_cuts_content_and_keeps_reasoning() {
        let mut st = ChannelStops::new(&stops(&["\n\n"])).unwrap();
        let mut out = st.pass(vec![r("plan"), c("line one\n")]);
        out.extend(st.pass(vec![c("\nline two")]));
        out.extend(st.flush());
        assert_eq!(out, vec![r("plan"), c("line one")]);
        assert!(st.stopped());
    }

    #[test]
    fn the_held_tail_is_flushed_at_the_end_without_a_match() {
        let mut st = ChannelStops::new(&stops(&["xyz"])).unwrap();
        assert_eq!(st.pass(vec![c("abx")]), vec![c("ab")]);
        assert_eq!(st.flush(), vec![c("x")]);
    }

    /// Review M1: content, then reasoning, then content again, with a stop split across the
    /// reasoning gap (`ab` | `c`). The first content's held `ab` is released at the switch;
    /// the stop must not complete with the `c` after the gap (before the fix the automaton
    /// kept its state, cut there, and in a debug build overflowed the cut index).
    #[test]
    fn a_stop_does_not_complete_across_a_channel_switch() {
        let mut st = ChannelStops::new(&stops(&["abc"])).unwrap();
        let mut out = st.pass(vec![c("xab")]);
        out.extend(st.pass(vec![r("think")]));
        out.extend(st.pass(vec![c("c tail")]));
        out.extend(st.flush());
        assert!(!st.stopped());
        let text: String = out
            .iter()
            .map(|p| match p {
                ThinkPiece::Content(s) | ThinkPiece::Reasoning(s) => s.as_str(),
            })
            .collect();
        assert_eq!(text, "xabthinkc tail");
        // One pass carrying all three pieces: the same.
        let mut st = ChannelStops::new(&stops(&["abc"])).unwrap();
        let mut out = st.pass(vec![c("xab"), r("think"), c("c tail")]);
        out.extend(st.flush());
        assert!(!st.stopped());
        assert_eq!(out, vec![c("x"), c("ab"), r("think"), c("c tail")]);
    }

    #[test]
    fn trim_reply_matches_the_streamed_stage() {
        let s = stops(&["STOP"]);
        assert_eq!(
            ChannelStops::trim_reply(&s, Some("a STOP b".into()), "answer"),
            (Some("a ".into()), String::new(), true)
        );
        assert_eq!(
            ChannelStops::trim_reply(&s, Some("plan".into()), "x STOP y"),
            (Some("plan".into()), "x ".into(), true)
        );
        assert_eq!(
            ChannelStops::trim_reply(&s, None, "no match"),
            (None, "no match".into(), false)
        );
    }

    // ---- r092-rp item 3 (rcB N2): the KMP matcher against the scan it replaced ----

    /// The matcher before r092-rp item 3 (the r092-rcB scan: `find` per stop over the held tail,
    /// hold = longest held suffix that is a proper prefix of a stop), kept verbatim as the
    /// reference the KMP trimmer must equal chunk by chunk.
    struct ScanReference {
        stops: Vec<String>,
        max_hold_chars: usize,
        held: String,
        stopped: bool,
    }

    impl ScanReference {
        fn new(stops: &[String]) -> Option<Self> {
            let stops = usable_stops(stops);
            let longest = stops.iter().map(|s| s.chars().count()).max()?;
            Some(Self {
                stops,
                max_hold_chars: longest.saturating_sub(1),
                held: String::new(),
                stopped: false,
            })
        }

        fn push(&mut self, chunk: &str) -> String {
            if self.stopped {
                return String::new();
            }
            self.held.push_str(chunk);
            if let Some(cut) = self.first_match() {
                self.stopped = true;
                self.held.truncate(cut);
                return std::mem::take(&mut self.held);
            }
            let keep_from = self.hold_start();
            let tail = self.held.split_off(keep_from);
            std::mem::replace(&mut self.held, tail)
        }

        fn finish(&mut self) -> String {
            std::mem::take(&mut self.held)
        }

        fn first_match(&self) -> Option<usize> {
            self.stops
                .iter()
                .filter_map(|s| self.held.find(s.as_str()).map(|at| (at + s.len(), at)))
                .min()
                .map(|(_, at)| at)
        }

        fn hold_start(&self) -> usize {
            if self.max_hold_chars == 0 {
                return self.held.len();
            }
            let window = self
                .held
                .char_indices()
                .rev()
                .nth(self.max_hold_chars - 1)
                .map_or(0, |(i, _)| i);
            self.held[window..]
                .char_indices()
                .map(|(i, _)| window + i)
                .find(|&p| {
                    let suffix = &self.held[p..];
                    self.stops.iter().any(|s| s.starts_with(suffix))
                })
                .unwrap_or(self.held.len())
        }
    }

    /// A small deterministic generator (xorshift64*), so the property test needs no new
    /// dependency and every failure is reproducible from its printed case.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: usize) -> usize {
            usize::try_from(self.next() % (n as u64)).unwrap()
        }
        fn text(&mut self, alphabet: &[&str], max_len: usize) -> String {
            (0..self.below(max_len + 1))
                .map(|_| alphabet[self.below(alphabet.len())])
                .collect()
        }
    }

    /// Property: for random stops (overlapping, repeated, multibyte, empty / duplicate entries)
    /// and random text cut into random chunks at char boundaries, the KMP trimmer emits exactly
    /// what the replaced scan emits — every `push`, `stopped` after it, and `finish` (also at
    /// random points between pushes, review M1).
    #[test]
    fn kmp_trimmer_equals_the_replaced_scan_on_random_inputs() {
        let alphabets: [&[&str]; 4] = [
            &["a", "b"],
            &["a", "b", "c", " "],
            &["a", "é", "€", "\n"],
            &["ab", "a", "b", "ba"],
        ];
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for case in 0..20_000 {
            let alphabet = alphabets[case % alphabets.len()];
            let n_stops = 1 + rng.below(4);
            let list: Vec<String> = (0..n_stops).map(|_| rng.text(alphabet, 6)).collect();
            let text = rng.text(alphabet, 40);
            let (Some(mut kmp), Some(mut scan)) =
                (StopTrimmer::new(&list), ScanReference::new(&list))
            else {
                assert_eq!(
                    StopTrimmer::new(&list).is_none(),
                    ScanReference::new(&list).is_none()
                );
                continue;
            };
            let bounds: Vec<usize> = text
                .char_indices()
                .map(|(i, _)| i)
                .chain([text.len()])
                .collect();
            let mut at = 0usize;
            while at < text.len() {
                let next_pos = bounds.iter().position(|&b| b == at).unwrap() + 1;
                let step = 1 + rng.below(4);
                let end = bounds[(next_pos + step - 1).min(bounds.len() - 1)];
                let chunk = &text[at..end];
                assert_eq!(
                    kmp.push(chunk),
                    scan.push(chunk),
                    "case {case}: stops {list:?}, text {text:?}, chunk at {at}..{end}"
                );
                assert_eq!(kmp.stopped(), scan.stopped, "case {case}");
                // Review M1: a `finish` between pushes (a channel switch) starts a new text —
                // the scan forgets everything with its held tail; the automata must too.
                if rng.below(5) == 0 {
                    assert_eq!(
                        kmp.finish(),
                        scan.finish(),
                        "case {case}: stops {list:?}, text {text:?}, finish at {end}"
                    );
                }
                at = end;
            }
            assert_eq!(
                kmp.finish(),
                scan.finish(),
                "case {case}: stops {list:?}, text {text:?}"
            );
        }
    }

    /// N2: a very long stop fed one byte per chunk (the scan's worst case: a 20,000-byte
    /// partial match held and re-scanned on every chunk) — an occurrence that breaks one byte
    /// short is released, the next full one cuts; the stream equals the buffered whole.
    #[test]
    fn a_long_stop_fed_byte_by_byte_matches_the_scan() {
        let stop = "ab".repeat(10_000);
        let list = vec![stop.clone(), "zz".to_owned()];
        let text = format!("{}c{stop}tail", &stop[..stop.len() - 1]);
        let mut kmp = StopTrimmer::new(&list).unwrap();
        let mut out = String::new();
        for (i, _) in text.char_indices() {
            out.push_str(&kmp.push(&text[i..=i]));
            if kmp.stopped() {
                break;
            }
        }
        let want = format!("{}c", &stop[..stop.len() - 1]);
        assert!(kmp.stopped());
        assert_eq!(out, want);
        assert_eq!(StopTrimmer::trim_whole(&list, &text), (want, true));
    }
}
