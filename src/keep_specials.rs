// ============================================================
// src/keep_specials.rs — keep-specials decode (0.9.2 r092-sp, W8 (1) + U1b)
// ============================================================
// By default the OpenVINO detokenizer drops every *special* added token from the
// decoded text. For models whose reasoning or tool-call markers are special tokens
// (Bielik: `<think>` / `<tool_call>`; Mistral: `[TOOL_CALLS]` / `[ARGS]`) that hides
// exactly the markers the server's parsers need: Bielik's thought then lands in
// `content` with no tags, Mistral's calls arrive as bare `name{json}`.
//
// For such a model the bridge decodes with `skip_special_tokens(false)`, and the
// engine thread removes the text of every other special token (EOS `<|im_end|>`,
// `</s>`, …) from the raw output before anything else sees it — the reasoning
// split, the tool-call parser, the thinking budget, the W7 joiner strip. The
// family markers stay. Per-model config key `keep_special_tokens`: `"auto"`
// (default) / `true` / `false`.
// ============================================================

use std::path::Path;
use std::sync::Arc;

use regex::Regex;

use crate::model_manager::config::read_json_text;

/// The reasoning and tool-call markers the server's parsers read, kept in the output when
/// keep-specials decode is on (every other special token's text is removed). `"auto"` turns
/// keep-specials on exactly when the model's token files mark one of these as special.
pub const FAMILY_MARKERS: [&str; 7] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "[TOOL_CALLS]",
    "[ARGS]",
    // r092-sp N1: tekken v11's call id marker (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{…}`).
    "[CALL_ID]",
];

/// The Mistral markers among [`FAMILY_MARKERS`] (a model keeping only these opts in per request,
/// `KeepDecode::mistral_only`).
pub const MISTRAL_MARKERS: [&str; 3] = ["[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"];

/// A special token that marks the `LiquidAI` LFM2 tool protocol. LFM2 also marks `<think>` as
/// special, but `"auto"` leaves it off (r092-sp P1): turning it on would move LFM2's thought
/// text out of `content`, a wire change for a family this round does not cover. `true` still
/// turns it on.
pub const LFM2_TOOL_MARKER: &str = "<|tool_call_start|>";

/// The per-model `keep_special_tokens` setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeepSpecialTokens {
    /// On when the model's token files mark a [`FAMILY_MARKERS`] entry as special (default).
    #[default]
    Auto,
    /// Always on.
    On,
    /// Always off (the detokenizer drops every special token, as before 0.9.2).
    Off,
}

impl KeepSpecialTokens {
    /// The config spelling: `"auto"`, `true` or `false`.
    #[must_use]
    pub fn as_json(self) -> serde_json::Value {
        match self {
            Self::Auto => serde_json::Value::String("auto".to_owned()),
            Self::On => serde_json::Value::Bool(true),
            Self::Off => serde_json::Value::Bool(false),
        }
    }

    /// Whether this is the default (`"auto"`).
    #[must_use]
    pub fn is_auto(&self) -> bool {
        *self == Self::Auto
    }
}

impl<'de> serde::Deserialize<'de> for KeepSpecialTokens {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        match &v {
            // R10 (owner): `null` means `"auto"`.
            serde_json::Value::Null => Ok(Self::Auto),
            serde_json::Value::String(s) if s == "auto" => Ok(Self::Auto),
            serde_json::Value::Bool(true) => Ok(Self::On),
            serde_json::Value::Bool(false) => Ok(Self::Off),
            other => Err(serde::de::Error::custom(format!(
                "keep_special_tokens must be \"auto\", true or false, got {other}"
            ))),
        }
    }
}

impl serde::Serialize for KeepSpecialTokens {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.as_json().serialize(s)
    }
}

/// The special added tokens of a model's token files.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SpecialTokenFacts {
    /// Every added token marked `"special": true` in `tokenizer.json` (`added_tokens`) or
    /// `tokenizer_config.json` (`added_tokens_decoder`), sorted, deduplicated.
    pub specials: Vec<String>,
    /// The same entries with their token ids, `(id, content)`, sorted, deduplicated.
    pub ids: Vec<(i64, String)>,
}

impl SpecialTokenFacts {
    /// Read the facts from `model_dir`. Missing or unreadable files contribute nothing (a
    /// model with no readable token file resolves `"auto"` to off). Blocking file I/O.
    #[must_use]
    pub fn read(model_dir: &Path) -> Self {
        let mut specials = Vec::new();
        let mut ids = Vec::new();
        if let Some(f) = parse::<TokenizerJson>(model_dir, "tokenizer.json") {
            for t in f.added_tokens.into_iter().filter(|t| t.special) {
                if let Some(id) = t.id {
                    ids.push((id, t.content.clone()));
                }
                specials.push(t.content);
            }
        }
        if let Some(f) = parse::<TokenizerConfigJson>(model_dir, "tokenizer_config.json") {
            for (key, t) in f
                .added_tokens_decoder
                .into_iter()
                .filter(|(_, t)| t.special)
            {
                if let Ok(id) = key.parse::<i64>() {
                    ids.push((id, t.content.clone()));
                }
                specials.push(t.content);
            }
        }
        specials.retain(|t| !t.is_empty());
        specials.sort();
        specials.dedup();
        ids.retain(|(_, t)| !t.is_empty());
        ids.sort();
        ids.dedup();
        Self { specials, ids }
    }

    /// r092-sp R3: the ids of every special token that is not a [`FAMILY_MARKERS`] entry — what
    /// the CB bridge drops before a keep-specials decode (sorted, deduplicated).
    #[must_use]
    pub fn drop_ids(&self) -> Vec<i64> {
        let mut out: Vec<i64> = self
            .ids
            .iter()
            .filter(|(_, t)| !FAMILY_MARKERS.contains(&t.as_str()))
            .map(|(id, _)| *id)
            .collect();
        out.dedup();
        out
    }

    /// The [`FAMILY_MARKERS`] these facts list as special.
    #[must_use]
    pub fn special_markers(&self) -> Vec<&'static str> {
        FAMILY_MARKERS
            .iter()
            .copied()
            .filter(|m| self.specials.iter().any(|s| s == m))
            .collect()
    }
}

/// What a model's `keep_special_tokens` resolved to at load.
#[derive(Debug, Clone)]
pub struct Resolution {
    /// `Some` = keep-specials decode on, with the output strip to apply; `None` = off.
    pub strip: Option<Arc<OutputStrip>>,
    /// The configured setting.
    pub setting: KeepSpecialTokens,
    /// The family markers the token files list as special (what `"auto"` looked at).
    pub markers: Vec<&'static str>,
}

/// r092-sp fix round: what the request path needs to know about a model's resolved keep-specials
/// decode (kept on the model record, handed out in `ChatContext`). All `false` = off.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeepDecode {
    /// Keep-specials decode is on.
    pub on: bool,
    /// On, and `<think>` is a special token: its reasoning arrives tagged and needs a think
    /// split even when the template does not hint thinking (R1: Bielik v3.1's `reasoning_effort`).
    pub think: bool,
    /// On, and the only markers kept are Mistral's (`[TOOL_CALLS]` / `[ARGS]`): useful only to a
    /// Mistral-family tools request; every other request decodes as before (R2).
    pub mistral_only: bool,
}

impl Resolution {
    /// Whether the bridge decodes with special tokens kept.
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.strip.is_some()
    }

    /// The request-path facts of this resolution.
    #[must_use]
    pub fn decode(&self) -> KeepDecode {
        let on = self.is_on();
        let mistral = |m: &&str| MISTRAL_MARKERS.contains(m);
        KeepDecode {
            on,
            think: on && self.markers.contains(&"<think>"),
            mistral_only: on && !self.markers.is_empty() && self.markers.iter().all(mistral),
        }
    }

    /// Log the resolved value once at load (INFO; no admin field in 0.9.2).
    pub fn log(&self, model_id: &str) {
        let setting = match self.setting {
            KeepSpecialTokens::Auto => "auto",
            KeepSpecialTokens::On => "true",
            KeepSpecialTokens::Off => "false",
        };
        tracing::info!(
            model_id,
            keep_special_tokens = setting,
            resolved = self.is_on(),
            special_markers = ?self.markers,
            stripped_specials = self.strip.as_ref().map_or(0, |s| s.len()),
            "keep-specials decode resolved"
        );
        if self.removes_nothing() {
            tracing::warn!(
                model_id,
                keep_special_tokens = setting,
                stripped_specials = self.strip.as_ref().map_or(0, |s| s.len()),
                "keep-specials decode is on but the token files give no special-token ids to \
                 drop: special-token text (the EOS included) may reach clients; check \
                 tokenizer.json / tokenizer_config.json or set keep_special_tokens to false"
            );
        }
    }

    /// r092-sp N3 (b): on, but the token files gave no ids for the bridge to drop (so the CB
    /// path removes nothing; with no strings either, neither do VLM / NPU).
    #[must_use]
    pub fn removes_nothing(&self) -> bool {
        self.strip.as_ref().is_some_and(|s| s.drop_ids.is_empty())
    }
}

/// Resolve `setting` against the token files of `model_dir`. Blocking file I/O.
#[must_use]
pub fn resolve(setting: KeepSpecialTokens, model_dir: &Path) -> Resolution {
    let facts = SpecialTokenFacts::read(model_dir);
    resolve_facts(setting, &facts)
}

/// [`resolve`] over already-read facts.
#[must_use]
pub fn resolve_facts(setting: KeepSpecialTokens, facts: &SpecialTokenFacts) -> Resolution {
    let markers = facts.special_markers();
    let lfm2 = facts.specials.iter().any(|s| s == LFM2_TOOL_MARKER);
    let on = match setting {
        KeepSpecialTokens::Auto => !markers.is_empty() && !lfm2,
        KeepSpecialTokens::On => true,
        KeepSpecialTokens::Off => false,
    };
    Resolution {
        strip: on.then(|| {
            let mut strip = OutputStrip::new(&facts.specials);
            strip.drop_ids = facts.drop_ids();
            Arc::new(strip)
        }),
        setting,
        markers,
    }
}

/// The special-token strings removed from a keep-specials model's raw output: every special
/// token but the [`FAMILY_MARKERS`].
#[derive(Debug, Default)]
pub struct OutputStrip {
    /// Alternation of the strip set, longest first; `None` when it is empty.
    re: Option<Regex>,
    /// The strip set, longest first.
    tokens: Vec<String>,
    /// Byte length of the longest token (the stream hold-back bound).
    max_len: usize,
    /// r092-sp R3: the strip set's token ids ([`SpecialTokenFacts::drop_ids`]): the CB bridge
    /// drops them before decode (exact), so the text strip runs on the VLM and NPU paths only.
    pub drop_ids: Vec<i64>,
}

impl OutputStrip {
    /// The strip for a model whose special tokens are `specials` (markers are kept).
    #[must_use]
    pub fn new<S: AsRef<str>>(specials: &[S]) -> Self {
        let mut tokens: Vec<String> = specials
            .iter()
            .map(|s| s.as_ref().to_owned())
            .filter(|s| !s.is_empty() && !FAMILY_MARKERS.contains(&s.as_str()))
            .collect();
        tokens.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        tokens.dedup();
        let re = if tokens.is_empty() {
            None
        } else {
            let pattern = tokens
                .iter()
                .map(|t| regex::escape(t))
                .collect::<Vec<_>>()
                .join("|");
            match Regex::new(&pattern) {
                Ok(re) => Some(re),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "keep-specials output strip failed to build; special-token text stays in \
                         the output"
                    );
                    None
                }
            }
        };
        let max_len = tokens.iter().map(String::len).max().unwrap_or(0);
        Self {
            re,
            tokens,
            max_len,
            drop_ids: Vec::new(),
        }
    }

    /// How many token strings are removed.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether nothing is removed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.re.is_none()
    }

    /// `s` with every strip-set token removed (a whole, non-streamed text).
    #[must_use]
    pub fn strip(&self, s: &str) -> String {
        match &self.re {
            Some(re) => re.replace_all(s, "").into_owned(),
            None => s.to_owned(),
        }
    }

    /// A streaming strip for one request.
    #[must_use]
    pub fn stripper(self: &Arc<Self>) -> SpecialStripper {
        SpecialStripper {
            strip: Arc::clone(self),
            pending: String::new(),
            pending_tokens: 0,
        }
    }

    /// The byte index from which the end of `s` could still become a strip token (a proper
    /// prefix of one); `s.len()` when nothing has to wait.
    fn undecided_from(&self, s: &str) -> usize {
        if self.max_len == 0 {
            return s.len();
        }
        let mut lo = s.len().saturating_sub(self.max_len - 1);
        while !s.is_char_boundary(lo) {
            lo += 1;
        }
        for (i, _) in s[lo..].char_indices() {
            let rest = &s[lo + i..];
            if self
                .tokens
                .iter()
                .any(|t| t.len() > rest.len() && t.starts_with(rest))
            {
                return lo + i;
            }
        }
        s.len()
    }
}

/// [`OutputStrip::strip`] for one request's stream: text is pushed per engine delta (with its
/// token count) and comes out with the strip set removed. A tail that may still become a strip
/// token waits for the next delta (never more than the longest token's length); a delta that
/// strips to nothing carries its token count to the next delta that has text, as the
/// detokenizer's own held-back text does. [`flush`](Self::flush) at every terminal exit.
#[derive(Debug)]
pub struct SpecialStripper {
    strip: Arc<OutputStrip>,
    pending: String,
    pending_tokens: usize,
}

impl SpecialStripper {
    /// Push one raw delta of `tokens` tokens; `Some((text, tokens))` to deliver (text non-empty,
    /// count including carried tokens), `None` when nothing is decided yet.
    pub fn push(&mut self, delta: &str, tokens: usize) -> Option<(String, usize)> {
        self.pending_tokens = self.pending_tokens.saturating_add(tokens);
        let Some(re) = &self.strip.re else {
            self.pending.push_str(delta);
            return self.take(self.pending.len());
        };
        self.pending.push_str(delta);
        let mut cut = self.strip.undecided_from(&self.pending);
        // A match that straddles the cut is complete: decide it too.
        for m in re.find_iter(&self.pending) {
            if m.start() < cut && m.end() > cut {
                cut = m.end();
            }
        }
        let decided = re.replace_all(&self.pending[..cut], "").into_owned();
        self.pending.drain(..cut);
        if decided.is_empty() {
            return None;
        }
        Some((decided, std::mem::take(&mut self.pending_tokens)))
    }

    /// The held-back rest at the end of the stream; `Some` when it has text.
    pub fn flush(&mut self) -> Option<(String, usize)> {
        let rest = std::mem::take(&mut self.pending);
        let text = self.strip.strip(&rest);
        if text.is_empty() {
            return None;
        }
        Some((text, std::mem::take(&mut self.pending_tokens)))
    }

    fn take(&mut self, cut: usize) -> Option<(String, usize)> {
        let out: String = self.pending.drain(..cut).collect();
        if out.is_empty() {
            return None;
        }
        Some((out, std::mem::take(&mut self.pending_tokens)))
    }
}

/// r092-sp R7: the keep-specials text strip of a VLM or NPU streamer callback (those paths get
/// decoded text only, no ids, so they strip text; the CB path drops ids in the bridge instead).
///
/// `go` is the engine's "keep generating" callback return (`false` on the VLM engine, `true` on
/// the NPU engine). A chunk the strip holds back entirely returns `go`. Once the consumer has
/// answered anything but `go` (client gone, thinking budget spent) the request is over:
/// [`Self::finish`] then flushes nothing — the held-back tail is at most a proper prefix of a
/// special token's text, cut off by the stop like any other undelivered text.
pub struct ChunkFeed {
    strip: Option<SpecialStripper>,
    go: bool,
    stopped: bool,
}

impl ChunkFeed {
    /// The feed of one request: stripping when the engine has keep-specials on (`strip`) and the
    /// request opted in (`on`, `GenParams::keep_specials`); a pass-through otherwise.
    #[must_use]
    pub fn new(strip: Option<&Arc<OutputStrip>>, on: bool, go: bool) -> Self {
        Self {
            strip: strip.filter(|_| on).map(OutputStrip::stripper),
            go,
            stopped: false,
        }
    }

    /// One raw streamer chunk: hand the decided text to `on_chunk` and return its answer.
    pub fn feed(&mut self, text: &str, on_chunk: impl FnOnce(&str) -> bool) -> bool {
        let answer = match self.strip.as_mut() {
            None => on_chunk(text),
            Some(st) => match st.push(text, 1) {
                Some((t, _)) => on_chunk(&t),
                None => self.go,
            },
        };
        if answer != self.go {
            self.stopped = true;
        }
        answer
    }

    /// After the generation: deliver the held-back tail (unless the consumer stopped it).
    pub fn finish(&mut self, on_chunk: impl FnOnce(&str) -> bool) {
        if self.stopped {
            return;
        }
        if let Some((t, _)) = self.strip.as_mut().and_then(SpecialStripper::flush) {
            let _ = on_chunk(&t);
        }
    }
}

fn parse<T: serde::de::DeserializeOwned>(dir: &Path, file: &str) -> Option<T> {
    let raw = read_json_text(&dir.join(file)).ok()?;
    serde_json::from_str(&raw).ok()
}

#[derive(serde::Deserialize)]
struct TokenizerJson {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(serde::Deserialize)]
struct TokenizerConfigJson {
    #[serde(default)]
    added_tokens_decoder: std::collections::BTreeMap<String, AddedToken>,
}

#[derive(serde::Deserialize)]
struct AddedToken {
    /// `tokenizer.json` carries the id in the entry (`tokenizer_config.json` keys it instead).
    #[serde(default)]
    id: Option<i64>,
    content: String,
    #[serde(default)]
    special: bool,
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn write(dir: &Path, name: &str, body: &str) {
        std::fs::write(dir.join(name), body).unwrap();
    }

    /// The shape of Bielik v3.0 / v3.1's files (`<think>` etc. special).
    fn bielik_dir() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "tokenizer.json",
            r#"{"added_tokens": [
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true},
                {"id": 32001, "content": "<|im_end|>", "special": true},
                {"id": 32005, "content": "<tool_call>", "special": true},
                {"id": 32006, "content": "</tool_call>", "special": true},
                {"id": 32007, "content": "<think>", "special": true},
                {"id": 32008, "content": "</think>", "special": true}
            ]}"#,
        );
        write(
            d.path(),
            "tokenizer_config.json",
            r#"{"added_tokens_decoder": {"32000": {"content": "<|im_start|>", "special": true}}}"#,
        );
        d
    }

    /// qwen3-8b: the markers are added tokens but not special.
    fn qwen_dir() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "tokenizer.json",
            r#"{"added_tokens": [
                {"content": "<|im_start|>", "special": true},
                {"content": "<|im_end|>", "special": true},
                {"content": "<tool_call>", "special": false},
                {"content": "<think>", "special": false},
                {"content": "</think>", "special": false}
            ]}"#,
        );
        d
    }

    /// gpt-oss: no marker at all.
    fn gpt_oss_dir() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "tokenizer.json",
            r#"{"added_tokens": [
                {"content": "<|start|>", "special": true},
                {"content": "<|channel|>", "special": true},
                {"content": "<|return|>", "special": true}
            ]}"#,
        );
        d
    }

    /// Mistral: `[TOOL_CALLS]` / `[ARGS]` special.
    fn mistral_dir() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "tokenizer_config.json",
            r#"{"added_tokens_decoder": {
                "1": {"content": "<s>", "special": true},
                "2": {"content": "</s>", "special": true},
                "9": {"content": "[TOOL_CALLS]", "special": true},
                "32": {"content": "[ARGS]", "special": true},
                "3": {"content": "[INST]", "special": true}
            }}"#,
        );
        d
    }

    /// R3: the CB bridge's drop set is every special id but the markers' (both token files);
    /// R1/R2: the request-path facts.
    #[test]
    fn drop_ids_and_decode_facts() {
        let b = resolve(KeepSpecialTokens::Auto, bielik_dir().path());
        let strip = b.strip.as_ref().unwrap();
        assert_eq!(strip.drop_ids, vec![1, 2, 32000, 32001]);
        assert_eq!(
            b.decode(),
            KeepDecode {
                on: true,
                think: true,
                mistral_only: false
            }
        );
        let m = resolve(KeepSpecialTokens::Auto, mistral_dir().path());
        assert_eq!(m.strip.as_ref().unwrap().drop_ids, vec![1, 2, 3]);
        assert_eq!(
            m.decode(),
            KeepDecode {
                on: true,
                think: false,
                mistral_only: true
            }
        );
        let off = resolve(KeepSpecialTokens::Off, bielik_dir().path());
        assert_eq!(off.decode(), KeepDecode::default());
        // N3 (b): forced on with no token ids → the load WARNs (removes nothing).
        assert!(!b.removes_nothing() && !off.removes_nothing());
        let none = tempfile::tempdir().unwrap();
        assert!(resolve(KeepSpecialTokens::On, none.path()).removes_nothing());
    }

    /// R7: the VLM / NPU streamer feed — each engine's continue value for a held chunk, the
    /// pass-through when off or not opted in, the post-generate flush, and no flush after a stop.
    #[test]
    fn chunk_feed_conventions_and_flush() {
        let s = Arc::new(OutputStrip::new(&["<|im_end|>", "<think>"]));
        for go in [true, false] {
            let mut got = Vec::new();
            let mut feed = ChunkFeed::new(Some(&s), true, go);
            assert_eq!(
                feed.feed("<|im", |t| {
                    got.push(t.to_owned());
                    go
                }),
                go,
                "a held chunk answers the engine's continue value"
            );
            assert_eq!(
                feed.feed("_end|><think>x<|", |t| {
                    got.push(t.to_owned());
                    go
                }),
                go
            );
            feed.finish(|t| {
                got.push(t.to_owned());
                go
            });
            assert_eq!(
                got.concat(),
                "<think>x<|",
                "the held tail is flushed at the end"
            );
            // A consumer stop: nothing flushed afterwards.
            let mut got = Vec::new();
            let mut feed = ChunkFeed::new(Some(&s), true, go);
            assert_eq!(
                feed.feed("a<|im", |t| {
                    got.push(t.to_owned());
                    !go
                }),
                !go
            );
            feed.finish(|t| {
                got.push(t.to_owned());
                go
            });
            assert_eq!(got, vec!["a".to_owned()]);
            // Off (no strip) or not opted in: raw pass-through.
            for mut feed in [
                ChunkFeed::new(None, true, go),
                ChunkFeed::new(Some(&s), false, go),
            ] {
                let mut got = Vec::new();
                feed.feed("a<|im_end|>", |t| {
                    got.push(t.to_owned());
                    go
                });
                feed.finish(|t| {
                    got.push(t.to_owned());
                    go
                });
                assert_eq!(got, vec!["a<|im_end|>".to_owned()]);
            }
        }
    }

    #[test]
    fn auto_resolves_on_for_bielik_and_mistral_off_for_qwen_and_gpt_oss() {
        let b = bielik_dir();
        let r = resolve(KeepSpecialTokens::Auto, b.path());
        assert!(r.is_on());
        assert_eq!(
            r.markers,
            vec!["<think>", "</think>", "<tool_call>", "</tool_call>"]
        );
        let m = mistral_dir();
        let r = resolve(KeepSpecialTokens::Auto, m.path());
        assert!(r.is_on());
        assert_eq!(r.markers, vec!["[TOOL_CALLS]", "[ARGS]"]);
        assert!(!resolve(KeepSpecialTokens::Auto, qwen_dir().path()).is_on());
        assert!(!resolve(KeepSpecialTokens::Auto, gpt_oss_dir().path()).is_on());
        let none = tempfile::tempdir().unwrap();
        assert!(!resolve(KeepSpecialTokens::Auto, none.path()).is_on());
        // LFM2 (P1): `<think>` special, but its tool protocol marks it — auto stays off.
        let lfm2 = SpecialTokenFacts {
            specials: vec![
                "<think>".into(),
                "</think>".into(),
                "<|tool_call_start|>".into(),
            ],
            ..SpecialTokenFacts::default()
        };
        assert!(!resolve_facts(KeepSpecialTokens::Auto, &lfm2).is_on());
        assert!(resolve_facts(KeepSpecialTokens::On, &lfm2).is_on());
    }

    #[test]
    fn explicit_settings_override_auto() {
        assert!(!resolve(KeepSpecialTokens::Off, bielik_dir().path()).is_on());
        let q = resolve(KeepSpecialTokens::On, qwen_dir().path());
        assert!(q.is_on());
        // Qwen with keep forced on: its specials are stripped, its (non-special) markers stay.
        let s = q.strip.unwrap();
        assert_eq!(s.strip("<think>a</think>b<|im_end|>"), "<think>a</think>b");
    }

    #[test]
    fn the_strip_removes_every_special_but_the_markers() {
        let r = resolve(KeepSpecialTokens::Auto, bielik_dir().path());
        let s = r.strip.unwrap();
        assert_eq!(s.len(), 4); // <s>, </s>, <|im_end|>, <|im_start|>
        assert_eq!(
            s.strip("<think>\nmyślę\n</think>\n\nOdpowiedź<|im_end|></s>"),
            "<think>\nmyślę\n</think>\n\nOdpowiedź"
        );
        assert_eq!(
            s.strip("<tool_call>\n{}\n</tool_call><|im_end|>"),
            "<tool_call>\n{}\n</tool_call>"
        );
        let m = resolve(KeepSpecialTokens::Auto, mistral_dir().path())
            .strip
            .unwrap();
        assert_eq!(
            m.strip("[TOOL_CALLS]f[ARGS]{}</s>[INST]"),
            "[TOOL_CALLS]f[ARGS]{}"
        );
    }

    #[test]
    fn config_values_parse_and_unknown_ones_are_an_error() {
        let p = |s: &str| serde_json::from_str::<KeepSpecialTokens>(s);
        assert_eq!(p(r#""auto""#).unwrap(), KeepSpecialTokens::Auto);
        assert_eq!(p("true").unwrap(), KeepSpecialTokens::On);
        assert_eq!(p("false").unwrap(), KeepSpecialTokens::Off);
        // R10 (owner): `null` means `"auto"`.
        assert_eq!(p("null").unwrap(), KeepSpecialTokens::Auto);
        for bad in [r#""on""#, r#""Auto""#, "1", r#""""#] {
            let e = p(bad).unwrap_err().to_string();
            assert!(e.contains("keep_special_tokens must be"), "{bad}: {e}");
        }
        assert_eq!(
            serde_json::to_string(&KeepSpecialTokens::Auto).unwrap(),
            r#""auto""#
        );
        assert_eq!(
            serde_json::to_string(&KeepSpecialTokens::Off).unwrap(),
            "false"
        );
    }

    #[test]
    fn a_model_entry_with_an_unknown_value_is_refused_and_auto_is_the_default() {
        use crate::model_manager::config::ModelEntry;
        let e: ModelEntry = serde_json::from_str(r#"{"vram_gb": 1.0}"#).unwrap();
        assert_eq!(e.policy.keep_special_tokens, KeepSpecialTokens::Auto);
        let e: ModelEntry =
            serde_json::from_str(r#"{"vram_gb": 1.0, "keep_special_tokens": false}"#).unwrap();
        assert_eq!(e.policy.keep_special_tokens, KeepSpecialTokens::Off);
        let e: ModelEntry =
            serde_json::from_str(r#"{"vram_gb": 1.0, "keep_special_tokens": null}"#).unwrap();
        assert_eq!(e.policy.keep_special_tokens, KeepSpecialTokens::Auto);
        let err =
            serde_json::from_str::<ModelEntry>(r#"{"vram_gb": 1.0, "keep_special_tokens": "yes"}"#)
                .unwrap_err()
                .to_string();
        assert!(
            err.contains(r#"keep_special_tokens must be "auto", true or false, got "yes""#),
            "{err}"
        );
        let tpl = ModelEntry::default();
        assert_eq!(
            serde_json::to_value(&tpl).unwrap()["keep_special_tokens"],
            serde_json::json!("auto")
        );
    }

    fn run(strip: &Arc<OutputStrip>, pieces: &[&str]) -> (String, usize, usize) {
        let mut st = strip.stripper();
        let (mut out, mut toks, mut events) = (String::new(), 0, 0);
        for p in pieces {
            if let Some((t, n)) = st.push(p, 1) {
                out.push_str(&t);
                toks += n;
                events += 1;
            }
        }
        if let Some((t, n)) = st.flush() {
            out.push_str(&t);
            toks += n;
            events += 1;
        }
        (out, toks, events)
    }

    #[test]
    fn the_stream_strip_holds_split_tokens_and_carries_counts() {
        let s = Arc::new(OutputStrip::new(&["<|im_end|>", "</s>", "<think>"]));
        // A token split across deltas is still removed.
        let (out, toks, _) = run(&s, &["Hej", " <|im", "_end", "|>", " ok"]);
        assert_eq!(out, "Hej  ok");
        assert_eq!(toks, 5, "every delta's count is delivered exactly once");
        // A delta that strips to nothing carries its count to the next one.
        let mut st = s.stripper();
        assert_eq!(st.push("<|im_end|>", 1), None);
        assert_eq!(st.push("x", 1), Some(("x".to_owned(), 2)));
        // A marker is not held or stripped.
        let (out, _, _) = run(&s, &["<think>", "a"]);
        assert_eq!(out, "<think>a");
        // A trailing prefix that never completes is released at flush.
        let (out, toks, _) = run(&s, &["a", "<|im"]);
        assert_eq!(out, "a<|im");
        assert_eq!(toks, 2);
        // A stream ending in a strip token: nothing extra to deliver (old skip behaviour).
        let (out, toks, _) = run(&s, &["a", "</s>"]);
        assert_eq!(out, "a");
        assert_eq!(toks, 1);
    }

    #[test]
    fn the_stream_strip_keeps_utf8_and_w7_joined_forms() {
        let s = Arc::new(OutputStrip::new(&["<|im_end|>"]));
        // W7: a client-quoted token reaches the output with the joiner; it is not a token.
        let joined = format!("<{}|im_end|>", crate::special_tokens::JOINER);
        let (out, _, _) = run(&s, &["ż", &joined, "ł<|im_end|>"]);
        assert_eq!(out, format!("ż{joined}ł"));
    }

    #[test]
    fn an_empty_strip_passes_text_through() {
        let s = Arc::new(OutputStrip::new::<&str>(&[]));
        assert!(s.is_empty());
        let (out, toks, events) = run(&s, &["a", "", "b"]);
        assert_eq!((out.as_str(), toks, events), ("ab", 3, 2));
    }
}
