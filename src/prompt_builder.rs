// ============================================================
// src/prompt_builder.rs — chat-template injection + tool-call parsing
// ============================================================
// Behavioural spec ported from stormVINO `prompt_builder.py`.
//
// Two responsibilities, mirroring the Python original:
//   1. INJECTION  — render the model's own Jinja chat template with the
//                   conversation + tool schemas (`build_prompt`, added in a
//                   later step). The template tells the model what tools exist
//                   and how to emit calls.
//   2. PARSING    — pull the model's tool calls back out of its raw output
//                   (`parse_tool_calls`), and strip Qwen-style `<think>` blocks
//                   (`extract_thinking`).
//
// Family handling: the *parser* differs per family (Qwen/Phi emit
// `<tool_call>{json}</tool_call>`; Mistral emits `name{json}`), so callers
// pass a [`ModelFamily`] detected once at model-load time.
//
// CRASH COURSE — why the regexes are `OnceLock<Option<Regex>>`:
//   These patterns are compile-time-constant literals that cannot realistically
//   fail to compile. But this crate denies `unwrap`/`expect` outside tests, so
//   we cannot `Regex::new(..).unwrap()`. Instead we cache `Regex::new(..).ok()`
//   once and, in the impossible event compilation failed, degrade gracefully to
//   "no matches" — never panicking, never violating the lint.
// ============================================================

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

use chrono::Local;
use minijinja::{AutoEscape, Environment, Value as JinjaValue, context};
use regex::Regex;
use serde::Serialize;

// ---- Model family ---------------------------------------------------

/// Which prompt/tool-call dialect a model speaks.
///
/// Detected from the model's chat template at load time (see [`ModelFamily::detect`]).
/// Drives [`parse_tool_calls`] — injection is universal (the model's own template).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    /// Native `apply_chat_template` tool support: Qwen3, Phi, Llama 3, Gemma.
    /// Output format: `<tool_call>{"name":…, "arguments":…}</tool_call>`.
    Default,
    /// Mistral anthracite-core `[SYSTEM_PROMPT][INST]` tokenizer.
    /// Output format: `function_name{"key": "value"}`.
    Mistral,
    /// Qwen3-Coder XML dialect.
    /// Injection: XML `<tools><function>…</function></tools>` schema block.
    /// Output format: `<tool_call><function=name><parameter=key>value</parameter></function></tool_call>`.
    QwenCoder,
    /// gpt-oss's harmony format tool calls (the `commentary` channel).
    /// Output format (after `HarmonyFilter`/`extract_reasoning_gpt_oss` has
    /// already stripped every true special token and channel-name word):
    /// `to=functions.name json{"key": "value"}` — the function name lives in
    /// the `to=` header, *outside* the JSON, which has no `"name"` key at
    /// all, unlike every other dialect above.
    GptOss,
    /// `LiquidAI` LFM2, which carries a dedicated tool protocol in its own
    /// vocabulary rather than in plain text: `<|tool_list_start|>`,
    /// `<|tool_call_start|>`, `<|tool_response_start|>` (and matching `_end`
    /// tokens).
    ///
    /// Output format: `<|tool_call_start|>[name(key="value"), …]<|tool_call_end|>`
    /// — a **Python list of keyword calls**, not JSON, optionally followed by
    /// prose in the same turn.
    ///
    /// **Caveat measured 2026-09-08** (the project's internal engineering log):
    /// those delimiters are *special* tokens (ids 8-13) and the model's
    /// detokenizer strips them — verified live via `/detokenize`, where each
    /// decodes to the empty string. [`parse_lfm2`] therefore bounds the call
    /// list by **shape** rather than by markers, and strips the markers when
    /// they are present so it upgrades cleanly if the bridge ever preserves
    /// them.
    Lfm2,
}

impl ModelFamily {
    /// Detect the family from the model's chat-template string.
    ///
    /// Mirrors stormVINO `get_adapter`: a `[SYSTEM_PROMPT]` marker means the
    /// Mistral template; `<function=` in the template instruction block means the
    /// Qwen3-Coder XML dialect; `<|channel|>` (present only in gpt-oss's harmony
    /// template on this box — checked against every other served model's
    /// template) means gpt-oss; everything else uses the Default (native-Jinja)
    /// dialect. (The `InternVL` `<IMG_CONTEXT>` branch is out of scope for text
    /// tool calling.)
    #[must_use]
    pub fn detect(template: &str) -> Self {
        if template.contains("[SYSTEM_PROMPT]") {
            Self::Mistral
        } else if template.contains("<function=") {
            Self::QwenCoder
        } else if template.contains("<|channel|>") {
            Self::GptOss
        } else if template.contains("<|tool_call_start|>")
            || template.contains("keep_past_thinking")
        {
            // Two markers because LFM2 ships two template generations. A
            // corrected template renders the model's own tool protocol and so
            // contains `<|tool_call_start|>` directly. The template actually
            // shipped with `lfm2-24b-a2b-int4-ov` does *not* — it renders tools
            // as plain `List of tools: [...]` text — so it is recognised by
            // `keep_past_thinking`, a variable unique to LFM2 across every
            // model served on this fleet (checked against every
            // `chat_template.jinja` present). Matching either keeps detection
            // stable across a template correction.
            Self::Lfm2
        } else {
            Self::Default
        }
    }

    /// Snake-case label for API surfaces (`generation_metadata`-style
    /// debugging fields) — same convention as [`ModelKind::label`]
    /// (`crate::model_manager::engine::ModelKind::label`).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Mistral => "mistral",
            Self::QwenCoder => "qwen_coder",
            Self::GptOss => "gpt_oss",
            Self::Lfm2 => "lfm2",
        }
    }
}

// ---- OpenAI tool-call shapes ----------------------------------------

/// The `function` payload inside an `OpenAI` tool call.
///
/// `arguments` is a JSON **string** (not an object) — this is the `OpenAI`
/// wire format: the model's argument object re-serialised to a compact string.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct FunctionCall {
    /// The function/tool name the model chose to call.
    pub name: String,
    /// The call arguments, encoded as a compact JSON string.
    pub arguments: String,
}

/// One `OpenAI`-format tool call, as it appears in `message.tool_calls`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ToolCall {
    /// Unique-within-response id (`"call_" + 8 hex`); the client echoes it back
    /// in the follow-up `tool` message so server and client can correlate.
    pub id: String,
    /// Always `"function"` — the only tool type `OpenAI` defines today.
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// The chosen function and its arguments.
    pub function: FunctionCall,
}

// ---- Compiled patterns (cached once) --------------------------------

fn tool_call_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    // (?s) = DOTALL: `.` matches newlines, so multi-line JSON inside the block
    // is captured. Non-greedy `.*?` stops at the first closing tag.
    RE.get_or_init(|| Regex::new(r"(?s)<tool_call>\s*(.*?)\s*</tool_call>").ok())
        .as_ref()
}

fn mistral_call_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)^([A-Za-z_][A-Za-z0-9_]*)(\{.*\})\s*$").ok())
        .as_ref()
}

fn qwen_coder_fn_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<function=([^>]+)>").ok())
        .as_ref()
}

fn qwen_coder_param_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<parameter=([^>]+)>\s*(.*?)\s*</parameter>").ok())
        .as_ref()
}

fn fenced_block_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    // (?s) = DOTALL. Non-greedy body: fences don't nest, so the first closing
    // ``` after the opening one is always the right one. The language tag is
    // any run of word/`+`/`-` chars (not just "json") — a model wrapping a
    // call in ` ```bash ` or ` ```python ` is common (live-observed:
    // `qwen3-vl-8b-int8-ov` used ` ```bash ` for a `write_file` pythonic
    // call, 2026-07-22) and previously leaked straight into the captured
    // body, breaking anything downstream that expects the body to start
    // clean (e.g. the pythonic-call identifier check).
    RE.get_or_init(|| Regex::new(r"(?s)```[A-Za-z0-9_+-]*\s*\n?(.*?)```").ok())
        .as_ref()
}

fn think_closed_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<think>(.*?)</think>").ok())
        .as_ref()
}

fn think_unclosed_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<think>(.*)").ok())
        .as_ref()
}

// ---- Helpers --------------------------------------------------------

/// Char-boundary-safe truncation for log messages (never splits a UTF-8 char).
fn truncate(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Byte offset in `s` for a `serde_json::Error`'s 1-based `(line, column)`.
/// `column` counts characters, not bytes, so within the target line we walk
/// `char_indices` rather than slicing by column directly.
fn line_col_to_byte_offset(s: &str, line: usize, column: usize) -> usize {
    let mut offset = 0;
    for (i, l) in s.split_inclusive('\n').enumerate() {
        if i + 1 == line {
            return offset
                + l.char_indices()
                    .nth(column.saturating_sub(1))
                    .map_or(l.len(), |(b, _)| b);
        }
        offset += l.len();
    }
    s.len()
}

/// A char-boundary-safe window of `radius` chars either side of `offset` in
/// `s`, marked with `…` where clipped. Centers a diagnostic log snippet on a
/// parse-error location instead of blindly truncating from the start, which
/// misses failures buried deep in a multi-KB tool-call argument blob.
fn context_window(s: &str, offset: usize, radius: usize) -> String {
    let offset = offset.min(s.len());
    let mut start = offset.saturating_sub(radius);
    while !s.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (offset + radius).min(s.len());
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    let prefix = if start > 0 { "…" } else { "" };
    let suffix = if end < s.len() { "…" } else { "" };
    format!("{prefix}{}{suffix}", &s[start..end])
}

/// Double any `\` in `raw` that isn't followed by one of JSON's own escape
/// characters (`"\/bfnrtu`), turning an invalid escape sequence into a
/// literal backslash. Never touches an already-valid escape, so it's a
/// no-op on well-formed JSON.
///
/// Fixes a real, repeatedly-observed failure mode (2026-07-22, live
/// incident — the project's internal engineering log): a model embedding generated code
/// (JS/CSS with a regex or template-literal backslash) inside a JSON
/// string `arguments` value without doubling the backslash for the JSON
/// wrapper. Without this, `serde_json::from_str` rejects the whole tool
/// call outright — the client (Hermes) got nothing usable back and kept
/// retrying the identical failing generation, pegging the GPU on an
/// ever-growing context each retry.
fn repair_invalid_backslash_escapes(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.peek() {
                Some('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' | 'u') => out.push('\\'),
                _ => out.push_str(r"\\"),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Parse `raw` as JSON (object, array, whatever `T` expects), falling back
/// to a repaired copy ([`repair_invalid_backslash_escapes`]) if the first
/// attempt fails. Used by every tool-call parser that hard-fails the whole
/// call on invalid JSON — the repair pass is what stands between one
/// malformed backslash and a client stuck retrying a doomed generation
/// forever.
fn parse_json_lenient<T: serde::de::DeserializeOwned>(raw: &str) -> Result<T, serde_json::Error> {
    match serde_json::from_str::<T>(raw) {
        Ok(v) => Ok(v),
        Err(first_err) => match serde_json::from_str::<T>(&repair_invalid_backslash_escapes(raw)) {
            Ok(v) => {
                tracing::debug!(
                    "tool_call JSON had an invalid backslash escape — repaired and parsed \
                     successfully"
                );
                Ok(v)
            }
            Err(_) => Err(first_err),
        },
    }
}

/// Generate an `OpenAI`-style tool-call id: `"call_"` + 8 lowercase hex.
///
/// Deterministic in its inputs (uses the fixed-key `DefaultHasher`, not the
/// randomised `RandomState`), so tests that fix `salt` can pin ids. `salt` is
/// per request ([`call_id_salt`], 0.9.2): without it the same call in two
/// requests got the same id, so a multi-turn history could carry duplicate ids.
/// `index` is mixed in so two *identical* calls in one response still get
/// distinct ids.
fn gen_call_id(salt: u64, index: usize, name: &str, arguments: &str) -> String {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    salt.hash(&mut hasher);
    index.hash(&mut hasher);
    name.hash(&mut hasher);
    arguments.hash(&mut hasher);
    // Low 32 bits → 8 hex chars, matching stormVINO's uuid4().hex[:8] width.
    format!("call_{:08x}", hasher.finish() & 0xFFFF_FFFF)
}

// ---- Prompt injection (chat template) -------------------------------

/// A `serde_json` formatter that mirrors Python `json.dumps` default separators
/// — `", "` between elements and `": "` after keys, no newlines.
///
/// HF chat templates call a `tojson` that is `json.dumps(x, ensure_ascii=False)`,
/// so it emits spaced separators. minijinja's built-in `tojson` is compact
/// (`,`/`:`) and would not byte-match the prompt the model was trained on, so
/// [`build_prompt`] registers a `tojson` override built on this formatter.
struct PyJsonFormatter;

impl serde_json::ser::Formatter for PyJsonFormatter {
    fn begin_array_value<W>(&mut self, w: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_key<W>(&mut self, w: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_value<W>(&mut self, w: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        w.write_all(b": ")
    }
}

/// `tojson` filter override producing Python-`json.dumps`-compatible output
/// (spaced separators, insertion-order keys, no Unicode/HTML escaping) so the
/// rendered prompt byte-matches HF `apply_chat_template`.
///
/// r092-sp (W8 (5)): HF's `tojson(x, ensure_ascii=False, indent=None, separators=None,
/// sort_keys=False)` keyword arguments are honoured as Python's `json.dumps` would; any other
/// keyword is an error (`minijinja`'s unused-kwargs check). No keyword: the original path.
#[allow(clippy::needless_pass_by_value)] // minijinja passes filter kwargs by value
fn tojson_py(
    value: &JinjaValue,
    kwargs: minijinja::value::Kwargs,
) -> Result<JinjaValue, minijinja::Error> {
    let opts = PyDumpsOptions::from_kwargs(&kwargs)?;
    kwargs.assert_all_used()?;
    if let Some(opts) = opts {
        let v = serde_json::to_value(value).map_err(|e| {
            minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                "tojson serialization failed",
            )
            .with_source(e)
        })?;
        let mut out = String::new();
        py_dumps(&v, &opts, 0, &mut out);
        return Ok(JinjaValue::from(out));
    }
    tojson_py_default(value)
}

/// Python `json.dumps` options from HF `tojson` keyword arguments.
struct PyDumpsOptions {
    /// `indent`: `None` = one line; else the per-level indent string (an int `n` = `n` spaces).
    indent: Option<String>,
    item_sep: String,
    key_sep: String,
    ensure_ascii: bool,
    sort_keys: bool,
}

impl PyDumpsOptions {
    /// `None` when no keyword was given (the caller keeps the original formatter).
    fn from_kwargs(kwargs: &minijinja::value::Kwargs) -> Result<Option<Self>, minijinja::Error> {
        let bad = |what: &str| {
            minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                format!("tojson: {what}"),
            )
        };
        let known = ["indent", "ensure_ascii", "separators", "sort_keys"];
        if !kwargs.args().any(|k| known.contains(&k)) {
            return Ok(None);
        }
        let indent = match kwargs.get::<Option<JinjaValue>>("indent")? {
            None => None,
            Some(v) if v.is_none() || v.is_undefined() => None,
            Some(v) => {
                if let Some(s) = v.as_str() {
                    Some(s.to_owned())
                } else {
                    let n = i64::try_from(v.clone())
                        .map_err(|_| bad("indent must be an integer, a string or none"))?;
                    Some(" ".repeat(usize::try_from(n.max(0)).unwrap_or(0)))
                }
            }
        };
        let (mut item_sep, mut key_sep) = if indent.is_some() {
            (",".to_owned(), ": ".to_owned())
        } else {
            (", ".to_owned(), ": ".to_owned())
        };
        if let Some(seps) = kwargs.get::<Option<JinjaValue>>("separators")?
            && !seps.is_none()
            && !seps.is_undefined()
        {
            let parts: Vec<String> = seps
                .try_iter()
                .map_err(|_| bad("separators must be a pair of strings"))?
                .map(|p| p.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| bad("separators must be a pair of strings"))?;
            let [i, k] = <[String; 2]>::try_from(parts)
                .map_err(|_| bad("separators must be a pair of strings"))?;
            item_sep = i;
            key_sep = k;
        }
        let ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
        let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
        Ok(Some(Self {
            indent,
            item_sep,
            key_sep,
            ensure_ascii,
            sort_keys,
        }))
    }
}

/// Python `json.dumps(v, …)` for `opts` (indent, separators, `ensure_ascii`, `sort_keys`).
fn py_dumps(v: &serde_json::Value, opts: &PyDumpsOptions, level: usize, out: &mut String) {
    use serde_json::Value;
    let newline = |out: &mut String, level: usize| {
        if let Some(ind) = &opts.indent {
            out.push('\n');
            for _ in 0..level {
                out.push_str(ind);
            }
        }
    };
    match v {
        Value::Array(items) if !items.is_empty() => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(&opts.item_sep);
                }
                newline(out, level + 1);
                py_dumps(item, opts, level + 1, out);
            }
            newline(out, level);
            out.push(']');
        }
        Value::Object(map) if !map.is_empty() => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            if opts.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (i, (k, val)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(&opts.item_sep);
                }
                newline(out, level + 1);
                py_string(k, opts.ensure_ascii, out);
                out.push_str(&opts.key_sep);
                py_dumps(val, opts, level + 1, out);
            }
            newline(out, level);
            out.push('}');
        }
        Value::String(s) => py_string(s, opts.ensure_ascii, out),
        other => out.push_str(&other.to_string()),
    }
}

/// A JSON string literal as Python writes it (`ensure_ascii`: every non-ASCII char as
/// `\uXXXX`, astral ones as a surrogate pair).
fn py_string(s: &str, ensure_ascii: bool, out: &mut String) {
    let quoted = serde_json::Value::String(s.to_owned()).to_string();
    if !ensure_ascii {
        out.push_str(&quoted);
        return;
    }
    for c in quoted.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for u in c.encode_utf16(&mut units) {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{u:04x}");
            }
        }
    }
}

/// The original `tojson` (no keyword arguments): `json.dumps(x, ensure_ascii=False)`.
fn tojson_py_default(value: &JinjaValue) -> Result<JinjaValue, minijinja::Error> {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PyJsonFormatter);
    value.serialize(&mut ser).map_err(|e| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            "tojson serialization failed",
        )
        .with_source(e)
    })?;
    let s = String::from_utf8(buf).map_err(|e| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            "tojson produced invalid UTF-8",
        )
        .with_source(e)
    })?;
    Ok(JinjaValue::from(s))
}

/// Render the model's own Jinja chat template with the conversation and any
/// tool schemas — the prompt actually sent to the engine.
///
/// `messages` are passed to the template **verbatim** (OpenAI-standard: the
/// client's messages, including any `system` turn, govern; the server injects
/// nothing). `tools` (when `Some`) populate the template's `tools` variable,
/// which triggers its native tool-injection branch (e.g. Qwen3's `<tools>`
/// block). `add_generation_prompt` is always true (we want the assistant turn).
///
/// The template is compiled per call: compilation is microseconds against tens
/// of milliseconds of generation, so it is not worth caching yet.
///
/// CRASH COURSE — two non-obvious minijinja settings, both load-bearing:
///   * **autoescape OFF** — HF chat templates emit raw text; HTML-escaping would
///     turn `<tool_call>` into `&lt;tool_call&gt;` and corrupt every JSON arg.
///   * **pycompat method callback** — HF templates call Python string methods
///     (`.split`, `.strip`, `.startswith`, …) that minijinja core lacks;
///     `minijinja-contrib`'s `pycompat` supplies them.
///
/// The N1 retry with string tool-call `arguments` applies here too, but its one-per-model
/// WARN is keyed `"unknown"` (shared by every caller of this function and of
/// [`build_prompt_with_kwargs`]); a caller whose messages can carry tool-call history should
/// use [`build_prompt_for_model`], which names the model.
///
/// # Errors
/// Returns an error if the template fails to compile or to render (e.g. a
/// message shape the template cannot handle) — the handler maps this to HTTP 400.
pub fn build_prompt<M: Serialize>(
    messages: &[M],
    tools: Option<&[serde_json::Value]>,
    template: &str,
    eos_token: &str,
    bos_token: &str,
    enable_thinking: Option<bool>,
    // Override for the model's built-in identity string. gpt-oss templates
    // expose this as `model_identity` and use it in the hardcoded system block
    // (replacing "You are ChatGPT…"). Other templates ignore it.
    model_identity: Option<&str>,
) -> anyhow::Result<String> {
    build_prompt_with_kwargs(
        messages,
        tools,
        template,
        eos_token,
        bos_token,
        &TemplateKwargs::from_enable_thinking(enable_thinking),
        model_identity,
    )
}

/// The thinking variables a request hands the chat template (0.9.1): built server-side from the
/// request's resolved thinking controls (`crate::thinking_budget::resolve`), never from raw
/// client JSON. `None` on a field = the variable is left undefined (the template's own default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TemplateKwargs {
    /// `enable_thinking` (Qwen3-style switch).
    pub enable_thinking: Option<bool>,
    /// `reasoning_effort` (gpt-oss's native control): `"none"` when thinking is off, the
    /// request's effort word when thinking is on at that effort.
    pub reasoning_effort: Option<&'static str>,
    /// `preserve_thinking` (templates that can keep earlier turns' reasoning).
    pub preserve_thinking: Option<bool>,
}

impl TemplateKwargs {
    /// Only `enable_thinking`, with the derived `reasoning_effort: "none"` when it is `false`
    /// (gpt-oss: an empty analysis channel) — what [`build_prompt`] has always passed.
    #[must_use]
    pub fn from_enable_thinking(enable_thinking: Option<bool>) -> Self {
        Self {
            enable_thinking,
            reasoning_effort: (enable_thinking == Some(false)).then_some("none"),
            preserve_thinking: None,
        }
    }

    /// The same variables as a JSON object for `VLMPipeline`'s template (which renders inside
    /// `OpenVINO GenAI`), holding only the keys that are set; `None` when none is.
    #[must_use]
    pub fn to_extra_context(self) -> Option<serde_json::Value> {
        let mut map = serde_json::Map::new();
        if let Some(v) = self.enable_thinking {
            map.insert("enable_thinking".to_owned(), serde_json::Value::Bool(v));
        }
        if let Some(v) = self.reasoning_effort {
            map.insert(
                "reasoning_effort".to_owned(),
                serde_json::Value::String(v.to_owned()),
            );
        }
        if let Some(v) = self.preserve_thinking {
            map.insert("preserve_thinking".to_owned(), serde_json::Value::Bool(v));
        }
        (!map.is_empty()).then_some(serde_json::Value::Object(map))
    }
}

/// [`build_prompt`] with every allowlisted thinking variable ([`TemplateKwargs`]) instead of
/// `enable_thinking` alone.
///
/// Like [`build_prompt`], its N1 WARN is keyed `"unknown"`; with tool-call history use
/// [`build_prompt_for_model`].
///
/// # Errors
/// As [`build_prompt`].
pub fn build_prompt_with_kwargs<M: Serialize>(
    messages: &[M],
    tools: Option<&[serde_json::Value]>,
    template: &str,
    eos_token: &str,
    bos_token: &str,
    kwargs: &TemplateKwargs,
    model_identity: Option<&str>,
) -> anyhow::Result<String> {
    let outcome = render_prompt_at(
        messages,
        tools,
        template,
        eos_token,
        bos_token,
        kwargs,
        model_identity,
        Local::now().fixed_offset(),
    );
    finish_render(outcome, None, string_arguments_warned()).0
}

/// The chat route's [`build_prompt_with_kwargs`] (no `model_identity` override), naming the
/// model `model_id` for the one-per-model WARN when its template needed the N1 retry with
/// string tool-call `arguments`.
///
/// # Errors
/// As [`build_prompt`].
pub fn build_prompt_for_model<M: Serialize>(
    model_id: &str,
    messages: &[M],
    tools: Option<&[serde_json::Value]>,
    template: &str,
    eos_token: &str,
    bos_token: &str,
    kwargs: &TemplateKwargs,
) -> anyhow::Result<String> {
    build_prompt_for_model_logged(
        model_id, messages, tools, template, eos_token, bos_token, kwargs,
    )
    .0
}

/// [`build_prompt_for_model`], also returning whether this call logged the N1 WARN (tests).
fn build_prompt_for_model_logged<M: Serialize>(
    model_id: &str,
    messages: &[M],
    tools: Option<&[serde_json::Value]>,
    template: &str,
    eos_token: &str,
    bos_token: &str,
    kwargs: &TemplateKwargs,
) -> (anyhow::Result<String>, bool) {
    let outcome = render_prompt_at(
        messages,
        tools,
        template,
        eos_token,
        bos_token,
        kwargs,
        None,
        Local::now().fixed_offset(),
    );
    finish_render(outcome, Some(model_id), string_arguments_warned())
}

/// Whether the process-wide N1 WARN set holds `model` (tests of the public and chat paths).
#[cfg(test)]
pub(crate) fn string_arguments_warned_for(model: &str) -> bool {
    string_arguments_warned()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(model)
}

fn generation_tag_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\{%([-+]?)\s*(end)?generation\s*([-+]?)%\}").ok())
        .as_ref()
}

/// Rewrite HF's assistant-mask tags (`{% generation %}` … `{% endgeneration %}`, used by
/// `transformers`' `return_assistant_tokens_mask`) into a no-op `{% if true %}` … `{% endif %}`,
/// keeping each tag's `-`/`+` whitespace-control markers, so the block renders exactly as if
/// the tags were absent. minijinja has no custom block tags, so this is a string pass before
/// `add_template`. Stock Bielik-11B-v3.1 has six real pairs, all `{%- generation %}`, plus
/// tags quoted inside `{# #}` comments (rewritten too, harmlessly).
fn strip_generation_tags(template: &str) -> std::borrow::Cow<'_, str> {
    let Some(re) = generation_tag_re() else {
        return std::borrow::Cow::Borrowed(template);
    };
    re.replace_all(template, |cap: &regex::Captures<'_>| {
        let stmt = if cap.get(2).is_some() {
            "endif"
        } else {
            "if true"
        };
        format!("{{%{} {stmt} {}%}}", &cap[1], &cap[3])
    })
}

/// [`build_prompt_with_kwargs`] with the clock `strftime_now` reads pinned to `now` (tests pin
/// it; the real path passes the local time).
#[allow(clippy::too_many_arguments)]
fn render_prompt_at<M: Serialize>(
    messages: &[M],
    tools: Option<&[serde_json::Value]>,
    template: &str,
    eos_token: &str,
    bos_token: &str,
    kwargs: &TemplateKwargs,
    model_identity: Option<&str>,
    now: chrono::DateTime<chrono::FixedOffset>,
) -> RenderOutcome {
    // Declared before `env`: the environment borrows the template source.
    let template = strip_generation_tags(template);
    let mut env = Environment::new();
    env.set_auto_escape_callback(|_| AutoEscape::None);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    // Override `tojson` to match HF's Python-style output (see tojson_py).
    env.add_filter("tojson", tojson_py);
    // `from_json` filter: parse a JSON string back to a structured value.
    // Used by Qwen3-Coder template to unpack tool_call.arguments on round-trips.
    // A value that is already structured passes through unchanged: the text path hands
    // templates object `arguments` since 0.9.2 (U3).
    env.add_filter(
        "from_json",
        |value: &JinjaValue| -> Result<JinjaValue, minijinja::Error> {
            let Some(s) = value.as_str() else {
                return Ok(value.clone());
            };
            let parsed: serde_json::Value = serde_json::from_str(s).map_err(|e| {
                minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    format!("from_json: invalid JSON: {e}"),
                )
            })?;
            Ok(JinjaValue::from_serialize(parsed))
        },
    );
    // Mistral templates call strftime_now(fmt) to embed today's date in the
    // default system prompt. Standard Jinja2 doesn't have this — it's a
    // Mistral-specific extension. We supply it from `now` (the local time on the real path).
    env.add_function("strftime_now", move |fmt: String| {
        now.format(&fmt).to_string()
    });
    // Some templates call raise_exception(msg) in error branches (e.g. when an
    // unsupported content block type is encountered). We wire it to a minijinja
    // error so the template render fails with a clear message rather than
    // "unknown function".
    // r092-rcA D4: the error carries a [`RaiseMarker`] source, so a caller can tell the
    // template's own refusal from any other render failure ([`TemplateRaised`]).
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, minijinja::Error> {
            Err(
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg.clone())
                    .with_source(RaiseMarker(msg)),
            )
        },
    );
    // A template that does not compile is never retried (`renders: 0`).
    if let Err(e) = env.add_template("chat", &template) {
        return RenderOutcome {
            result: Err(anyhow::anyhow!("invalid chat template: {e}")),
            renders: 0,
            last_raise: None,
        };
    }
    let tmpl = match env.get_template("chat") {
        Ok(t) => t,
        Err(e) => {
            return RenderOutcome {
                result: Err(anyhow::anyhow!("chat template unavailable: {e}")),
                renders: 0,
                last_raise: None,
            };
        }
    };

    // When tools is None we pass UNDEFINED so templates that guard with
    // `{%- if not tools is defined %}` (e.g. Qwen3-Coder) correctly fall
    // into their "no tools" branch.  Passing serialised None would give a
    // defined-but-null value that breaks `tools | length` in those templates.
    let tools_val = tools.map_or(JinjaValue::UNDEFINED, JinjaValue::from_serialize);
    // `enable_thinking`: pass UNDEFINED when not set (template defaults to thinking
    // enabled). Pass `false` explicitly to trigger the Qwen3 template's
    // `<think>\n\n</think>` closed-block prefill, which suppresses thinking.
    // `true` is passed as defined-true (model decides, same as default for most templates).
    let thinking_val = kwargs
        .enable_thinking
        .map_or(JinjaValue::UNDEFINED, JinjaValue::from);
    // `reasoning_effort`: gpt-oss uses this instead of `enable_thinking`. When
    // thinking is suppressed, `"none"` makes the template pre-fill an empty
    // analysis channel and the model skips reasoning; a request's own effort word
    // reaches it when thinking is on at that effort (0.9.1). Otherwise UNDEFINED,
    // so the template uses its own default.
    let reasoning_effort_val = kwargs
        .reasoning_effort
        .map_or(JinjaValue::UNDEFINED, JinjaValue::from);
    let preserve_thinking_val = kwargs
        .preserve_thinking
        .map_or(JinjaValue::UNDEFINED, JinjaValue::from);
    let model_identity_val = model_identity.map_or(JinjaValue::UNDEFINED, JinjaValue::from);
    let render = |messages_val: JinjaValue| {
        let ctx = context! {
            messages => messages_val,
            tools => tools_val.clone(),
            add_generation_prompt => true,
            eos_token => eos_token,
            bos_token => bos_token,
            enable_thinking => thinking_val.clone(),
            reasoning_effort => reasoning_effort_val.clone(),
            preserve_thinking => preserve_thinking_val.clone(),
            model_identity => model_identity_val.clone(),
        };
        tmpl.render(ctx)
    };
    render_with_n1_retry(messages, render)
}

/// The renders of [`render_prompt_at`]: the mapping `arguments` first, then (N1) once more with
/// the client's strings when that failed and a mapping was built.
fn render_with_n1_retry<M: Serialize>(
    messages: &[M],
    render: impl Fn(JinjaValue) -> Result<String, minijinja::Error>,
) -> RenderOutcome {
    let (messages_val, mapped) = template_messages(messages, ArgumentsShape::Mapping);
    let first = match render(messages_val) {
        Ok(prompt) => {
            return RenderOutcome {
                result: Ok(prompt),
                renders: 1,
                last_raise: None,
            };
        }
        Err(e) => e,
    };
    // N1: a template that fails on the mapping (e.g. `'x' + tool_call.arguments`, a type error
    // for string + map) gets one more render with the client's strings — the pre-U3 shape.
    // Nothing to retry when no mapping was built; a second failure reports the first error.
    if !mapped {
        return RenderOutcome {
            last_raise: raised_reason(&first),
            result: Err(render_error(&first)),
            renders: 1,
        };
    }
    let (messages_val, _) = template_messages(messages, ArgumentsShape::String);
    match render(messages_val) {
        Ok(prompt) => RenderOutcome {
            result: Ok(prompt),
            renders: 2,
            last_raise: None,
        },
        Err(second) => RenderOutcome {
            result: Err(render_error(&first)),
            renders: 2,
            last_raise: raised_reason(&second),
        },
    }
}

/// The reason a chat template gave in its own `raise_exception(…)` call, when that call is what
/// failed the render: the [`RaiseMarker`] is looked for along the whole `source()` chain,
/// because an include, a `super()` block or a recursive loop wraps the original error.
fn raised_reason(err: &minijinja::Error) -> Option<String> {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(marker) = e.downcast_ref::<RaiseMarker>() {
            return Some(marker.0.clone());
        }
        cur = e.source();
    }
    None
}

/// The caller's error for a failed render: the text it always had (`chat template render
/// failed: …`); a template's own refusal is a [`TemplateRaised`] a caller can downcast to.
fn render_error(err: &minijinja::Error) -> anyhow::Error {
    let display = format!("chat template render failed: {err}");
    match raised_reason(err) {
        Some(reason) => anyhow::Error::new(TemplateRaised { reason, display }),
        None => anyhow::anyhow!(display),
    }
}

/// The source the server's `raise_exception` attaches to its minijinja error (r092-rcA D4).
#[derive(Debug)]
struct RaiseMarker(String);

impl std::fmt::Display for RaiseMarker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RaiseMarker {}

/// A render that failed because the chat template itself called `raise_exception(…)` — the
/// template's author refusing the messages — as opposed to any other render error. Its
/// `Display` is the render error text callers always showed; [`Self::reason`] is the
/// template's own message. Reached through `anyhow::Error::downcast_ref`.
#[derive(Debug)]
pub struct TemplateRaised {
    reason: String,
    display: String,
}

impl TemplateRaised {
    /// The message the template passed to `raise_exception`.
    #[must_use]
    pub fn reason(&self) -> &str {
        &self.reason
    }
}

impl std::fmt::Display for TemplateRaised {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.display)
    }
}

impl std::error::Error for TemplateRaised {}

/// A pre-flight render of a **vision** request's messages (r092-rcA D4): `Some(reason)` when
/// the model's chat template refuses them with its own `raise_exception`, so the handler can
/// answer 400 before it starts a stream. `None` when the render succeeds **or fails any other
/// way** — `OpenVINO GenAI` renders a vision model's template itself (minja, not minijinja), so
/// a minijinja-only failure must not refuse a request `GenAI` may serve.
///
/// With tool-call history the N1 retry applies: the request is refused only when the render
/// with the client's string `arguments` (the wire form) raised too; a template that raises on
/// the mapping but renders the strings is not refused. Logs nothing (no N1 WARN: this render's
/// prompt is thrown away).
#[must_use]
pub fn template_refusal<M: Serialize>(
    messages: &[M],
    tools: Option<&[serde_json::Value]>,
    template: &str,
    eos_token: &str,
    bos_token: &str,
    kwargs: &TemplateKwargs,
) -> Option<String> {
    let outcome = render_prompt_at(
        messages,
        tools,
        template,
        eos_token,
        bos_token,
        kwargs,
        None,
        Local::now().fixed_offset(),
    );
    if outcome.result.is_ok() {
        return None;
    }
    outcome.last_raise
}

/// What [`render_prompt_at`] did: the prompt (or the first error) and how many times the
/// template was rendered — `2` with an `Ok` means the N1 retry with string `arguments` was used.
struct RenderOutcome {
    result: anyhow::Result<String>,
    renders: u8,
    /// On failure, the `raise_exception` reason of the **last** render tried (the string
    /// `arguments` one after an N1 retry), `None` when that render failed another way.
    last_raise: Option<String>,
}

impl RenderOutcome {
    /// Whether the prompt came from the N1 retry (string `arguments`).
    fn used_string_arguments(&self) -> bool {
        self.renders == 2 && self.result.is_ok()
    }
}

/// Models whose template needed the N1 string-`arguments` retry, so the WARN is logged once
/// per model per process.
fn string_arguments_warned() -> &'static Mutex<HashSet<String>> {
    static WARNED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    WARNED.get_or_init(|| Mutex::new(HashSet::new()))
}

/// The prompt of `outcome`, logging the N1 WARN the first time `model_id` needed the retry
/// (tracked in `warned`). The `bool` is whether this call logged it. Only the model id is
/// logged — no request content.
fn finish_render(
    outcome: RenderOutcome,
    model_id: Option<&str>,
    warned: &Mutex<HashSet<String>>,
) -> (anyhow::Result<String>, bool) {
    let mut logged = false;
    if outcome.used_string_arguments() {
        let model = model_id.unwrap_or("unknown");
        let first_time = {
            let mut set = warned
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // `contains` first: a model already warned about allocates nothing per request.
            !set.contains(model) && set.insert(model.to_owned())
        };
        if first_time {
            tracing::warn!(
                model = %model,
                "template uses tool-call arguments as a string; rendered with string arguments"
            );
            logged = true;
        }
    }
    (outcome.result, logged)
}

/// A history tool call's `arguments` for the chat template (U3, 0.9.2): the client's JSON
/// string that holds an object, exposed as a **mapping** (`|items`, `.key`, `is mapping`,
/// `|tojson`, `in`) whose plain rendering (`{{ x }}`, `|string`, `~`) is the client's original
/// string, byte for byte — so a template that prints `arguments` bare (gpt-oss harmony) gets
/// what it got before, and one that iterates it (Qwen3.5/3.6 `arguments|items`) works.
/// Limitation: `"…" + arguments` is a type error in minijinja (string + map), as for any
/// mapping; no fleet template does it, and such a render is retried once with the client's
/// strings (N1, [`render_prompt_at`]).
#[derive(Debug)]
struct ToolArguments {
    raw: String,
    map: serde_json::Map<String, serde_json::Value>,
}

impl minijinja::value::Object for ToolArguments {
    fn repr(self: &std::sync::Arc<Self>) -> minijinja::value::ObjectRepr {
        minijinja::value::ObjectRepr::Map
    }

    fn get_value(self: &std::sync::Arc<Self>, key: &JinjaValue) -> Option<JinjaValue> {
        self.map.get(key.as_str()?).map(JinjaValue::from_serialize)
    }

    fn enumerate(self: &std::sync::Arc<Self>) -> minijinja::value::Enumerator {
        minijinja::value::Enumerator::Values(
            self.map
                .keys()
                .map(|k| JinjaValue::from(k.as_str()))
                .collect(),
        )
    }

    fn enumerator_len(self: &std::sync::Arc<Self>) -> Option<usize> {
        Some(self.map.len())
    }

    fn render(self: &std::sync::Arc<Self>, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.raw)
    }
}

/// The template's `messages` value. Serialised as given, except that every
/// `tool_calls[].function.arguments` string holding a JSON object becomes a [`ToolArguments`]
/// mapping (U3), and an empty or whitespace-only one an empty [`ToolArguments`] (R6); any
/// other `arguments` value is passed as sent. With [`ArgumentsShape::String`] every `arguments`
/// is passed as sent (the pre-U3 shape, for N1's retry). The `bool` is whether at least one
/// [`ToolArguments`] was built.
fn template_messages<M: Serialize>(messages: &[M], shape: ArgumentsShape) -> (JinjaValue, bool) {
    fn map_value(
        map: serde_json::Map<String, serde_json::Value>,
        f: impl Fn(&str, serde_json::Value) -> JinjaValue,
    ) -> JinjaValue {
        map.into_iter()
            .map(|(k, v)| {
                let jv = f(&k, v);
                (k, jv)
            })
            .collect()
    }
    fn mapping(raw: String, map: serde_json::Map<String, serde_json::Value>) -> JinjaValue {
        JinjaValue::from_object(ToolArguments { raw, map })
    }
    fn arguments_value(v: serde_json::Value, mapped: &Cell<bool>) -> JinjaValue {
        match v {
            // R6: an empty or whitespace-only string is "no arguments" — an empty mapping, so
            // `|items` / `from_json|items` templates render it; printed bare it stays the
            // client's bytes (as R1).
            // Only JSON's four whitespace characters count (an NBSP-only string stays a string).
            serde_json::Value::String(raw)
                if raw
                    .trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r'))
                    .is_empty() =>
            {
                mapped.set(true);
                mapping(raw, serde_json::Map::new())
            }
            serde_json::Value::String(raw) => match serde_json::from_str(&raw) {
                Ok(serde_json::Value::Object(map)) => {
                    mapped.set(true);
                    mapping(raw, map)
                }
                _ => JinjaValue::from(raw),
            },
            v => JinjaValue::from_serialize(&v),
        }
    }
    fn function_value(k: &str, v: serde_json::Value, mapped: &Cell<bool>) -> JinjaValue {
        match v {
            serde_json::Value::Object(f) if k == "function" => map_value(f, |k, v| {
                if k == "arguments" {
                    arguments_value(v, mapped)
                } else {
                    JinjaValue::from_serialize(&v)
                }
            }),
            // W7 R1: an `arguments` at the top level of a call (no `function` wrapper) — Qwen3-
            // Coder and LFM2 fall back to `tool_call` itself — gets the same mapping.
            v @ serde_json::Value::String(_) if k == "arguments" => arguments_value(v, mapped),
            v => JinjaValue::from_serialize(&v),
        }
    }
    fn message_value(k: &str, v: serde_json::Value, mapped: &Cell<bool>) -> JinjaValue {
        match v {
            serde_json::Value::Array(calls) if k == "tool_calls" => calls
                .into_iter()
                .map(|c| match c {
                    serde_json::Value::Object(c) => {
                        map_value(c, |k, v| function_value(k, v, mapped))
                    }
                    c => JinjaValue::from_serialize(&c),
                })
                .collect(),
            v => JinjaValue::from_serialize(&v),
        }
    }
    if shape == ArgumentsShape::String {
        return (JinjaValue::from_serialize(messages), false);
    }
    let Ok(serde_json::Value::Array(list)) = serde_json::to_value(messages) else {
        return (JinjaValue::from_serialize(messages), false);
    };
    let mapped = Cell::new(false);
    let value = list
        .into_iter()
        .map(|m| match m {
            serde_json::Value::Object(m)
                if m.get("tool_calls").is_some_and(serde_json::Value::is_array) =>
            {
                map_value(m, |k, v| message_value(k, v, &mapped))
            }
            m => JinjaValue::from_serialize(&m),
        })
        .collect();
    (value, mapped.get())
}

/// How [`template_messages`] hands history `tool_calls[].function.arguments` strings to the
/// chat template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArgumentsShape {
    /// U3/R1/R6: a JSON-object (or empty) string becomes a [`ToolArguments`] mapping.
    Mapping,
    /// N1 retry: every `arguments` as the client sent it (the pre-U3 shape).
    String,
}

// ---- Tool-call parsing ----------------------------------------------

/// Extract tool calls from a model's raw output.
///
/// Returns `(Some(calls), remaining_text)` when one or more calls are found
/// (with the call markup stripped from `remaining_text`), or `(None, text)`
/// when there are none. Malformed individual calls are logged and skipped
/// rather than failing the whole parse — matching stormVINO.
///
/// Call [`extract_thinking`] first to remove `<think>` blocks; this function
/// does not look inside them.
///
/// Same as [`parse_tool_calls_with_tools`] with no tool schemas and the fixed id salt `0`
/// (generated ids are then a pure function of the call — used by tests).
#[must_use]
pub fn parse_tool_calls(text: &str, family: ModelFamily) -> (Option<Vec<ToolCall>>, String) {
    parse_tool_calls_with_tools(text, family, None, 0)
}

/// [`parse_tool_calls`] with the request's `OpenAI` tool schemas (`tools`) and a per-request
/// id salt (`id_salt`, see [`call_id_salt`]) mixed into every generated call id, so the same
/// call in two requests gets different ids.
///
/// `tools` is read by the Qwen XML dialect (`ModelFamily::QwenCoder`: parameter values typed
/// from the declared JSON-schema `type`, `<NAME>` tags for declared parameters, required
/// parameters enforced — see `parse_qwen_coder_xml`) and by Mistral (`name{json}` calls are
/// found only for declared tool names — see `parse_mistral`).
#[must_use]
pub fn parse_tool_calls_with_tools(
    text: &str,
    family: ModelFamily,
    tools: Option<&[serde_json::Value]>,
    id_salt: u64,
) -> (Option<Vec<ToolCall>>, String) {
    let salt = id_salt;
    match family {
        ModelFamily::Default => parse_default(text, salt),
        ModelFamily::Lfm2 => parse_lfm2(text, salt),
        ModelFamily::Mistral => parse_mistral(text, tools, salt),
        ModelFamily::QwenCoder => parse_qwen_coder_xml(text, tools, salt),
        ModelFamily::GptOss => parse_gpt_oss_tool_calls(text, salt),
    }
}

/// The per-request tool-call id salt for `request_id` (the response's `chatcmpl-…` id, unique
/// per request: it carries the creation second and a process-wide sequence number).
#[must_use]
pub fn call_id_salt(request_id: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    request_id.hash(&mut hasher);
    hasher.finish()
}

// ---- LFM2 (LiquidAI) ------------------------------------------------

/// LFM2 emits a **Python list of keyword calls**, normally delimited by
/// `<|tool_call_start|>` / `<|tool_call_end|>`:
///
/// ```text
/// <|tool_call_start|>[get_status(candidate_id="12345")]<|tool_call_end|>Checking now.
/// ```
///
/// Those delimiters are *special tokens* (ids 10/11) and `OpenVINO`'s detokenizer
/// strips them — verified live via `/detokenize`, where each decodes to the
/// empty string — so in practice only the bare `[...]` list survives into the
/// text this sees. The list is therefore bounded by **shape**, not by markers.
/// Markers are still stripped first when present, so this becomes a pure
/// upgrade if the bridge is ever changed to preserve them.
///
/// Bounding walks the text quote-aware (both `'` and `"`, with backslash
/// escapes) and bracket-depth-aware, which is precisely where a regex fails:
/// an argument value may legally contain `)`, `]` or `,`.
///
/// Trailing prose after the call is normal for this model and is preserved in
/// `remaining`, so it lands in `content` beside `tool_calls` — a legal `OpenAI`
/// shape.
fn parse_lfm2(text: &str, salt: u64) -> (Option<Vec<ToolCall>>, String) {
    // Markers are normally absent (stripped by the detokenizer) but are
    // authoritative bounds when present.
    let cleaned = text
        .replace("<|tool_call_start|>", "")
        .replace("<|tool_call_end|>", "");
    let scan: &str = if cleaned == text { text } else { &cleaned };

    let bytes = scan.as_bytes();
    let mut calls = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'[' {
            i += 1;
            continue;
        }
        let Some(end) = match_bracket(scan, i) else {
            i += 1;
            continue;
        };
        let inner = &scan[i + 1..end];
        if let Some(parsed) = parse_lfm2_call_list(inner, calls.len(), salt) {
            calls.extend(parsed);
            spans.push((i, end + 1));
            i = end + 1;
        } else {
            i += 1;
        }
    }

    if calls.is_empty() {
        // The model card allows a JSON dialect when the system prompt asks for
        // one, so fall through to the shared fallbacks rather than giving up.
        let (json_calls, rest) = parse_fenced_json_fallback(scan, salt);
        if json_calls.is_some() {
            return (json_calls, rest);
        }
        return parse_pythonic_call_fallback(scan, salt);
    }
    (Some(calls), remove_spans(scan, &spans))
}

/// Index of the `]`/`)`/`}` closing the bracket that opens at `open`, skipping
/// over quoted strings so a bracket inside a string literal never counts.
fn match_bracket(s: &str, open: usize) -> Option<usize> {
    let b = s.as_bytes();
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    for (idx, &c) in b.iter().enumerate().skip(open) {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == b'\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            b'\'' | b'"' => quote = Some(c),
            b'[' | b'(' | b'{' => depth += 1,
            b']' | b')' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse the inside of a `[...]` as a comma-separated list of `name(k=v, …)`
/// calls. Returns `None` unless **every** element is a well-formed keyword
/// call — that all-or-nothing rule is what keeps ordinary prose containing
/// brackets (markdown links, citations, `[Note(s)]`) from being mistaken for a
/// tool call.
fn parse_lfm2_call_list(inner: &str, id_offset: usize, salt: u64) -> Option<Vec<ToolCall>> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut calls = Vec::new();
    for element in split_top_level(trimmed, b',') {
        let element = element.trim();
        let open = element.find('(')?;
        if !element.ends_with(')') {
            return None;
        }
        let name = element[..open].trim();
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
            || name.starts_with(|c: char| c.is_ascii_digit())
        {
            return None;
        }
        let args_src = &element[open + 1..element.len() - 1];
        let mut args = serde_json::Map::new();
        for arg in split_top_level(args_src.trim(), b',') {
            let arg = arg.trim();
            if arg.is_empty() {
                continue;
            }
            let Some(eq) = find_top_level_eq(arg) else {
                // Positional arguments cannot be mapped to parameter names
                // without the tool schema, which is not available here — skip
                // the whole call rather than guess at a binding.
                tracing::warn!(
                    call = %truncate(element, 100),
                    "LFM2 tool call has a positional argument — skipped (no schema to bind it to)"
                );
                return None;
            };
            let key = arg[..eq].trim();
            if key.is_empty() {
                return None;
            }
            args.insert(key.to_owned(), parse_py_literal(arg[eq + 1..].trim())?);
        }
        let arguments = serde_json::to_string(&serde_json::Value::Object(args)).ok()?;
        let idx = id_offset + calls.len();
        calls.push(ToolCall {
            id: gen_call_id(salt, idx, name, &arguments),
            kind: "function",
            function: FunctionCall {
                name: name.to_owned(),
                arguments,
            },
        });
    }
    (!calls.is_empty()).then_some(calls)
}

/// Split on `sep` at bracket depth 0, outside string literals.
fn split_top_level(s: &str, sep: u8) -> Vec<&str> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    let mut start = 0;
    for (i, &c) in b.iter().enumerate() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == b'\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            b'\'' | b'"' => quote = Some(c),
            b'[' | b'(' | b'{' => depth += 1,
            b']' | b')' | b'}' => depth -= 1,
            _ if c == sep && depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

/// Offset of the `=` separating a keyword from its value, at depth 0 and
/// outside strings. Rejects `==`/`!=`/`<=`/`>=` so a comparison inside a
/// positional expression is not mistaken for a binding.
fn find_top_level_eq(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    for (i, &c) in b.iter().enumerate() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == b'\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            b'\'' | b'"' => quote = Some(c),
            b'[' | b'(' | b'{' => depth += 1,
            b']' | b')' | b'}' => depth -= 1,
            b'=' if depth == 0 => {
                let prev = i.checked_sub(1).map(|p| b[p]);
                let next = b.get(i + 1).copied();
                if matches!(prev, Some(b'!' | b'<' | b'>' | b'=')) || next == Some(b'=') {
                    continue;
                }
                return Some(i);
            }
            _ => {}
        }
    }
    None
}

/// Read one Python/JSON literal into a [`serde_json::Value`].
///
/// Accepts both quote styles, Python's `True`/`False`/`None` **and** JSON's
/// `true`/`false`/`null` (the model's own template renders nested values with
/// `tojson`, so both dialects genuinely occur in one call), numbers, and
/// nested lists/dicts. Returns `None` for anything unrecognised, which fails
/// the whole call — deliberately conservative.
fn parse_py_literal(raw: &str) -> Option<serde_json::Value> {
    let s = raw.trim();
    match s {
        "True" | "true" => return Some(serde_json::Value::Bool(true)),
        "False" | "false" => return Some(serde_json::Value::Bool(false)),
        "None" | "null" => return Some(serde_json::Value::Null),
        "" => return None,
        _ => {}
    }
    let b = s.as_bytes();
    if (b[0] == b'\'' || b[0] == b'"') && b.len() >= 2 && b[b.len() - 1] == b[0] {
        return Some(serde_json::Value::String(unescape_py(&s[1..s.len() - 1])));
    }
    if b[0] == b'[' || b[0] == b'{' {
        // Normalise Python literals to JSON, then let serde do the parsing.
        // Single-quoted strings are re-quoted by the same walker used above,
        // so a `"` inside a `'...'` string survives.
        let json = pythonish_to_json(s)?;
        return serde_json::from_str(&json).ok();
    }
    s.parse::<i64>()
        .ok()
        .map(|n| serde_json::Value::Number(n.into()))
        .or_else(|| {
            s.parse::<f64>()
                .ok()
                .and_then(serde_json::Number::from_f64)
                .map(serde_json::Value::Number)
        })
}

/// Python string-escape handling for the subset the model's own template can
/// emit (`\\`, `\'`, `\"`, `\n`, `\r`, `\t`), plus JSON's `\/` → `/`; any other
/// escaped char is kept without its backslash.
fn unescape_py(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

/// Rewrite a Python-ish container literal as JSON: single-quoted strings become
/// double-quoted, and the bare words `True`/`False`/`None` become their JSON
/// spellings. Content inside strings is left alone.
fn pythonish_to_json(src: &str) -> Option<String> {
    let mut out = String::with_capacity(src.len() + 8);
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\'' | b'"' => {
                let quote = bytes[i];
                let mut j = i + 1;
                let mut escaped = false;
                while j < bytes.len() {
                    if escaped {
                        escaped = false;
                    } else if bytes[j] == b'\\' {
                        escaped = true;
                    } else if bytes[j] == quote {
                        break;
                    }
                    j += 1;
                }
                if j >= bytes.len() {
                    return None; // unterminated string
                }
                let body = unescape_py(src.get(i + 1..j)?);
                out.push_str(&serde_json::to_string(&body).ok()?);
                i = j + 1;
            }
            _ => {
                let mut replaced = false;
                for (word, json) in [("True", "true"), ("False", "false"), ("None", "null")] {
                    // Only a whole word, so `Nonetheless` is not rewritten.
                    let boundary_ok = src.get(i + word.len()..).is_none_or(|rest| {
                        rest.chars()
                            .next()
                            .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_')
                    });
                    if src[i..].starts_with(word) && boundary_ok {
                        out.push_str(json);
                        i += word.len();
                        replaced = true;
                        break;
                    }
                }
                if !replaced {
                    let ch = src.get(i..)?.chars().next()?;
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
        }
    }
    Some(out)
}

/// Qwen/Phi/Llama/Gemma: one or more `<tool_call>{json}</tool_call>` blocks.
fn parse_default(text: &str, salt: u64) -> (Option<Vec<ToolCall>>, String) {
    let Some(re) = tool_call_re() else {
        return (None, text.trim().to_owned());
    };

    let mut calls = Vec::new();
    for (idx, cap) in re.captures_iter(text).enumerate() {
        let raw = &cap[1];
        match parse_json_lenient::<serde_json::Value>(raw) {
            Ok(value) => {
                let Some(name) = value.get("name").and_then(serde_json::Value::as_str) else {
                    tracing::warn!(raw = %truncate(raw, 100), "tool_call JSON missing string 'name'");
                    continue;
                };
                // `arguments` defaults to {} when absent; re-serialise to a
                // compact JSON string (the OpenAI wire format for arguments).
                let args = value
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                let arguments = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_owned());
                calls.push(ToolCall {
                    id: gen_call_id(salt, idx, name, &arguments),
                    kind: "function",
                    function: FunctionCall {
                        name: name.to_owned(),
                        arguments,
                    },
                });
            }
            Err(e) => {
                let offset = line_col_to_byte_offset(raw, e.line(), e.column());
                tracing::warn!(
                    error = %e,
                    len = raw.len(),
                    context = %context_window(raw, offset, 160),
                    "failed to parse tool_call JSON (repair attempt also failed)"
                );
                tracing::debug!(raw = %raw, "full unparseable tool_call blob");
            }
        }
    }

    if calls.is_empty() {
        let (json_calls, json_remaining) = parse_fenced_json_fallback(text, salt);
        if json_calls.is_some() {
            return (json_calls, json_remaining);
        }
        return parse_pythonic_call_fallback(text, salt);
    }
    let remaining = re.replace_all(text, "").trim().to_owned();
    (Some(calls), remaining)
}

/// Lenient fallback for `Default`-family models that ignore the `<tool_call>`
/// delimiter instruction and instead emit the same `{"name":…, "arguments":…}`
/// shape wrapped in a markdown code fence, or bare with no wrapper at all.
/// Only reached when no `<tool_call>` tags matched.
///
/// Observed with `qwen2.5-coder-14b-int4`: the rendered prompt correctly
/// instructs `<tool_call>` delimiters (verified by direct template render),
/// but the model's code-completion training biases it toward wrapping JSON
/// in a ` ```json ` fence instead — the call content is right, the wrapper
/// isn't. Deliberately conservative: a candidate object must carry a string
/// `name` plus an object `arguments`/`parameters` key before it's accepted as
/// a call, so ordinary JSON-in-prose (a common thing to see in real answers)
/// doesn't get misread as a tool call.
fn parse_fenced_json_fallback(text: &str, salt: u64) -> (Option<Vec<ToolCall>>, String) {
    let trimmed = text.trim();

    if let Some(re) = fenced_block_re() {
        let mut calls = Vec::new();
        let mut spans = Vec::new();
        for (idx, cap) in re.captures_iter(trimmed).enumerate() {
            let whole = cap.get(0).map_or((0, 0), |m| (m.start(), m.end()));
            let Some(obj) = cap.get(1).and_then(|b| balanced_json_object(b.as_str())) else {
                continue;
            };
            let Some(call) = try_tool_call_from_json(obj, idx, salt) else {
                continue;
            };
            calls.push(call);
            spans.push(whole);
        }
        if !calls.is_empty() {
            return (Some(calls), remove_spans(trimmed, &spans));
        }
    }

    // No fence, or none of the fenced bodies were call-shaped: maybe the
    // entire response IS the bare object.
    if let Some(call) = try_tool_call_from_json(trimmed, 0, salt) {
        return (Some(vec![call]), String::new());
    }

    (None, trimmed.to_owned())
}

/// Locate the first balanced `{...}` span in `text`. Mirrors
/// `parse_mistral_v3`'s brace-depth walk — doesn't account for `{`/`}` inside
/// string literals, which tool-call argument values essentially never carry.
fn balanced_json_object(text: &str) -> Option<&str> {
    let open = text.find('{')?;
    let mut depth = 0i32;
    for (i, ch) in text[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[open..open + i + ch.len_utf8()]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Remove the given byte spans (in `re.captures_iter` order — ascending,
/// non-overlapping since matches can't overlap) from `text`.
fn remove_spans(text: &str, spans: &[(usize, usize)]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for &(start, end) in spans {
        out.push_str(&text[cursor..start]);
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out.trim().to_owned()
}

/// Parse `raw` as JSON and, if shaped like a tool call (string `name`, object
/// `arguments`/`parameters`), build a `ToolCall`. Returns `None` for anything
/// else — most non-matches here are ordinary JSON or prose, not malformed
/// calls, so unlike the primary `<tool_call>` parser this doesn't log.
fn try_tool_call_from_json(raw: &str, idx: usize, salt: u64) -> Option<ToolCall> {
    let value: serde_json::Value = parse_json_lenient(raw).ok()?;
    let name = value.get("name")?.as_str()?;
    let args = value
        .get("arguments")
        .or_else(|| value.get("parameters"))
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    if !args.is_object() {
        return None;
    }
    let arguments = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_owned());
    Some(ToolCall {
        id: gen_call_id(salt, idx, name, &arguments),
        kind: "function",
        function: FunctionCall {
            name: name.to_owned(),
            arguments,
        },
    })
}

/// Bash/pythonic fallback: `function_name(key="value", key2="value2")`,
/// optionally inside a fence. Reached only when neither the primary
/// `<tool_call>` parser nor the fenced/bare-JSON fallback matched.
///
/// Observed live (2026-07-22, real Hermes traffic — the project's internal engineering log):
/// `qwen3-vl-8b-int8-ov` emitted `write_file(path="...", content="...")` — a
/// keyword-call expression, neither `<tool_call>` XML nor a JSON object —
/// for a large-content call. Deliberately conservative like the JSON
/// fallback: only tried against a whole fenced body or the whole trimmed
/// response, never a substring found mid-prose (a bare `name(...)` inside an
/// explanatory sentence is rejected by the identifier check in
/// [`try_parse_pythonic_call`] — a name containing spaces or punctuation
/// from surrounding prose fails the alphanumeric/underscore-only test).
fn parse_pythonic_call_fallback(text: &str, salt: u64) -> (Option<Vec<ToolCall>>, String) {
    let trimmed = text.trim();

    if let Some(cap) = fenced_block_re().and_then(|re| re.captures(trimmed)) {
        let body = cap[1].trim();
        if let Some(call) = try_parse_pythonic_call(body, salt) {
            let whole = cap.get(0).map_or((0, 0), |m| (m.start(), m.end()));
            let remaining = remove_spans(trimmed, &[whole]);
            return (Some(vec![call]), remaining);
        }
    }

    if let Some(call) = try_parse_pythonic_call(trimmed, salt) {
        return (Some(vec![call]), String::new());
    }

    (None, trimmed.to_owned())
}

/// Parse a single `identifier(key="value", key2=bareToken, ...)` expression.
///
/// Python/JS string escaping (`\"`, `\\`, `\n`, `\t`, `\r`, ...) is a strict
/// subset of JSON's, so once a quoted value's boundaries are found — walked
/// char-by-char, honouring `\` only so an escaped quote doesn't end the
/// string early — the raw captured text (escapes untouched) drops straight
/// into a hand-built JSON string and parses correctly with no
/// re-interpretation needed. A bare (unquoted) value is passed through
/// as-is, letting [`parse_json_lenient`] accept plain JSON literals
/// (`true`, `false`, `123`) same as a real JSON object would.
fn try_parse_pythonic_call(text: &str, salt: u64) -> Option<ToolCall> {
    use std::fmt::Write as _;
    let text = text.trim();
    let open_byte = text.find('(')?;
    let name = text[..open_byte].trim();
    let first = name.chars().next()?;
    if !(first.is_ascii_alphabetic() || first == '_')
        || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return None;
    }

    let after_open = &text[open_byte + 1..];
    let close_byte = after_open.rfind(')')?;
    let args_src = &after_open[..close_byte];

    let cs: Vec<char> = args_src.chars().collect();
    let n = cs.len();
    let mut i = 0usize;
    let mut fields: Vec<(String, String)> = Vec::new();

    while i < n {
        while i < n && (cs[i].is_whitespace() || cs[i] == ',') {
            i += 1;
        }
        if i >= n {
            break;
        }
        let key_start = i;
        while i < n && (cs[i].is_ascii_alphanumeric() || cs[i] == '_') {
            i += 1;
        }
        if i == key_start {
            return None;
        }
        let key: String = cs[key_start..i].iter().collect();
        while i < n && cs[i].is_whitespace() {
            i += 1;
        }
        if i >= n || cs[i] != '=' {
            return None;
        }
        i += 1;
        while i < n && cs[i].is_whitespace() {
            i += 1;
        }
        if i >= n {
            return None;
        }
        let value_json = if cs[i] == '"' {
            i += 1;
            let val_start = i;
            let mut closed = false;
            while i < n {
                if cs[i] == '\\' && i + 1 < n {
                    i += 2;
                    continue;
                }
                if cs[i] == '"' {
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return None;
            }
            let raw: String = cs[val_start..i].iter().collect();
            i += 1;
            format!("\"{raw}\"")
        } else {
            let bare_start = i;
            while i < n && cs[i] != ',' {
                i += 1;
            }
            let bare: String = cs[bare_start..i].iter().collect();
            bare.trim().to_owned()
        };
        fields.push((key, value_json));
    }

    if fields.is_empty() {
        return None;
    }

    let mut json = String::from("{");
    for (idx, (k, v)) in fields.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        let _ = write!(json, "\"{k}\":{v}");
    }
    json.push('}');

    let args_value: serde_json::Value = parse_json_lenient(&json).ok()?;
    let arguments = serde_json::to_string(&args_value).unwrap_or_else(|_| "{}".to_owned());
    Some(ToolCall {
        id: gen_call_id(salt, 0, name, &arguments),
        kind: "function",
        function: FunctionCall {
            name: name.to_owned(),
            arguments,
        },
    })
}

/// Mistral v3+: `[TOOL_CALLS] [{"name":…, "arguments":{…}, "id":"…"}, …]`
///
/// The model emits `arguments` as a JSON **object** (not a string), and
/// includes a native `id`. If the id is absent we fall back to `gen_call_id`.
fn parse_mistral_v3(text: &str, salt: u64) -> Option<Vec<ToolCall>> {
    let marker = "[TOOL_CALLS]";
    let pos = text.find(marker)?;
    let after = text[pos + marker.len()..].trim();
    if !after.starts_with('[') {
        return None;
    }
    // Find the end of the JSON array. We walk past the opening '['.
    let arr_json = {
        let mut depth = 0i32;
        let mut end = 0usize;
        for (i, ch) in after.char_indices() {
            match ch {
                '[' | '{' => depth += 1,
                ']' | '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        if end == 0 {
            return None;
        }
        &after[..end]
    };

    let entries = parse_json_lenient::<Vec<serde_json::Value>>(arr_json).ok()?;
    let mut calls = Vec::with_capacity(entries.len());
    for (idx, entry) in entries.iter().enumerate() {
        let name = entry.get("name").and_then(serde_json::Value::as_str)?;
        let args_val = entry
            .get("arguments")
            .cloned()
            .unwrap_or(serde_json::json!({}));
        let arguments = serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_owned());
        let id = entry
            .get("id")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| gen_call_id(salt, idx, name, &arguments), str::to_owned);
        calls.push(ToolCall {
            id,
            kind: "function",
            function: FunctionCall {
                name: name.to_owned(),
                arguments,
            },
        });
    }
    if calls.is_empty() { None } else { Some(calls) }
}

/// Mistral's tool-call marker (special token id 9).
const MISTRAL_TOOL_CALLS: &str = "[TOOL_CALLS]";
/// Mistral tekken v11+ arguments marker (special; named `[ARGS]` in a tokenizer that names it).
const MISTRAL_ARGS: &str = "[ARGS]";
/// Mistral tekken v11+ call-id marker.
const MISTRAL_CALL_ID: &str = "[CALL_ID]";

/// r092-sp U1b: the native tekken v11+ form with the markers kept:
/// `[TOOL_CALLS]name[ARGS]{json}` (optionally `[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}`), one
/// marker per call or several `name[ARGS]{json}` after one marker. A tokenizer that leaves
/// `[ARGS]` unnamed (`<SPECIAL_32>`, stripped as a special token) gives `[TOOL_CALLS]name{json}`,
/// also accepted. Text before the first marker (and after the last call) is the content.
/// `None` when no call parses (the caller falls back to the marker-free rules).
fn parse_mistral_markers(text: &str, salt: u64) -> Option<(Vec<ToolCall>, String)> {
    let first = text.find(MISTRAL_TOOL_CALLS)?;
    let mut content = text[..first].trim_end().to_owned();
    let mut calls = Vec::new();
    let mut pos = first;
    loop {
        let rest = &text[pos..];
        let skip = if rest.starts_with(MISTRAL_TOOL_CALLS) {
            MISTRAL_TOOL_CALLS.len()
        } else {
            0
        };
        let body_start = pos + skip;
        let body = &text[body_start..];
        let lead = body.len() - body.trim_start().len();
        let name_start = body_start + lead;
        let name_len = text[name_start..]
            .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-' || c == '.'))
            .unwrap_or(text.len() - name_start);
        if name_len == 0 {
            break;
        }
        let name = &text[name_start..name_start + name_len];
        let mut cur = name_start + name_len;
        let mut native_id = None;
        if text[cur..].starts_with(MISTRAL_CALL_ID) {
            cur += MISTRAL_CALL_ID.len();
            // R11: the id runs to `[ARGS]`, or to the arguments' `{` when `[ARGS]` is absent.
            let rest = &text[cur..];
            let id_len = [rest.find(MISTRAL_ARGS), rest.find('{')]
                .into_iter()
                .flatten()
                .min()
                .unwrap_or(0);
            native_id = Some(rest[..id_len].trim().to_owned()).filter(|s| !s.is_empty());
            cur += id_len;
        }
        if text[cur..].starts_with(MISTRAL_ARGS) {
            cur += MISTRAL_ARGS.len();
        }
        cur += text[cur..].len() - text[cur..].trim_start().len();
        if !text[cur..].starts_with('{') {
            break;
        }
        // R11: a malformed or truncated later call ends the list; the calls before it stand
        // (its text becomes the tail content). A malformed first call is no marker call at all.
        let value = json_object_end(text, cur).and_then(|end| {
            parse_json_lenient::<serde_json::Value>(&text[cur..end])
                .ok()
                .filter(serde_json::Value::is_object)
                .map(|v| (end, v))
        });
        let Some((end, value)) = value else {
            if calls.is_empty() {
                return None;
            }
            break;
        };
        let arguments = serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_owned());
        let idx = calls.len();
        calls.push(ToolCall {
            id: native_id.unwrap_or_else(|| gen_call_id(salt, idx, name, &arguments)),
            kind: "function",
            function: FunctionCall {
                name: name.to_owned(),
                arguments,
            },
        });
        pos = end;
        let after = text[pos..].trim_start();
        if after.is_empty() {
            break;
        }
        // Another call: a marker, or a bare `name[ARGS]{…}` / `name{…}` right after.
        let next = &text[text.len() - after.len()..];
        let looks_like_call = next.starts_with(MISTRAL_TOOL_CALLS)
            || next
                .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-' || c == '.'))
                .is_some_and(|i| {
                    i > 0 && (next[i..].starts_with(MISTRAL_ARGS) || next[i..].starts_with('{'))
                });
        if !looks_like_call {
            break;
        }
        pos = text.len() - after.len();
    }
    if calls.is_empty() {
        return None;
    }
    let tail = text[pos..]
        .replace(MISTRAL_TOOL_CALLS, "")
        .replace(MISTRAL_ARGS, "");
    let tail = tail.trim();
    if !tail.is_empty() {
        if !content.is_empty() {
            content.push('\n');
        }
        content.push_str(tail);
    }
    Some((calls, content))
}

/// Mistral: try v3 `[TOOL_CALLS] [...]` first; then bare `name{json}` calls.
///
/// The `OpenVINO` detokenizer drops Mistral's special tokens (`[TOOL_CALLS]`, id 9, and the
/// tekken v11+ `[ARGS]` slot, id 32), so a native call reaches us as bare `name{json}`, often
/// after prose (`…an AA battery.replenish{"item_id": "i11"}`) and possibly several in a row.
/// With declared tools ([`parse_mistral_declared`]) every `name{json}` whose `name` is a
/// declared tool name is a call, anywhere in the reply; the rest is content. Without tool
/// schemas only a reply that is exactly one `name{json}` is a call (the pre-0.9.2 rule).
fn parse_mistral(
    text: &str,
    tools: Option<&[serde_json::Value]>,
    salt: u64,
) -> (Option<Vec<ToolCall>>, String) {
    if let Some(calls) = parse_mistral_v3(text, salt) {
        return (Some(calls), String::new());
    }
    // r092-sp U1b: with keep-specials decode the real markers arrive.
    if text.contains(MISTRAL_TOOL_CALLS) {
        if let Some((calls, rest)) = parse_mistral_markers(text, salt) {
            return (Some(calls), rest);
        }
        // Marker text that is not a well-formed call: the old rules on the text without it.
        let plain = text
            .replace(MISTRAL_TOOL_CALLS, "")
            .replace(MISTRAL_ARGS, "")
            .replace(MISTRAL_CALL_ID, "");
        return parse_mistral(&plain, tools, salt);
    }
    let names = declared_tool_names(tools);
    if !names.is_empty() {
        return parse_mistral_declared(text, &names, salt);
    }

    let trimmed = text.trim();
    let Some(re) = mistral_call_re() else {
        return (None, trimmed.to_owned());
    };
    let Some(cap) = re.captures(trimmed) else {
        return (None, trimmed.to_owned());
    };

    let name = &cap[1];
    let args_str = &cap[2];
    match parse_json_lenient::<serde_json::Value>(args_str) {
        Ok(value) => {
            let arguments = serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_owned());
            let call = ToolCall {
                id: gen_call_id(salt, 0, name, &arguments),
                kind: "function",
                function: FunctionCall {
                    name: name.to_owned(),
                    arguments,
                },
            };
            (Some(vec![call]), String::new())
        }
        Err(e) => {
            tracing::warn!(error = %e, "failed to parse Mistral tool_call args");
            (None, trimmed.to_owned())
        }
    }
}

/// The function names declared in `tools` (`{"type":"function","function":{"name"}}` or a bare
/// `{"name"}`), in request order, without empty names.
fn declared_tool_names(tools: Option<&[serde_json::Value]>) -> Vec<&str> {
    tools
        .unwrap_or_default()
        .iter()
        .map(|t| t.get("function").unwrap_or(t))
        .filter_map(|f| f.get("name").and_then(serde_json::Value::as_str))
        .filter(|n| !n.is_empty())
        .collect()
}

/// End (exclusive byte offset) of the JSON object that opens at `text[open]` (`{`): a
/// brace-depth walk that skips braces inside string literals (with `\` escapes). `None` when
/// the object never closes.
fn json_object_end(text: &str, open: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate().skip(open) {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Mistral `name{json}` calls for the declared tool `names`, anywhere in `text` (U1a, 0.9.2).
///
/// At each `{`, the longest declared name that ends right there **and starts on a word
/// boundary** (text start, or a preceding char outside `[A-Za-z0-9_]`) starts a candidate, so
/// an undeclared `mark_finish{…}` is never the declared `finish` (a name glued to a preceding
/// word by the stripped `[TOOL_CALLS]` therefore stays text — the safe direction). The
/// balanced JSON object that follows must parse as an object (lenient escapes). Scanning resumes after an accepted call, so a name inside one call's
/// arguments is never a call. Text outside the calls is returned trimmed as the remainder.
fn parse_mistral_declared(
    text: &str,
    names: &[&str],
    salt: u64,
) -> (Option<Vec<ToolCall>>, String) {
    let mut calls = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    let mut search = 0usize;
    while let Some(rel) = text[search..].find('{') {
        let open = search + rel;
        search = open + 1;
        let Some(name) = names
            .iter()
            .filter(|n| {
                open >= cursor + n.len()
                    && text[cursor..open].ends_with(**n)
                    && text[..open - n.len()]
                        .chars()
                        .next_back()
                        .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
            })
            .max_by_key(|n| n.len())
        else {
            continue;
        };
        let Some(end) = json_object_end(text, open) else {
            tracing::warn!(
                name = %name,
                raw = %truncate(&text[open..], 100),
                "Mistral call-shaped text for a declared tool has an unclosed JSON object; kept as text"
            );
            continue;
        };
        let raw = &text[open..end];
        match parse_json_lenient::<serde_json::Value>(raw) {
            Ok(value @ serde_json::Value::Object(_)) => {
                let arguments = serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_owned());
                calls.push(ToolCall {
                    id: gen_call_id(salt, calls.len(), name, &arguments),
                    kind: "function",
                    function: FunctionCall {
                        name: (*name).to_owned(),
                        arguments,
                    },
                });
                spans.push((open - name.len(), end));
                cursor = end;
                search = end;
            }
            Ok(_) | Err(_) => {
                tracing::warn!(
                    name = %name,
                    raw = %truncate(raw, 100),
                    "Mistral call-shaped text for a declared tool is not a JSON object; kept as text"
                );
            }
        }
    }
    if calls.is_empty() {
        return (None, text.trim().to_owned());
    }
    (Some(calls), remove_spans(text, &spans))
}

/// Qwen3-Coder XML dialect: `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`
///
/// Arguments are extracted as key/value pairs. Each (trimmed) value is bare
/// text, typed by [`qwen_xml_value`] from the called function's declared
/// parameter schema in `tools` — the model writes Python literals
/// (`True`/`False`/`None`) there, and a string parameter must stay a string.
/// Multiple sequential `<tool_call>` blocks are each parsed as a separate call.
fn parse_qwen_coder_xml(
    text: &str,
    tools: Option<&[serde_json::Value]>,
    salt: u64,
) -> (Option<Vec<ToolCall>>, String) {
    let (Some(outer_re), Some(fn_re), Some(param_re)) =
        (tool_call_re(), qwen_coder_fn_re(), qwen_coder_param_re())
    else {
        return (None, text.trim().to_owned());
    };

    let mut calls = Vec::new();
    let mut incomplete = false;
    for (idx, cap) in outer_re.captures_iter(text).enumerate() {
        let block = &cap[1];
        let Some(fn_cap) = fn_re.captures(block) else {
            tracing::warn!(
                block = %truncate(block, 100),
                "QwenCoder: no <function=...> in tool_call block"
            );
            continue;
        };
        // Trimmed for the schema lookup and the emitted name alike (QXL R6).
        let name = fn_cap[1].trim();
        let properties = tool_properties(tools, name);
        let mut args = serde_json::Map::new();
        for param_cap in param_re.captures_iter(block) {
            let key = param_cap[1].trim().to_owned();
            let raw_val = param_cap[2].trim();
            let declared = properties
                .and_then(|p| p.get(&key))
                .and_then(declared_types);
            args.insert(key, qwen_xml_value(raw_val, declared.as_deref()));
        }
        // W4 (a): a declared parameter written as `<NAME>value</NAME>` (qwen3.5 with many tools
        // and thinking off drifts to this form). Searched outside the `<parameter=…>` blocks.
        if let Some(props) = properties {
            let rest = param_re.replace_all(block, "");
            let names: Vec<&str> = props.keys().map(String::as_str).collect();
            for (key, raw_val) in top_level_tags(&rest, &names) {
                if args.contains_key(key) {
                    continue;
                }
                let declared = props.get(key).and_then(declared_types);
                args.insert(key.to_owned(), qwen_xml_value(raw_val, declared.as_deref()));
            }
        }
        // W4 (b): never a call that silently lacks a required parameter.
        let missing: Vec<&str> = tool_required(tools, name)
            .into_iter()
            .filter(|r| !args.contains_key(*r))
            .collect();
        if !missing.is_empty() {
            tracing::warn!(
                tool = %name,
                missing = %missing.join(", "),
                "QwenCoder: tool call lacks required parameters; returning the text, no tool call"
            );
            incomplete = true;
            continue;
        }
        let arguments = serde_json::to_string(&serde_json::Value::Object(args))
            .unwrap_or_else(|_| "{}".to_owned());
        calls.push(ToolCall {
            id: gen_call_id(salt, idx, name, &arguments),
            kind: "function",
            function: FunctionCall {
                name: name.to_owned(),
                arguments,
            },
        });
    }

    // One incomplete call turns the whole reply into text: the client sees everything the
    // model wrote instead of a partial set of calls (W4 b).
    if calls.is_empty() || incomplete {
        return (None, text.trim().to_owned());
    }
    let remaining = outer_re.replace_all(text, "").trim().to_owned();
    (Some(calls), remaining)
}

/// The top-level `<NAME>value</NAME>` elements of a Qwen XML function block, for the declared
/// parameter `names`, in order (W4 a). Scanned left to right and each matched element consumed
/// whole, so a declared tag nested inside another one's value (`<content>…<title>T</title>…
/// </content>`) is that value's text, not a parameter. An element whose closing tag is missing
/// takes the rest of the block up to `</function>` (trimmed) — only when no other declared tag
/// opens in that rest (the R19 shape: `<prompt>A small red lighthouse ...\n</function>`).
/// The first element of a name wins; later ones are returned too (the caller keeps the first).
fn top_level_tags<'b, 'n>(block: &'b str, names: &[&'n str]) -> Vec<(&'n str, &'b str)> {
    let next_open = |from: usize| -> Option<(usize, &'n str)> {
        names
            .iter()
            .filter_map(|n| {
                block[from..]
                    .find(&format!("<{n}>"))
                    .map(|i| (from + i, *n))
            })
            .min_by_key(|&(i, n)| (i, std::cmp::Reverse(n.len())))
    };
    let fn_end = block.find("</function>").unwrap_or(block.len());
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some((at, name)) = next_open(pos) {
        let start = at + name.len() + 2;
        if let Some(len) = block[start..].find(&format!("</{name}>")) {
            out.push((name, block[start..start + len].trim()));
            pos = start + len + name.len() + 3;
        } else {
            let end = fn_end.max(start);
            if next_open(start).is_none_or(|(i, _)| i >= end) {
                out.push((name, block[start..end].trim()));
                pos = end;
            } else {
                pos = start;
            }
        }
    }
    out
}

/// The `parameters.required` names of the tool called `name` in `tools` (empty when the tool
/// or the list is absent).
fn tool_required<'a>(tools: Option<&'a [serde_json::Value]>, name: &str) -> Vec<&'a str> {
    tools
        .unwrap_or_default()
        .iter()
        .map(|t| t.get("function").unwrap_or(t))
        .find(|f| f.get("name").and_then(serde_json::Value::as_str) == Some(name))
        .and_then(|f| f.get("parameters")?.get("required")?.as_array())
        .map(|r| r.iter().filter_map(serde_json::Value::as_str).collect())
        .unwrap_or_default()
}

/// The `parameters.properties` object of the first tool in `tools` whose
/// function is called `name` (`{"type":"function","function":{"name",
/// "parameters"}}`, or the same object without the `function` wrapper).
fn tool_properties<'a>(
    tools: Option<&'a [serde_json::Value]>,
    name: &str,
) -> Option<&'a serde_json::Map<String, serde_json::Value>> {
    tools?
        .iter()
        .map(|t| t.get("function").unwrap_or(t))
        .find(|f| f.get("name").and_then(serde_json::Value::as_str) == Some(name))?
        .get("parameters")?
        .get("properties")?
        .as_object()
}

/// The JSON-schema type names one parameter declares: `type` as a string or an
/// array of strings; with no `type`, an `enum` whose members are all strings
/// counts as `string`; else the union of the same for its `anyOf` / `oneOf`
/// members. `OpenAPI`'s `"nullable": true`, on the property or on one of those
/// members, adds `null`. `None` (no schema) when nothing declares a type, or when
/// any union member declares none (a `$ref`, a mixed `enum`, …) — then the value
/// is typed as if no schema existed.
fn declared_types(prop: &serde_json::Value) -> Option<Vec<&str>> {
    fn type_names<'a>(v: &'a serde_json::Value, out: &mut Vec<&'a str>) -> bool {
        match v.get("type") {
            Some(serde_json::Value::String(s)) => out.push(s),
            Some(serde_json::Value::Array(a)) => {
                out.extend(a.iter().filter_map(serde_json::Value::as_str));
            }
            _ => match v.get("enum").and_then(serde_json::Value::as_array) {
                Some(e) if !e.is_empty() && e.iter().all(serde_json::Value::is_string) => {
                    out.push("string");
                }
                _ => return false,
            },
        }
        true
    }
    let nullable =
        |v: &serde_json::Value| v.get("nullable") == Some(&serde_json::Value::Bool(true));
    let mut out = Vec::new();
    if !type_names(prop, &mut out) {
        let members = prop
            .get("anyOf")
            .or_else(|| prop.get("oneOf"))?
            .as_array()?;
        for m in members {
            if !type_names(m, &mut out) {
                return None;
            }
            // QXL N2: a member's own `"nullable": true` counts too.
            if nullable(m) {
                out.push("null");
            }
        }
    }
    if nullable(prop) {
        out.push("null");
    }
    (!out.is_empty()).then_some(out)
}

/// `true` when every quoted string body in the Python-ish container `src` uses
/// only the backslash escapes `unescape_py` decodes faithfully (`\\`, `\'`,
/// `\"`, `\n`, `\r`, `\t`, and JSON's `\/` → `/`, QXL N1). Any other escape (`\b`, a `\u` + hex escape, …) would be
/// silently mangled by [`pythonish_to_json`] (the backslash dropped), so the
/// Qwen XML path then keeps the raw text instead (QXL R2). LFM2 does not use
/// this check.
fn qwen_container_escapes_ok(src: &str) -> bool {
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let quote = bytes[i];
        if quote != b'\'' && quote != b'"' {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < bytes.len() && bytes[j] != quote {
            if bytes[j] == b'\\' {
                match bytes.get(j + 1) {
                    Some(b'\\' | b'\'' | b'"' | b'/' | b'n' | b'r' | b't') => j += 1,
                    _ => return false,
                }
            }
            j += 1;
        }
        i = j + 1;
    }
    true
}

/// Type one Qwen XML `<parameter=…>` value (already trimmed) as JSON.
///
/// With the parameter's declared JSON-schema types (`declared`), first match wins:
/// 1. `boolean` declared: `True`/`true` → `true`, `False`/`false` → `false`;
/// 2. *null rule:* `None`/`null` → `null` when `null` is declared **or**
///    `string` is not (so `{"type":"integer"}` and `{"type":"boolean"}` alike
///    give `null`; only a string-typed, non-nullable parameter keeps `"None"`);
/// 3. `integer`/`number`/`object`/`array` declared: the value parsed as JSON,
///    or as a Python-literal container (`{'a': True}`, `[1, None]`) when its
///    strings use only escapes `unescape_py` decodes faithfully. With `string`
///    also declared, only a value of a declared kind is taken; without it, any
///    parse is taken (as before this typing existed);
/// 4. `string` declared: a value that is one whole JSON string literal
///    (`"Hanoi"`) is decoded (the pre-0.9.1 behaviour); anything else is the
///    raw text, never converted (`None`, `123`, `true`, `[1, 2]` stay strings);
/// 5. `integer`/`number`/`object`/`array` declared but nothing parsed: the raw
///    text (`True` for an `integer` stays `"True"`);
/// 6. otherwise (only `boolean` and/or `null` declared, nothing matched): as
///    with no schema.
///
/// With no schema, or none of the known type names declared: bare `True` /
/// `False` / `None` → `true` / `false` / `null`, else JSON, else the raw text.
fn qwen_xml_value(raw: &str, declared: Option<&[&str]>) -> serde_json::Value {
    const KNOWN: [&str; 7] = [
        "string", "boolean", "null", "integer", "number", "object", "array",
    ];
    let untyped = || match raw {
        "True" => serde_json::Value::Bool(true),
        "False" => serde_json::Value::Bool(false),
        "None" => serde_json::Value::Null,
        _ => {
            serde_json::from_str(raw).unwrap_or_else(|_| serde_json::Value::String(raw.to_owned()))
        }
    };
    let Some(types) = declared.filter(|t| t.iter().any(|n| KNOWN.contains(n))) else {
        return untyped();
    };
    let has = |name: &str| types.contains(&name);
    if has("boolean") {
        match raw {
            "True" | "true" => return serde_json::Value::Bool(true),
            "False" | "false" => return serde_json::Value::Bool(false),
            _ => {}
        }
    }
    if matches!(raw, "None" | "null") && (has("null") || !has("string")) {
        return serde_json::Value::Null;
    }
    let structured = ["integer", "number", "object", "array"]
        .iter()
        .any(|t| has(t));
    if structured {
        let parsed = serde_json::from_str::<serde_json::Value>(raw)
            .ok()
            .or_else(|| {
                if (raw.starts_with('{') || raw.starts_with('[')) && qwen_container_escapes_ok(raw)
                {
                    serde_json::from_str(&pythonish_to_json(raw)?).ok()
                } else {
                    None
                }
            });
        if let Some(v) = parsed {
            let kind_declared = match &v {
                serde_json::Value::Number(n) => {
                    has("number") || (has("integer") && (n.is_i64() || n.is_u64()))
                }
                serde_json::Value::Object(_) => has("object"),
                serde_json::Value::Array(_) => has("array"),
                _ => false,
            };
            if kind_declared || !has("string") {
                return v;
            }
        }
    }
    if has("string") {
        if raw.len() >= 2
            && raw.starts_with('"')
            && raw.ends_with('"')
            && let Ok(s @ serde_json::Value::String(_)) = serde_json::from_str(raw)
        {
            return s;
        }
        serde_json::Value::String(raw.to_owned())
    } else if structured {
        serde_json::Value::String(raw.to_owned())
    } else {
        untyped()
    }
}

fn gpt_oss_tool_call_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    // gpt-oss's harmony tool-call header, as it survives `HarmonyFilter`
    // (every true special token already stripped): "to=functions.NAME" then
    // a content-type word (almost always "json") glued directly onto the
    // JSON arguments object with no separator — the residue of the harmony
    // spec's `<|message|>` token. The JSON body itself is matched separately
    // via `balanced_json_object` (nested objects need brace-depth tracking,
    // not a regex).
    RE.get_or_init(|| Regex::new(r"to=functions\.([A-Za-z_][A-Za-z0-9_.]*)\s+[A-Za-z]*").ok())
        .as_ref()
}

/// gpt-oss's harmony tool-call dialect: zero or more
/// `to=functions.NAME <content_type>{ARGS}` segments. Unlike every other
/// family this server parses, the function name lives in the `to=` header,
/// *outside* the JSON — the JSON body holds only the arguments, no `"name"`
/// key — so `try_tool_call_from_json`'s "candidate object must carry a
/// string `name`" heuristic (used by the other families' lenient fallbacks)
/// cannot recognize this shape at all; it needs its own parser.
///
/// Meant to run on already-`HarmonyFilter`-processed text (the `commentary`
/// channel content that ends up in `reasoning_content`, not `content` — see
/// `extract_reasoning_gpt_oss`), not raw engine output.
fn parse_gpt_oss_tool_calls(text: &str, salt: u64) -> (Option<Vec<ToolCall>>, String) {
    let Some(re) = gpt_oss_tool_call_re() else {
        return (None, text.trim().to_owned());
    };

    let mut calls = Vec::new();
    let mut spans = Vec::new();
    for (idx, cap) in re.captures_iter(text).enumerate() {
        let Some(whole) = cap.get(0) else { continue };
        let name = &cap[1];
        let Some(obj) = balanced_json_object(&text[whole.end()..]) else {
            tracing::warn!(
                name,
                "gpt-oss tool call header with no following JSON object"
            );
            continue;
        };
        match parse_json_lenient::<serde_json::Value>(obj) {
            Ok(value) => {
                let arguments = serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_owned());
                calls.push(ToolCall {
                    id: gen_call_id(salt, idx, name, &arguments),
                    kind: "function",
                    function: FunctionCall {
                        name: name.to_owned(),
                        arguments,
                    },
                });
                spans.push((whole.start(), whole.end() + obj.len()));
            }
            Err(e) => {
                tracing::warn!(
                    name,
                    error = %e,
                    raw = %truncate(obj, 160),
                    "failed to parse gpt-oss tool call arguments"
                );
            }
        }
    }

    if calls.is_empty() {
        return (None, text.trim().to_owned());
    }
    (Some(calls), remove_spans(text, &spans))
}

// ---- Thinking extraction --------------------------------------------

/// Strip Qwen-style `<think>…</think>` reasoning from raw output.
///
/// Returns `(thinking, answer)`. A closed block yields its inner text as
/// `thinking` and the block removed from `answer`. An *unclosed* `<think>`
/// (the model hit `max_tokens` mid-thought) returns the partial thinking and
/// the text *before* the tag as the answer — `""` when there is none. Nothing
/// is fabricated: `finish_reason` (`length` or `stop`) tells the client why the
/// answer is empty, and the streaming `ScanState` emits the same content, so
/// both stream modes agree. No `<think>` at all → `(None, trimmed_text)`.
///
/// A *dangling close* — a `</think>` with no matching opening `<think>` — is
/// the Qwen3 thinking-mode shape: the chat template prefills the opening
/// `<think>` into the **prompt**, so the model's output begins mid-thought and
/// emits only the closing tag. Everything up to the first `</think>` is the
/// reasoning; the remainder is the answer.
#[must_use]
pub fn extract_thinking(text: &str, starts_in_thinking: bool) -> (Option<String>, String) {
    let (thinking, answer) = extract_thinking_untrimmed(text, starts_in_thinking);
    (
        thinking.map(|t| t.trim().to_owned()),
        answer.trim().to_owned(),
    )
}

/// [`extract_thinking`] without its final whitespace trim of either part (r092-rcB R1: a client
/// stop is cut on the untrimmed split, as the stream sees it, and the trim applied after).
#[must_use]
pub fn extract_thinking_untrimmed(
    text: &str,
    starts_in_thinking: bool,
) -> (Option<String>, String) {
    // Shape (d): the prompt prefilled an open `<think>` and the
    // model never emitted the closing tag (token budget cut it mid-thought).
    // Without this branch the text has no tags at all and would fall through
    // to the no-op arm below, leaking the entire reasoning into `content`.
    // Checked FIRST: when the output genuinely starts inside thinking, any
    // `<think>` the model re-opens later is still part of the reasoning, so
    // the pair/unclosed branches below must not carve it up.
    if starts_in_thinking && !text.contains(CLOSE_TAG) {
        tracing::warn!(
            chars = text.len(),
            "prefilled <think> never closed — model likely hit max_tokens mid-thought"
        );
        return (Some(text.to_owned()), String::new());
    }

    if let Some(re) = think_closed_re()
        && let Some(cap) = re.captures(text)
    {
        let thinking = cap[1].to_owned();
        let answer = re.replace_all(text, "").into_owned();
        return (Some(thinking), answer);
    }

    // Dangling close: the matched-pair regex failed, so any `</think>` here has
    // no opening tag in the output (it was prefilled into the prompt). Treat the
    // text before it as reasoning. Checked BEFORE the unclosed-`<think>` branch,
    // which requires an opening tag and so cannot match this shape anyway.
    if let Some(idx) = text.find(CLOSE_TAG) {
        let thinking = text[..idx].to_owned();
        let answer = text[idx + CLOSE_TAG.len()..].to_owned();
        return (Some(thinking), answer);
    }

    if let Some(re) = think_unclosed_re()
        && let Some(cap) = re.captures(text)
    {
        let start = cap.get(0).map_or(0, |m| m.start());
        let thinking = cap[1].to_owned();
        let answer = text[..start].to_owned();
        tracing::warn!(
            chars = thinking.len(),
            "unclosed <think> block — model likely hit max_tokens mid-thought"
        );
        return (Some(thinking), answer);
    }

    (None, text.to_owned())
}

/// Does this chat template **prefill an open `<think>`** into the assistant
/// generation prompt? (Qwen3 thinking mode.)
///
/// Such a template puts the opening `<think>` in the prompt, so the model's
/// output starts mid-thought and emits only the closing `</think>`. The
/// streaming [`ThinkFilter`] must therefore *start* in thinking mode — by the
/// time the close arrives, the reasoning tokens have already streamed.
///
/// Detection: remove every matched `<think>…</think>` pair (the explicit
/// *non*-thinking prefill `<think>\n\n</think>`). If a bare `<think>` survives,
/// the default (thinking-enabled) branch prefills an unclosed tag → `true`.
/// Templates with no think tags, or only closed ones, → `false`.
#[must_use]
pub fn template_prefills_thinking(template: &str) -> bool {
    match think_closed_re() {
        Some(re) => re.replace_all(template, "").contains(OPEN_TAG),
        None => template.contains(OPEN_TAG),
    }
}

/// Does this **rendered prompt** end with an open `<think>` — i.e. will the
/// model's output start inside a thinking block?
///
/// Per-request ground truth, unlike [`template_prefills_thinking`]'s static
/// template scan: a request with `enable_thinking: false` renders a
/// *closed* `<think>\n\n</think>` prefill, so the output starts OUTSIDE
/// thinking even though the template source contains a bare `<think>` in its
/// other branch. Use this wherever the rendered prompt exists (CB/NPU paths);
/// the VLM path renders inside `OpenVINO` `GenAI` and must keep the static check.
#[must_use]
pub fn prompt_ends_in_thinking(prompt: &str) -> bool {
    prompt.trim_end().ends_with(OPEN_TAG)
}

// ---- Streaming think filter -----------------------------------------

const OPEN_TAG: &str = "<think>";
const CLOSE_TAG: &str = "</think>";

/// One filtered output piece from the streaming [`ThinkFilter`].
#[derive(Debug, PartialEq, Eq)]
pub enum ThinkPiece {
    /// Visible answer text — goes to `delta.content` in SSE.
    Content(String),
    /// Reasoning text from inside `<think>…</think>` — goes to
    /// `delta.reasoning_content` in SSE.
    Reasoning(String),
}

#[derive(Debug, Clone, Copy)]
enum ThinkMode {
    Normal,
    Thinking,
}

/// Stateful streaming filter that strips `<think>…</think>` blocks from a
/// token-by-token feed, handling tags that split across token boundaries.
///
/// Feed each engine token via [`process`](Self::process); call
/// [`flush`](Self::flush) once the token channel closes.
pub struct ThinkFilter {
    mode: ThinkMode,
    /// Bytes held back because they might be the start of a tag.
    pending: String,
}

impl Default for ThinkFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkFilter {
    /// Create a fresh filter in `Normal` (content-passthrough) mode.
    #[must_use]
    pub fn new() -> Self {
        Self::starting_in_thinking(false)
    }

    /// Create a filter whose initial mode is chosen by `yes`.
    ///
    /// Pass `true` when the model's chat template prefills an open `<think>`
    /// (see [`template_prefills_thinking`]): the output begins mid-thought with
    /// no opening tag, so the filter must start in `Thinking` mode to route the
    /// leading reasoning to `reasoning_content` and drop the trailing
    /// `</think>` rather than leaking it into `content`.
    #[must_use]
    pub fn starting_in_thinking(yes: bool) -> Self {
        Self {
            mode: if yes {
                ThinkMode::Thinking
            } else {
                ThinkMode::Normal
            },
            pending: String::new(),
        }
    }

    /// Feed one raw token. Returns the content/reasoning pieces safe to emit.
    /// Empty strings are never included in the output.
    pub fn process(&mut self, tok: &str) -> Vec<ThinkPiece> {
        self.pending.push_str(tok);
        let mut out = Vec::new();
        loop {
            match self.mode {
                ThinkMode::Normal => {
                    if let Some(idx) = self.pending.find(OPEN_TAG) {
                        let before = self.pending[..idx].to_owned();
                        let rest = self.pending[idx + OPEN_TAG.len()..].to_owned();
                        if !before.is_empty() {
                            out.push(ThinkPiece::Content(before));
                        }
                        self.pending = rest;
                        self.mode = ThinkMode::Thinking;
                        // Continue loop: process `rest` in Thinking mode.
                    } else {
                        let hold = max_tag_overlap(&self.pending, OPEN_TAG);
                        let safe_end = self.pending.len() - hold;
                        if safe_end > 0 {
                            out.push(ThinkPiece::Content(self.pending[..safe_end].to_owned()));
                        }
                        self.pending = self.pending[safe_end..].to_owned();
                        break;
                    }
                }
                ThinkMode::Thinking => {
                    if let Some(idx) = self.pending.find(CLOSE_TAG) {
                        let before = self.pending[..idx].to_owned();
                        let rest = self.pending[idx + CLOSE_TAG.len()..].to_owned();
                        if !before.is_empty() {
                            out.push(ThinkPiece::Reasoning(before));
                        }
                        self.pending = rest;
                        self.mode = ThinkMode::Normal;
                        // Continue loop: process `rest` in Normal mode.
                    } else {
                        let hold = max_tag_overlap(&self.pending, CLOSE_TAG);
                        let safe_end = self.pending.len() - hold;
                        if safe_end > 0 {
                            out.push(ThinkPiece::Reasoning(self.pending[..safe_end].to_owned()));
                        }
                        self.pending = self.pending[safe_end..].to_owned();
                        break;
                    }
                }
            }
        }
        out
    }

    /// Flush any remaining buffered bytes when the token stream ends.
    ///
    /// The pending buffer holds at most `tag.len() - 1` bytes — a partial tag
    /// prefix that was never completed. Emit it in the current mode.
    pub fn flush(&mut self) -> Vec<ThinkPiece> {
        if self.pending.is_empty() {
            return vec![];
        }
        let s = std::mem::take(&mut self.pending);
        match self.mode {
            ThinkMode::Normal => vec![ThinkPiece::Content(s)],
            ThinkMode::Thinking => vec![ThinkPiece::Reasoning(s)],
        }
    }
}

/// Returns the length of the longest suffix of `s` that is also a prefix of
/// `tag`. At most `tag.len() - 1` (a full match would have been found by
/// `str::find` already). Used to decide how many bytes to hold back.
fn max_tag_overlap(s: &str, tag: &str) -> usize {
    // tag.len().saturating_sub(1) avoids underflow on a zero-length tag
    // (impossible with our constants, but safe).
    let max_len = s.len().min(tag.len().saturating_sub(1));
    for i in (1..=max_len).rev() {
        if s.ends_with(&tag[..i]) {
            return i;
        }
    }
    0
}

// ---- gpt-oss harmony channel handling --------------------------------
//
// gpt-oss doesn't use `<think>…</think>` — its reasoning is structured into
// "channels" (`analysis`, `final`, `commentary`) delimited by true special
// tokens (`<|channel|>`, `<|message|>`, `<|start|>`, `<|end|>`). OpenVINO's
// tokenizer strips those special tokens by default, so only the channel-name
// *word* (an ordinary vocabulary token) and, at a mid-stream transition, the
// "assistant" role word survive as plain text. Confirmed live against
// `gpt-oss-20b-int4-ov` (2026-07-27, non-streaming): a thinking-enabled
// response decodes verbatim as
// `"analysisThe user asks...Ensure minimal output.\n\nassistantfinal4"` —
// bare "analysis" at the very start, then the glued "assistantfinal" at the
// analysis→final boundary, zero separator either time. Streaming confirmed
// the same content splits across ordinary token-sized SSE deltas
// (`"assistant"` and `"final"` as two separate events), not one atomic chunk.

/// gpt-oss channel names that can appear as literal plain text at a channel
/// boundary.
const GPT_OSS_CHANNEL_NAMES: &[&str] = &["final", "analysis", "commentary"];

/// Longest channel name ("commentary") — the leading-word detector buffers
/// this many bytes before concluding no channel word is present.
const MAX_CHANNEL_NAME_LEN: usize = 10;

/// If `text` starts with a gpt-oss channel name, word-boundary-guarded,
/// return the matched name.
///
/// Case-insensitive; matches only when the character after the name is
/// non-alphabetic or uppercase, so "finally" is not mistaken for a leaked
/// "final" but "finalI'm" and "final answer" both match. Same rule (and the
/// same accepted trade-off — a genuine answer opening with "Final ...",
/// "Analysis ...", or "Commentary ..." as its very first word is misread as
/// a channel leak) as `realtime.rs::strip_gpt_oss_channel_prefix`, which
/// proved it out in production first; not shared code (different call
/// shape), but deliberately the same rule.
fn match_leading_channel_word(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    GPT_OSS_CHANNEL_NAMES.iter().copied().find(|&name| {
        lower.starts_with(name)
            && text[name.len()..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_alphabetic() || c.is_uppercase())
    })
}

/// Which visible destination a gpt-oss channel's content routes to.
/// `analysis` and `commentary` (gpt-oss's tool-call channel — its
/// `to=functions...` syntax isn't parsed into a structured tool call yet,
/// tracked separately) both stay out of `content` for now by routing to
/// `Reasoning`.
fn harmony_mode_for(channel_name: &str) -> HarmonyMode {
    if channel_name == "final" {
        HarmonyMode::Content
    } else {
        HarmonyMode::Reasoning
    }
}

/// Find the first mid-stream harmony channel transition in `text`: the
/// literal, zero-separator sequence "assistant" + a channel name — the
/// residue of `<|end|><|start|>assistant<|channel|>NAME<|message|>` once
/// `OpenVINO` strips every true special token.
///
/// No trailing word-boundary check is needed here (unlike the leading-word
/// case): "assistant" is never organically followed with zero separator by
/// "final"/"analysis"/"commentary" in real English, so the compound glue
/// alone is the safety margin — reasoning prose that legitimately contains
/// those words (e.g. "in the final analysis") scans clean because they
/// aren't glued to a preceding "assistant".
///
/// Returns `(byte_index_of_match_start, marker_byte_len, mode_to_enter)`.
fn find_harmony_transition(text: &str) -> Option<(usize, usize, HarmonyMode)> {
    let lower = text.to_ascii_lowercase();
    GPT_OSS_CHANNEL_NAMES
        .iter()
        .filter_map(|&name| {
            let marker = format!("assistant{name}");
            lower
                .find(&marker)
                .map(|idx| (idx, marker.len(), harmony_mode_for(name)))
        })
        .min_by_key(|&(idx, _, _)| idx)
}

/// Longest possible partial-match holdback across all three transition
/// markers ("assistant" + channel name), so the streaming filter never emits
/// text that might still turn out to be the start of a transition once more
/// tokens arrive.
fn max_harmony_overlap(s: &str) -> usize {
    GPT_OSS_CHANNEL_NAMES
        .iter()
        .map(|name| max_tag_overlap(s, &format!("assistant{name}")))
        .max()
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HarmonyMode {
    /// Buffering the first bytes of the turn to detect a leading bare
    /// channel-name word (gpt-oss sometimes re-declares its own starting
    /// channel as plain text despite a prompt-side channel hint).
    AwaitingLeadChannel,
    /// Emitting reasoning text (`analysis`/`commentary` channel content) —
    /// routed to `reasoning_content`.
    Reasoning,
    /// Emitting the visible answer (`final` channel) — routed to `content`.
    Content,
}

/// Stateful streaming filter for gpt-oss's harmony channel format — the
/// counterpart to [`ThinkFilter`] for models whose reasoning isn't wrapped in
/// `<think>…</think>` tags. See [`extract_reasoning_gpt_oss`] for the
/// buffered/non-streaming equivalent, built on this same filter so the two
/// paths cannot drift apart.
pub struct HarmonyFilter {
    mode: HarmonyMode,
    pending: String,
}

impl Default for HarmonyFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl HarmonyFilter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            mode: HarmonyMode::AwaitingLeadChannel,
            pending: String::new(),
        }
    }

    /// Feed one raw token. Returns the content/reasoning pieces safe to emit.
    pub fn process(&mut self, tok: &str) -> Vec<ThinkPiece> {
        self.pending.push_str(tok);
        let mut out = Vec::new();
        loop {
            match self.mode {
                HarmonyMode::AwaitingLeadChannel => {
                    if self.pending.len() <= MAX_CHANNEL_NAME_LEN {
                        break; // wait for more (or `flush()` at stream end)
                    }
                    self.mode = match match_leading_channel_word(&self.pending) {
                        Some(name) => {
                            self.pending = self.pending[name.len()..].to_owned();
                            harmony_mode_for(name)
                        }
                        // gpt-oss should always open with a channel word;
                        // degrade safely to Content rather than lose the
                        // response.
                        None => HarmonyMode::Content,
                    };
                    // loop continues, reprocessing `pending` under the new mode
                }
                HarmonyMode::Reasoning => {
                    if let Some((idx, marker_len, next_mode)) =
                        find_harmony_transition(&self.pending)
                    {
                        let before = self.pending[..idx].to_owned();
                        self.pending = self.pending[idx + marker_len..].to_owned();
                        if !before.is_empty() {
                            out.push(ThinkPiece::Reasoning(before));
                        }
                        self.mode = next_mode;
                        // loop continues
                    } else {
                        let hold = max_harmony_overlap(&self.pending);
                        let safe_end = self.pending.len() - hold;
                        if safe_end > 0 {
                            out.push(ThinkPiece::Reasoning(self.pending[..safe_end].to_owned()));
                        }
                        self.pending = self.pending[safe_end..].to_owned();
                        break;
                    }
                }
                HarmonyMode::Content => {
                    // Harmony emits at most one `final` segment per assistant
                    // turn — no further transition is expected once here, so
                    // pass everything through without holding anything back.
                    if !self.pending.is_empty() {
                        out.push(ThinkPiece::Content(std::mem::take(&mut self.pending)));
                    }
                    break;
                }
            }
        }
        out
    }

    /// Flush any remaining buffered bytes when the token stream ends.
    pub fn flush(&mut self) -> Vec<ThinkPiece> {
        if self.pending.is_empty() {
            return vec![];
        }
        match self.mode {
            HarmonyMode::AwaitingLeadChannel => {
                // Short response (<= MAX_CHANNEL_NAME_LEN bytes) never
                // crossed the buffering threshold in `process` — resolve now.
                match match_leading_channel_word(&self.pending) {
                    Some(name) => {
                        let rest = self.pending[name.len()..].to_owned();
                        self.pending.clear();
                        if rest.is_empty() {
                            vec![]
                        } else {
                            vec![match harmony_mode_for(name) {
                                HarmonyMode::Content => ThinkPiece::Content(rest),
                                HarmonyMode::Reasoning | HarmonyMode::AwaitingLeadChannel => {
                                    ThinkPiece::Reasoning(rest)
                                }
                            }]
                        }
                    }
                    None => vec![ThinkPiece::Content(std::mem::take(&mut self.pending))],
                }
            }
            HarmonyMode::Reasoning => {
                vec![ThinkPiece::Reasoning(std::mem::take(&mut self.pending))]
            }
            HarmonyMode::Content => vec![ThinkPiece::Content(std::mem::take(&mut self.pending))],
        }
    }
}

/// Buffered (non-streaming) counterpart to [`HarmonyFilter`] — splits a
/// complete gpt-oss response into `(reasoning, answer)`, mirroring
/// [`extract_thinking`]'s signature for `<think>`-tag models. Built on
/// `HarmonyFilter` itself (process the whole text, then flush) rather than a
/// second hand-written scanner, so streaming and buffered behavior cannot
/// drift apart.
#[must_use]
pub fn extract_reasoning_gpt_oss(text: &str) -> (Option<String>, String) {
    let (reasoning, answer) = extract_reasoning_gpt_oss_untrimmed(text);
    (
        reasoning
            .map(|r| r.trim().to_owned())
            .filter(|r| !r.is_empty()),
        answer.trim().to_owned(),
    )
}

/// [`extract_reasoning_gpt_oss`] without the final trim (r092-rcB R1): the reasoning is `None`
/// exactly when the split routed no reasoning text at all, otherwise as split — a blank
/// (whitespace-only) reasoning is kept, so a client stop string the stream saw in it is seen by
/// the buffered cut too (r092-rp N10); the caller's trim turns a blank reasoning into `None`.
#[must_use]
pub fn extract_reasoning_gpt_oss_untrimmed(text: &str) -> (Option<String>, String) {
    let mut filter = HarmonyFilter::new();
    let mut reasoning = String::new();
    let mut answer = String::new();
    for piece in filter.process(text).into_iter().chain(filter.flush()) {
        match piece {
            ThinkPiece::Reasoning(s) => reasoning.push_str(&s),
            ThinkPiece::Content(s) => answer.push_str(&s),
        }
    }
    let reasoning = (!reasoning.is_empty()).then_some(reasoning);
    (reasoning, answer)
}

// ---- Reasoning spans (0.9.1 V1-usage) --------------------------------

/// Which reasoning split a request's output gets — the same choice the chat handler makes for its
/// streaming filter (`ContentFilter::for_request`): gpt-oss harmony channels for
/// [`ReasoningParser::GptOss`](crate::model_manager::ReasoningParser::GptOss), `<think>…</think>`
/// for every other parser **and for no parser at all** (a model that never emits `<think>` simply
/// has no reasoning span). Carried to the engines in
/// [`GenParams::reasoning`](crate::ov_cb::GenParams::reasoning) so they can count
/// `usage.completion_tokens_details.reasoning_tokens` next to the tokens they generate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReasoningSplit {
    /// The model's reasoning parser tag (`None`: raw `<think>` rule).
    pub parser: Option<crate::model_manager::ReasoningParser>,
    /// The rendered prompt ends in an open `<think>`: the output starts inside reasoning.
    pub starts_in_thinking: bool,
}

impl ReasoningSplit {
    /// The split for a request served with `parser`, whose output starts inside a `<think>`
    /// block when `starts_in_thinking`.
    #[must_use]
    pub fn new(
        parser: Option<crate::model_manager::ReasoningParser>,
        starts_in_thinking: bool,
    ) -> Self {
        Self {
            parser,
            starts_in_thinking,
        }
    }

    /// The byte ranges of `text` (a request's whole raw output) that are reasoning, **markers
    /// included** (`<think>`, `</think>`; for gpt-oss the leading channel word and the
    /// `assistantfinal` transition). The non-marker bytes inside these ranges are exactly the
    /// bytes [`ThinkFilter`] / [`HarmonyFilter`] route to `reasoning_content` when fed the same
    /// text, so the count and the streamed `reasoning_content` cannot drift apart.
    #[must_use]
    pub fn reasoning_spans(self, text: &str) -> Vec<std::ops::Range<usize>> {
        if matches!(
            self.parser,
            Some(crate::model_manager::ReasoningParser::GptOss)
        ) {
            harmony_reasoning_span(text).into_iter().collect()
        } else {
            think_reasoning_spans(text, self.starts_in_thinking)
        }
    }
}

/// [`ThinkFilter`]'s routing as byte ranges: from an opening `<think>` (or byte 0 when the
/// output starts in thinking) through the end of the next `</think>`, or to the end of the text
/// when the block never closes.
fn think_reasoning_spans(text: &str, starts_in_thinking: bool) -> Vec<std::ops::Range<usize>> {
    let mut spans = Vec::new();
    let mut pos = 0;
    let mut start = 0;
    let mut in_think = starts_in_thinking;
    loop {
        if in_think {
            if let Some(i) = text[pos..].find(CLOSE_TAG) {
                let end = pos + i + CLOSE_TAG.len();
                spans.push(start..end);
                pos = end;
                in_think = false;
            } else {
                if start < text.len() {
                    spans.push(start..text.len());
                }
                return spans;
            }
        } else if let Some(i) = text[pos..].find(OPEN_TAG) {
            start = pos + i;
            pos = start + OPEN_TAG.len();
            in_think = true;
        } else {
            return spans;
        }
    }
}

/// [`HarmonyFilter`]'s routing as one byte range: an output that opens on a reasoning channel
/// word (`analysis` / `commentary`) is reasoning up to the end of its first `assistantfinal`
/// transition (a mid-stream `assistantanalysis` / `assistantcommentary` stays in reasoning), or
/// to the end of the text. An output that opens on `final`, or on no channel word, has none.
fn harmony_reasoning_span(text: &str) -> Option<std::ops::Range<usize>> {
    let lead = match_leading_channel_word(text)?;
    if harmony_mode_for(lead) != HarmonyMode::Reasoning {
        return None;
    }
    // ASCII lowercasing keeps byte offsets, so an index in `lower` is an index in `text`.
    let lower = text.to_ascii_lowercase();
    let marker = "assistantfinal";
    let end = lower[lead.len()..]
        .find(marker)
        .map_or(text.len(), |i| lead.len() + i + marker.len());
    Some(0..end)
}

// ---- Thinking budget support (0.9.1) --------------------------------

/// The `<think>` opening marker (for `crate::thinking_budget`'s running detector).
pub(crate) const THINK_OPEN_TAG: &str = OPEN_TAG;
/// The `</think>` closing marker (for `crate::thinking_budget`'s running detector).
pub(crate) const THINK_CLOSE_TAG: &str = CLOSE_TAG;
/// The harmony reasoning → answer transition [`harmony_reasoning_span`] ends at, lower case.
pub(crate) const HARMONY_FINAL_MARKER: &str = "assistantfinal";
/// Bytes of output after which the leading gpt-oss channel word is decided: one past the longest
/// channel name, so the word-boundary character is seen too.
pub(crate) const HARMONY_LEAD_DECISION_BYTES: usize = MAX_CHANNEL_NAME_LEN + 1;

/// When `text` (the start of a gpt-oss output) opens on a reasoning channel word (`analysis` /
/// `commentary`), the byte length of that word — the same lead [`harmony_reasoning_span`] uses;
/// `None` when it opens on `final` or on no channel word.
pub(crate) fn harmony_reasoning_lead_len(text: &str) -> Option<usize> {
    let lead = match_leading_channel_word(text)?;
    (harmony_mode_for(lead) == HarmonyMode::Reasoning).then_some(lead.len())
}

/// `true` when some gpt-oss channel name and `text` are prefixes of one another: more output
/// could still make `text` open on a channel word.
pub(crate) fn harmony_lead_still_open(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    GPT_OSS_CHANNEL_NAMES
        .iter()
        .any(|name| name.starts_with(lower.as_str()) || lower.starts_with(name))
}

/// The `(reasoning, answer)` split of an output the thinking budget stopped (0.9.1): the
/// reasoning spans of `split` (markers removed, trimmed) and whatever answer text lies outside
/// them — normally none. Like [`extract_thinking`] (since r092-rcA), an unclosed block yields
/// no placeholder text: the stop was the server's, and the response says so with
/// `finish_reason: "length"`.
#[must_use]
pub fn extract_thinking_at_budget(text: &str, split: ReasoningSplit) -> (Option<String>, String) {
    let (reasoning, answer) = extract_thinking_at_budget_untrimmed(text, split);
    (
        reasoning.map(|r| r.trim().to_owned()),
        answer.trim().to_owned(),
    )
}

/// [`extract_thinking_at_budget`] without the final trim (r092-rcB R1): the reasoning is `None`
/// exactly when it is blank.
#[must_use]
pub fn extract_thinking_at_budget_untrimmed(
    text: &str,
    split: ReasoningSplit,
) -> (Option<String>, String) {
    let spans = split.reasoning_spans(text);
    let mut reasoning = String::new();
    let mut answer = String::new();
    let mut pos = 0;
    for span in &spans {
        answer.push_str(&text[pos..span.start]);
        reasoning.push_str(&text[span.clone()]);
        pos = span.end;
    }
    answer.push_str(&text[pos..]);
    if split.parser == Some(crate::model_manager::ReasoningParser::GptOss) {
        // The harmony span holds the lead channel word and the `assistantfinal` glue: strip
        // them the way the buffered harmony filter does.
        let (r, a) = extract_reasoning_gpt_oss(&reasoning);
        let reasoning = r.unwrap_or_default();
        let answer = format!("{a}{answer}");
        let reasoning = (!reasoning.trim().is_empty()).then_some(reasoning);
        return (reasoning, answer);
    }
    let reasoning = reasoning.replace(OPEN_TAG, "").replace(CLOSE_TAG, "");
    let reasoning = (!reasoning.trim().is_empty()).then_some(reasoning);
    (reasoning, answer)
}

// ============================================================
// Unit tests
// ============================================================

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    // ---- ModelFamily::detect ----

    #[test]
    fn detect_mistral_from_system_prompt_marker() {
        assert_eq!(
            ModelFamily::detect("...[SYSTEM_PROMPT]{tools}..."),
            ModelFamily::Mistral
        );
    }

    #[test]
    fn detect_default_for_qwen_style_template() {
        assert_eq!(
            ModelFamily::detect("{%- if tools %}<tools>...</tools>"),
            ModelFamily::Default
        );
    }

    // ---- parse_tool_calls: Default (<tool_call>) ----

    #[test]
    fn default_single_tool_call() {
        let text =
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#;
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("one call expected");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        // arguments is a compact JSON *string*
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
        assert_eq!(calls[0].kind, "function");
        assert!(calls[0].id.starts_with("call_"));
        assert!(
            remaining.is_empty(),
            "tags should be stripped: {remaining:?}"
        );
    }

    #[test]
    fn default_multiple_tool_calls() {
        let text = concat!(
            r#"<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>"#,
            "\n",
            r#"<tool_call>{"name": "b", "arguments": {"y": 2}}</tool_call>"#,
        );
        let (calls, _) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("two calls expected");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "a");
        assert_eq!(calls[1].function.name, "b");
        // ids must be distinct within a response
        assert_ne!(calls[0].id, calls[1].id);
    }

    #[test]
    fn default_mixed_prose_and_call_strips_to_prose() {
        let text = concat!(
            "Let me check that for you.\n",
            r#"<tool_call>{"name": "lookup", "arguments": {}}</tool_call>"#,
        );
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        assert!(calls.is_some());
        assert_eq!(remaining, "Let me check that for you.");
    }

    #[test]
    fn default_arguments_absent_defaults_to_empty_object() {
        let text = r#"<tool_call>{"name": "ping"}</tool_call>"#;
        let (calls, _) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.unwrap();
        assert_eq!(calls[0].function.arguments, "{}");
    }

    #[test]
    fn default_malformed_json_is_skipped() {
        let text = "<tool_call>{not valid json}</tool_call>";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        assert!(
            calls.is_none(),
            "malformed call must not produce a ToolCall"
        );
        // No valid call → original text returned (trimmed).
        assert_eq!(remaining, text);
    }

    #[test]
    fn default_invalid_backslash_escape_is_repaired() {
        // Reproduces the 2026-07-22 live incident (the project's internal engineering log): a model
        // embeds generated JS with an unescaped regex backslash inside the
        // JSON `content` argument. Un-repaired, this fails outright and the
        // client is left retrying a doomed generation forever.
        let text = r#"<tool_call>{"name": "write_file", "arguments": {"path": "x.js", "content": "const re = /\d+/;"}}</tool_call>"#;
        let (calls, _) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("invalid \\d escape should be repaired, not dropped");
        assert_eq!(calls[0].function.name, "write_file");
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["content"], r"const re = /\d+/;");
    }

    #[test]
    fn default_repair_does_not_corrupt_valid_escapes() {
        let text = r#"<tool_call>{"name": "write_file", "arguments": {"content": "line1\nline2\t\"quoted\"\\backslash"}}</tool_call>"#;
        let (calls, _) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("well-formed escapes must parse without repair");
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["content"], "line1\nline2\t\"quoted\"\\backslash");
    }

    #[test]
    fn default_one_valid_one_malformed_keeps_the_valid_one() {
        let text = concat!(
            "<tool_call>{bad}</tool_call>",
            r#"<tool_call>{"name": "ok", "arguments": {}}</tool_call>"#,
        );
        let (calls, _) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("the valid call survives");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "ok");
    }

    #[test]
    fn default_no_call_returns_text_unchanged() {
        let text = "Just a normal answer with no tools.";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        assert!(calls.is_none());
        assert_eq!(remaining, text);
    }

    #[test]
    fn context_window_centers_on_offset_with_markers() {
        let s = "0123456789abcdefghij";
        assert_eq!(context_window(s, 10, 3), "…789abc…");
    }

    #[test]
    fn context_window_no_markers_when_offset_covers_whole_string() {
        let s = "short";
        assert_eq!(context_window(s, 2, 10), "short");
    }

    #[test]
    fn line_col_to_byte_offset_finds_second_line() {
        let s = "abc\ndef";
        // serde_json errors are 1-based; column 2 on line 2 is the 'e'.
        assert_eq!(line_col_to_byte_offset(s, 2, 2), 5);
    }

    #[test]
    fn default_malformed_json_log_context_centers_on_error_location() {
        // A long valid-looking prefix followed by a broken tail: the old
        // 200-char-prefix truncation would have shown only the harmless
        // start. Confirms line_col_to_byte_offset/context_window land on the
        // actual failure instead.
        let padding = "x".repeat(300);
        let raw = format!(r#"{{"name": "{padding}", "arguments": {{}} BROKEN"#);
        let err = serde_json::from_str::<serde_json::Value>(&raw).expect_err("must fail to parse");
        let offset = line_col_to_byte_offset(&raw, err.line(), err.column());
        let window = context_window(&raw, offset, 20);
        assert!(
            window.contains("BROKEN"),
            "expected the error-centered window to contain the broken tail, got: {window}"
        );
    }

    // ---- parse_tool_calls: Default fenced-json fallback (qwen2.5-coder) ----

    #[test]
    fn default_fenced_json_call_is_parsed() {
        // Reproduces the qwen2.5-coder-14b-int4 / Hermes Agent bug: the model
        // ignores the <tool_call> delimiter instruction and wraps the same
        // shape in a markdown fence instead.
        let text = "```json\n{\"name\": \"search_files\", \"arguments\": {\"pattern\": \"*\", \"path\": \"/home/user\"}}\n```";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("fenced call should be recognised");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "search_files");
        assert_eq!(
            calls[0].function.arguments,
            r#"{"pattern":"*","path":"/home/user"}"#
        );
        assert!(
            remaining.is_empty(),
            "fence should be stripped: {remaining:?}"
        );
    }

    #[test]
    fn default_fenced_json_nested_arguments_not_truncated() {
        // Guards the balanced-brace scan: a naive non-greedy regex over the
        // JSON body would stop at the FIRST '}' (closing the inner object),
        // producing invalid/truncated JSON.
        let text = r#"```json
{"name": "search_files", "arguments": {"filter": {"path": "/home", "depth": 2}}}
```"#;
        let (calls, _) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("nested-argument call should still parse");
        assert_eq!(
            calls[0].function.arguments,
            r#"{"filter":{"path":"/home","depth":2}}"#
        );
    }

    #[test]
    fn default_bare_json_call_no_fence_is_parsed() {
        let text = r#"{"name": "ping", "arguments": {}}"#;
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("bare call should be recognised");
        assert_eq!(calls[0].function.name, "ping");
        assert!(remaining.is_empty());
    }

    #[test]
    fn default_fenced_json_parameters_key_is_honored() {
        let text = "```json\n{\"name\": \"lookup\", \"parameters\": {\"q\": \"rust\"}}\n```";
        let (calls, _) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("parameters key should be accepted like arguments");
        assert_eq!(calls[0].function.arguments, r#"{"q":"rust"}"#);
    }

    #[test]
    fn default_fenced_non_call_json_is_left_as_content() {
        // A fenced block that IS valid JSON but isn't shaped like a call
        // (no "name") must not be misread as one.
        let text = "```json\n{\"city\": \"Paris\", \"temp_c\": 18}\n```";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        assert!(calls.is_none());
        assert_eq!(remaining, text.trim());
    }

    #[test]
    fn default_fenced_code_block_is_left_as_content() {
        // An ordinary (non-JSON) fenced code example must not be consumed.
        let text = "```python\ndef f(x):\n    return x + 1\n```";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        assert!(calls.is_none());
        assert_eq!(remaining, text.trim());
    }

    #[test]
    fn default_incidental_json_in_prose_is_not_a_call() {
        // JSON mentioned mid-sentence, not fenced and not the whole response
        // — must not trigger the bare-object fallback.
        let text = r#"Sure, something like {"name": "x", "arguments": {}} would work."#;
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        assert!(calls.is_none());
        assert_eq!(remaining, text);
    }

    // ---- parse_tool_calls: Default pythonic-call fallback (2026-07-22 live incident) ----

    #[test]
    fn default_fenced_pythonic_call_is_parsed() {
        // Reproduces the real Hermes/qwen3-vl-8b-int8-ov incident: a bash
        // fence wrapping a keyword-call expression instead of any JSON shape.
        let text = "```bash\nwrite_file(path=\"/home/user/test.html\", content=\"<html>\\n<body>ok</body>\\n</html>\")\n```";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("pythonic call should be recognised");
        assert_eq!(calls[0].function.name, "write_file");
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["path"], "/home/user/test.html");
        assert_eq!(args["content"], "<html>\n<body>ok</body>\n</html>");
        assert!(
            remaining.is_empty(),
            "fence should be stripped: {remaining:?}"
        );
    }

    #[test]
    fn default_bare_pythonic_call_no_fence_is_parsed() {
        let text = r#"read_file(path="test.html")"#;
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("bare pythonic call should be recognised");
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].function.arguments, r#"{"path":"test.html"}"#);
        assert!(remaining.is_empty());
    }

    #[test]
    fn default_pythonic_call_escaped_quote_in_value_does_not_terminate_early() {
        let text = r#"write_file(path="x.html", content="<div class=\"a\">hi</div>")"#;
        let (calls, _) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("escaped quote inside value must not truncate the string");
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["content"], r#"<div class="a">hi</div>"#);
    }

    #[test]
    fn default_pythonic_call_bare_value_is_parsed_as_json_literal() {
        let text = r"write_todos(merge=true, count=3)";
        let (calls, _) = parse_tool_calls(text, ModelFamily::Default);
        let calls = calls.expect("bare true/number values should parse");
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["merge"], true);
        assert_eq!(args["count"], 3);
    }

    #[test]
    fn default_fenced_pythonic_call_with_leading_narration_is_parsed() {
        // Reproduces the OTHER 2026-07-22 incident (the project's internal engineering log,
        // "Real-Hermes tool-call flakiness"): qwen3-vl-8b-int8-ov narrated a fake
        // ```bash\nread_file(path="./test.html")\n``` block instead of a
        // structured <tool_call>, prefixed by conversational narration —
        // unlike the bare mid-prose case above, `fenced_block_re` isn't
        // anchored to the whole text, so a fence anywhere in the response
        // (with prose before/after it) is still found and its body parsed.
        // Verifies the pythonic fallback (built later that session for the
        // sibling write_file incident) already catches this exact shape,
        // independent of any temperature/sampling change.
        let text = "Let me check that file for you:\n```bash\nread_file(path=\"./test.html\")\n```\nOne moment.";
        let (calls, _remaining) = parse_tool_calls(text, ModelFamily::Default);
        let calls =
            calls.expect("fenced pythonic call must be found despite surrounding narration");
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].function.arguments, r#"{"path":"./test.html"}"#);
    }

    #[test]
    fn default_pythonic_call_embedded_in_prose_is_rejected() {
        // A call-shaped fragment mid-sentence must not be mistaken for a
        // real call — the "name" would contain spaces/punctuation from the
        // surrounding prose and fail the identifier check.
        let text = r#"I will call search(query="x") once I have more info."#;
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Default);
        assert!(calls.is_none());
        assert_eq!(remaining, text);
    }

    // ---- parse_tool_calls: Mistral (name{json}) ----

    #[test]
    fn mistral_single_call() {
        let text = r#"get_weather{"city": "Paris"}"#;
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Mistral);
        let calls = calls.expect("one call expected");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
        assert!(remaining.is_empty());
    }

    #[test]
    fn mistral_non_matching_returns_text() {
        let text = "This is just prose, not a call.";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Mistral);
        assert!(calls.is_none());
        assert_eq!(remaining, text);
    }

    #[test]
    fn mistral_malformed_args_returns_text() {
        let text = "do_thing{not json}";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Mistral);
        assert!(calls.is_none());
        assert_eq!(remaining, text);
    }

    // ---- parse_tool_calls: Mistral name{json} for declared tools (U1a, 0.9.2) ----

    /// The nine tools of the Wigilia demo run (mistral-small-3.2-24b-int4-ov, 2026-11-27).
    fn wigilia_tools() -> Vec<serde_json::Value> {
        [
            "hang_on_tree",
            "replenish_robot_baby_energy",
            "serve_on_table",
            "take_from_table",
            "take_from_tree",
            "extinguish",
            "talk_to_visitor",
            "ask_human",
            "finish",
        ]
        .iter()
        .map(|n| serde_json::json!({"type": "function", "function": {"name": n}}))
        .collect()
    }

    fn mistral(text: &str) -> (Option<Vec<ToolCall>>, String) {
        parse_tool_calls_with_tools(text, ModelFamily::Mistral, Some(&wigilia_tools()), 0)
    }

    #[test]
    fn mistral_wigilia_turn14_prose_then_call() {
        // Real reply content of turn 14 (served as plain content by 0.9.1).
        let text = "To keep the robot baby alive, I need to replenish its energy. I will give it an AA \
                    battery.replenish_robot_baby_energy{\"reason\": \"Keep the robot baby alive.\", \"item_id\": \"i11\"}";
        let (calls, remaining) = mistral(text);
        let calls = calls.expect("the declared call after the prose");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "replenish_robot_baby_energy");
        assert_eq!(
            calls[0].function.arguments,
            r#"{"reason":"Keep the robot baby alive.","item_id":"i11"}"#
        );
        assert_eq!(
            remaining,
            "To keep the robot baby alive, I need to replenish its energy. I will give it an AA battery."
        );
    }

    #[test]
    fn mistral_wigilia_turn5_bare_call() {
        // Turn 5's raw text is not in the run log (0.9.1 parsed it); reconstructed from the
        // returned call: name + arguments with the model's spaced separators.
        let text = r#"replenish_robot_baby_energy{"reason": "Energy drops below critical threshold.", "item_id": "i6"}"#;
        let (calls, remaining) = mistral(text);
        let calls = calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].function.arguments,
            r#"{"reason":"Energy drops below critical threshold.","item_id":"i6"}"#
        );
        assert!(remaining.is_empty());
    }

    #[test]
    fn mistral_several_calls_glued_or_separated() {
        let (calls, remaining) =
            mistral(r#"hang_on_tree{"item_id": "i1"}hang_on_tree{"item_id": "i2"}"#);
        let calls = calls.unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].function.arguments, r#"{"item_id":"i2"}"#);
        assert_ne!(calls[0].id, calls[1].id);
        assert!(remaining.is_empty());

        let (calls, remaining) = mistral(
            "First the star.\nhang_on_tree{\"item_id\": \"i1\"}\n\n serve_on_table{\"item_id\": \"d3\"} done",
        );
        let names: Vec<_> = calls
            .unwrap()
            .into_iter()
            .map(|c| c.function.name)
            .collect();
        assert_eq!(names, ["hang_on_tree", "serve_on_table"]);
        assert_eq!(remaining, "First the star.\n\n\n  done");
    }

    #[test]
    fn mistral_undeclared_name_stays_content() {
        let text = r#"I would call feed_baby{"item_id": "i6"} but it does not exist."#;
        let (calls, remaining) = mistral(text);
        assert!(calls.is_none());
        assert_eq!(remaining, text);
        // Without schemas the old whole-reply rule still applies to any name.
        let (calls, _) = parse_tool_calls(r#"feed_baby{"item_id": "i6"}"#, ModelFamily::Mistral);
        assert!(calls.is_some());
    }

    /// R2: the name must start on a word boundary — an undeclared name ending in a declared one
    /// stays text, and so does a declared name glued to a preceding word.
    #[test]
    fn mistral_declared_name_needs_a_word_boundary() {
        let tools: Vec<serde_json::Value> = ["finish", "search"]
            .iter()
            .map(|n| serde_json::json!({"type": "function", "function": {"name": n}}))
            .collect();
        let parse = |t: &str| parse_tool_calls_with_tools(t, ModelFamily::Mistral, Some(&tools), 0);
        for text in [
            r#"mark_finish{"x": 1}"#,
            r#"web_search{"q": "a"}"#,
            r#"research{"q": "a"}"#,
            r#"Now batteryfinish{"x": 1}"#,
        ] {
            let (calls, remaining) = parse(text);
            assert!(calls.is_none(), "{text}");
            assert_eq!(remaining, text);
        }
        for (text, rest) in [
            (r#"Done.finish{"x": 1}"#, "Done."),
            ("Done\nfinish{\"x\": 1}", "Done"),
            (r#"finish{"x": 1}"#, ""),
            (r#"(search{"q": "a"})"#, "()"),
        ] {
            let (calls, remaining) = parse(text);
            assert_eq!(calls.map(|c| c.len()), Some(1), "{text}");
            assert_eq!(remaining, rest, "{text}");
        }
    }

    /// R3: with two declared names ending at the same brace, the longest one is the call.
    /// `tree` / `energy` are rejected by the boundary already; `weather` vs `get-weather`
    /// (both on a boundary, `-` is not an identifier char) needs the longest-name rule — the
    /// first-listed `weather` would be wrong.
    #[test]
    fn mistral_longest_declared_name_wins() {
        let tools: Vec<serde_json::Value> = [
            "tree",
            "take_from_tree",
            "energy",
            "replenish_robot_baby_energy",
            "weather",
            "get-weather",
        ]
        .iter()
        .map(|n| serde_json::json!({"type": "function", "function": {"name": n}}))
        .collect();
        let name = |t: &str| {
            parse_tool_calls_with_tools(t, ModelFamily::Mistral, Some(&tools), 0)
                .0
                .unwrap()[0]
                .function
                .name
                .clone()
        };
        assert_eq!(name(r#"take_from_tree{"spot": 3}"#), "take_from_tree");
        assert_eq!(
            name(r#"ok.replenish_robot_baby_energy{"item_id": "i6"}"#),
            "replenish_robot_baby_energy"
        );
        assert_eq!(name(r#"get-weather{"city": "Hanoi"}"#), "get-weather");
        assert_eq!(name(r#"weather{"city": "Hanoi"}"#), "weather");
    }

    #[test]
    fn mistral_braces_and_names_inside_strings_do_not_split_calls() {
        let text = r#"talk_to_visitor{"text": "Use finish{\"x\": 1} } later"}finish{}"#;
        let (calls, remaining) = mistral(text);
        let calls = calls.unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "talk_to_visitor");
        assert_eq!(
            calls[0].function.arguments,
            r#"{"text":"Use finish{\"x\": 1} } later"}"#
        );
        assert_eq!(calls[1].function.name, "finish");
        assert_eq!(calls[1].function.arguments, "{}");
        assert!(remaining.is_empty());
    }

    #[test]
    fn mistral_declared_name_with_broken_json_stays_content() {
        let text = r#"finish{"reason": } and more"#;
        let (calls, remaining) = mistral(text);
        assert!(calls.is_none());
        assert_eq!(remaining, text);
        let (calls, _) = mistral(r#"finish{"reason": "x""#);
        assert!(calls.is_none(), "unclosed object");
    }

    // ---- r092-sp U1b: Mistral tekken v11+ markers kept ([TOOL_CALLS]name[ARGS]{json}) ----

    #[test]
    fn mistral_markers_wigilia_turn14_shape() {
        // Turn 14 with keep-specials decode: prose, then the native call.
        let text = "To keep the robot baby alive, I will give it an AA battery.\
                    [TOOL_CALLS]replenish_robot_baby_energy[ARGS]{\"reason\": \"low\", \"item_id\": \"i11\"}";
        // No declared tools needed: the marker itself makes it a call.
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Mistral);
        let calls = calls.expect("one call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "replenish_robot_baby_energy");
        assert_eq!(
            calls[0].function.arguments,
            r#"{"reason":"low","item_id":"i11"}"#
        );
        assert_eq!(
            remaining,
            "To keep the robot baby alive, I will give it an AA battery."
        );
    }

    #[test]
    fn mistral_markers_several_calls_ids_and_unnamed_args_slot() {
        // One marker per call, a native call id on the second.
        let text = "[TOOL_CALLS]feed[ARGS]{\"x\": 1}[TOOL_CALLS]play[CALL_ID]abc123def[ARGS]{}";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Mistral);
        let calls = calls.unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "feed");
        assert_eq!(calls[1].function.name, "play");
        assert_eq!(calls[1].id, "abc123def");
        assert!(remaining.is_empty());
        // Several calls after one marker.
        let (calls, _) = parse_tool_calls(
            "[TOOL_CALLS]feed[ARGS]{\"x\": 1}play[ARGS]{\"y\": 2}",
            ModelFamily::Mistral,
        );
        assert_eq!(calls.unwrap().len(), 2);
        // `[ARGS]` unnamed in the tokenizer (`<SPECIAL_32>`, stripped): `[TOOL_CALLS]name{json}`.
        let (calls, remaining) =
            parse_tool_calls("Sure.[TOOL_CALLS]feed{\"x\": 1}", ModelFamily::Mistral);
        assert_eq!(calls.unwrap()[0].function.arguments, r#"{"x":1}"#);
        assert_eq!(remaining, "Sure.");
    }

    /// r092-sp R11: `[CALL_ID]id{json}` without `[ARGS]` keeps the name and the id apart; a
    /// truncated or malformed later call keeps the calls parsed before it.
    #[test]
    fn mistral_markers_call_id_without_args_and_truncated_later_call() {
        let (calls, _) = parse_tool_calls(
            "[TOOL_CALLS]feed[CALL_ID]abc123def{\"x\": 1}",
            ModelFamily::Mistral,
        );
        let calls = calls.unwrap();
        assert_eq!(calls[0].function.name, "feed");
        assert_eq!(calls[0].id, "abc123def");
        assert_eq!(calls[0].function.arguments, r#"{"x":1}"#);
        for tail in [
            "[TOOL_CALLS]play[ARGS]{\"y\": ",
            "[TOOL_CALLS]play[ARGS]{\"y\": }",
        ] {
            let text = format!("[TOOL_CALLS]feed[ARGS]{{\"x\": 1}}{tail}");
            let (calls, remaining) = parse_tool_calls(&text, ModelFamily::Mistral);
            let calls = calls.unwrap_or_default();
            assert_eq!(calls.len(), 1, "{text}");
            assert_eq!(calls[0].function.name, "feed");
            assert!(!remaining.contains("[TOOL_CALLS]") && !remaining.contains("[ARGS]"));
        }
    }

    #[test]
    fn mistral_markers_malformed_fall_back_without_marker_text() {
        // Broken JSON after the marker: no call, and no marker text in the content.
        let (calls, remaining) =
            parse_tool_calls("Hi [TOOL_CALLS]feed[ARGS]{\"x\": }", ModelFamily::Mistral);
        assert!(calls.is_none());
        assert!(!remaining.contains("[TOOL_CALLS]") && !remaining.contains("[ARGS]"));
        // The v3 array form still wins when it is what follows the marker.
        let (calls, _) = parse_tool_calls(
            r#"[TOOL_CALLS] [{"name": "f", "arguments": {}, "id": "123456789"}]"#,
            ModelFamily::Mistral,
        );
        assert_eq!(calls.unwrap()[0].id, "123456789");
        // Markers not kept (keep-specials off): tc1's bare `name{json}` fallback is unchanged.
        let (calls, _) = parse_tool_calls(r#"feed{"x": 1}"#, ModelFamily::Mistral);
        assert_eq!(calls.unwrap()[0].function.name, "feed");
    }

    // ---- parse_tool_calls: Mistral v3 ([TOOL_CALLS]) ----

    #[test]
    fn mistral_v3_single_call_with_id() {
        let text = r#"[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Paris"}, "id": "abc123xyz"}]"#;
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Mistral);
        let calls = calls.expect("one call expected");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        // arguments serialised to compact JSON string
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
        assert_eq!(calls[0].id, "abc123xyz");
        assert!(remaining.is_empty());
    }

    #[test]
    fn mistral_v3_multiple_calls() {
        let text = concat!(
            r#"[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Paris"}, "id": "id000001a"}, "#,
            r#"{"name": "get_time", "arguments": {"tz": "UTC"}, "id": "id000002b"}]"#,
        );
        let (calls, _) = parse_tool_calls(text, ModelFamily::Mistral);
        let calls = calls.expect("two calls expected");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_time");
        assert_eq!(calls[0].id, "id000001a");
        assert_eq!(calls[1].id, "id000002b");
    }

    #[test]
    fn mistral_v3_missing_id_gets_generated() {
        let text = r#"[TOOL_CALLS] [{"name": "ping", "arguments": {}}]"#;
        let (calls, _) = parse_tool_calls(text, ModelFamily::Mistral);
        let calls = calls.expect("one call expected");
        assert!(
            calls[0].id.starts_with("call_"),
            "generated id: {}",
            calls[0].id
        );
    }

    #[test]
    fn mistral_v3_takes_priority_over_v1() {
        // If both patterns appear somehow, v3 wins (checked first).
        let text = r#"[TOOL_CALLS] [{"name": "real_fn", "arguments": {}, "id": "123456789"}] fake_fn{"x":1}"#;
        let (calls, _) = parse_tool_calls(text, ModelFamily::Mistral);
        let calls = calls.expect("v3 parse expected");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "real_fn");
    }

    // ---- ModelFamily::detect: QwenCoder ----

    #[test]
    fn detect_qwen_coder_from_function_tag() {
        assert_eq!(
            ModelFamily::detect("... <function=example_fn> ... <tool_call> ..."),
            ModelFamily::QwenCoder
        );
    }

    #[test]
    fn detect_mistral_beats_qwen_coder() {
        // [SYSTEM_PROMPT] is checked first; should never appear in QwenCoder
        // templates, but if it did, Mistral wins.
        assert_eq!(
            ModelFamily::detect("[SYSTEM_PROMPT] <function=x>"),
            ModelFamily::Mistral
        );
    }

    // ---- parse_tool_calls: QwenCoder XML ----

    #[test]
    fn qwen_coder_single_call_string_param() {
        let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::QwenCoder);
        let calls = calls.expect("one call expected");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
        assert!(calls[0].id.starts_with("call_"));
        assert!(remaining.is_empty());
    }

    #[test]
    fn qwen_coder_multiple_calls() {
        let text = concat!(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=get_current_time>\n<parameter=timezone>\nEurope/Paris\n</parameter>\n</function>\n</tool_call>",
        );
        let (calls, _) = parse_tool_calls(text, ModelFamily::QwenCoder);
        let calls = calls.expect("two calls expected");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_current_time");
        // IDs must be distinct
        assert_ne!(calls[0].id, calls[1].id);
    }

    #[test]
    fn qwen_coder_no_call_returns_text() {
        let text = "Just a normal answer.";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::QwenCoder);
        assert!(calls.is_none());
        assert_eq!(remaining, text);
    }

    #[test]
    fn qwen_coder_prose_before_call_stripped() {
        let text = "Let me check.\n<tool_call>\n<function=lookup>\n<parameter=q>\nrust\n</parameter>\n</function>\n</tool_call>";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::QwenCoder);
        assert!(calls.is_some());
        assert_eq!(remaining, "Let me check.");
    }

    // ---- QwenCoder XML: schema-typed parameter values (QXL, 0.9.1) ----

    /// One `<tool_call>` block in the shape Qwen3.5/3.6/Coder emit.
    fn qxl_call(name: &str, params: &[(&str, &str)]) -> String {
        let mut s = format!("<tool_call>\n<function={name}>\n");
        for (k, v) in params {
            for part in ["<parameter=", k, ">\n", v, "\n</parameter>\n"] {
                s.push_str(part);
            }
        }
        s.push_str("</function>\n</tool_call>");
        s
    }

    /// The live test's schema (2026-11-20, a B70 box): `get_forecast` with a
    /// string, a boolean, an integer and a `string|null` parameter, plus a
    /// `configure` tool with object/array/anyOf parameters.
    fn qxl_tools() -> Vec<serde_json::Value> {
        vec![
            serde_json::json!({"type": "function", "function": {
                "name": "get_forecast",
                "parameters": {"type": "object", "properties": {
                    "city": {"type": "string"},
                    "metric": {"type": "boolean"},
                    "days": {"type": "integer"},
                    "note": {"type": ["string", "null"]}
                }}
            }}),
            serde_json::json!({"type": "function", "function": {
                "name": "configure",
                "parameters": {"type": "object", "properties": {
                    "opts": {"type": "object"},
                    "items": {"type": "array"},
                    "label": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "count": {"type": ["string", "integer"]},
                    "free": {"description": "no type declared"},
                    "ratio": {"type": "number"},
                    "tag": {"type": "string", "nullable": true},
                    "mode": {"enum": ["a", "b"]},
                    "mixed": {"enum": ["a", 1]}
                }}
            }}),
        ]
    }

    /// Parse `text` as `QwenCoder` with `tools`, returning each call's
    /// arguments as a JSON value.
    fn qxl_args(text: &str, tools: Option<&[serde_json::Value]>) -> Vec<serde_json::Value> {
        let (calls, _) = parse_tool_calls_with_tools(text, ModelFamily::QwenCoder, tools, 0);
        calls
            .expect("tool call expected")
            .iter()
            .map(|c| serde_json::from_str(&c.function.arguments).expect("arguments are JSON"))
            .collect()
    }

    #[test]
    fn qwen_xml_live_case_typed_from_schema() {
        let tools = qxl_tools();
        let text = qxl_call(
            "get_forecast",
            &[
                ("city", "Hanoi"),
                ("metric", "True"),
                ("days", "3"),
                ("note", "None"),
            ],
        );
        let (calls, _) =
            parse_tool_calls_with_tools(&text, ModelFamily::QwenCoder, Some(&tools), 0);
        let calls = calls.expect("one call");
        // Exact bytes the client receives (serde_json has preserve_order).
        assert_eq!(
            calls[0].function.arguments,
            r#"{"city":"Hanoi","metric":true,"days":3,"note":null}"#
        );
    }

    #[test]
    fn qwen_xml_boolean_false_and_json_spellings() {
        let tools = qxl_tools();
        for (raw, want) in [("False", false), ("false", false), ("true", true)] {
            let args = qxl_args(&qxl_call("get_forecast", &[("metric", raw)]), Some(&tools));
            assert_eq!(args[0]["metric"], serde_json::Value::Bool(want), "{raw}");
        }
        let args = qxl_args(&qxl_call("get_forecast", &[("note", "null")]), Some(&tools));
        assert_eq!(args[0]["note"], serde_json::Value::Null);
    }

    #[test]
    fn qwen_xml_string_param_never_converted() {
        let tools = qxl_tools();
        for raw in [
            "None",
            "123",
            "true",
            "False",
            "null",
            "[1, 2]",
            "\"unterminated",
            "\"a\" and \"b\"",
        ] {
            let args = qxl_args(&qxl_call("get_forecast", &[("city", raw)]), Some(&tools));
            assert_eq!(args[0]["city"], serde_json::json!(raw), "{raw}");
        }
        // R3: one whole JSON string literal is decoded, as before 0.9.1.
        // `|` stands for a backslash: `"a\"b` + `\u` + `00e9"` (a JSON escape).
        let escaped = r#""a|"b|u00e9""#.replace('|', "\\");
        for (raw, want) in [("\"Hanoi\"", "Hanoi"), (escaped.as_str(), "a\"bé")] {
            let args = qxl_args(&qxl_call("get_forecast", &[("city", raw)]), Some(&tools));
            assert_eq!(args[0]["city"], serde_json::json!(want), "{raw}");
        }
        // `string|null`: a non-null value stays a string, even numeric-looking.
        let args = qxl_args(&qxl_call("get_forecast", &[("note", "123")]), Some(&tools));
        assert_eq!(args[0]["note"], serde_json::json!("123"));
    }

    #[test]
    fn qwen_xml_no_schema_maps_bare_python_literals() {
        let text = qxl_call(
            "anything",
            &[
                ("a", "True"),
                ("b", "False"),
                ("c", "None"),
                ("d", "7"),
                ("e", "word"),
            ],
        );
        let want = serde_json::json!({"a": true, "b": false, "c": null, "d": 7, "e": "word"});
        // No tools at all, and the legacy entry point (also no tools).
        assert_eq!(qxl_args(&text, None)[0], want);
        let (calls, _) = parse_tool_calls(&text, ModelFamily::QwenCoder);
        let legacy: serde_json::Value =
            serde_json::from_str(&calls.expect("call").remove(0).function.arguments).expect("JSON");
        assert_eq!(legacy, want);
        // A parameter with no `type` in an otherwise-declared function.
        let tools = qxl_tools();
        let args = qxl_args(&qxl_call("configure", &[("free", "None")]), Some(&tools));
        assert_eq!(args[0]["free"], serde_json::Value::Null);
        // A parameter the function does not declare.
        let args = qxl_args(
            &qxl_call("get_forecast", &[("extra", "True")]),
            Some(&tools),
        );
        assert_eq!(args[0]["extra"], serde_json::Value::Bool(true));
    }

    #[test]
    fn qwen_xml_unknown_function_uses_no_schema_path() {
        let tools = qxl_tools();
        let args = qxl_args(
            &qxl_call("not_declared", &[("city", "None"), ("n", "123")]),
            Some(&tools),
        );
        assert_eq!(args[0], serde_json::json!({"city": null, "n": 123}));
    }

    #[test]
    fn qwen_xml_python_literal_containers() {
        let tools = qxl_tools();
        let text = qxl_call(
            "configure",
            &[
                ("opts", "{'a': True, 'b': None, 'c': 'it\\'s'}"),
                ("items", "[1, None, 'x']"),
            ],
        );
        let args = qxl_args(&text, Some(&tools));
        assert_eq!(
            args[0]["opts"],
            serde_json::json!({"a": true, "b": null, "c": "it's"})
        );
        assert_eq!(args[0]["items"], serde_json::json!([1, null, "x"]));
        // JSON containers still parse as before; an unparseable one stays raw.
        let args = qxl_args(
            &qxl_call(
                "configure",
                &[("opts", "{\"k\": [true]}"), ("items", "[oops")],
            ),
            Some(&tools),
        );
        assert_eq!(args[0]["opts"], serde_json::json!({"k": [true]}));
        assert_eq!(args[0]["items"], serde_json::json!("[oops"));
    }

    #[test]
    fn qwen_xml_union_types() {
        let tools = qxl_tools();
        // anyOf string|null, as Pydantic writes Optional[str].
        let args = qxl_args(&qxl_call("configure", &[("label", "None")]), Some(&tools));
        assert_eq!(args[0]["label"], serde_json::Value::Null);
        let args = qxl_args(&qxl_call("configure", &[("label", "42")]), Some(&tools));
        assert_eq!(args[0]["label"], serde_json::json!("42"));
        // string|integer: an integer is taken, anything else stays a string.
        let args = qxl_args(&qxl_call("configure", &[("count", "5")]), Some(&tools));
        assert_eq!(args[0]["count"], serde_json::json!(5));
        let args = qxl_args(&qxl_call("configure", &[("count", "5.5")]), Some(&tools));
        assert_eq!(args[0]["count"], serde_json::json!("5.5"));
        let args = qxl_args(&qxl_call("configure", &[("count", "True")]), Some(&tools));
        assert_eq!(args[0]["count"], serde_json::json!("True"));
        // integer only: an unparseable value falls back to the raw string, as before.
        let args = qxl_args(
            &qxl_call("get_forecast", &[("days", "True"), ("metric", "1")]),
            Some(&tools),
        );
        assert_eq!(args[0]["days"], serde_json::json!("True"));
        // boolean only, unmatched: no-schema path (JSON parse), as before.
        assert_eq!(args[0]["metric"], serde_json::json!(1));
    }

    /// R1: the null rule — `None`/`null` is `null` unless the parameter is a
    /// non-nullable string; `OpenAPI` `nullable: true` counts as `null`.
    #[test]
    fn qwen_xml_none_null_rule() {
        let tools = qxl_tools();
        for (func, key) in [
            ("get_forecast", "days"),
            ("configure", "ratio"),
            ("configure", "opts"),
            ("configure", "items"),
            ("get_forecast", "metric"),
            ("configure", "tag"),
        ] {
            for raw in ["None", "null"] {
                let args = qxl_args(&qxl_call(func, &[(key, raw)]), Some(&tools));
                assert_eq!(args[0][key], serde_json::Value::Null, "{key}={raw}");
            }
        }
        let args = qxl_args(&qxl_call("get_forecast", &[("city", "None")]), Some(&tools));
        assert_eq!(args[0]["city"], serde_json::json!("None"));
        let args = qxl_args(&qxl_call("configure", &[("tag", "x")]), Some(&tools));
        assert_eq!(args[0]["tag"], serde_json::json!("x"));
    }

    /// R2: a Python-ish container whose strings carry an escape the
    /// pythonish rewrite cannot keep (`\b`, a `\u` + hex escape) stays the raw
    /// text. In the literals below `|` stands for a backslash.
    #[test]
    fn qwen_xml_container_unsafe_escapes_stay_raw() {
        let tools = qxl_tools();
        for raw in [
            r#"{"re": "|bword|b", "ok": None}"#,
            r"{'name': 'caf|u00e9', 'ok': True}",
            r"['a|x41', None]",
        ] {
            let raw = raw.replace('|', "\\");
            assert!(
                !raw.contains('é'),
                "the escape must reach the parser undecoded"
            );
            let key = if raw.starts_with('[') {
                "items"
            } else {
                "opts"
            };
            let args = qxl_args(&qxl_call("configure", &[(key, &raw)]), Some(&tools));
            assert_eq!(args[0][key], serde_json::json!(raw), "{raw}");
        }
        // Plain JSON with those escapes still parses (no pythonish step).
        let json_raw = r#"{"re": "|bw", "n": "caf|u00e9"}"#.replace('|', "\\");
        let args = qxl_args(&qxl_call("configure", &[("opts", &json_raw)]), Some(&tools));
        assert_eq!(
            args[0]["opts"],
            serde_json::json!({"re": "\u{8}w", "n": "café"})
        );
    }

    // ---- W4 + QXL N1/N2 (0.9.2) ----

    fn w4_tools() -> Vec<serde_json::Value> {
        vec![serde_json::json!({"type": "function", "function": {
            "name": "generate_image",
            "description": "",
            "parameters": {"type": "object", "properties": {
                "prompt": {"type": "string"},
                "size": {"type": "string"}
            }, "required": ["prompt"]}
        }})]
    }

    /// W4 (a): `qwen3.5-4b-int8-ov`, thinking off, 40 tools (Open `WebUI`) wrote the declared
    /// parameter as `<prompt>…</prompt>` (raw text recorded only up to "A small red lighthouse
    /// ..."; the rest of this fixture is reconstructed).
    #[test]
    fn qwen_xml_declared_parameter_as_name_tag() {
        let text = "<tool_call>\n<function=generate_image>\n<prompt>A small red lighthouse on a \
                    rocky shore at sunset</prompt>\n</function>\n</tool_call>";
        let (calls, remaining) =
            parse_tool_calls_with_tools(text, ModelFamily::QwenCoder, Some(&w4_tools()), 0);
        let calls = calls.expect("the <prompt> tag is the declared parameter");
        assert_eq!(
            calls[0].function.arguments,
            r#"{"prompt":"A small red lighthouse on a rocky shore at sunset"}"#
        );
        assert!(remaining.is_empty());
        // Mixed forms; `<parameter=…>` wins for the same name; undeclared tags are ignored.
        let text = "<tool_call>\n<function=generate_image>\n<parameter=prompt>\nfrom param\n\
                    </parameter>\n<prompt>ignored</prompt>\n<size>512x512</size>\n<style>x</style>\n\
                    </function>\n</tool_call>";
        let args = qxl_args(text, Some(&w4_tools()));
        assert_eq!(
            args[0],
            serde_json::json!({"prompt": "from param", "size": "512x512"})
        );
        // A `<NAME>` tag inside a `<parameter=…>` value is that value's text, not a parameter.
        let text = "<tool_call>\n<function=generate_image>\n<parameter=prompt>\nsay <size>big</size>\n\
                    </parameter>\n</function>\n</tool_call>";
        let args = qxl_args(text, Some(&w4_tools()));
        assert_eq!(
            args[0],
            serde_json::json!({"prompt": "say <size>big</size>"})
        );
    }

    /// W4 (b): a call that misses a required parameter is not a call; the raw text is returned.
    #[test]
    fn qwen_xml_missing_required_parameter_is_no_call() {
        let text = "<tool_call>\n<function=generate_image>\n<size>1x1</size>\n\
                    </function>\n</tool_call>";
        let (calls, remaining) =
            parse_tool_calls_with_tools(text, ModelFamily::QwenCoder, Some(&w4_tools()), 0);
        assert!(calls.is_none(), "never a silent {{}}");
        assert_eq!(remaining, text);
        // One incomplete call among complete ones: the whole reply is text.
        let good = qxl_call("generate_image", &[("prompt", "ok")]);
        let bad = qxl_call("generate_image", &[("size", "1x1")]);
        let both = format!("{good}\n{bad}");
        let (calls, remaining) =
            parse_tool_calls_with_tools(&both, ModelFamily::QwenCoder, Some(&w4_tools()), 0);
        assert!(calls.is_none());
        assert_eq!(remaining, both);
        // No schema → no required check (pre-0.9.2 behaviour).
        let (calls, _) = parse_tool_calls(&bad, ModelFamily::QwenCoder);
        assert!(calls.is_some());
    }

    /// R4: only top-level declared tags count; one nested in another parameter's value is
    /// that value's text.
    #[test]
    fn qwen_xml_nested_declared_tag_is_not_a_parameter() {
        let tools = vec![serde_json::json!({"type": "function", "function": {
            "name": "write_page",
            "parameters": {"type": "object", "properties": {
                "content": {"type": "string"}, "title": {"type": "string"}
            }, "required": ["content"]}
        }})];
        let text = "<tool_call>\n<function=write_page>\n<content><h1>x</h1><title>T</title></content>\n\
                    </function>\n</tool_call>";
        let args = qxl_args(text, Some(&tools));
        assert_eq!(
            args[0],
            serde_json::json!({"content": "<h1>x</h1><title>T</title>"})
        );
        // Siblings at the top level are both read.
        let text = "<tool_call>\n<function=write_page>\n<title>T</title>\n<content>c</content>\n\
                    </function>\n</tool_call>";
        let args = qxl_args(text, Some(&tools));
        assert_eq!(args[0], serde_json::json!({"title": "T", "content": "c"}));
    }

    /// R5: the R19 evidence never shows `</prompt>` (reconstructed fixture: the recorded raw
    /// text stops at "A small red lighthouse ..."). An unclosed declared tag takes the rest up
    /// to `</function>`, only when no other declared tag follows.
    #[test]
    fn qwen_xml_unclosed_declared_tag_runs_to_function_end() {
        let text = "<tool_call>\n<function=generate_image>\n<prompt>A small red lighthouse ...\n\
                    </function>\n</tool_call>";
        let args = qxl_args(text, Some(&w4_tools()));
        assert_eq!(
            args[0],
            serde_json::json!({"prompt": "A small red lighthouse ..."})
        );
        // Without `</function>` it runs to the end of the block.
        let text = "<tool_call>\n<function=generate_image>\n<prompt>lighthouse\n</tool_call>";
        let args = qxl_args(text, Some(&w4_tools()));
        assert_eq!(args[0], serde_json::json!({"prompt": "lighthouse"}));
        // Another declared tag after it: the unclosed one is not guessed → required missing.
        let text = "<tool_call>\n<function=generate_image>\n<prompt>lighthouse\n<size>1x1</size>\n\
                    </function>\n</tool_call>";
        let (calls, _) =
            parse_tool_calls_with_tools(text, ModelFamily::QwenCoder, Some(&w4_tools()), 0);
        assert!(calls.is_none());
    }

    /// QXL N1: JSON's `\/` inside a Python-ish container decodes to `/` instead of keeping the
    /// whole value raw. `|` stands for a backslash.
    #[test]
    fn qwen_xml_container_escaped_slash_decodes() {
        let tools = qxl_tools();
        let raw = r"{'url': 'https:|/|/x.org|/a', 'ok': True}".replace('|', "\\");
        let args = qxl_args(&qxl_call("configure", &[("opts", &raw)]), Some(&tools));
        assert_eq!(
            args[0]["opts"],
            serde_json::json!({"url": "https://x.org/a", "ok": true})
        );
    }

    /// QXL N2: `"nullable": true` on an `anyOf` member adds `null` like the top-level flag.
    #[test]
    fn qwen_xml_nullable_inside_any_of_member() {
        let tools = vec![serde_json::json!({"type": "function", "function": {
            "name": "f",
            "parameters": {"type": "object", "properties": {
                "s": {"anyOf": [{"type": "string", "nullable": true}, {"type": "integer"}]},
                "t": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
            }}
        }})];
        let args = qxl_args(
            &qxl_call("f", &[("s", "None"), ("t", "None")]),
            Some(&tools),
        );
        assert_eq!(args[0]["s"], serde_json::Value::Null);
        assert_eq!(args[0]["t"], serde_json::json!("None"));
        assert_eq!(
            declared_types(&tools[0]["function"]["parameters"]["properties"]["s"]),
            Some(vec!["string", "null", "integer"])
        );
    }

    /// R5: an all-string `enum` without `type` is a string; a mixed one is no
    /// schema.
    #[test]
    fn qwen_xml_string_enum_is_string() {
        let tools = qxl_tools();
        let args = qxl_args(
            &qxl_call("configure", &[("mode", "123"), ("mixed", "123")]),
            Some(&tools),
        );
        assert_eq!(args[0]["mode"], serde_json::json!("123"));
        assert_eq!(args[0]["mixed"], serde_json::json!(123));
    }

    /// R6: the function name is trimmed for the schema lookup and the output.
    #[test]
    fn qwen_xml_function_name_trimmed() {
        let tools = qxl_tools();
        let text = "<tool_call>\n<function= get_forecast >\n<parameter=metric>\nTrue\n</parameter>\n<parameter=city>\n123\n</parameter>\n</function>\n</tool_call>";
        let (calls, _) = parse_tool_calls_with_tools(text, ModelFamily::QwenCoder, Some(&tools), 0);
        let calls = calls.expect("call");
        assert_eq!(calls[0].function.name, "get_forecast");
        assert_eq!(
            calls[0].function.arguments,
            r#"{"metric":true,"city":"123"}"#
        );
    }

    #[test]
    fn qwen_xml_two_calls_each_typed_by_own_schema() {
        let tools = qxl_tools();
        let text = format!(
            "{}\n{}",
            qxl_call("get_forecast", &[("city", "123"), ("metric", "False")]),
            qxl_call("configure", &[("items", "[True]"), ("count", "7")]),
        );
        let args = qxl_args(&text, Some(&tools));
        assert_eq!(args.len(), 2);
        assert_eq!(args[0], serde_json::json!({"city": "123", "metric": false}));
        assert_eq!(args[1], serde_json::json!({"items": [true], "count": 7}));
    }

    #[test]
    fn qwen_xml_tools_do_not_change_other_families() {
        let tools = qxl_tools();
        let samples = [
            (
                ModelFamily::Default,
                "<tool_call>{\"name\": \"get_forecast\", \"arguments\": {\"city\": 123}}</tool_call>",
            ),
            (ModelFamily::Lfm2, "[get_forecast(city=123, metric=True)]"),
            (ModelFamily::Mistral, "get_forecast{\"city\": 123}"),
            (
                ModelFamily::GptOss,
                "to=functions.get_forecast json{\"city\": 123}",
            ),
        ];
        for (family, text) in samples {
            let plain = parse_tool_calls(text, family);
            let typed = parse_tool_calls_with_tools(text, family, Some(&tools), 0);
            assert!(plain.0.is_some(), "{family:?} sample must parse");
            let plain_args: Vec<_> = plain
                .0
                .iter()
                .flatten()
                .map(|c| (c.id.clone(), c.function.arguments.clone()))
                .collect();
            let typed_args: Vec<_> = typed
                .0
                .iter()
                .flatten()
                .map(|c| (c.id.clone(), c.function.arguments.clone()))
                .collect();
            assert_eq!(plain_args, typed_args, "{family:?}");
            assert_eq!(plain.1, typed.1, "{family:?}");
        }
    }

    // ---- templates/lfm2.jinja (the shipped override) ----

    /// The repo-shipped LFM2 template must actually parse under minijinja.
    /// Upstream's copy does not: it uses `{% generation %}`, a transformers-only
    /// tag minijinja has no statement for. This is the regression guard for
    /// edit 1 in that file's header.
    #[test]
    fn shipped_lfm2_template_parses_and_renders() {
        let template = include_str!("../templates/lfm2.jinja");
        let messages = vec![serde_json::json!({"role": "user", "content": "hi"})];
        let out = build_prompt(
            &messages,
            None,
            template,
            "<|im_end|>",
            "<|startoftext|>",
            None,
            None,
        )
        .expect("shipped LFM2 template must render");
        assert!(out.contains("<|im_start|>user"), "got: {out}");
        assert!(out.contains("hi"), "got: {out}");
    }

    /// The bug this override exists to fix: the model-shipped template renders
    /// **nothing** for an assistant turn carrying `tool_calls`, so the turn
    /// replays as an empty `<|im_start|>assistant<|im_end|>` and the model sees
    /// a tool result it never appears to have asked for. The corrected template
    /// must render the call back in the model's own protocol.
    #[test]
    fn shipped_lfm2_template_renders_an_assistant_tool_call_turn() {
        let template = include_str!("../templates/lfm2.jinja");
        let messages = vec![
            serde_json::json!({"role": "user", "content": "weather in Gdansk?"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                // OpenAI wire format: `arguments` is a JSON *string*, which
                // upstream's macro rejects outright (edit 2 in the header).
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\": \"Gdansk\"}"}
                }]
            }),
            serde_json::json!({"role": "tool", "content": "12C"}),
        ];
        let out = build_prompt(
            &messages,
            None,
            template,
            "<|im_end|>",
            "<|startoftext|>",
            None,
            None,
        )
        .expect("tool-call turn must render");
        assert!(
            out.contains("<|tool_call_start|>"),
            "the assistant turn must replay the call in LFM2's own protocol, got: {out}"
        );
        assert!(
            out.contains("get_weather("),
            "call must be rendered Pythonic, got: {out}"
        );
        assert!(
            out.contains("Gdansk"),
            "the JSON-string arguments must be parsed, got: {out}"
        );
        assert!(
            out.contains("12C"),
            "the tool result must still render, got: {out}"
        );
    }

    /// A round trip: what `parse_lfm2` extracts must be renderable back into a
    /// prompt, which is what makes multi-turn tool conversations work at all.
    #[test]
    fn lfm2_parse_then_render_round_trips() {
        let (calls, _) = parse_tool_calls("[get_weather(city='Gdansk')]", ModelFamily::Lfm2);
        let calls = calls.expect("must parse");
        let messages = vec![serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": calls[0].id,
                "type": "function",
                "function": {
                    "name": calls[0].function.name,
                    "arguments": calls[0].function.arguments,
                }
            }]
        })];
        let template = include_str!("../templates/lfm2.jinja");
        let out = build_prompt(
            &messages,
            None,
            template,
            "<|im_end|>",
            "<|startoftext|>",
            None,
            None,
        )
        .expect("round trip must render");
        assert!(out.contains("get_weather(city="), "got: {out}");
        assert!(out.contains("Gdansk"), "got: {out}");
    }

    // ---- enable_thinking on the VLM path (Option D) ----

    /// The regression that landing `extra_context` WITHOUT the request-aware
    /// `vlm_starts_thinking` guard would have caused, pinned at the layer where
    /// the damage happens.
    ///
    /// With `enable_thinking: false` the template emits a CLOSED prefill, so
    /// generation starts OUTSIDE thinking. If the caller still passes
    /// `starts_in_thinking = true`, `extract_thinking` takes the shape-(d)
    /// cut-off branch: the real answer is swallowed into reasoning and the
    /// caller is handed an empty answer instead (r092-rcA D2: no placeholder).
    #[test]
    fn thinking_misroute_swallows_the_answer_when_starts_in_thinking_is_wrong() {
        let model_output = "The answer is 4.";
        let (thinking, answer) = extract_thinking(model_output, true);
        assert_eq!(
            answer, "",
            "wrong starts_in_thinking must swallow the answer — the regression \
             this test exists to document"
        );
        assert_eq!(thinking.as_deref(), Some(model_output));
    }

    /// The same output with the CORRECT flag: answer preserved, no reasoning.
    #[test]
    fn closed_prefill_output_is_preserved_when_starts_in_thinking_is_false() {
        let (thinking, answer) = extract_thinking("The answer is 4.", false);
        assert_eq!(answer, "The answer is 4.");
        assert!(thinking.is_none());
    }

    /// The consequence that actually matters for an agent client: tool calls
    /// are parsed out of `answer`, so a misrouted `starts_in_thinking` loses
    /// every one of them. This is the concrete "3/3 clean calls become 0/3"
    /// regression.
    #[test]
    fn misrouted_thinking_loses_tool_calls_entirely() {
        let with_call =
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Gdansk\"}}</tool_call>";

        // Correct flag: the call survives and parses.
        let (_, answer_ok) = extract_thinking(with_call, false);
        let (calls_ok, _) = parse_tool_calls(&answer_ok, ModelFamily::Default);
        assert_eq!(calls_ok.expect("call must parse").len(), 1);

        // Misrouted: `answer` is empty, so there is nothing to parse.
        let (_, answer_bad) = extract_thinking(with_call, true);
        let (calls_bad, _) = parse_tool_calls(&answer_bad, ModelFamily::Default);
        assert!(
            calls_bad.is_none(),
            "documents the regression: a misrouted flag destroys tool calls"
        );
    }

    /// `template_prefills_thinking` is a static scan and always reports `true`
    /// for a Qwen-style template, because the source contains BOTH branches.
    /// That is exactly why the runtime guard has to consider the request — the
    /// template alone cannot tell you which branch was taken.
    #[test]
    fn qwen_style_template_always_scans_as_prefilling_thinking() {
        let tmpl = "{%- if enable_thinking is defined and enable_thinking is false %}\
                    {{- '<think>\\n\\n</think>\\n\\n' }}{%- else %}{{- '<think>\\n' }}{%- endif %}";
        assert!(
            template_prefills_thinking(tmpl),
            "static scan sees the open-branch tag regardless of the flag"
        );
    }

    // ---- parse_lfm2 ----

    /// The model card's own example, verbatim — including the markers, which
    /// the detokenizer normally strips, and the prose that follows the call in
    /// the same turn.
    #[test]
    fn lfm2_parses_the_model_card_example() {
        let text = "<|tool_call_start|>[get_candidate_status(candidate_id=\"12345\")]\
                    <|tool_call_end|>Checking the current status of candidate ID 12345.";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Lfm2);
        let calls = calls.expect("model-card example must parse");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_candidate_status");
        assert_eq!(calls[0].function.arguments, r#"{"candidate_id":"12345"}"#);
        assert_eq!(
            remaining,
            "Checking the current status of candidate ID 12345."
        );
    }

    /// The realistic case: markers stripped by the detokenizer, so only the
    /// bare list survives. This is what the parser actually sees in production.
    #[test]
    fn lfm2_parses_a_bare_list_without_markers() {
        let (calls, _) = parse_tool_calls("[get_weather(city='Gdansk')]", ModelFamily::Lfm2);
        let calls = calls.expect("bare list must parse");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, r#"{"city":"Gdansk"}"#);
    }

    /// Both quote styles occur: the card uses `"`, the upstream template's own
    /// `format_arg_value` emits `'`.
    #[test]
    fn lfm2_accepts_both_quote_styles() {
        let (a, _) = parse_tool_calls("[f(x=\"v\")]", ModelFamily::Lfm2);
        let (b, _) = parse_tool_calls("[f(x='v')]", ModelFamily::Lfm2);
        assert_eq!(
            a.expect("double")
                .first()
                .map(|c| c.function.arguments.clone()),
            b.expect("single")
                .first()
                .map(|c| c.function.arguments.clone())
        );
    }

    /// Several calls arrive comma-joined inside one list.
    #[test]
    fn lfm2_parses_multiple_calls_in_one_list() {
        let (calls, remaining) = parse_tool_calls("[a(x=1), b(y='two')] done", ModelFamily::Lfm2);
        let calls = calls.expect("two calls");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "a");
        assert_eq!(calls[1].function.arguments, r#"{"y":"two"}"#);
        assert_eq!(remaining, "done");
        assert_ne!(calls[0].id, calls[1].id, "ids must be distinct");
    }

    /// The case a regex cannot handle: brackets, commas and quotes *inside* a
    /// string argument must not terminate the call.
    #[test]
    fn lfm2_handles_delimiters_inside_string_arguments() {
        let (calls, _) = parse_tool_calls(r#"[search(q="a) , ] b", limit=2)]"#, ModelFamily::Lfm2);
        let calls = calls.expect("must survive delimiters inside the string");
        assert_eq!(calls.len(), 1);
        // Compare parsed values, not the serialised string — key order is an
        // implementation detail of the JSON map, and what matters here is that
        // the `)`, `,` and `]` inside the quoted argument did not terminate it.
        let v: serde_json::Value =
            serde_json::from_str(&calls[0].function.arguments).expect("valid JSON");
        assert_eq!(v["q"], serde_json::json!("a) , ] b"));
        assert_eq!(v["limit"], serde_json::json!(2));
    }

    /// Python and JSON spellings both occur — the template renders nested
    /// values with `tojson` while scalars go through `| string`.
    #[test]
    fn lfm2_accepts_python_and_json_scalars() {
        let (calls, _) = parse_tool_calls(
            "[f(a=True, b=None, c=false, d=1.5, e=[1, 2], g={'k': 'v'})]",
            ModelFamily::Lfm2,
        );
        let calls = calls.expect("must parse");
        let args = &calls.first().expect("one call").function.arguments;
        let v: serde_json::Value = serde_json::from_str(args).expect("valid JSON");
        assert_eq!(v["a"], serde_json::json!(true));
        assert_eq!(v["b"], serde_json::Value::Null);
        assert_eq!(v["c"], serde_json::json!(false));
        assert_eq!(v["d"], serde_json::json!(1.5));
        assert_eq!(v["e"], serde_json::json!([1, 2]));
        assert_eq!(v["g"], serde_json::json!({"k": "v"}));
    }

    /// Ordinary prose containing brackets must not be mistaken for a call —
    /// this is the whole risk of shape-based bounding, so pin it hard.
    #[test]
    fn lfm2_does_not_false_positive_on_prose() {
        for text in [
            "See [the docs](https://example.com) for details.",
            "As shown in [1] and [2].",
            "Use the list [1, 2, 3] here.",
            "Call [Note(s)] carefully.",
            "Nothing bracketed at all.",
        ] {
            let (calls, remaining) = parse_tool_calls(text, ModelFamily::Lfm2);
            assert!(calls.is_none(), "must not parse a call from: {text}");
            assert_eq!(remaining, text, "prose must survive untouched: {text}");
        }
    }

    /// A truncated list (hit `max_tokens` mid-call) must stay prose rather than
    /// be half-parsed into a bogus call.
    #[test]
    fn lfm2_unterminated_list_is_left_as_text() {
        let text = "[get_weather(city=\"Gda";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::Lfm2);
        assert!(calls.is_none());
        assert_eq!(remaining, text);
    }

    /// Positional arguments cannot be bound to parameter names without the
    /// tool schema, so the call is skipped rather than guessed at.
    #[test]
    fn lfm2_positional_arguments_are_not_guessed() {
        let (calls, _) = parse_tool_calls("[get_weather('Gdansk')]", ModelFamily::Lfm2);
        assert!(
            calls.is_none(),
            "positional args must not be invented into names"
        );
    }

    /// The card allows a JSON dialect when the system prompt asks for one, so
    /// the shared fallbacks must still be reachable.
    #[test]
    fn lfm2_falls_back_to_json_dialect() {
        let text =
            "```json\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Gdansk\"}}\n```";
        let (calls, _) = parse_tool_calls(text, ModelFamily::Lfm2);
        assert!(calls.is_some(), "JSON dialect must still be parsed");
    }

    // ---- ModelFamily::detect: Lfm2 ----

    /// A corrected LFM2 template renders the model's own tool protocol, so it
    /// contains the marker directly.
    #[test]
    fn detects_lfm2_from_tool_call_token_in_template() {
        assert_eq!(
            ModelFamily::detect(
                "{%- if tools %}<|tool_list_start|>...<|tool_call_start|>{% endif %}"
            ),
            ModelFamily::Lfm2
        );
    }

    /// The template actually shipped with `lfm2-24b-a2b-int4-ov` contains none
    /// of the tool tokens — it renders tools as plain `List of tools: [...]`
    /// text — so detection falls back to `keep_past_thinking`, which is unique
    /// to LFM2 across every model served on this fleet.
    #[test]
    fn detects_lfm2_from_shipped_template_without_tool_tokens() {
        let shipped = "{{- bos_token -}}{%- set keep_past_thinking = keep_past_thinking \
                       | default(false) -%}{%- if tools -%}List of tools: [{%- endif -%}";
        assert!(
            !shipped.contains("<|tool_call_start|>"),
            "fixture must lack the marker"
        );
        assert_eq!(ModelFamily::detect(shipped), ModelFamily::Lfm2);
    }

    /// Ordinary Qwen-style templates must not be captured by either LFM2
    /// marker — this is the regression that would silently re-dialect every
    /// other served model.
    #[test]
    fn qwen_style_template_is_not_lfm2() {
        assert_eq!(
            ModelFamily::detect("{%- if tools %}<tools>...</tools>{% endif %}<tool_call>"),
            ModelFamily::Default
        );
    }

    /// The earlier families win over LFM2 when both could match — order in
    /// `detect` is load-bearing, so pin it.
    #[test]
    fn earlier_families_take_precedence_over_lfm2() {
        assert_eq!(
            ModelFamily::detect("[SYSTEM_PROMPT] keep_past_thinking"),
            ModelFamily::Mistral
        );
        assert_eq!(
            ModelFamily::detect("<|channel|>analysis keep_past_thinking"),
            ModelFamily::GptOss
        );
    }

    /// The label is part of the response surface (`model_family`), so an
    /// operator can see which dialect was applied.
    #[test]
    fn lfm2_label_is_snake_case() {
        assert_eq!(ModelFamily::Lfm2.label(), "lfm2");
    }

    // ---- ModelFamily::detect: GptOss ----

    #[test]
    fn detect_gpt_oss_from_channel_tag() {
        assert_eq!(
            ModelFamily::detect("... <|channel|>analysis<|message|> ..."),
            ModelFamily::GptOss
        );
    }

    #[test]
    fn detect_mistral_beats_gpt_oss() {
        // Same precedence rule as detect_mistral_beats_qwen_coder — checked
        // first, wins if a template somehow carried both markers.
        assert_eq!(
            ModelFamily::detect("[SYSTEM_PROMPT] <|channel|>x"),
            ModelFamily::Mistral
        );
    }

    // ---- ModelFamily::label ----

    /// Every variant has a distinct, stable `snake_case` label — the
    /// `generation_metadata`/chat-response `model_family` wire value.
    #[test]
    fn label_covers_every_variant_distinctly() {
        assert_eq!(ModelFamily::Default.label(), "default");
        assert_eq!(ModelFamily::Mistral.label(), "mistral");
        assert_eq!(ModelFamily::QwenCoder.label(), "qwen_coder");
        assert_eq!(ModelFamily::GptOss.label(), "gpt_oss");

        let labels = [
            ModelFamily::Default.label(),
            ModelFamily::Mistral.label(),
            ModelFamily::QwenCoder.label(),
            ModelFamily::GptOss.label(),
        ];
        let unique: std::collections::BTreeSet<&str> = labels.iter().copied().collect();
        assert_eq!(unique.len(), labels.len(), "labels must all be distinct");
    }

    // ---- parse_tool_calls: gpt-oss harmony ----
    //
    // Live-verified against `gpt-oss-20b-int4-ov` (2026-07-27) via a real
    // /v1/chat/completions tool-calling request. Meant to run on text
    // `HarmonyFilter` has already processed (see extract_reasoning_gpt_oss) —
    // these samples are exactly what showed up in `reasoning_content`.

    #[test]
    fn gpt_oss_single_call_with_leading_reasoning() {
        let text = "We need to call function get_weather with location \"San Francisco\". \
            to=functions.get_weather json{\"location\":\"San Francisco\"}";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::GptOss);
        let calls = calls.expect("one call expected");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            calls[0].function.arguments,
            r#"{"location":"San Francisco"}"#
        );
        assert!(calls[0].id.starts_with("call_"));
        assert_eq!(
            remaining,
            "We need to call function get_weather with location \"San Francisco\"."
        );
    }

    #[test]
    fn gpt_oss_bare_call_no_leading_reasoning() {
        // The enable_thinking:false live sample: no analysis text at all.
        let text = "to=functions.get_weather json{\"location\":\"San Francisco\"}";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::GptOss);
        let calls = calls.expect("one call expected");
        assert_eq!(calls[0].function.name, "get_weather");
        assert!(remaining.is_empty());
    }

    #[test]
    fn gpt_oss_call_with_nested_json_arguments() {
        // balanced_json_object must track brace depth, not stop at the first
        // '}' (which would truncate a nested object).
        let text = "to=functions.book_flight json\
            {\"origin\":\"SFO\",\"passenger\":{\"name\":\"A\",\"seat\":{\"row\":12}}}";
        let (calls, _) = parse_tool_calls(text, ModelFamily::GptOss);
        let calls = calls.expect("one call expected");
        assert_eq!(calls[0].function.name, "book_flight");
        assert_eq!(
            calls[0].function.arguments,
            r#"{"origin":"SFO","passenger":{"name":"A","seat":{"row":12}}}"#
        );
    }

    #[test]
    fn gpt_oss_multiple_calls() {
        let text = "to=functions.get_weather json{\"location\":\"SF\"} \
            to=functions.get_time json{\"tz\":\"PST\"}";
        let (calls, _) = parse_tool_calls(text, ModelFamily::GptOss);
        let calls = calls.expect("two calls expected");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_time");
        assert_ne!(calls[0].id, calls[1].id);
    }

    #[test]
    fn gpt_oss_no_call_returns_text() {
        let text = "Just ordinary analysis-channel reasoning, no tool call here.";
        let (calls, remaining) = parse_tool_calls(text, ModelFamily::GptOss);
        assert!(calls.is_none());
        assert_eq!(remaining, text);
    }

    #[test]
    fn gpt_oss_malformed_arguments_are_skipped_not_fatal() {
        let text = "to=functions.get_weather json{not valid json}";
        let (calls, _) = parse_tool_calls(text, ModelFamily::GptOss);
        assert!(
            calls.is_none(),
            "malformed call must not be reported as a call"
        );
    }

    // ---- extract_thinking ----

    #[test]
    fn thinking_closed_block_is_stripped() {
        let text = "<think>reasoning here</think>The answer.";
        let (thinking, answer) = extract_thinking(text, false);
        assert_eq!(thinking.as_deref(), Some("reasoning here"));
        assert_eq!(answer, "The answer.");
    }

    #[test]
    fn thinking_unclosed_block_keeps_prefix_as_answer() {
        let text = "Partial answer.<think>cut off mid thought";
        let (thinking, answer) = extract_thinking(text, false);
        assert_eq!(thinking.as_deref(), Some("cut off mid thought"));
        assert_eq!(answer, "Partial answer.");
    }

    #[test]
    fn thinking_unclosed_with_no_prefix_yields_empty_answer() {
        // r092-rcA D2: no fabricated "thinking was cut off" text — the
        // streaming ScanState emits no content here either, and
        // `finish_reason` tells the client why.
        let text = "<think>only thinking, no answer yet";
        let (thinking, answer) = extract_thinking(text, false);
        assert_eq!(thinking.as_deref(), Some("only thinking, no answer yet"));
        assert_eq!(answer, "");
    }

    #[test]
    fn thinking_absent_returns_none_and_trimmed_text() {
        let text = "  plain answer  ";
        let (thinking, answer) = extract_thinking(text, false);
        assert!(thinking.is_none());
        assert_eq!(answer, "plain answer");
    }

    #[test]
    fn thinking_dangling_close_is_stripped() {
        // Qwen3.6 shape: template prefilled the opening <think> into the prompt,
        // so the output has reasoning + a closing </think> + answer, with NO
        // opening tag. Regression for the B70 Qwen3.6-35B-A3B think leak.
        let text = "Here's a thinking process:\n1. capital of France is Paris.\n</think>\n\nParis";
        let (thinking, answer) = extract_thinking(text, false);
        assert_eq!(
            thinking.as_deref(),
            Some("Here's a thinking process:\n1. capital of France is Paris.")
        );
        assert_eq!(answer, "Paris");
    }

    #[test]
    fn prefilled_thinking_never_closed_is_all_reasoning() {
        // Shape (d): prompt prefilled <think>, model never emitted the
        // closing tag before max_tokens — NO tags in the output at all. With
        // starts_in_thinking the whole text is reasoning + an empty answer;
        // without it (pre-fix behavior) it would all leak into content.
        let text = "Here's a thinking process:\n1. Analyze the request.";
        let (thinking, answer) = extract_thinking(text, true);
        assert_eq!(thinking.as_deref(), Some(text));
        assert_eq!(answer, "");
    }

    #[test]
    fn prefilled_thinking_with_close_still_splits_normally() {
        // starts_in_thinking + a closing tag present → the dangling-close
        // branch handles it; the new shape-(d) branch must not swallow it.
        let text = "reasoning prose\n</think>\n\nWarsaw";
        let (thinking, answer) = extract_thinking(text, true);
        assert_eq!(thinking.as_deref(), Some("reasoning prose"));
        assert_eq!(answer, "Warsaw");
    }

    #[test]
    fn plain_answer_without_prefill_flag_is_untouched() {
        // A non-prefill request (starts_in_thinking = false) with tagless
        // output stays entirely in content — no false reasoning extraction.
        let (thinking, answer) = extract_thinking("Warsaw", false);
        assert!(thinking.is_none());
        assert_eq!(answer, "Warsaw");
    }

    // ---- prompt_ends_in_thinking ----

    #[test]
    fn rendered_prompt_open_think_tail_detected() {
        // Thinking-enabled render: assistant turn ends with an open <think>.
        assert!(prompt_ends_in_thinking("<|im_start|>assistant\n<think>\n"));
        // enable_thinking:false render: the prefill is CLOSED — output starts
        // outside thinking. The static template scan gets this wrong;
        // the rendered-prompt check must not.
        assert!(!prompt_ends_in_thinking(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ));
        // No think tags at all (non-reasoning model).
        assert!(!prompt_ends_in_thinking("<|im_start|>assistant\n"));
    }

    // ---- template_prefills_thinking ----

    #[test]
    fn prefill_detected_when_default_branch_leaves_open_think() {
        // Qwen3-style: explicit-disable branch emits a closed pair, default
        // branch prefills an unclosed <think>. The bare tag survives stripping.
        let tmpl = "...{{- '<think>\\n\\n</think>\\n\\n' }}...{{- '<think>\\n' }}...";
        assert!(template_prefills_thinking(tmpl));
    }

    #[test]
    fn prefill_absent_for_closed_only_or_no_think_templates() {
        assert!(!template_prefills_thinking(
            "...{{- '<think>\\n\\n</think>\\n\\n' }}..."
        ));
        assert!(!template_prefills_thinking(
            "{{- '<|im_start|>assistant\\n' }}"
        ));
    }

    #[test]
    fn think_filter_starting_in_thinking_strips_prefilled_reasoning() {
        // Streaming counterpart: no opening tag in the feed; the filter starts
        // in Thinking mode, routes leading text to Reasoning, drops the close.
        let mut f = ThinkFilter::starting_in_thinking(true);
        let pieces = f.process("reasoning text</think>Paris");
        assert_eq!(
            pieces,
            vec![
                ThinkPiece::Reasoning("reasoning text".into()),
                ThinkPiece::Content("Paris".into()),
            ]
        );
    }

    // ---- build_prompt (minijinja) ----

    /// A tiny stand-in template exercising the same features the real Qwen3
    /// template uses: a `tools` branch, `tojson`, a loop over messages, and a
    /// generation-prompt tail.
    const TEST_TEMPLATE: &str = concat!(
        "{%- if tools %}<tools>{{ tools | tojson }}</tools>\n{% endif -%}",
        "{%- for m in messages -%}{{ m.role }}: {{ m.content }}\n{% endfor -%}",
        "{%- if add_generation_prompt %}assistant:{% endif -%}",
    );

    #[test]
    fn build_prompt_renders_messages_and_tools() {
        let messages = vec![
            serde_json::json!({"role": "system", "content": "You are helpful."}),
            serde_json::json!({"role": "user", "content": "Hi"}),
        ];
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "get_weather"}
        })];
        let out = build_prompt(&messages, Some(&tools), TEST_TEMPLATE, "", "", None, None).unwrap();
        assert!(out.contains("<tools>"), "tools branch must render: {out}");
        assert!(out.contains("get_weather"), "tool name must appear: {out}");
        assert!(out.contains("system: You are helpful."));
        assert!(out.contains("user: Hi"));
        assert!(out.ends_with("assistant:"), "gen prompt tail: {out}");
    }

    #[test]
    fn build_prompt_without_tools_skips_tools_branch() {
        let messages = vec![serde_json::json!({"role": "user", "content": "Hi"})];
        let out = build_prompt(&messages, None, TEST_TEMPLATE, "", "", None, None).unwrap();
        assert!(!out.contains("<tools>"), "no tools → no tools block: {out}");
    }

    /// Qwen3-Coder style: guards with `{%- if not tools is defined %}` and then
    /// calls `tools | length`.  When tools=None is serialised as null the guard
    /// is skipped (null IS defined) and |length on null crashes.  UNDEFINED fixes it.
    #[test]
    fn build_prompt_undefined_tools_passes_is_defined_guard() {
        let messages = vec![serde_json::json!({"role": "user", "content": "hi"})];
        let tmpl = concat!(
            "{%- if not tools is defined %}{%- set tools = [] %}{%- endif %}",
            "{%- if tools | length > 0 %}HAS_TOOLS{% else %}NO_TOOLS{% endif %}"
        );
        let out = build_prompt(&messages, None, tmpl, "", "", None, None).unwrap();
        assert_eq!(out, "NO_TOOLS");
    }

    /// Autoescape MUST be off — angle brackets, ampersands, and quotes pass
    /// through verbatim. If this regresses, every `<tool_call>` and JSON arg
    /// silently corrupts into HTML entities.
    #[test]
    fn build_prompt_does_not_html_escape() {
        let messages = vec![serde_json::json!({
            "role": "user",
            "content": r#"compare <a> & <b> say "hi""#
        })];
        let out = build_prompt(&messages, None, TEST_TEMPLATE, "", "", None, None).unwrap();
        assert!(
            out.contains(r#"<a> & <b> say "hi""#),
            "must not escape: {out}"
        );
        assert!(!out.contains("&lt;"), "no &lt; entity: {out}");
        assert!(!out.contains("&amp;"), "no &amp; entity: {out}");
        assert!(!out.contains("&quot;"), "no &quot; entity: {out}");
    }

    /// Proves the pycompat callback is wired: a Python string method the HF
    /// templates rely on (`.startswith`) resolves instead of erroring.
    #[test]
    fn build_prompt_supports_python_string_methods() {
        let messages = vec![serde_json::json!({"role": "system", "content": "x"})];
        let tmpl = "{%- if messages[0].role.startswith('sys') %}YES{% else %}NO{% endif -%}";
        let out = build_prompt(&messages, None, tmpl, "", "", None, None).unwrap();
        assert_eq!(out, "YES");
    }

    #[test]
    fn build_prompt_render_error_is_propagated() {
        // Calling an undefined function should surface as Err, not a panic.
        let messages = vec![serde_json::json!({"role": "user", "content": "hi"})];
        let tmpl = "{{ this_function_does_not_exist() }}";
        assert!(build_prompt(&messages, None, tmpl, "", "", None, None).is_err());
    }

    #[test]
    fn build_prompt_strftime_now_renders_current_date() {
        let messages = vec![serde_json::json!({"role": "user", "content": "hi"})];
        // Minimal Mistral-style template that calls strftime_now.
        let tmpl = r#"{%- set today = strftime_now("%Y-%m-%d") %}{{ today }}"#;
        let out = build_prompt(&messages, None, tmpl, "", "", None, None).unwrap();
        // Must look like a date: YYYY-MM-DD, starting with "20".
        assert!(out.starts_with("20"), "expected date, got: {out}");
        assert_eq!(out.len(), 10, "expected YYYY-MM-DD, got: {out}");
        assert_eq!(out.as_bytes()[4], b'-');
        assert_eq!(out.as_bytes()[7], b'-');
    }

    #[test]
    fn build_prompt_raise_exception_propagates_as_error() {
        let messages = vec![serde_json::json!({"role": "user", "content": "hi"})];
        let tmpl = r#"{{ raise_exception("unsupported role") }}"#;
        let err = build_prompt(&messages, None, tmpl, "", "", None, None).unwrap_err();
        assert!(err.to_string().contains("unsupported role"), "got: {err}");
        // r092-rcA D4: typed, with the template's own reason; the text is unchanged.
        let raised = err.downcast_ref::<TemplateRaised>().unwrap();
        assert_eq!(raised.reason(), "unsupported role");
        assert!(
            err.to_string()
                .starts_with("chat template render failed: invalid operation: unsupported role"),
            "got: {err}"
        );
    }

    fn refusal(messages: &[serde_json::Value], tmpl: &str) -> Option<String> {
        template_refusal(messages, None, tmpl, "", "", &TemplateKwargs::default())
    }

    /// r092-rcA D4: only the template's own `raise_exception` is a refusal — also when it is
    /// called from a macro or a loop — never another render error (minijinja ≠ `GenAI`'s minja).
    #[test]
    fn template_refusal_is_only_the_templates_own_raise() {
        let user = vec![serde_json::json!({"role": "user", "content": "hi"})];
        assert_eq!(refusal(&user, "{{ messages[0].content }}"), None);
        assert_eq!(
            refusal(&user, "{{ raise_exception('No user query found') }}").as_deref(),
            Some("No user query found")
        );
        let in_macro = "{% macro check(m) %}{% if m.role != 'system' %}\
                        {{ raise_exception('System message must be at the beginning.') }}\
                        {% endif %}{% endmacro %}\
                        {% for m in messages %}{{ check(m) }}{% endfor %}";
        assert_eq!(
            refusal(&user, in_macro).as_deref(),
            Some("System message must be at the beginning.")
        );
        // Other failures are not refusals: unknown function, type error.
        for other in ["{{ no_such_function() }}", "{{ 'x' + 1 }}"] {
            assert_eq!(refusal(&user, other), None, "{other}");
            let err = build_prompt(&user, None, other, "", "", None, None).unwrap_err();
            assert!(err.downcast_ref::<TemplateRaised>().is_none(), "{other}");
        }
    }

    /// r092-rcA D4 × N1: with tool-call history the refusal follows the render with the
    /// client's string `arguments` (the wire form); a raise on the mapping alone is not one.
    #[test]
    fn template_refusal_follows_the_string_arguments_render() {
        let history = args_history(r#"{"a": 1}"#);
        let mapping_only = format!(
            "{{% if {ARGS} is mapping %}}{{{{ raise_exception('mapping') }}}}{{% endif %}}ok"
        );
        assert_eq!(refusal(&history, &mapping_only), None);
        let both = format!(
            "{{% if {ARGS} is mapping %}}{{{{ raise_exception('first') }}}}\
             {{% else %}}{{{{ raise_exception('second') }}}}{{% endif %}}"
        );
        assert_eq!(refusal(&history, &both).as_deref(), Some("second"));
        // The string render fails some other way: not a refusal.
        let string_other = format!(
            "{{% if {ARGS} is mapping %}}{{{{ raise_exception('first') }}}}\
             {{% else %}}{{{{ no_such_function() }}}}{{% endif %}}"
        );
        assert_eq!(refusal(&history, &string_other), None);
    }

    // ---- gen_call_id ----

    #[test]
    fn call_id_format_is_call_plus_8_hex() {
        let id = gen_call_id(0, 0, "f", "{}");
        assert!(id.starts_with("call_"));
        let hex = &id["call_".len()..];
        assert_eq!(hex.len(), 8);
        assert!(hex.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn call_id_distinct_for_distinct_index() {
        assert_ne!(gen_call_id(0, 0, "f", "{}"), gen_call_id(0, 1, "f", "{}"));
    }

    #[test]
    fn call_id_differs_across_request_salts_and_keeps_its_shape() {
        let a = gen_call_id(call_id_salt("chatcmpl-rv-1-1"), 0, "f", "{}");
        let b = gen_call_id(call_id_salt("chatcmpl-rv-1-2"), 0, "f", "{}");
        assert_ne!(a, b);
        for id in [&a, &b] {
            assert_eq!(id.len(), "call_".len() + 8);
            assert!(id["call_".len()..].chars().all(|c| c.is_ascii_hexdigit()));
        }
        // In-response distinctness still holds under one salt.
        let s = call_id_salt("chatcmpl-rv-1-3");
        assert_ne!(gen_call_id(s, 0, "f", "{}"), gen_call_id(s, 1, "f", "{}"));
        // Through the parser: same text, two requests → different ids.
        let text = "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>";
        let id_in = |salt| {
            parse_tool_calls_with_tools(text, ModelFamily::Default, None, salt)
                .0
                .unwrap()[0]
                .id
                .clone()
        };
        assert_ne!(id_in(call_id_salt("r1")), id_in(call_id_salt("r2")));
        assert_eq!(id_in(7), id_in(7));
    }

    #[test]
    fn call_id_deterministic_for_same_inputs() {
        assert_eq!(
            gen_call_id(0, 3, "f", r#"{"a":1}"#),
            gen_call_id(0, 3, "f", r#"{"a":1}"#)
        );
    }

    // ---- ThinkFilter ----

    #[test]
    fn think_filter_normal_token_passes_through() {
        let mut f = ThinkFilter::new();
        let pieces = f.process("hello");
        assert_eq!(pieces, vec![ThinkPiece::Content("hello".into())]);
    }

    #[test]
    fn think_filter_complete_block_in_one_token() {
        let mut f = ThinkFilter::new();
        let pieces = f.process("<think>reasoning</think>answer");
        assert_eq!(
            pieces,
            vec![
                ThinkPiece::Reasoning("reasoning".into()),
                ThinkPiece::Content("answer".into()),
            ]
        );
    }

    #[test]
    fn think_filter_open_tag_split_across_boundaries() {
        let mut f = ThinkFilter::new();
        let p1 = f.process("hello <thi");
        let p2 = f.process("nk>thinking</think>answer");
        let all: Vec<_> = p1.into_iter().chain(p2).collect();
        assert_eq!(
            all,
            vec![
                ThinkPiece::Content("hello ".into()),
                ThinkPiece::Reasoning("thinking".into()),
                ThinkPiece::Content("answer".into()),
            ]
        );
    }

    #[test]
    fn think_filter_close_tag_split_across_boundaries() {
        let mut f = ThinkFilter::new();
        let p1 = f.process("<think>thinking</");
        let p2 = f.process("think>answer");
        let all: Vec<_> = p1.into_iter().chain(p2).collect();
        assert_eq!(
            all,
            vec![
                ThinkPiece::Reasoning("thinking".into()),
                ThinkPiece::Content("answer".into()),
            ]
        );
    }

    /// `flush` returns the partial-close-tag buffer as Reasoning when the
    /// stream ends while the filter is still inside a `<think>` block.
    #[test]
    fn think_filter_flush_partial_close_tag_is_reasoning() {
        // "reasoning" is emitted immediately; "</thi" is held as a potential
        // close-tag prefix and is only released by flush().
        let mut f = ThinkFilter::new();
        let during = f.process("<think>reasoning</thi");
        let flushed = f.flush();
        assert_eq!(during, vec![ThinkPiece::Reasoning("reasoning".into())]);
        assert_eq!(flushed, vec![ThinkPiece::Reasoning("</thi".into())]);
    }

    #[test]
    fn think_filter_flush_partial_open_tag_is_content() {
        // "<thi" was held as a potential open tag; flush emits it as Content.
        let mut f = ThinkFilter::new();
        let during = f.process("partial <thi");
        let flushed = f.flush();
        assert_eq!(during, vec![ThinkPiece::Content("partial ".into())]);
        assert_eq!(flushed, vec![ThinkPiece::Content("<thi".into())]);
    }

    #[test]
    fn think_filter_empty_token_produces_nothing() {
        let mut f = ThinkFilter::new();
        assert!(f.process("").is_empty());
    }

    #[test]
    fn think_filter_flush_empty_normal_is_empty() {
        let mut f = ThinkFilter::new();
        assert!(f.flush().is_empty());
    }

    // ---- gpt-oss harmony channel handling ----

    /// Live-verified byte-for-byte against `gpt-oss-20b-int4-ov`
    /// (2026-07-27, non-streaming, thinking enabled): the full raw response
    /// for "What is 2+2? Answer briefly."
    const HARMONY_LIVE_SAMPLE: &str = "analysisThe user asks \"What is 2+2?\" \
        They want a brief answer. Simple.\n\nWe can respond with \"4\".\n\n\
        Thus reply. Ensure minimal output.\n\nassistantfinal4";

    #[test]
    fn extract_reasoning_gpt_oss_splits_live_sample() {
        let (reasoning, answer) = extract_reasoning_gpt_oss(HARMONY_LIVE_SAMPLE);
        assert_eq!(answer, "4");
        let reasoning = reasoning.expect("analysis channel must surface as reasoning");
        assert!(
            reasoning.starts_with("The user asks"),
            "leading bare 'analysis' word must be stripped: {reasoning:?}"
        );
        assert!(
            reasoning.ends_with("Ensure minimal output."),
            "trailing 'assistantfinal' marker must be stripped: {reasoning:?}"
        );
        assert!(
            !reasoning.contains("assistantfinal"),
            "transition marker must not leak into reasoning_content: {reasoning:?}"
        );
    }

    /// Live-verified: `enable_thinking:false` response for the same prompt
    /// decodes as exactly "final4" — short enough to never cross
    /// `HarmonyFilter`'s streaming buffering threshold, so this also proves
    /// `flush()` resolves a still-buffering `AwaitingLeadChannel` state.
    #[test]
    fn extract_reasoning_gpt_oss_strips_short_leading_final_no_analysis() {
        let (reasoning, answer) = extract_reasoning_gpt_oss("final4");
        assert_eq!(reasoning, None);
        assert_eq!(answer, "4");
    }

    #[test]
    fn extract_reasoning_gpt_oss_no_channel_word_passes_through() {
        // Degrade-safely case: no leading channel word at all (should not
        // happen for a well-behaved gpt-oss response, but must not eat text).
        let (reasoning, answer) = extract_reasoning_gpt_oss("just a plain answer, no channels");
        assert_eq!(reasoning, None);
        assert_eq!(answer, "just a plain answer, no channels");
    }

    #[test]
    fn extract_reasoning_gpt_oss_commentary_channel_hidden_from_answer() {
        // No `final` segment at all -- a tool-call-only turn. commentary is
        // hidden from `content` (routed to reasoning) rather than leaking the
        // raw `to=functions...` syntax into the visible answer.
        let (reasoning, answer) =
            extract_reasoning_gpt_oss("commentaryI should call the weather tool.");
        assert_eq!(answer, "");
        assert_eq!(
            reasoning,
            Some("I should call the weather tool.".to_owned())
        );
    }

    #[test]
    fn harmony_filter_streaming_matches_live_token_boundaries() {
        // Live-verified SSE delta shape for the same prompt: "analysis" and
        // the transition's "assistant"/"final" each arrive as their own
        // whole-word token event, not glued or sub-word-split. Concatenated,
        // these tokens reproduce HARMONY_LIVE_SAMPLE byte-for-byte (asserted
        // below) — this is the streaming-granularity view of that same
        // captured response, not an independent live run.
        let tokens = [
            "analysis",
            "The",
            " user",
            " asks",
            " \"",
            "What",
            " is",
            " ",
            "2",
            "+",
            "2",
            "?\"",
            " They",
            " want",
            " a",
            " brief",
            " answer",
            ".",
            " Simple",
            ".\n\n",
            "We",
            " can",
            " respond",
            " with",
            " \"",
            "4",
            "\"",
            ".\n\n",
            "Thus",
            " reply",
            ".",
            " Ensure",
            " minimal",
            " output",
            ".\n\n",
            "assistant",
            "final",
            "4",
        ];
        assert_eq!(
            tokens.concat(),
            HARMONY_LIVE_SAMPLE,
            "token boundaries must reassemble to the exact live-captured sample"
        );
        let mut f = HarmonyFilter::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        for tok in tokens {
            for piece in f.process(tok) {
                match piece {
                    ThinkPiece::Reasoning(s) => reasoning.push_str(&s),
                    ThinkPiece::Content(s) => content.push_str(&s),
                }
            }
        }
        for piece in f.flush() {
            match piece {
                ThinkPiece::Reasoning(s) => reasoning.push_str(&s),
                ThinkPiece::Content(s) => content.push_str(&s),
            }
        }
        assert_eq!(content, "4");
        assert!(reasoning.starts_with("The user asks"));
        assert!(reasoning.trim_end().ends_with("minimal output."));
        assert!(!reasoning.contains("assistantfinal"));
        assert!(!reasoning.contains("assistant"));
    }

    #[test]
    fn harmony_filter_transition_marker_split_across_many_tokens() {
        // Worst-case token granularity: the compound marker itself split
        // into single-character pieces across the boundary. "Thinking"
        // (capitalized, like real model output starting a new sentence) —
        // lowercase would fail the leading-word boundary guard by design
        // (see `match_leading_channel_word`'s doc comment).
        let mut f = HarmonyFilter::new();
        let mut pieces = Vec::new();
        for tok in [
            "analysis", "Thinking", "a", "s", "s", "i", "s", "t", "a", "n", "t", "f", "i", "n",
            "a", "l", "answer",
        ] {
            pieces.extend(f.process(tok));
        }
        pieces.extend(f.flush());
        let reasoning: String = pieces
            .iter()
            .filter_map(|p| match p {
                ThinkPiece::Reasoning(s) => Some(s.as_str()),
                ThinkPiece::Content(_) => None,
            })
            .collect();
        let content: String = pieces
            .iter()
            .filter_map(|p| match p {
                ThinkPiece::Content(s) => Some(s.as_str()),
                ThinkPiece::Reasoning(_) => None,
            })
            .collect();
        assert_eq!(reasoning, "Thinking");
        assert_eq!(content, "answer");
    }

    #[test]
    fn harmony_filter_reasoning_prose_containing_channel_words_not_misdetected() {
        // "final analysis" and "commentary" as ordinary reasoning prose, with
        // no preceding "assistant" glue, must not trigger a false transition.
        let (reasoning, answer) = extract_reasoning_gpt_oss(
            "analysisIn the final analysis, the commentary track was unhelpful.\
            assistantfinalDone.",
        );
        assert_eq!(answer, "Done.");
        assert_eq!(
            reasoning,
            Some("In the final analysis, the commentary track was unhelpful.".to_owned())
        );
    }

    #[test]
    fn harmony_filter_empty_token_produces_nothing() {
        let mut f = HarmonyFilter::new();
        assert!(f.process("").is_empty());
    }

    #[test]
    fn harmony_filter_flush_empty_is_empty() {
        let mut f = HarmonyFilter::new();
        assert!(f.flush().is_empty());
    }

    // ---- ReasoningSplit::reasoning_spans (0.9.1 V1-usage) ----

    /// The spans with their markers removed are exactly what the streaming filter routes to
    /// `reasoning_content` for the same text, so the token count follows the streamed split.
    fn assert_spans_match_filter(text: &str, split: ReasoningSplit) {
        let spans = split.reasoning_spans(text);
        let gpt_oss = matches!(
            split.parser,
            Some(crate::model_manager::ReasoningParser::GptOss)
        );
        let from_spans: String = spans
            .iter()
            .map(|r| {
                let mut s = text[r.clone()].to_owned();
                if gpt_oss {
                    for name in GPT_OSS_CHANNEL_NAMES {
                        if s.to_ascii_lowercase().starts_with(name) {
                            s = s[name.len()..].to_owned();
                            break;
                        }
                    }
                    if s.to_ascii_lowercase().ends_with("assistantfinal") {
                        s.truncate(s.len() - "assistantfinal".len());
                    }
                    for name in GPT_OSS_CHANNEL_NAMES {
                        let marker = format!("assistant{name}");
                        while let Some(i) = s.to_ascii_lowercase().find(&marker) {
                            s.replace_range(i..i + marker.len(), "");
                        }
                    }
                } else {
                    s = s.replace(OPEN_TAG, "").replace(CLOSE_TAG, "");
                }
                s
            })
            .collect();
        // Feed the filter byte-chunked (3-byte pieces on char boundaries) like a token stream.
        let mut pieces = Vec::new();
        let mut start = 0;
        while start < text.len() {
            let mut end = (start + 3).min(text.len());
            while !text.is_char_boundary(end) {
                end += 1;
            }
            pieces.push(&text[start..end]);
            start = end;
        }
        let mut from_filter = String::new();
        let mut push = |ps: Vec<ThinkPiece>| {
            for p in ps {
                if let ThinkPiece::Reasoning(r) = p {
                    from_filter.push_str(&r);
                }
            }
        };
        if gpt_oss {
            let mut f = HarmonyFilter::new();
            for p in &pieces {
                push(f.process(p));
            }
            push(f.flush());
        } else {
            let mut f = ThinkFilter::starting_in_thinking(split.starts_in_thinking);
            for p in &pieces {
                push(f.process(p));
            }
            push(f.flush());
        }
        assert_eq!(from_spans, from_filter, "text {text:?} split {split:?}");
    }

    #[test]
    fn reasoning_spans_follow_the_streaming_filters() {
        use crate::model_manager::ReasoningParser;
        let qwen = |s| ReasoningSplit::new(Some(ReasoningParser::Qwen3), s);
        let none = ReasoningSplit::default();
        let oss = ReasoningSplit::new(Some(ReasoningParser::GptOss), false);
        for text in [
            "<think>a b</think>answer",
            "pre <think>x</think> mid <think>y</think> end",
            "<think>never closed",
            "no markup at all",
            "",
            "ünïcödé <think>żółw</think>ok",
        ] {
            assert_spans_match_filter(text, qwen(false));
            assert_spans_match_filter(text, none);
        }
        for text in [
            "prefilled</think>answer",
            "all reasoning",
            "r</think>a<think>b</think>c",
        ] {
            assert_spans_match_filter(text, qwen(true));
        }
        for text in [
            "analysisThe user asks.assistantfinal4",
            "analysisStep assistantcommentary more assistantfinalDone",
            "finalJust the answer",
            "Hello there, no channel",
            "analysisCut off mid-thought",
        ] {
            assert_spans_match_filter(text, oss);
        }
    }

    #[test]
    fn reasoning_spans_include_the_markers() {
        let split = ReasoningSplit::new(Some(crate::model_manager::ReasoningParser::Qwen3), false);
        let text = "x<think>r</think>y";
        assert_eq!(split.reasoning_spans(text), vec![1..17]);
        let oss = ReasoningSplit::new(Some(crate::model_manager::ReasoningParser::GptOss), false);
        let text = "analysisR.assistantfinalA";
        assert_eq!(oss.reasoning_spans(text), vec![0..24]);
    }

    // ---- 0.9.1 thinking control: template kwargs + budget-stop split ----

    /// A template that prints each allowlisted thinking variable and a non-allowlisted one.
    const KWARGS_PROBE: &str = "et={{ enable_thinking if enable_thinking is defined else 'U' }};\
         re={{ reasoning_effort if reasoning_effort is defined else 'U' }};\
         pt={{ preserve_thinking if preserve_thinking is defined else 'U' }};\
         x={{ thinking if thinking is defined else 'U' }};bos={{ bos_token }}";

    fn render(kwargs: &TemplateKwargs) -> String {
        let msgs = vec![serde_json::json!({"role": "user", "content": "hi"})];
        build_prompt_with_kwargs(&msgs, None, KWARGS_PROBE, "</s>", "<s>", kwargs, None).unwrap()
    }

    #[test]
    fn allowlisted_kwargs_reach_the_template_and_nothing_else() {
        assert_eq!(
            render(&TemplateKwargs::default()),
            "et=U;re=U;pt=U;x=U;bos=<s>"
        );
        let all = TemplateKwargs {
            enable_thinking: Some(true),
            reasoning_effort: Some("high"),
            preserve_thinking: Some(false),
        };
        // minijinja 2.24 prints a boolean as `True`/`False`, matching HF's Python Jinja
        // stringification (2.21 printed `true`/`false`).
        assert_eq!(render(&all), "et=True;re=high;pt=False;x=U;bos=<s>");
        // The old entry point keeps its behaviour: off → reasoning_effort "none".
        let msgs = vec![serde_json::json!({"role": "user", "content": "hi"})];
        let old =
            build_prompt(&msgs, None, KWARGS_PROBE, "</s>", "<s>", Some(false), None).unwrap();
        assert_eq!(old, "et=False;re=none;pt=U;x=U;bos=<s>");
    }

    #[test]
    fn vlm_extra_context_holds_only_the_set_keys() {
        assert_eq!(TemplateKwargs::default().to_extra_context(), None);
        assert_eq!(
            TemplateKwargs::from_enable_thinking(Some(false)).to_extra_context(),
            Some(serde_json::json!({"enable_thinking": false, "reasoning_effort": "none"}))
        );
        let all = TemplateKwargs {
            enable_thinking: Some(true),
            reasoning_effort: Some("low"),
            preserve_thinking: Some(true),
        };
        let v = all.to_extra_context().unwrap();
        let mut keys: Vec<&String> = v.as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(
            keys,
            vec!["enable_thinking", "preserve_thinking", "reasoning_effort"]
        );
    }

    #[test]
    fn budget_stop_split_never_yields_the_placeholder() {
        let qwen = |s| ReasoningSplit::new(Some(crate::model_manager::ReasoningParser::Qwen3), s);
        let (r, a) = extract_thinking_at_budget("<think>long thought", qwen(false));
        assert_eq!((r.as_deref(), a.as_str()), (Some("long thought"), ""));
        let (r, a) = extract_thinking_at_budget("still thinking", qwen(true));
        assert_eq!((r.as_deref(), a.as_str()), (Some("still thinking"), ""));
        // Text before the block is the answer that exists.
        let (r, a) = extract_thinking_at_budget("Sure. <think>hmm", qwen(false));
        assert_eq!((r.as_deref(), a.as_str()), (Some("hmm"), "Sure."));
        // A tool call written inside the reasoning stays reasoning.
        let (r, a) = extract_thinking_at_budget(
            "<think>maybe <tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>",
            qwen(false),
        );
        assert!(r.unwrap().contains("<tool_call>"));
        assert_eq!(a, "");
        let oss = ReasoningSplit::new(Some(crate::model_manager::ReasoningParser::GptOss), false);
        let (r, a) = extract_thinking_at_budget("analysisThe user asks about", oss);
        assert_eq!(
            (r.as_deref(), a.as_str()),
            (Some("The user asks about"), "")
        );
        for (_, a) in [
            extract_thinking_at_budget("<think>x", qwen(false)),
            extract_thinking_at_budget("x", qwen(true)),
        ] {
            assert!(!a.contains("cut off"));
        }
    }

    // ---- Stock Bielik-11B-v3.1 template (r092-tc1): generation tags + loop controls ----
    //
    // Fixtures in tests/fixtures/bielik31/: the stock template (sha256 0d0cfaab…fefd70, as
    // embedded in the IR's tokenizer_config.json) and five prompts rendered by HF
    // `apply_chat_template` (Python Jinja) at 2026-11-25, a Wednesday night. The inputs below
    // are reconstructed from those renders. Expected bytes do not depend on boolean
    // stringification (no boolean is printed), so they hold for minijinja 2.21 and 2.24 alike.

    const BIELIK31: &str = include_str!("../tests/fixtures/bielik31/chat_template.jinja");

    fn bielik_render(
        messages: &[serde_json::Value],
        tools: Option<&[serde_json::Value]>,
    ) -> String {
        // 23:00 → the template's "night" (hour < 5 or >= 22).
        let now = chrono::DateTime::parse_from_rfc3339("2026-11-25T23:00:00+01:00").unwrap();
        let outcome = render_prompt_at(
            messages,
            tools,
            BIELIK31,
            "<|im_end|>",
            "<s>",
            &TemplateKwargs::default(),
            None,
            now,
        );
        assert_eq!(outcome.renders, 1, "the stock template needs no N1 retry");
        outcome.result.unwrap()
    }

    fn bielik_weather_tool() -> serde_json::Value {
        serde_json::json!({"type": "function", "function": {"name": "get_weather",
            "description": "Pogoda w mieście", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"]}}})
    }

    fn assert_same_text(got: &str, want: &str) {
        if got != want {
            let at = got
                .bytes()
                .zip(want.bytes())
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(want.len()));
            panic!(
                "render differs at byte {at} (got {} bytes, want {}):\n got: {:?}\nwant: {:?}",
                got.len(),
                want.len(),
                &got[at.saturating_sub(40)..(at + 80).min(got.len())],
                &want[at.saturating_sub(40)..(at + 80).min(want.len())]
            );
        }
    }

    #[test]
    fn generation_tags_become_noop_blocks_keeping_whitespace_markers() {
        assert_eq!(
            strip_generation_tags("a{%- generation %}b{%- endgeneration %}c"),
            "a{%- if true %}b{%- endif %}c"
        );
        assert_eq!(
            strip_generation_tags("{% generation -%}x{%+endgeneration+%}"),
            "{% if true -%}x{%+ endif +%}"
        );
        // Other statements are untouched (borrowed, no copy).
        assert!(matches!(
            strip_generation_tags("{% if generation %}{% endif %}"),
            std::borrow::Cow::Borrowed(_)
        ));
        // Whitespace parity: the stripped block renders as if the tags were absent.
        let msgs = vec![serde_json::json!({"role": "user", "content": "hi"})];
        let with = "A\n    {%- generation %}\n  B{%- endgeneration %}\nC";
        let without = "A\n    {%- if true %}\n  B{%- endif %}\nC";
        assert_eq!(
            build_prompt(&msgs, None, with, "", "", None, None).unwrap(),
            build_prompt(&msgs, None, without, "", "", None, None).unwrap()
        );
    }

    #[test]
    fn loop_break_and_continue_are_supported() {
        let msgs = vec![serde_json::json!({"role": "user", "content": "hi"})];
        let tmpl = "{% for i in [1, 2, 3, 4] %}{% if i == 2 %}{% continue %}{% endif %}\
                    {% if i == 4 %}{% break %}{% endif %}{{ i }}{% endfor %}";
        assert_eq!(
            build_prompt(&msgs, None, tmpl, "", "", None, None).unwrap(),
            "13"
        );
    }

    // ---- r092-sp: the shipped official Bielik v3.0 template (templates/bielik.jinja) ----
    // Goldens: tests/fixtures/bielik30/*.hf.txt, rendered by gen_expected.py (jinja2 with HF's
    // environment and json.dumps `tojson`).

    fn bielik30_render(messages: &[serde_json::Value], enable_thinking: Option<bool>) -> String {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Pogoda dla miasta (°C)",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "Miasto, np. Kraków"}},
                    "required": ["city"]
                }
            }
        })];
        let now = chrono::DateTime::parse_from_rfc3339("2026-11-28T12:00:00+01:00").unwrap();
        let outcome = render_prompt_at(
            messages,
            Some(&tools),
            crate::model_manager::template::BIELIK_V30_TEMPLATE,
            "<|im_end|>",
            "<s>",
            &TemplateKwargs::from_enable_thinking(enable_thinking),
            None,
            now,
        );
        outcome.result.unwrap()
    }

    #[test]
    fn bielik30_tools_render_matches_hf_with_tojson_indent() {
        let msgs = [serde_json::json!({"role": "user", "content": "Jaka jest pogoda w Krakowie?"})];
        assert_eq!(
            bielik30_render(&msgs, Some(false)),
            include_str!("../tests/fixtures/bielik30/tools_thinking_off.hf.txt")
        );
        let msgs = [
            serde_json::json!({"role": "system", "content": "Jesteś pomocnym asystentem."}),
            serde_json::json!({"role": "user", "content": "Pogoda w Gdańsku?"}),
        ];
        assert_eq!(
            bielik30_render(&msgs, Some(true)),
            include_str!("../tests/fixtures/bielik30/system_tools_thinking_on.hf.txt")
        );
    }

    #[test]
    fn the_shipped_bielik_template_is_the_upstream_file() {
        use sha2::Digest as _;
        let t = crate::model_manager::template::BIELIK_V30_TEMPLATE;
        // R7: the full sha256 of the upstream file (bielik-tools
        // `tools/bielik_advanced_chat_template.jinja`), checked when it was copied.
        let digest = sha2::Sha256::digest(t.as_bytes());
        let hex = digest.iter().fold(String::new(), |mut s, b| {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
            s
        });
        assert_eq!(
            hex,
            "8c6f17d9778354605e5e300c98704fd44f4d0bcbd23b08b0a59db05f54efd78c"
        );
        assert_eq!(t.len(), 5213);
        assert!(t.starts_with("{#- Control tags (<|im_start|>, <|im_end|>, <think>"));
        assert!(t.contains("{{- \"<think>\\n\\n</think>\\n\\n\"}}"));
    }

    #[test]
    fn tojson_honours_hf_keyword_arguments() {
        let render = |expr: &str, v: serde_json::Value| {
            let mut env = Environment::new();
            env.add_filter("tojson", tojson_py);
            env.render_str(
                &format!("{{{{ v | {expr} }}}}"),
                minijinja::context! { v => v },
            )
        };
        let v = serde_json::json!({"b": [1, 2], "a": "zażółć", "e": {}, "f": []});
        // No keyword: unchanged (spaced separators, one line, raw UTF-8).
        assert_eq!(
            render("tojson", v.clone()).unwrap(),
            r#"{"b": [1, 2], "a": "zażółć", "e": {}, "f": []}"#
        );
        assert_eq!(
            render("tojson(indent=2)", v.clone()).unwrap(),
            "{\n  \"b\": [\n    1,\n    2\n  ],\n  \"a\": \"zażółć\",\n  \"e\": {},\n  \"f\": []\n}"
        );
        assert_eq!(
            render("tojson(sort_keys=true, separators=(',', ':'))", v.clone()).unwrap(),
            r#"{"a":"zażółć","b":[1,2],"e":{},"f":[]}"#
        );
        assert_eq!(
            render("tojson(ensure_ascii=true)", serde_json::json!("ż😀")).unwrap(),
            // `"ż😀"`, built from parts so no tool rewrites the escapes.
            format!("\"{0}u017c{0}ud83d{0}ude00\"", '\\')
        );
        assert_eq!(
            render("tojson(indent=none)", serde_json::json!([1])).unwrap(),
            "[1]"
        );
        // An unknown keyword is still an error.
        assert!(render("tojson(indnet=4)", v).is_err());
    }

    #[test]
    fn stock_bielik31_template_now_compiles() {
        assert!(BIELIK31.contains("{%- generation %}") && BIELIK31.contains("{%- break -%}"));
        let msgs = vec![serde_json::json!({"role": "user", "content": "hi"})];
        build_prompt(&msgs, None, BIELIK31, "<|im_end|>", "<s>", None, None).unwrap();
    }

    #[test]
    fn bielik31_golden_a_plain() {
        let msgs =
            vec![serde_json::json!({"role": "user", "content": "Co przedstawia polskie godło?"})];
        assert_same_text(
            &bielik_render(&msgs, None),
            include_str!("../tests/fixtures/bielik31/a_plain.hf.txt"),
        );
    }

    #[test]
    fn bielik31_golden_b_system_user() {
        let msgs = vec![
            serde_json::json!({"role": "system", "content": "Odpowiadaj krótko, po polsku."}),
            serde_json::json!({"role": "user", "content": "Jak masz na imię?"}),
        ];
        assert_same_text(
            &bielik_render(&msgs, None),
            include_str!("../tests/fixtures/bielik31/b_system_user.hf.txt"),
        );
    }

    #[test]
    fn bielik31_golden_c_multiturn() {
        let msgs = vec![
            serde_json::json!({"role": "user", "content": "Cześć!"}),
            serde_json::json!({"role": "assistant", "content": "Dzień dobry! W czym mogę pomóc?"}),
            serde_json::json!({"role": "user", "content": "Podaj stolicę Polski."}),
            serde_json::json!({"role": "assistant", "content": "Warszawa."}),
            serde_json::json!({"role": "user", "content": "A Francji?"}),
        ];
        assert_same_text(
            &bielik_render(&msgs, None),
            include_str!("../tests/fixtures/bielik31/c_multiturn.hf.txt"),
        );
    }

    #[test]
    fn bielik31_golden_d_tools_user() {
        let msgs = vec![serde_json::json!({"role": "user", "content": "Jaka pogoda w Krakowie?"})];
        let tools = vec![bielik_weather_tool()];
        assert_same_text(
            &bielik_render(&msgs, Some(&tools)),
            include_str!("../tests/fixtures/bielik31/d_tools_user.hf.txt"),
        );
    }

    #[test]
    fn bielik31_golden_e_toolcall_history() {
        let msgs = vec![
            serde_json::json!({"role": "user", "content": "Jaka pogoda w Krakowie?"}),
            serde_json::json!({"role": "assistant", "content": "", "tool_calls": [{"id": "call_1",
                "type": "function", "function": {"name": "get_weather",
                "arguments": "{\"city\": \"Krakow\"}"}}]}),
            serde_json::json!({"role": "tool", "tool_call_id": "call_1", "content": "12C, deszcz"}),
            serde_json::json!({"role": "user", "content": "Dzięki. A czy brać parasol?"}),
        ];
        let tools = vec![bielik_weather_tool()];
        assert_same_text(
            &bielik_render(&msgs, Some(&tools)),
            include_str!("../tests/fixtures/bielik31/e_toolcall_history.hf.txt"),
        );
    }

    #[test]
    fn bielik31_golden_e_through_the_text_path_normalisation() {
        // The real request shape: `content: null` beside tool_calls, arguments as a JSON
        // string — normalised by messages_to_template_values (D3 empty content, U3 object
        // arguments rendered by the template's own `tojson`).
        let messages: Vec<crate::handlers::chat::ChatMessage> =
            serde_json::from_value(serde_json::json!([
                {"role": "user", "content": "Jaka pogoda w Krakowie?"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1",
                    "type": "function", "function": {"name": "get_weather",
                    "arguments": "{\"city\":\"Krakow\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "12C, deszcz"},
                {"role": "user", "content": "Dzięki. A czy brać parasol?"}
            ]))
            .unwrap();
        let msgs = crate::handlers::chat::messages_to_template_values(&messages);
        let tools = vec![bielik_weather_tool()];
        assert_same_text(
            &bielik_render(&msgs, Some(&tools)),
            include_str!("../tests/fixtures/bielik31/e_toolcall_history.hf.txt"),
        );
    }

    #[test]
    fn from_json_passes_structured_values_through() {
        let msgs = vec![serde_json::json!({"role": "user", "content": "hi",
            "a": "{\"k\": 1}", "b": {"k": 2}})];
        let tmpl = "{{ (messages[0].a | from_json).k }}{{ (messages[0].b | from_json).k }}";
        assert_eq!(
            build_prompt(&msgs, None, tmpl, "", "", None, None).unwrap(),
            "12"
        );
    }

    // ---- R1: history arguments as a mapping that renders as the client's string ----

    fn args_history(raw: &str) -> Vec<serde_json::Value> {
        vec![
            serde_json::json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1",
            "type": "function", "function": {"name": "f", "arguments": raw}}]}),
        ]
    }

    fn render_args(raw: &str, tmpl: &str) -> String {
        build_prompt(&args_history(raw), None, tmpl, "", "", None, None).unwrap()
    }

    const ARGS: &str = "messages[0].tool_calls[0].function.arguments";

    #[test]
    fn bare_printed_arguments_are_the_client_string_verbatim() {
        // gpt-oss harmony (`{{- tool_call.arguments }}`, no tojson on purpose).
        let raw = r#"{"ok": true, "n": null,"big":12345678901234567890 , "s":"Kraków"}"#;
        assert_eq!(render_args(raw, &format!("{{{{- {ARGS} }}}}")), raw);
        assert_eq!(render_args(raw, &format!("{{{{ {ARGS}|string }}}}")), raw);
        assert_eq!(
            render_args(raw, &format!("{{{{ 'a' ~ {ARGS} }}}}")),
            format!("a{raw}")
        );
        let gpt_oss = "{%- for m in messages %}{%- for tool_call in m.tool_calls %}\
            <|message|>{{- tool_call.function.arguments }}<|call|>{%- endfor %}{%- endfor %}";
        let raw = r#"{"ok": true, "n": null}"#;
        assert_eq!(
            render_args(raw, gpt_oss),
            format!("<|message|>{raw}<|call|>")
        );
    }

    #[test]
    fn history_arguments_behave_as_a_mapping() {
        let raw = r#"{"ok": true, "n": null, "city": "Hanoi"}"#;
        assert_eq!(
            render_args(
                raw,
                &format!("{{% for k, v in {ARGS}|items %}}{{{{ k }}}}={{{{ v }}}};{{% endfor %}}")
            ),
            "ok=True;n=None;city=Hanoi;"
        );
        assert_eq!(
            render_args(
                raw,
                &format!("{{% for k, v in {ARGS}.items() %}}{{{{ k }}}};{{% endfor %}}")
            ),
            "ok;n;city;"
        );
        assert_eq!(
            render_args(raw, &format!("{{{{ {ARGS}|tojson }}}}")),
            r#"{"ok": true, "n": null, "city": "Hanoi"}"#
        );
        assert_eq!(
            render_args(
                raw,
                &format!("{{{{ {ARGS} is mapping }}}}|{{{{ {ARGS} is string }}}}")
            ),
            "True|False"
        );
        assert_eq!(
            render_args(
                raw,
                &format!(
                    "{{{{ {ARGS}.city }}}}{{{{ {ARGS}['ok'] }}}}{{{{ 'n' in {ARGS} }}}}{{{{ {ARGS}|length }}}}"
                )
            ),
            "HanoiTrueTrue3"
        );
        // Qwen3-Coder: `arguments|from_json` on the mapping passes it through.
        assert_eq!(
            render_args(raw, &format!("{{{{ ({ARGS}|from_json).city }}}}")),
            "Hanoi"
        );
    }

    #[test]
    fn non_object_argument_strings_stay_strings() {
        // `""` left this list in R6: an empty string is now an empty mapping (below).
        for raw in ["not json", "[1, 2]", "\"x\""] {
            assert_eq!(
                render_args(raw, &format!("{{{{ {ARGS} is string }}}}:{{{{ {ARGS} }}}}")),
                format!("True:{raw}")
            );
        }
    }

    // ---- R6: empty / whitespace-only arguments are an empty mapping ----

    /// Qwen3.5/3.6 stock fragment (`tool_call.arguments|items`).
    const QWEN35_ARGS: &str = "{%- for m in messages %}{%- for tool_call in m.tool_calls %}\
        {%- if tool_call.function is defined %}{%- set tool_call = tool_call.function %}{%- endif %}\
        {{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\
        {%- if tool_call.arguments is defined %}\
        {%- for args_name, args_value in tool_call.arguments|items %}\
        {{- '<parameter=' + args_name + '>\\n' }}{{- args_value | string }}{{- '\\n</parameter>\\n' }}\
        {%- endfor %}{%- endif %}{{- '</function>\\n</tool_call>' }}{%- endfor %}{%- endfor %}";

    /// Qwen3-Coder stock fragment (`tool_call.arguments | from_json`, then `|items`).
    const QWEN3_CODER_ARGS: &str = "{%- for m in messages %}{%- for tool_call in m.tool_calls %}\
        {%- if tool_call.function is defined %}{%- set tool_call = tool_call.function %}{%- endif %}\
        {{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\
        {%- if tool_call.arguments is defined %}\
        {%- set arguments = tool_call.arguments | from_json %}\
        {%- for args_name, args_value in arguments|items %}\
        {{- '<parameter=' + args_name + '>\\n' }}{{- args_value | string }}{{- '\\n</parameter>\\n' }}\
        {%- endfor %}{%- endif %}{{- '</function>\\n</tool_call>' }}{%- endfor %}{%- endfor %}";

    #[test]
    fn empty_arguments_render_as_no_parameters_on_qwen_templates() {
        for raw in ["", " ", "\n", " \t\r\n "] {
            for tmpl in [QWEN35_ARGS, QWEN3_CODER_ARGS] {
                assert_eq!(
                    render_args(raw, tmpl),
                    "<tool_call>\n<function=f>\n</function>\n</tool_call>",
                    "raw = {raw:?}"
                );
            }
        }
        // The same fragments still render a real object's parameters.
        for tmpl in [QWEN35_ARGS, QWEN3_CODER_ARGS] {
            assert_eq!(
                render_args(r#"{"city": "Hanoi"}"#, tmpl),
                "<tool_call>\n<function=f>\n<parameter=city>\nHanoi\n</parameter>\n</function>\n</tool_call>"
            );
        }
    }

    #[test]
    fn empty_arguments_are_an_empty_mapping_printing_the_client_bytes() {
        for raw in ["", "  ", "\n"] {
            assert_eq!(
                render_args(
                    raw,
                    &format!(
                        "{{{{ {ARGS} is mapping }}}}|{{{{ {ARGS} is string }}}}|{{{{ {ARGS}|length }}}}|{{{{ {ARGS}|tojson }}}}|[{{{{ {ARGS} }}}}]"
                    )
                ),
                format!("True|False|0|{{}}|[{raw}]"),
                "raw = {raw:?}"
            );
            // Behaviour changes pinned (review R3): an empty mapping is falsy — a
            // whitespace-only string used to be truthy — and no longer equals `""`.
            assert_eq!(
                render_args(
                    raw,
                    &format!(
                        "{{% if {ARGS} %}}truthy{{% else %}}falsy{{% endif %}}|{{{{ {ARGS} == '' }}}}"
                    )
                ),
                "falsy|False",
                "raw = {raw:?}"
            );
        }
    }

    #[test]
    fn only_json_whitespace_makes_arguments_empty() {
        // NBSP (and other non-JSON whitespace) is not JSON whitespace: the string stays a string.
        for raw in ["\u{a0}", " \u{a0}\n", "\u{2003}"] {
            assert_eq!(
                render_args(raw, &format!("{{{{ {ARGS} is string }}}}:{{{{ {ARGS} }}}}")),
                format!("True:{raw}"),
                "raw = {raw:?}"
            );
        }
    }

    // ---- N1: one retry with string arguments when the mapping render fails ----

    fn outcome_for(messages: &[serde_json::Value], tmpl: &str) -> RenderOutcome {
        let now = chrono::DateTime::parse_from_rfc3339("2026-11-28T12:00:00+01:00").unwrap();
        render_prompt_at(
            messages,
            None,
            tmpl,
            "",
            "",
            &TemplateKwargs::default(),
            None,
            now,
        )
    }

    /// A template that concatenates `arguments` as a string (a type error for string + map).
    fn concat_template() -> String {
        format!("{{{{ 'x' + {ARGS} }}}}")
    }

    #[test]
    fn string_concatenating_template_renders_with_the_client_string() {
        let raw = r#"{"city":"Kraków", "n": 12345678901234567890}"#;
        let outcome = outcome_for(&args_history(raw), &concat_template());
        assert_eq!(outcome.renders, 2);
        assert!(outcome.used_string_arguments());
        assert_eq!(outcome.result.unwrap(), format!("x{raw}"));
        // R6's empty mapping is rescued the same way.
        let outcome = outcome_for(&args_history(" "), &concat_template());
        assert_eq!(outcome.result.unwrap(), "x ");
        // The public path returns the same prompt.
        assert_eq!(
            build_prompt_for_model(
                "n1-test-public-path",
                &args_history(raw),
                None,
                &concat_template(),
                "",
                "",
                &TemplateKwargs::default(),
            )
            .unwrap(),
            format!("x{raw}")
        );
    }

    #[test]
    fn unrelated_failure_returns_its_first_error_after_at_most_two_renders() {
        let outcome = outcome_for(
            &args_history(r#"{"a": 1}"#),
            "{{ raise_exception('boom') }}",
        );
        assert_eq!(outcome.renders, 2);
        assert!(!outcome.used_string_arguments());
        let err = outcome.result.unwrap_err().to_string();
        assert!(err.contains("boom"), "{err}");
        // The first render's error is the one reported, not the retry's.
        let tmpl = format!(
            "{{% if {ARGS} is mapping %}}{{{{ raise_exception('first') }}}}\
             {{% else %}}{{{{ raise_exception('second') }}}}{{% endif %}}"
        );
        let err = outcome_for(&args_history(r#"{"a": 1}"#), &tmpl)
            .result
            .unwrap_err()
            .to_string();
        assert!(err.contains("first") && !err.contains("second"), "{err}");
    }

    #[test]
    fn no_retry_without_a_mapping() {
        // Non-object arguments, and no tool calls at all: one render, its error.
        for msgs in [
            args_history("not json"),
            vec![serde_json::json!({"role": "user", "content": "hi"})],
        ] {
            let outcome = outcome_for(&msgs, "{{ raise_exception('boom') }}");
            assert_eq!(outcome.renders, 1);
            assert!(outcome.result.unwrap_err().to_string().contains("boom"));
        }
        // A template that does not compile is not rendered at all.
        let outcome = outcome_for(&args_history(r#"{"a": 1}"#), "{% if %}");
        assert_eq!(outcome.renders, 0);
        assert!(outcome.result.is_err());
    }

    #[test]
    fn mapping_template_takes_the_first_render() {
        let outcome = outcome_for(&args_history(r#"{"city": "Hanoi"}"#), QWEN35_ARGS);
        assert_eq!(outcome.renders, 1);
        assert_eq!(
            outcome.result.unwrap(),
            "<tool_call>\n<function=f>\n<parameter=city>\nHanoi\n</parameter>\n</function>\n</tool_call>"
        );
    }

    #[test]
    fn string_arguments_warn_is_logged_once_per_model() {
        let warned = Mutex::new(HashSet::new());
        let retried = || outcome_for(&args_history(r#"{"a": 1}"#), &concat_template());
        let (first, logged) = finish_render(retried(), Some("model-a"), &warned);
        assert!(first.is_ok() && logged, "first request logs");
        let (second, logged) = finish_render(retried(), Some("model-a"), &warned);
        assert!(second.is_ok() && !logged, "second request does not");
        let (_, logged) = finish_render(retried(), Some("model-b"), &warned);
        assert!(logged, "another model logs its own");
        // A first-render success or a failed retry never logs.
        let plain = outcome_for(&args_history(r#"{"a": 1}"#), QWEN35_ARGS);
        let (_, logged) = finish_render(plain, Some("model-c"), &warned);
        let failed = outcome_for(&args_history(r#"{"a": 1}"#), "{{ raise_exception('x') }}");
        let (_, logged_failed) = finish_render(failed, Some("model-c"), &warned);
        assert!(!logged && !logged_failed);
        let set = warned.lock().unwrap();
        assert_eq!(set.len(), 2);
        assert!(!set.contains("model-c"));
    }

    #[test]
    fn public_path_warns_once_under_the_model_id() {
        // Review R1: through `build_prompt_for_model` and the process-wide set. The id is
        // unique to this test, so parallel tests cannot touch its entry.
        let id = "n1-review-r1-public-path-model";
        let call = || {
            build_prompt_for_model_logged(
                id,
                &args_history(r#"{"a": 1}"#),
                None,
                &concat_template(),
                "",
                "",
                &TemplateKwargs::default(),
            )
        };
        assert!(!string_arguments_warned_for(id));
        let (first, logged) = call();
        assert_eq!(first.unwrap(), r#"x{"a": 1}"#);
        assert!(logged, "the first request logs");
        // Keyed by the model id, not "unknown".
        assert!(string_arguments_warned_for(id));
        let (second, logged) = call();
        assert!(second.is_ok() && !logged, "the second request does not");
    }
}
