//! `POST /v1/responses` — the `OpenAI` Responses API, as a thin adapter over
//! [`chat_completions`](super::chat::chat_completions).
//!
//! The Responses API is what newer `OpenAI` clients speak (the official SDKs' default
//! `client.responses.create`, Codex-style agents, …). It is a different *shape* over the same
//! thing a chat completion does, so this module does not run a second inference path:
//!
//! 1. [`to_chat_request`] rewrites the request into a `/v1/chat/completions` body
//!    (`input` items → `messages`, flat `tools` → nested `tools`, `text.format` →
//!    `response_format`, `reasoning.effort` → `reasoning_effort`, `max_output_tokens` →
//!    `max_completion_tokens`).
//! 2. The existing chat handler runs it, unchanged — so model lookup, on-demand load, admission,
//!    sampling defaults, reasoning parsers, tool-call dialects, structured output, metrics, and
//!    every error envelope are the chat path's, byte for byte.
//! 3. The answer is rewritten back: a `chat.completion` becomes a `response` object
//!    ([`chat_completion_to_response`]); a `chat.completion.chunk` stream becomes the Responses
//!    event stream ([`StreamTranslator`]) with typed, numbered events.
//!
//! The server is **stateless**: `previous_response_id`, `conversation`, `background` and
//! stored-item `item_reference`s are refused with a 400 rather than silently dropped, and every
//! response says `store: false`. Clients resend the history each turn (as Codex-style agents do
//! with `store: false`). Built-in hosted tools (`web_search`, `file_search`, …) are refused too —
//! only `function` tools exist here.

use std::collections::VecDeque;
use std::convert::Infallible;

use axum::{
    Json,
    body::Body,
    extract::State,
    http::{StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
};
use futures_util::StreamExt as _;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::chat::{ChatRequest, chat_completions, next_response_seq, unix_now};
use super::error::{JsonBody, openai_error, openai_error_with_param, unsupported_param};
use crate::app_state::AppState;

/// Largest chat answer the adapter will buffer to translate (a completion is bounded by the
/// token cap long before this).
const MAX_UPSTREAM_BODY: usize = 64 * 1024 * 1024;

/// Chat-completions extension fields a Responses client may send as-is (the same extensions
/// the chat route documents); anything else unknown is ignored, like on the chat route.
const PASSTHROUGH: &[&str] = &[
    "top_k",
    "repetition_penalty",
    "seed",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "chat_template_kwargs",
    "enable_thinking",
    "thinking_budget_tokens",
    "thinking_token_budget",
];

// ── Request ──────────────────────────────────────────────────────────────────

/// Incoming `POST /v1/responses` body. Most fields stay raw JSON so the adapter, not serde,
/// words the 400 for a wrong shape (and names the field).
#[derive(Debug, Deserialize)]
pub struct ResponsesRequest {
    /// Model id, as on the chat route.
    pub model: String,
    /// A string (one user turn) or an array of input items.
    #[serde(default)]
    pub input: Option<Value>,
    /// System prompt, prepended as a `system` message.
    #[serde(default)]
    pub instructions: Option<Value>,
    /// `true` → the Responses event stream.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Generation cap (`max_completion_tokens` on the chat route).
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Flat function tools: `{"type":"function","name":…,"parameters":…}`.
    #[serde(default)]
    pub tools: Option<Value>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// `{"effort": …}`; `summary` is accepted and ignored.
    #[serde(default)]
    pub reasoning: Option<Value>,
    /// `{"format": {"type": "text" | "json_object" | "json_schema", …}}`.
    #[serde(default)]
    pub text: Option<Value>,
    // Stateful features this server does not have → explicit 400s, never silent drops.
    #[serde(default)]
    pub previous_response_id: Option<Value>,
    #[serde(default)]
    pub conversation: Option<Value>,
    #[serde(default)]
    pub background: Option<bool>,
    /// Every other field: the chat extensions in [`PASSTHROUGH`] are forwarded, the rest ignored.
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// A request the adapter refuses: becomes the standard 400 envelope.
#[derive(Debug, PartialEq, Eq)]
pub struct AdapterError {
    pub message: String,
    pub param: Option<String>,
    /// `unsupported_parameter` is built through the shared helper; everything else is
    /// `invalid_request_error` with this machine code.
    pub code: &'static str,
}

impl AdapterError {
    fn invalid(param: &str, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            param: Some(param.to_owned()),
            code: "invalid_request",
        }
    }

    fn unsupported(param: &str, why: &str) -> Self {
        Self {
            message: why.to_owned(),
            param: Some(param.to_owned()),
            code: "unsupported_parameter",
        }
    }

    fn into_http(self) -> Response {
        if self.code == "unsupported_parameter" {
            return unsupported_param(self.param.as_deref().unwrap_or("input"), &self.message);
        }
        openai_error_with_param(
            StatusCode::BAD_REQUEST,
            self.message,
            "invalid_request_error",
            Some(self.code),
            self.param.as_deref(),
        )
    }
}

/// The request fields echoed back on the `response` object.
#[derive(Debug, Clone)]
pub struct Echo {
    model: String,
    instructions: Option<String>,
    max_output_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    tools: Value,
    tool_choice: Value,
    text: Value,
    reasoning: Value,
    metadata: Value,
    user: Value,
}

impl Echo {
    fn from_request(req: &ResponsesRequest) -> Self {
        Self {
            model: req.model.clone(),
            instructions: req
                .instructions
                .as_ref()
                .and_then(Value::as_str)
                .map(str::to_owned),
            max_output_tokens: req.max_output_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            tools: req
                .tools
                .clone()
                .filter(Value::is_array)
                .unwrap_or(json!([])),
            tool_choice: req.tool_choice.clone().unwrap_or(json!("auto")),
            text: req
                .text
                .clone()
                .filter(Value::is_object)
                .unwrap_or(json!({"format": {"type": "text"}})),
            reasoning: req
                .reasoning
                .clone()
                .filter(Value::is_object)
                .unwrap_or(json!({"effort": null, "summary": null})),
            metadata: req
                .rest
                .get("metadata")
                .filter(|m| m.is_object())
                .cloned()
                .unwrap_or(json!({})),
            user: req.rest.get("user").cloned().unwrap_or(Value::Null),
        }
    }

    /// The `response` object around `output`/`usage`.
    fn response(&self, ids: &Ids, status: &str, output: &[Value], usage: Option<&Value>) -> Value {
        json!({
            "id": ids.response,
            "object": "response",
            "created_at": ids.created_at,
            "status": status,
            "error": null,
            "incomplete_details": null,
            "instructions": self.instructions,
            "max_output_tokens": self.max_output_tokens,
            "model": self.model,
            "output": output,
            // The model may emit several calls in one turn; the server does not cap them.
            "parallel_tool_calls": true,
            "previous_response_id": null,
            "reasoning": self.reasoning,
            "store": false,
            "temperature": self.temperature,
            "text": self.text,
            "tool_choice": self.tool_choice,
            "tools": self.tools,
            "top_p": self.top_p,
            "truncation": "disabled",
            "usage": usage,
            "user": self.user,
            "metadata": self.metadata,
        })
    }
}

/// Process-unique ids for one response and its items.
#[derive(Debug, Clone)]
pub struct Ids {
    response: String,
    suffix: String,
    created_at: u64,
}

impl Ids {
    fn new() -> Self {
        let created_at = unix_now();
        let suffix = format!("{created_at:x}{:06x}", next_response_seq());
        Self {
            response: format!("resp_{suffix}"),
            suffix,
            created_at,
        }
    }

    fn item(&self, prefix: &str, n: usize) -> String {
        format!("{prefix}_{}{n:02x}", self.suffix)
    }
}

// ── Request translation ──────────────────────────────────────────────────────

/// Rewrite a Responses request into a `/v1/chat/completions` body. Pure: no I/O, no state.
pub fn to_chat_request(req: &ResponsesRequest, stream: bool) -> Result<Value, AdapterError> {
    if req
        .previous_response_id
        .as_ref()
        .is_some_and(|v| !v.is_null())
    {
        return Err(AdapterError::unsupported(
            "previous_response_id",
            "this server is stateless and stores no responses; resend the conversation in `input`",
        ));
    }
    if req.conversation.as_ref().is_some_and(|v| !v.is_null()) {
        return Err(AdapterError::unsupported(
            "conversation",
            "this server is stateless and has no stored conversations; resend them in `input`",
        ));
    }
    if req.background == Some(true) {
        return Err(AdapterError::unsupported(
            "background",
            "background responses need stored state; run the request in the foreground",
        ));
    }

    let mut messages = Vec::new();
    match &req.instructions {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => {
            if !s.is_empty() {
                messages.push(json!({"role": "system", "content": s}));
            }
        }
        Some(_) => {
            return Err(AdapterError::invalid(
                "instructions",
                "`instructions` must be a string",
            ));
        }
    }
    match &req.input {
        None | Some(Value::Null) => {
            return Err(AdapterError::invalid("input", "`input` is required"));
        }
        Some(input) => messages.extend(input_to_messages(input)?),
    }
    if messages.is_empty() {
        return Err(AdapterError::invalid("input", "`input` must not be empty"));
    }

    let mut chat = Map::new();
    chat.insert("model".into(), Value::String(req.model.clone()));
    chat.insert("messages".into(), Value::Array(messages));
    chat.insert("stream".into(), Value::Bool(stream));
    if stream {
        // The final response object carries `usage`; ask the chat path for it.
        chat.insert("stream_options".into(), json!({"include_usage": true}));
    }
    if let Some(n) = req.max_output_tokens {
        chat.insert("max_completion_tokens".into(), json!(n));
    }
    if let Some(t) = req.temperature {
        chat.insert("temperature".into(), json!(t));
    }
    if let Some(p) = req.top_p {
        chat.insert("top_p".into(), json!(p));
    }
    for key in PASSTHROUGH {
        if let Some(v) = req.rest.get(*key).filter(|v| !v.is_null()) {
            chat.insert((*key).to_owned(), v.clone());
        }
    }

    if let Some(tools) = convert_tools(req.tools.as_ref())? {
        chat.insert("tools".into(), Value::Array(tools));
    }
    if let Some(choice) = convert_tool_choice(req.tool_choice.as_ref())? {
        chat.insert("tool_choice".into(), choice);
    }
    if let Some(fmt) = convert_text_format(req.text.as_ref())? {
        chat.insert("response_format".into(), fmt);
    }
    if let Some(effort) = convert_reasoning(req.reasoning.as_ref())? {
        chat.insert("reasoning_effort".into(), effort);
    }
    Ok(Value::Object(chat))
}

/// `input`: a string, or an array of items (messages, function calls and their outputs,
/// reasoning items we drop).
fn input_to_messages(input: &Value) -> Result<Vec<Value>, AdapterError> {
    let items = match input {
        Value::String(s) => return Ok(vec![json!({"role": "user", "content": s})]),
        Value::Array(items) => items,
        _ => {
            return Err(AdapterError::invalid(
                "input",
                "`input` must be a string or an array of items",
            ));
        }
    };
    let mut out: Vec<Value> = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let at = format!("input[{i}]");
        let Some(obj) = item.as_object() else {
            return Err(AdapterError::invalid(
                &at,
                "each input item must be an object",
            ));
        };
        let kind = obj.get("type").and_then(Value::as_str);
        match kind {
            None | Some("message") => out.push(convert_message(obj, &at)?),
            Some("function_call") => {
                let call = json!({
                    "id": required_str(obj, "call_id", &at)?,
                    "type": "function",
                    "function": {
                        "name": required_str(obj, "name", &at)?,
                        "arguments": arguments_string(obj.get("arguments")),
                    },
                });
                // A response's calls follow its text in one assistant turn: fold them in.
                match out.last_mut() {
                    Some(last)
                        if last["role"] == "assistant" && last.get("tool_call_id").is_none() =>
                    {
                        match last.get_mut("tool_calls").and_then(Value::as_array_mut) {
                            Some(calls) => calls.push(call),
                            None => last["tool_calls"] = json!([call]),
                        }
                    }
                    _ => out
                        .push(json!({"role": "assistant", "content": null, "tool_calls": [call]})),
                }
            }
            Some("function_call_output") => out.push(json!({
                "role": "tool",
                "tool_call_id": required_str(obj, "call_id", &at)?,
                "content": output_text(obj.get("output")),
            })),
            // Prior reasoning is not fed back: chat templates have no slot for it.
            Some("reasoning") => {}
            Some("item_reference") => {
                return Err(AdapterError::unsupported(
                    &at,
                    "item_reference needs stored responses; send the item itself",
                ));
            }
            Some(_) => {
                return Err(AdapterError::unsupported(
                    &at,
                    "this input item type is not supported (messages, function_call and \
                     function_call_output are)",
                ));
            }
        }
    }
    Ok(out)
}

fn required_str<'a>(
    obj: &'a Map<String, Value>,
    key: &str,
    at: &str,
) -> Result<&'a str, AdapterError> {
    obj.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            AdapterError::invalid(&format!("{at}.{key}"), format!("`{key}` is required"))
        })
}

/// `arguments` is a JSON *string* in both APIs; tolerate a client that sends the object.
fn arguments_string(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => "{}".to_owned(),
        Some(other) => other.to_string(),
    }
}

/// A `function_call_output.output`: a string, or a list of text parts.
fn output_text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<String>(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

/// One `message` item (or a bare `{role, content}`) → one chat message.
fn convert_message(obj: &Map<String, Value>, at: &str) -> Result<Value, AdapterError> {
    let role = obj
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| AdapterError::invalid(&format!("{at}.role"), "`role` is required"))?;
    // Unknown roles fall through to the chat path's own role validation (a 400 naming it).
    let content = match obj.get("content") {
        None | Some(Value::Null) => Value::String(String::new()),
        Some(Value::String(s)) => Value::String(s.clone()),
        Some(Value::Array(parts)) => convert_parts(parts, at)?,
        Some(_) => {
            return Err(AdapterError::invalid(
                &format!("{at}.content"),
                "`content` must be a string or an array of parts",
            ));
        }
    };
    Ok(json!({"role": role, "content": content}))
}

/// Content parts → a plain string when text-only (what chat templates want), else the chat
/// multimodal array.
fn convert_parts(parts: &[Value], at: &str) -> Result<Value, AdapterError> {
    let mut chat_parts: Vec<Value> = Vec::new();
    let mut has_image = false;
    for (j, part) in parts.iter().enumerate() {
        let here = format!("{at}.content[{j}]");
        match part.get("type").and_then(Value::as_str) {
            Some("input_text" | "output_text" | "text") => {
                let text = part.get("text").and_then(Value::as_str).unwrap_or_default();
                chat_parts.push(json!({"type": "text", "text": text}));
            }
            Some("refusal") => {
                let text = part
                    .get("refusal")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                chat_parts.push(json!({"type": "text", "text": text}));
            }
            Some("input_image") => {
                // `image_url` is a URL / data URL string here (chat nests it in an object).
                let url = part
                    .get("image_url")
                    .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)));
                let Some(url) = url else {
                    return Err(AdapterError::unsupported(
                        &here,
                        "only `image_url` images are supported (not `file_id`)",
                    ));
                };
                has_image = true;
                chat_parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
            }
            _ => {
                return Err(AdapterError::unsupported(
                    &here,
                    "this content part type is not supported (input_text, output_text and \
                     input_image are)",
                ));
            }
        }
    }
    if has_image {
        return Ok(Value::Array(chat_parts));
    }
    let text: String = chat_parts
        .iter()
        .filter_map(|p| p["text"].as_str())
        .collect();
    Ok(Value::String(text))
}

/// Flat function tools → the nested chat shape. `None` = no tools.
fn convert_tools(tools: Option<&Value>) -> Result<Option<Vec<Value>>, AdapterError> {
    let list = match tools {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(list)) => list,
        Some(_) => return Err(AdapterError::invalid("tools", "`tools` must be an array")),
    };
    if list.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(list.len());
    for (i, tool) in list.iter().enumerate() {
        let at = format!("tools[{i}]");
        let Some(obj) = tool.as_object() else {
            return Err(AdapterError::invalid(&at, "each tool must be an object"));
        };
        if obj.get("type").and_then(Value::as_str) != Some("function") {
            return Err(AdapterError::unsupported(
                &at,
                "only `function` tools are supported (hosted tools such as web_search, \
                 file_search and code_interpreter need services this server does not run)",
            ));
        }
        // Already nested (a chat-shaped tool)? pass it through.
        if obj.get("function").is_some_and(Value::is_object) {
            out.push(tool.clone());
            continue;
        }
        let name = required_str(obj, "name", &at)?;
        let mut f = Map::new();
        f.insert("name".into(), Value::String(name.to_owned()));
        for key in ["description", "parameters", "strict"] {
            if let Some(v) = obj.get(key).filter(|v| !v.is_null()) {
                f.insert(key.to_owned(), v.clone());
            }
        }
        out.push(json!({"type": "function", "function": Value::Object(f)}));
    }
    Ok(Some(out))
}

/// `tool_choice`: `"auto"|"none"|"required"` pass through; `{type:"function",name}` nests.
fn convert_tool_choice(choice: Option<&Value>) -> Result<Option<Value>, AdapterError> {
    match choice {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(Value::String(s.clone()))),
        Some(Value::Object(o)) if o.get("type").and_then(Value::as_str) == Some("function") => {
            if o.get("function").is_some_and(Value::is_object) {
                return Ok(Some(Value::Object(o.clone())));
            }
            let name = required_str(o, "name", "tool_choice")?;
            Ok(Some(
                json!({"type": "function", "function": {"name": name}}),
            ))
        }
        Some(_) => Err(AdapterError::unsupported(
            "tool_choice",
            "only \"auto\", \"none\", \"required\" and {\"type\":\"function\",\"name\":…} are supported",
        )),
    }
}

/// `text.format` → chat `response_format`. `None` = free text.
fn convert_text_format(text: Option<&Value>) -> Result<Option<Value>, AdapterError> {
    let Some(text) = text.filter(|t| !t.is_null()) else {
        return Ok(None);
    };
    let Some(text) = text.as_object() else {
        return Err(AdapterError::invalid("text", "`text` must be an object"));
    };
    let Some(format) = text.get("format").filter(|f| !f.is_null()) else {
        return Ok(None);
    };
    let Some(format) = format.as_object() else {
        return Err(AdapterError::invalid(
            "text.format",
            "`text.format` must be an object",
        ));
    };
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "json_object"}))),
        Some("json_schema") => {
            let Some(schema) = format.get("schema").filter(|s| s.is_object()) else {
                return Err(AdapterError::invalid(
                    "text.format.schema",
                    "`schema` is required for `json_schema`",
                ));
            };
            let mut js = Map::new();
            js.insert(
                "name".into(),
                format.get("name").cloned().unwrap_or(json!("response")),
            );
            js.insert("schema".into(), schema.clone());
            for key in ["description", "strict"] {
                if let Some(v) = format.get(key).filter(|v| !v.is_null()) {
                    js.insert(key.to_owned(), v.clone());
                }
            }
            Ok(Some(
                json!({"type": "json_schema", "json_schema": Value::Object(js)}),
            ))
        }
        _ => Err(AdapterError::unsupported(
            "text.format.type",
            "supported formats are `text`, `json_object` and `json_schema`",
        )),
    }
}

/// `reasoning.effort` → chat `reasoning_effort` (the chat path validates the word).
fn convert_reasoning(reasoning: Option<&Value>) -> Result<Option<Value>, AdapterError> {
    match reasoning {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(o)) => Ok(o.get("effort").filter(|e| !e.is_null()).cloned()),
        Some(_) => Err(AdapterError::invalid(
            "reasoning",
            "`reasoning` must be an object",
        )),
    }
}

// ── Non-streaming response ───────────────────────────────────────────────────

/// `usage` in the Responses shape, from a chat `usage` object.
fn convert_usage(chat_usage: &Value) -> Value {
    let n = |v: &Value| v.as_u64().unwrap_or(0);
    let input = n(&chat_usage["prompt_tokens"]);
    let output = n(&chat_usage["completion_tokens"]);
    json!({
        "input_tokens": input,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": output,
        "output_tokens_details": {
            "reasoning_tokens": n(&chat_usage["completion_tokens_details"]["reasoning_tokens"]),
        },
        "total_tokens": input + output,
    })
}

fn message_item(id: &str, text: &str, status: &str) -> Value {
    json!({
        "id": id,
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    })
}

fn reasoning_item(id: &str, text: &str) -> Value {
    json!({
        "id": id,
        "type": "reasoning",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": text}],
    })
}

fn function_call_item(id: &str, call_id: &str, name: &str, arguments: &str, status: &str) -> Value {
    json!({
        "id": id,
        "type": "function_call",
        "status": status,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    })
}

/// `(status, incomplete_reason)` for a chat `finish_reason`.
fn status_for(finish_reason: Option<&str>) -> (&'static str, Option<&'static str>) {
    match finish_reason {
        Some("length") => ("incomplete", Some("max_output_tokens")),
        Some("content_filter") => ("incomplete", Some("content_filter")),
        _ => ("completed", None),
    }
}

/// A buffered `chat.completion` → a `response` object.
pub fn chat_completion_to_response(chat: &Value, echo: &Echo, ids: &Ids) -> Value {
    let choice = &chat["choices"][0];
    let msg = &choice["message"];
    let mut output = Vec::new();

    if let Some(text) = msg["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
        output.push(reasoning_item(&ids.item("rs", output.len()), text));
    }
    let text = msg["content"].as_str().unwrap_or_default();
    let calls = msg["tool_calls"].as_array().map_or(&[][..], Vec::as_slice);
    if !text.is_empty() || (calls.is_empty() && output.is_empty()) {
        output.push(message_item(
            &ids.item("msg", output.len()),
            text,
            "completed",
        ));
    }
    for call in calls {
        output.push(function_call_item(
            &ids.item("fc", output.len()),
            call["id"].as_str().unwrap_or_default(),
            call["function"]["name"].as_str().unwrap_or_default(),
            call["function"]["arguments"].as_str().unwrap_or("{}"),
            "completed",
        ));
    }

    let (status, reason) = status_for(choice["finish_reason"].as_str());
    let usage = convert_usage(&chat["usage"]);
    let mut resp = echo.response(ids, status, &output, Some(&usage));
    if let Some(reason) = reason {
        resp["incomplete_details"] = json!({"reason": reason});
    }
    resp
}

// ── Streaming ────────────────────────────────────────────────────────────────

/// An item being streamed, not yet `output_item.done`.
#[derive(Debug)]
enum Open {
    Reasoning {
        id: String,
        index: usize,
        text: String,
    },
    Message {
        id: String,
        index: usize,
        text: String,
    },
    Call {
        id: String,
        index: usize,
        /// The chat stream's `tool_calls[].index`, which fragments are merged by.
        chat_index: u64,
        call_id: String,
        name: String,
        arguments: String,
    },
}

/// Turns the chat route's `chat.completion.chunk` frames into Responses events.
///
/// Pure and synchronous: feed it each frame's `data:` text with [`Self::on_data`], collect the
/// events (each a JSON object whose `type` is also the SSE event name, already numbered).
#[derive(Debug)]
pub struct StreamTranslator {
    echo: Echo,
    ids: Ids,
    seq: u64,
    /// Finished items by output index (`None` while still open).
    items: Vec<Option<Value>>,
    /// At most one text item (reasoning or message) plus any number of calls, in open order.
    open: Vec<Open>,
    finish_reason: Option<String>,
    usage: Option<Value>,
    /// A mid-stream error frame: `(code, message, envelope type)`.
    error: Option<(String, String, String)>,
    finished: bool,
}

impl StreamTranslator {
    pub fn new(echo: Echo, ids: Ids) -> Self {
        Self {
            echo,
            ids,
            seq: 0,
            items: Vec::new(),
            open: Vec::new(),
            finish_reason: None,
            usage: None,
            error: None,
            finished: false,
        }
    }

    /// Whether the terminal event has been produced.
    pub fn finished(&self) -> bool {
        self.finished
    }

    fn emit(&mut self, out: &mut Vec<Value>, mut ev: Value) {
        ev["sequence_number"] = json!(self.seq);
        self.seq += 1;
        out.push(ev);
    }

    /// `response.created` + `response.in_progress`.
    pub fn start(&mut self) -> Vec<Value> {
        let mut out = Vec::new();
        let resp = self.echo.response(&self.ids, "in_progress", &[], None);
        self.emit(
            &mut out,
            json!({"type": "response.created", "response": resp.clone()}),
        );
        self.emit(
            &mut out,
            json!({"type": "response.in_progress", "response": resp}),
        );
        out
    }

    fn next_index(&mut self) -> usize {
        self.items.push(None);
        self.items.len() - 1
    }

    /// Close the open reasoning/message item (calls stay open until the end).
    fn close_text(&mut self, out: &mut Vec<Value>) {
        let Some(pos) = self
            .open
            .iter()
            .position(|o| matches!(o, Open::Reasoning { .. } | Open::Message { .. }))
        else {
            return;
        };
        let item = self.open.remove(pos);
        self.close(item, out);
    }

    fn close(&mut self, item: Open, out: &mut Vec<Value>) {
        match item {
            Open::Message { id, index, text } => {
                self.emit(
                    out,
                    json!({"type": "response.output_text.done", "item_id": id,
                        "output_index": index, "content_index": 0, "text": text,
                        "logprobs": []}),
                );
                self.emit(
                    out,
                    json!({"type": "response.content_part.done", "item_id": id,
                        "output_index": index, "content_index": 0,
                        "part": {"type": "output_text", "text": text, "annotations": []}}),
                );
                let done = message_item(&id, &text, "completed");
                self.finish_item(index, done, out);
            }
            Open::Reasoning { id, index, text } => {
                self.emit(
                    out,
                    json!({"type": "response.reasoning_text.done", "item_id": id,
                        "output_index": index, "content_index": 0, "text": text}),
                );
                let done = reasoning_item(&id, &text);
                self.finish_item(index, done, out);
            }
            Open::Call {
                id,
                index,
                call_id,
                name,
                arguments,
                ..
            } => {
                self.emit(
                    out,
                    json!({"type": "response.function_call_arguments.done", "item_id": id,
                        "output_index": index, "name": name, "arguments": arguments}),
                );
                let done = function_call_item(&id, &call_id, &name, &arguments, "completed");
                self.finish_item(index, done, out);
            }
        }
    }

    fn finish_item(&mut self, index: usize, item: Value, out: &mut Vec<Value>) {
        self.emit(
            out,
            json!({"type": "response.output_item.done", "output_index": index, "item": item.clone()}),
        );
        self.items[index] = Some(item);
    }

    fn open_message(&mut self, out: &mut Vec<Value>) {
        let index = self.next_index();
        let id = self.ids.item("msg", index);
        self.emit(
            out,
            json!({"type": "response.output_item.added", "output_index": index,
                "item": {"id": id, "type": "message", "status": "in_progress",
                         "role": "assistant", "content": []}}),
        );
        self.emit(
            out,
            json!({"type": "response.content_part.added", "item_id": id, "output_index": index,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []}}),
        );
        self.open.push(Open::Message {
            id,
            index,
            text: String::new(),
        });
    }

    fn open_reasoning(&mut self, out: &mut Vec<Value>) {
        let index = self.next_index();
        let id = self.ids.item("rs", index);
        self.emit(
            out,
            json!({"type": "response.output_item.added", "output_index": index,
                "item": {"id": id, "type": "reasoning", "summary": []}}),
        );
        self.open.push(Open::Reasoning {
            id,
            index,
            text: String::new(),
        });
    }

    fn text_delta(&mut self, reasoning: bool, delta: &str, out: &mut Vec<Value>) {
        let is_wanted = |o: &Open| {
            if reasoning {
                matches!(o, Open::Reasoning { .. })
            } else {
                matches!(o, Open::Message { .. })
            }
        };
        if !self.open.iter().any(is_wanted) {
            self.close_text(out);
            if reasoning {
                self.open_reasoning(out);
            } else {
                self.open_message(out);
            }
        }
        let Some(open) = self.open.iter_mut().find(|o| is_wanted(o)) else {
            return;
        };
        let (id, index) = match open {
            Open::Reasoning { id, index, text } | Open::Message { id, index, text } => {
                text.push_str(delta);
                (id.clone(), *index)
            }
            Open::Call { .. } => return,
        };
        let kind = if reasoning {
            "response.reasoning_text.delta"
        } else {
            "response.output_text.delta"
        };
        self.emit(
            out,
            json!({"type": kind, "item_id": id, "output_index": index,
                "content_index": 0, "delta": delta}),
        );
        // The SDK models require `logprobs` on text deltas; this server has none to report.
        if !reasoning && let Some(ev) = out.last_mut() {
            ev["logprobs"] = json!([]);
        }
    }

    fn call_delta(&mut self, call: &Value, out: &mut Vec<Value>) {
        let chat_index = call["index"].as_u64().unwrap_or(0);
        let name = call["function"]["name"].as_str().unwrap_or_default();
        let args = call["function"]["arguments"].as_str().unwrap_or_default();
        let known = self
            .open
            .iter()
            .any(|o| matches!(o, Open::Call { chat_index: c, .. } if *c == chat_index));
        if !known {
            self.close_text(out);
            let index = self.next_index();
            let id = self.ids.item("fc", index);
            let call_id = call["id"].as_str().unwrap_or_default().to_owned();
            self.emit(
                out,
                json!({"type": "response.output_item.added", "output_index": index,
                    "item": {"id": id, "type": "function_call", "status": "in_progress",
                             "call_id": call_id, "name": name, "arguments": ""}}),
            );
            self.open.push(Open::Call {
                id,
                index,
                chat_index,
                call_id,
                name: name.to_owned(),
                arguments: String::new(),
            });
        }
        if args.is_empty() {
            return;
        }
        let Some(Open::Call {
            id,
            index,
            arguments,
            ..
        }) = self
            .open
            .iter_mut()
            .find(|o| matches!(o, Open::Call { chat_index: c, .. } if *c == chat_index))
        else {
            return;
        };
        arguments.push_str(args);
        let (id, index) = (id.clone(), *index);
        self.emit(
            out,
            json!({"type": "response.function_call_arguments.delta", "item_id": id,
                "output_index": index, "delta": args}),
        );
    }

    /// One frame's `data:` text → events.
    pub fn on_data(&mut self, data: &str) -> Vec<Value> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        if data.trim() == "[DONE]" {
            self.complete(&mut out);
            return out;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return out;
        };
        // The chat stream's mid-stream failure: a bare error envelope.
        if let Some(err) = v.get("error").filter(|e| e.is_object()) {
            let code = err["code"].as_str().unwrap_or("server_error").to_owned();
            let message = err["message"]
                .as_str()
                .unwrap_or("inference error")
                .to_owned();
            let kind = err["type"].as_str().unwrap_or("server_error").to_owned();
            self.error = Some((code, message, kind));
            return out;
        }
        if let Some(usage) = v.get("usage").filter(|u| u.is_object()) {
            self.usage = Some(convert_usage(usage));
        }
        let choice = &v["choices"][0];
        if let Some(reason) = choice["finish_reason"].as_str() {
            self.finish_reason = Some(reason.to_owned());
        }
        let delta = &choice["delta"];
        if let Some(r) = delta["reasoning_content"]
            .as_str()
            .filter(|s| !s.is_empty())
        {
            self.text_delta(true, r, &mut out);
        }
        if let Some(c) = delta["content"].as_str().filter(|s| !s.is_empty()) {
            self.text_delta(false, c, &mut out);
        }
        if let Some(calls) = delta["tool_calls"].as_array() {
            for call in calls {
                self.call_delta(call, &mut out);
            }
        }
        out
    }

    /// The upstream ended without `[DONE]` (dropped connection, cancelled engine).
    pub fn on_upstream_end(&mut self) -> Vec<Value> {
        let mut out = Vec::new();
        if !self.finished {
            if self.error.is_none() {
                self.error = Some((
                    "stream_interrupted".to_owned(),
                    "the generation stream ended before it completed".to_owned(),
                    "server_error".to_owned(),
                ));
            }
            self.complete(&mut out);
        }
        out
    }

    /// Close everything and emit the terminal event.
    fn complete(&mut self, out: &mut Vec<Value>) {
        self.finished = true;
        // Close in output-index order so `output_item.done` events are monotonic.
        let mut open = std::mem::take(&mut self.open);
        open.sort_by_key(|o| match o {
            Open::Reasoning { index, .. }
            | Open::Message { index, .. }
            | Open::Call { index, .. } => *index,
        });
        for item in open {
            self.close(item, out);
        }
        if self.items.is_empty() && self.error.is_none() {
            // A model that said nothing still answers with one (empty) message.
            self.open_message(out);
            let open = std::mem::take(&mut self.open);
            for item in open {
                self.close(item, out);
            }
        }
        let output: Vec<Value> = self.items.iter().flatten().cloned().collect();
        if let Some((code, message, kind)) = self.error.clone() {
            self.emit(
                out,
                json!({"type": "error", "code": code, "message": message, "param": null}),
            );
            let mut resp = self
                .echo
                .response(&self.ids, "failed", &output, self.usage.as_ref());
            resp["error"] = json!({"code": response_error_code(&code, &kind), "message": message});
            self.emit(out, json!({"type": "response.failed", "response": resp}));
            return;
        }
        let (status, reason) = status_for(self.finish_reason.as_deref());
        let mut resp = self
            .echo
            .response(&self.ids, status, &output, self.usage.as_ref());
        let kind = if let Some(reason) = reason {
            resp["incomplete_details"] = json!({"reason": reason});
            "response.incomplete"
        } else {
            "response.completed"
        };
        self.emit(out, json!({"type": kind, "response": resp}));
    }
}

/// `response.error.code` is a closed set in the `OpenAI` SDK models (a code outside it makes a
/// strict client throw while parsing the event), so the chat path's finer codes map onto it.
/// The standalone `error` event just before keeps the original code.
fn response_error_code(code: &str, kind: &str) -> &'static str {
    match (kind, code) {
        ("invalid_request_error", _) => "invalid_prompt",
        (
            _,
            "pool_exhausted" | "device_at_capacity" | "server_overloaded" | "insufficient_memory",
        ) => "rate_limit_exceeded",
        _ => "server_error",
    }
}

/// One SSE frame from the chat stream.
#[derive(Debug, PartialEq, Eq)]
enum Frame {
    Data(String),
    /// A comment-only frame (keep-alive).
    Comment,
}

/// Pull every complete frame (terminated by a blank line) off the front of `buf`.
fn drain_frames(buf: &mut Vec<u8>) -> Vec<Frame> {
    let mut frames = Vec::new();
    while let Some(end) = buf.windows(2).position(|w| w == b"\n\n") {
        let raw: Vec<u8> = buf.drain(..end + 2).collect();
        let text = String::from_utf8_lossy(&raw[..end]);
        let mut data: Vec<&str> = Vec::new();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                data.push(rest.strip_prefix(' ').unwrap_or(rest));
            }
        }
        if data.is_empty() {
            frames.push(Frame::Comment);
        } else {
            frames.push(Frame::Data(data.join("\n")));
        }
    }
    frames
}

fn to_sse(ev: &Value) -> Event {
    let name = ev["type"].as_str().unwrap_or("message");
    Event::default().event(name).data(ev.to_string())
}

/// Everything the SSE pump carries between polls.
struct Pump {
    upstream: axum::body::BodyDataStream,
    buf: Vec<u8>,
    tr: StreamTranslator,
    out: VecDeque<Event>,
}

// ── Handler ──────────────────────────────────────────────────────────────────

/// `POST /v1/responses`.
pub async fn responses(
    State(state): State<AppState>,
    JsonBody(req): JsonBody<ResponsesRequest>,
) -> Response {
    let stream = req.stream.unwrap_or(false);
    let chat_body = match to_chat_request(&req, stream) {
        Ok(b) => b,
        Err(e) => return e.into_http(),
    };
    let chat_req: ChatRequest = match serde_json::from_value(chat_body) {
        Ok(r) => r,
        Err(e) => {
            tracing::debug!(error = %e, "responses: translated request did not parse");
            return openai_error(
                StatusCode::BAD_REQUEST,
                "malformed request body: a field has the wrong type",
                "invalid_request_error",
                Some("invalid_body"),
            );
        }
    };
    let echo = Echo::from_request(&req);
    let ids = Ids::new();

    let upstream = chat_completions(State(state), JsonBody(chat_req)).await;
    let is_sse = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));
    // A refusal (4xx/5xx) is the chat route's own envelope: same shape on this route.
    if !upstream.status().is_success() || is_sse != stream {
        return upstream;
    }

    if !stream {
        return buffered(upstream.into_body(), &echo, &ids).await;
    }

    let mut tr = StreamTranslator::new(echo, ids);
    let out: VecDeque<Event> = tr.start().iter().map(to_sse).collect();
    let pump = Pump {
        upstream: upstream.into_body().into_data_stream(),
        buf: Vec::new(),
        tr,
        out,
    };
    let events = futures_util::stream::unfold(pump, |mut p| async move {
        loop {
            if let Some(ev) = p.out.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), p));
            }
            if p.tr.finished() {
                return None;
            }
            #[allow(clippy::single_match_else)]
            match p.upstream.next().await {
                Some(Ok(bytes)) => {
                    p.buf.extend_from_slice(&bytes);
                    for frame in drain_frames(&mut p.buf) {
                        match frame {
                            Frame::Comment => {
                                p.out.push_back(Event::default().comment("keep-alive"));
                            }
                            Frame::Data(d) => p.out.extend(p.tr.on_data(&d).iter().map(to_sse)),
                        }
                    }
                }
                Some(Err(_)) | None => {
                    let evs = p.tr.on_upstream_end();
                    p.out.extend(evs.iter().map(to_sse));
                }
            }
        }
    });
    Sse::new(events).into_response()
}

/// The non-streaming tail: read the `chat.completion`, answer with the `response`.
async fn buffered(body: Body, echo: &Echo, ids: &Ids) -> Response {
    let fail = || {
        openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal error: the completion could not be translated",
            "server_error",
            Some("response_translation_failed"),
        )
    };
    let Ok(bytes) = axum::body::to_bytes(body, MAX_UPSTREAM_BODY).await else {
        return fail();
    };
    let Ok(chat) = serde_json::from_slice::<Value>(&bytes) else {
        return fail();
    };
    Json(chat_completion_to_response(&chat, echo, ids)).into_response()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn req(v: Value) -> ResponsesRequest {
        serde_json::from_value(v).unwrap()
    }

    fn chat_of(v: Value) -> Value {
        to_chat_request(&req(v), false).unwrap()
    }

    fn err_of(v: Value) -> AdapterError {
        to_chat_request(&req(v), false).unwrap_err()
    }

    #[test]
    fn string_input_is_one_user_message() {
        let c = chat_of(json!({"model": "m", "input": "hi"}));
        assert_eq!(c["messages"], json!([{"role": "user", "content": "hi"}]));
        assert_eq!(c["stream"], false);
        assert!(c.get("stream_options").is_none());
    }

    #[test]
    fn instructions_become_a_leading_system_message() {
        let c = chat_of(json!({"model": "m", "instructions": "be brief", "input": "hi"}));
        assert_eq!(
            c["messages"][0],
            json!({"role": "system", "content": "be brief"})
        );
        assert_eq!(c["messages"][1]["role"], "user");
    }

    #[test]
    fn streaming_asks_the_chat_path_for_usage() {
        let c = to_chat_request(&req(json!({"model": "m", "input": "hi"})), true).unwrap();
        assert_eq!(c["stream"], true);
        assert_eq!(c["stream_options"]["include_usage"], true);
    }

    #[test]
    fn message_items_with_typed_parts_collapse_to_text() {
        let c = chat_of(json!({"model": "m", "input": [
            {"role": "developer", "content": "rules"},
            {"type": "message", "role": "user",
             "content": [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}]},
            {"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": "ok", "annotations": []}]},
        ]}));
        let m = c["messages"].as_array().unwrap();
        assert_eq!(m[0], json!({"role": "developer", "content": "rules"}));
        assert_eq!(m[1]["content"], "ab");
        assert_eq!(m[2], json!({"role": "assistant", "content": "ok"}));
    }

    #[test]
    fn images_keep_the_multimodal_array() {
        let c = chat_of(json!({"model": "m", "input": [{"role": "user", "content": [
            {"type": "input_text", "text": "what is this?"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
        ]}]}));
        assert_eq!(
            c["messages"][0]["content"],
            json!([
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ])
        );
    }

    #[test]
    fn image_by_file_id_is_refused() {
        let e = err_of(json!({"model": "m", "input": [{"role": "user", "content": [
            {"type": "input_image", "file_id": "file-1"}]}]}));
        assert_eq!(e.code, "unsupported_parameter");
        assert_eq!(e.param.as_deref(), Some("input[0].content[0]"));
    }

    #[test]
    fn function_calls_fold_into_the_preceding_assistant_turn() {
        let c = chat_of(json!({"model": "m", "input": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "checking"},
            {"type": "function_call", "call_id": "call_1", "name": "wx", "arguments": "{\"a\":1}"},
            {"type": "function_call", "call_id": "call_2", "name": "wx", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
            {"type": "function_call_output", "call_id": "call_2",
             "output": [{"type": "input_text", "text": "rain"}]},
        ]}));
        let m = c["messages"].as_array().unwrap();
        assert_eq!(m.len(), 4, "{m:?}");
        assert_eq!(m[1]["content"], "checking");
        assert_eq!(m[1]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(m[1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(m[1]["tool_calls"][0]["function"]["arguments"], "{\"a\":1}");
        assert_eq!(
            m[2],
            json!({"role": "tool", "tool_call_id": "call_1", "content": "sunny"})
        );
        assert_eq!(m[3]["content"], "rain");
    }

    #[test]
    fn a_call_after_a_tool_result_starts_a_new_assistant_turn() {
        let c = chat_of(json!({"model": "m", "input": [
            {"role": "user", "content": "x"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "r"},
            {"type": "function_call", "call_id": "c2", "name": "f", "arguments": "{}"},
        ]}));
        let m = c["messages"].as_array().unwrap();
        assert_eq!(m.len(), 4);
        assert_eq!(m[1]["content"], Value::Null);
        assert_eq!(m[3]["role"], "assistant");
        assert_eq!(m[3]["tool_calls"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn object_arguments_are_stringified() {
        let c = chat_of(json!({"model": "m", "input": [
            {"type": "function_call", "call_id": "c", "name": "f", "arguments": {"a": 1}}]}));
        assert_eq!(
            c["messages"][0]["tool_calls"][0]["function"]["arguments"],
            "{\"a\":1}"
        );
    }

    #[test]
    fn reasoning_items_are_dropped_and_references_refused() {
        let c = chat_of(json!({"model": "m", "input": [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"role": "user", "content": "hi"}]}));
        assert_eq!(c["messages"].as_array().unwrap().len(), 1);
        let e = err_of(json!({"model": "m", "input": [{"type": "item_reference", "id": "x"}]}));
        assert_eq!(e.code, "unsupported_parameter");
        let e = err_of(json!({"model": "m", "input": [{"type": "web_search_call"}]}));
        assert_eq!(e.param.as_deref(), Some("input[0]"));
    }

    #[test]
    fn missing_call_id_names_the_field() {
        let e = err_of(json!({"model": "m", "input": [
            {"type": "function_call_output", "output": "x"}]}));
        assert_eq!(e.param.as_deref(), Some("input[0].call_id"));
        assert_eq!(e.code, "invalid_request");
    }

    #[test]
    fn stateful_features_are_refused_not_dropped() {
        for (field, value) in [
            ("previous_response_id", json!("resp_1")),
            ("conversation", json!("conv_1")),
            ("background", json!(true)),
        ] {
            let mut body = json!({"model": "m", "input": "hi"});
            body[field] = value;
            let e = err_of(body);
            assert_eq!(e.code, "unsupported_parameter", "{field}");
            assert_eq!(e.param.as_deref(), Some(field));
        }
        // null / false are the defaults, not requests.
        let c = chat_of(json!({"model": "m", "input": "hi",
            "previous_response_id": null, "background": false, "conversation": null}));
        assert_eq!(c["messages"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn missing_or_empty_input_is_a_400() {
        assert_eq!(
            err_of(json!({"model": "m"})).param.as_deref(),
            Some("input")
        );
        assert_eq!(
            err_of(json!({"model": "m", "input": []})).param.as_deref(),
            Some("input")
        );
        assert_eq!(
            err_of(json!({"model": "m", "input": 5})).param.as_deref(),
            Some("input")
        );
        assert_eq!(
            err_of(json!({"model": "m", "input": "x", "instructions": 5}))
                .param
                .as_deref(),
            Some("instructions")
        );
    }

    #[test]
    fn flat_tools_are_nested_and_hosted_tools_refused() {
        let c = chat_of(json!({"model": "m", "input": "hi", "tools": [
            {"type": "function", "name": "wx", "description": "d",
             "parameters": {"type": "object"}, "strict": true}]}));
        assert_eq!(
            c["tools"][0],
            json!({"type": "function", "function": {"name": "wx", "description": "d",
                "parameters": {"type": "object"}, "strict": true}})
        );
        let e = err_of(json!({"model": "m", "input": "hi", "tools": [{"type": "web_search"}]}));
        assert_eq!(e.code, "unsupported_parameter");
        assert_eq!(e.param.as_deref(), Some("tools[0]"));
        let e = err_of(json!({"model": "m", "input": "hi", "tools": [{"type": "function"}]}));
        assert_eq!(e.param.as_deref(), Some("tools[0].name"));
        // An empty list is no tools.
        assert!(
            chat_of(json!({"model": "m", "input": "hi", "tools": []}))
                .get("tools")
                .is_none()
        );
    }

    #[test]
    fn tool_choice_forms() {
        let t = |choice: Value| {
            chat_of(json!({"model": "m", "input": "hi", "tool_choice": choice}))["tool_choice"]
                .clone()
        };
        assert_eq!(t(json!("required")), "required");
        assert_eq!(
            t(json!({"type": "function", "name": "wx"})),
            json!({"type": "function", "function": {"name": "wx"}})
        );
        let e = err_of(json!({"model": "m", "input": "hi",
            "tool_choice": {"type": "allowed_tools", "tools": []}}));
        assert_eq!(e.param.as_deref(), Some("tool_choice"));
    }

    #[test]
    fn text_format_maps_to_response_format() {
        let f = |fmt: Value| {
            chat_of(json!({"model": "m", "input": "hi", "text": {"format": fmt}}))
                .get("response_format")
                .cloned()
        };
        assert_eq!(f(json!({"type": "text"})), None);
        assert_eq!(
            f(json!({"type": "json_object"})),
            Some(json!({"type": "json_object"}))
        );
        assert_eq!(
            f(
                json!({"type": "json_schema", "name": "p", "schema": {"type": "object"}, "strict": true})
            ),
            Some(json!({"type": "json_schema", "json_schema":
                {"name": "p", "schema": {"type": "object"}, "strict": true}}))
        );
        let e = err_of(
            json!({"model": "m", "input": "hi", "text": {"format": {"type": "json_schema"}}}),
        );
        assert_eq!(e.param.as_deref(), Some("text.format.schema"));
        let e = err_of(json!({"model": "m", "input": "hi", "text": {"format": {"type": "xml"}}}));
        assert_eq!(e.param.as_deref(), Some("text.format.type"));
    }

    #[test]
    fn sampling_reasoning_and_extensions_carry_over() {
        let c = chat_of(json!({"model": "m", "input": "hi", "max_output_tokens": 77,
            "temperature": 0.2, "top_p": 0.9, "reasoning": {"effort": "low", "summary": "auto"},
            "top_k": 40, "seed": 7, "store": true, "metadata": {"a": "b"}, "unknown_thing": 1}));
        assert_eq!(c["max_completion_tokens"], 77);
        assert!((c["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-6);
        assert_eq!(c["reasoning_effort"], "low");
        assert_eq!(c["top_k"], 40);
        assert_eq!(c["seed"], 7);
        for k in [
            "store",
            "metadata",
            "unknown_thing",
            "reasoning",
            "max_output_tokens",
        ] {
            assert!(c.get(k).is_none(), "{k} leaked into the chat body");
        }
        // The translated body must itself be a valid chat request.
        let _: ChatRequest = serde_json::from_value(c).unwrap();
    }

    fn echo() -> Echo {
        Echo::from_request(&req(json!({"model": "m", "input": "hi"})))
    }

    #[test]
    fn plain_completion_becomes_a_message_response() {
        let chat = json!({"choices": [{"message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
                      "completion_tokens_details": {"reasoning_tokens": 1}}});
        let r = chat_completion_to_response(&chat, &echo(), &Ids::new());
        assert_eq!(r["object"], "response");
        assert_eq!(r["status"], "completed");
        assert_eq!(r["store"], false);
        assert_eq!(r["output"][0]["type"], "message");
        assert_eq!(r["output"][0]["content"][0]["text"], "hello");
        assert_eq!(r["usage"]["input_tokens"], 3);
        assert_eq!(r["usage"]["output_tokens"], 2);
        assert_eq!(r["usage"]["total_tokens"], 5);
        assert_eq!(r["usage"]["output_tokens_details"]["reasoning_tokens"], 1);
    }

    #[test]
    fn reasoning_and_tool_calls_become_their_own_items_in_order() {
        let chat = json!({"choices": [{"message": {"role": "assistant", "content": null,
            "reasoning_content": "hmm",
            "tool_calls": [{"id": "call_a", "type": "function",
                "function": {"name": "wx", "arguments": "{\"c\":\"Oslo\"}"}}]},
            "finish_reason": "tool_calls"}], "usage": {}});
        let r = chat_completion_to_response(&chat, &echo(), &Ids::new());
        let kinds: Vec<_> = r["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["type"].clone())
            .collect();
        assert_eq!(kinds, [json!("reasoning"), json!("function_call")]);
        assert_eq!(r["output"][0]["content"][0]["text"], "hmm");
        assert_eq!(r["output"][1]["call_id"], "call_a");
        assert_eq!(r["output"][1]["arguments"], "{\"c\":\"Oslo\"}");
        assert_eq!(r["status"], "completed");
        // ids are unique within the response
        let ids: std::collections::HashSet<_> = r["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["id"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(ids.len(), 2);
    }

    #[test]
    fn length_is_incomplete_and_empty_output_still_has_a_message() {
        let chat = json!({"choices": [{"message": {"role": "assistant", "content": ""},
            "finish_reason": "length"}], "usage": {}});
        let r = chat_completion_to_response(&chat, &echo(), &Ids::new());
        assert_eq!(r["status"], "incomplete");
        assert_eq!(r["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(r["output"].as_array().unwrap().len(), 1);
    }

    // ── streaming ──

    fn translate(frames: &[&str]) -> Vec<Value> {
        let mut t = StreamTranslator::new(echo(), Ids::new());
        let mut evs = t.start();
        for f in frames {
            evs.extend(t.on_data(f));
        }
        evs
    }

    fn types(evs: &[Value]) -> Vec<&str> {
        evs.iter().map(|e| e["type"].as_str().unwrap()).collect()
    }

    #[allow(clippy::needless_pass_by_value)]
    fn chunk(delta: Value, finish: Value) -> String {
        json!({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}).to_string()
    }

    #[test]
    fn text_stream_event_order_and_numbering() {
        let evs = translate(&[
            &chunk(json!({"role": "assistant"}), Value::Null),
            &chunk(json!({"content": "Hel"}), Value::Null),
            &chunk(json!({"content": "lo"}), Value::Null),
            &chunk(json!({}), json!("stop")),
            &json!({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}})
                .to_string(),
            "[DONE]",
        ]);
        assert_eq!(
            types(&evs),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        for (i, e) in evs.iter().enumerate() {
            assert_eq!(e["sequence_number"], i, "sequence_number must count 0..");
        }
        assert_eq!(evs[6]["text"], "Hello");
        let done = evs.last().unwrap();
        assert_eq!(done["response"]["status"], "completed");
        assert_eq!(done["response"]["output"][0]["content"][0]["text"], "Hello");
        assert_eq!(done["response"]["usage"]["input_tokens"], 4);
    }

    #[test]
    fn reasoning_then_text_close_in_order() {
        let evs = translate(&[
            &chunk(json!({"reasoning_content": "th"}), Value::Null),
            &chunk(json!({"reasoning_content": "ink"}), Value::Null),
            &chunk(json!({"content": "ans"}), Value::Null),
            &chunk(json!({}), json!("stop")),
            "[DONE]",
        ]);
        let t = types(&evs);
        let rd = t
            .iter()
            .position(|x| *x == "response.reasoning_text.done")
            .unwrap();
        let ma = t
            .iter()
            .rposition(|x| *x == "response.output_item.added")
            .unwrap();
        assert!(
            rd < ma,
            "reasoning item closes before the message opens: {t:?}"
        );
        let out = evs.last().unwrap()["response"]["output"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(out[0]["type"], "reasoning");
        assert_eq!(out[0]["content"][0]["text"], "think");
        assert_eq!(out[1]["type"], "message");
        assert_eq!(evs[ma]["output_index"], 1);
    }

    #[test]
    fn tool_call_stream_emits_argument_events_and_completes() {
        let evs = translate(&[
            &chunk(
                json!({"tool_calls": [{"index": 0, "id": "call_z", "type": "function",
                    "function": {"name": "wx", "arguments": "{\"c\":1}"}}]}),
                Value::Null,
            ),
            &chunk(json!({}), json!("tool_calls")),
            "[DONE]",
        ]);
        assert_eq!(
            types(&evs)[2..],
            [
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        let out = &evs.last().unwrap()["response"]["output"][0];
        assert_eq!(out["call_id"], "call_z");
        assert_eq!(out["name"], "wx");
        assert_eq!(out["arguments"], "{\"c\":1}");
    }

    #[test]
    fn fragmented_tool_arguments_merge_by_index() {
        let evs = translate(&[
            &chunk(
                json!({"tool_calls": [{"index": 0, "id": "c0", "function": {"name": "a", "arguments": "{\"x\""}}]}),
                Value::Null,
            ),
            &chunk(
                json!({"tool_calls": [{"index": 1, "id": "c1", "function": {"name": "b", "arguments": "{}"}}]}),
                Value::Null,
            ),
            &chunk(
                json!({"tool_calls": [{"index": 0, "function": {"arguments": ":1}"}}]}),
                Value::Null,
            ),
            "[DONE]",
        ]);
        let out = evs.last().unwrap()["response"]["output"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0]["arguments"], "{\"x\":1}");
        assert_eq!(out[1]["name"], "b");
        // done events come out in output-index order
        let done_idx: Vec<_> = evs
            .iter()
            .filter(|e| e["type"] == "response.output_item.done")
            .map(|e| e["output_index"].as_u64().unwrap())
            .collect();
        assert_eq!(done_idx, [0, 1]);
    }

    #[test]
    fn length_finish_is_response_incomplete() {
        let evs = translate(&[
            &chunk(json!({"content": "x"}), Value::Null),
            &chunk(json!({}), json!("length")),
            "[DONE]",
        ]);
        let last = evs.last().unwrap();
        assert_eq!(last["type"], "response.incomplete");
        assert_eq!(
            last["response"]["incomplete_details"]["reason"],
            "max_output_tokens"
        );
    }

    #[test]
    fn midstream_error_is_error_then_response_failed() {
        let err =
            json!({"error": {"message": "boom", "type": "server_error", "code": "pool_exhausted"}});
        let evs = translate(&[
            &chunk(json!({"content": "par"}), Value::Null),
            &err.to_string(),
            &chunk(json!({}), json!("error")),
            "[DONE]",
        ]);
        let t = types(&evs);
        assert_eq!(t[t.len() - 2..], ["error", "response.failed"]);
        let last = evs.last().unwrap();
        assert_eq!(last["response"]["status"], "failed");
        assert_eq!(last["response"]["error"]["code"], "rate_limit_exceeded");
        assert_eq!(last["response"]["error"]["message"], "boom");
        // the standalone `error` event keeps the precise code
        assert_eq!(evs[evs.len() - 2]["code"], "pool_exhausted");
        // the partial text is closed and kept
        assert_eq!(last["response"]["output"][0]["content"][0]["text"], "par");
    }

    #[test]
    fn upstream_dropping_without_done_fails_the_response() {
        let mut t = StreamTranslator::new(echo(), Ids::new());
        t.start();
        t.on_data(&chunk(json!({"content": "x"}), Value::Null));
        let evs = t.on_upstream_end();
        assert_eq!(evs.last().unwrap()["type"], "response.failed");
        assert_eq!(
            evs.last().unwrap()["response"]["error"]["code"],
            "server_error"
        );
        assert_eq!(evs[evs.len() - 2]["code"], "stream_interrupted");
        assert!(t.finished());
        assert!(
            t.on_upstream_end().is_empty(),
            "terminal event is emitted once"
        );
        assert!(t.on_data("[DONE]").is_empty());
    }

    #[test]
    fn empty_generation_still_yields_one_message() {
        let evs = translate(&[&chunk(json!({"role": "assistant"}), Value::Null), "[DONE]"]);
        let out = evs.last().unwrap()["response"]["output"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["content"][0]["text"], "");
    }

    #[test]
    fn frame_splitter_handles_split_chunks_comments_and_multibyte() {
        let mut buf = Vec::new();
        let whole = "data: {\"a\":\"żółw\"}\n\n: keep-alive\n\ndata: [DONE]\n\n"
            .as_bytes()
            .to_vec();
        let mut frames = Vec::new();
        // feed one byte at a time: a frame must never be cut inside a UTF-8 sequence
        for b in whole {
            buf.push(b);
            frames.extend(drain_frames(&mut buf));
        }
        assert_eq!(
            frames,
            [
                Frame::Data("{\"a\":\"żółw\"}".into()),
                Frame::Comment,
                Frame::Data("[DONE]".into()),
            ]
        );
        assert!(buf.is_empty());
    }
}
