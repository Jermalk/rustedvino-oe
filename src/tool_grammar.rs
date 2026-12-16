//! Grammar-enforced tool calls for a forcing `tool_choice` (`"required"` or a named
//! function).
//!
//! Without this, a forcing `tool_choice` is only a steering instruction in the prompt
//! (`ToolChoice::steer` in `handlers/chat.rs`). A small model can still answer in prose,
//! misspell the function name, or emit arguments that do not match the tool's
//! `parameters` schema. With it, the engine's structured-output backend (xgrammar,
//! bundled in `OpenVINO` `GenAI`) masks every token that would leave the tool-call
//! format, so the reply is a well-formed call of an offered tool.
//!
//! [`forced_tool_call_grammar`] builds a complete xgrammar *structural tag*,
//! `{"type": "structural_tag", "format": …}`, as JSON. The bridge hands it to
//! `StructuredOutputConfig::structural_tags_config` as the plain-string alternative, which
//! `GenAI` passes to xgrammar verbatim (measured: unlike its typed alternatives, it does
//! not add the `structural_tag` wrapper itself, and a bare `format` object is refused with
//! `Structural tag's type must be a string "structural_tag"`). Shape of `format` for the
//! default `<tool_call>` dialect:
//!
//! ```text
//! or(
//!   sequence( tag("<think>", any_text, "</think>"), regex(\s*), CALLS ),
//!   CALLS
//! )
//! CALLS = triggered_tags(trigger "<tool_call>", one tag per tool, at_least_one)
//! ```
//!
//! `at_least_one` makes the output *start* with a call (measured against xgrammar:
//! no prose before it), so a model with a `<think>` reasoning parser gets an optional
//! `<think>…</think>` block in front explicitly, and a prompt whose template already
//! opened `<think>` gets a required `…</think>` instead. Any other model gets `CALLS`
//! alone. After the first call, text and further calls are allowed
//! (parallel calls stay possible); every later `<tool_call>` is constrained too.
//!
//! Dialects:
//! - [`ModelFamily::Default`] (`<tool_call>{"name": …, "arguments": …}</tool_call>`):
//!   the function name is fixed by the tag and the arguments are constrained by the
//!   tool's `parameters` JSON Schema.
//! - [`ModelFamily::QwenCoder`] (`<tool_call><function=NAME><parameter=…>`): the
//!   wrapper and the function name are enforced; parameter bodies are free text.
//!   xgrammar's `qwen_xml_parameter` format was rejected on purpose: its values
//!   cannot contain a newline, `<` or `>`, so a coder model could not write code into a
//!   `content` parameter.
//! - Mistral, gpt-oss (harmony) and LFM2 get `None`: their calls are delimited by
//!   special tokens or headers the grammar cannot see reliably. They keep the
//!   steering instruction only.

use crate::model_manager::ReasoningParser;
use crate::prompt_builder::{ModelFamily, ReasoningSplit};
use serde_json::{Value, json};

/// The `<tool_call>` trigger both supported dialects open a call with.
const TRIGGER: &str = "<tool_call>";

/// The structural-tag JSON (`{"type": "structural_tag", "format": …}`) that forces a tool call, or `None` when the dialect is not
/// supported or no usable tool is offered.
///
/// `tools` are the request's (normalised) `OpenAI` tool objects, either
/// `{"type": "function", "function": {…}}` or a bare `{"name": …}`. `only` restricts
/// the call to one function (`tool_choice: {"type": "function", …}`); `None` allows
/// every offered tool (`tool_choice: "required"`). `reasoning` says whether the output
/// starts inside an open `<think>` block (then a `…</think>` must come first) and whether
/// the model has a `<think>` reasoning parser (then an optional block may come first).
#[must_use]
pub fn forced_tool_call_grammar(
    family: ModelFamily,
    tools: &[Value],
    only: Option<&str>,
    reasoning: ReasoningSplit,
) -> Option<String> {
    let tag: fn(&str, &Value) -> Value = match family {
        ModelFamily::Default => default_tag,
        ModelFamily::QwenCoder => |name, _| qwen_coder_tag(name),
        ModelFamily::Mistral | ModelFamily::GptOss | ModelFamily::Lfm2 => return None,
    };
    let tags: Vec<Value> = tool_functions(tools)
        .filter(|(name, _)| only.is_none_or(|o| o == *name))
        .map(|(name, params)| tag(name, params))
        .collect();
    if tags.is_empty() {
        return None;
    }
    let calls = json!({
        "type": "triggered_tags",
        "triggers": [TRIGGER],
        "tags": tags,
        "at_least_one": true,
        "stop_after_first": false,
    });
    let ws = json!({"type": "regex", "pattern": "\\s*"});
    let thinks = matches!(
        reasoning.parser,
        Some(ReasoningParser::Qwen3 | ReasoningParser::GptOss)
    );
    let format = if reasoning.starts_in_thinking {
        // The template opened `<think>`: finish the thought, then call.
        json!({"type": "sequence", "elements": [think_block(""), ws, calls]})
    } else if thinks {
        // A thinking model may still open its own `<think>` block before the call.
        json!({"type": "or", "elements": [
            {"type": "sequence", "elements": [think_block("<think>"), ws, calls.clone()]},
            calls,
        ]})
    } else {
        // No `<think>` branch for a model without one: a model that wandered into it
        // without ever having learned `</think>` would ramble to max_tokens (measured with
        // a random-logits model under GenAI).
        calls
    };
    Some(json!({"type": "structural_tag", "format": format}).to_string())
}

/// A free-text reasoning block ending at `</think>`; `begin` is `<think>` or empty
/// (when the prompt already opened it).
fn think_block(begin: &str) -> Value {
    json!({"type": "tag", "begin": begin, "content": {"type": "any_text"}, "end": "</think>"})
}

/// `<tool_call>\n{"name": "NAME", "arguments": <schema-constrained object>}\n</tool_call>`
/// — the layout the default dialect's chat templates teach and the parser reads.
fn default_tag(name: &str, params: &Value) -> Value {
    // serde_json escapes the name exactly as a JSON string; the tag begin is literal.
    let quoted = Value::String(name.to_owned()).to_string();
    json!({
        "type": "tag",
        "begin": format!("{TRIGGER}\n{{\"name\": {quoted}, \"arguments\": "),
        "content": {"type": "json_schema", "json_schema": arguments_schema(params)},
        "end": "}\n</tool_call>",
    })
}

/// `<tool_call>\n<function=NAME>\n … </function>\n</tool_call>` with a free body.
fn qwen_coder_tag(name: &str) -> Value {
    json!({
        "type": "tag",
        "begin": format!("{TRIGGER}\n<function={name}>\n"),
        "content": {"type": "any_text"},
        "end": "</function>\n</tool_call>",
    })
}

/// The schema the call's `arguments` must match. `arguments` is always a JSON object,
/// so a missing, empty or non-object `parameters` becomes "any object"; a declared
/// object schema is used as given.
fn arguments_schema(params: &Value) -> Value {
    match params {
        Value::Object(m) if !m.is_empty() => {
            let mut schema = m.clone();
            // An object schema with no `properties` and no `additionalProperties` would
            // be read by xgrammar's strict mode as "no properties allowed", i.e. only
            // `{}`. A tool declaring just `{"type": "object"}` means "any object".
            if !schema.contains_key("properties") && !schema.contains_key("additionalProperties") {
                schema.insert("additionalProperties".to_owned(), Value::Bool(true));
            }
            Value::Object(schema)
        }
        _ => json!({"type": "object", "additionalProperties": true}),
    }
}

/// `(name, parameters)` of each function tool, first occurrence of a name only.
fn tool_functions(tools: &[Value]) -> impl Iterator<Item = (&str, &Value)> {
    let mut seen = std::collections::HashSet::new();
    tools.iter().filter_map(move |t| {
        let f = t.get("function").filter(|f| f.is_object()).unwrap_or(t);
        let name = f.get("name")?.as_str().filter(|n| !n.is_empty())?;
        seen.insert(name)
            .then(|| (name, f.get("parameters").unwrap_or(&Value::Null)))
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn weather() -> Value {
        json!({"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                "required": ["city"]}}})
    }

    /// The `format` object of a built structural tag (checking the wrapper on the way).
    fn parse(s: &str) -> Value {
        let mut v: Value = serde_json::from_str(s).unwrap();
        assert_eq!(v["type"], "structural_tag");
        v["format"].take()
    }

    /// The `triggered_tags` element (the last alternative / last sequence element).
    fn calls(format: &Value) -> &Value {
        match format["type"].as_str().unwrap() {
            "or" => &format["elements"][1],
            "sequence" => &format["elements"][2],
            "triggered_tags" => format,
            other => panic!("unexpected root {other}"),
        }
    }

    #[test]
    fn default_dialect_forces_a_schema_checked_call() {
        let g = forced_tool_call_grammar(
            ModelFamily::Default,
            &[weather()],
            None,
            ReasoningSplit::new(Some(ReasoningParser::Qwen3), false),
        )
        .unwrap();
        let f = parse(&g);
        assert_eq!(f["type"], "or");
        let c = calls(&f);
        assert_eq!(c["type"], "triggered_tags");
        assert_eq!(c["triggers"], json!(["<tool_call>"]));
        assert_eq!(c["at_least_one"], true);
        assert_eq!(c["stop_after_first"], false);
        let tag = &c["tags"][0];
        assert_eq!(
            tag["begin"],
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        );
        assert_eq!(tag["end"], "}\n</tool_call>");
        assert_eq!(tag["content"]["type"], "json_schema");
        assert_eq!(tag["content"]["json_schema"]["required"], json!(["city"]));
        // The thinking alternative carries the same calls element.
        let think = &f["elements"][0];
        assert_eq!(think["elements"][0]["begin"], "<think>");
        assert_eq!(think["elements"][0]["end"], "</think>");
        assert_eq!(&think["elements"][2], c);
    }

    #[test]
    fn model_without_reasoning_parser_gets_no_think_branch() {
        for parser in [
            None,
            Some(ReasoningParser::Mistral),
            Some(ReasoningParser::Phi),
        ] {
            let f = parse(
                &forced_tool_call_grammar(
                    ModelFamily::Default,
                    &[weather()],
                    None,
                    ReasoningSplit::new(parser, false),
                )
                .unwrap(),
            );
            assert_eq!(f["type"], "triggered_tags", "{parser:?}");
        }
    }

    #[test]
    fn open_think_prompt_requires_closing_the_thought_first() {
        let split = ReasoningSplit::new(None, true);
        let f = parse(
            &forced_tool_call_grammar(ModelFamily::Default, &[weather()], None, split).unwrap(),
        );
        assert_eq!(f["type"], "sequence");
        assert_eq!(f["elements"][0]["begin"], "");
        assert_eq!(f["elements"][0]["end"], "</think>");
        assert_eq!(f["elements"][1]["pattern"], "\\s*");
    }

    #[test]
    fn named_choice_keeps_only_that_tool() {
        let other = json!({"type": "function", "function": {"name": "get_time"}});
        let f = parse(
            &forced_tool_call_grammar(
                ModelFamily::Default,
                &[weather(), other],
                Some("get_time"),
                ReasoningSplit::default(),
            )
            .unwrap(),
        );
        let tags = calls(&f)["tags"].as_array().unwrap();
        assert_eq!(tags.len(), 1);
        assert!(tags[0]["begin"].as_str().unwrap().contains("\"get_time\""));
        // No parameters: any object.
        assert_eq!(
            tags[0]["content"]["json_schema"],
            json!({"type": "object", "additionalProperties": true})
        );
    }

    #[test]
    fn bare_object_schema_allows_any_properties() {
        let t = json!({"name": "f", "parameters": {"type": "object"}});
        let f = parse(
            &forced_tool_call_grammar(ModelFamily::Default, &[t], None, ReasoningSplit::default())
                .unwrap(),
        );
        assert_eq!(
            calls(&f)["tags"][0]["content"]["json_schema"],
            json!({"type": "object", "additionalProperties": true})
        );
    }

    #[test]
    fn declared_additional_properties_is_kept() {
        let t =
            json!({"name": "f", "parameters": {"type": "object", "additionalProperties": false}});
        let f = parse(
            &forced_tool_call_grammar(ModelFamily::Default, &[t], None, ReasoningSplit::default())
                .unwrap(),
        );
        assert_eq!(
            calls(&f)["tags"][0]["content"]["json_schema"]["additionalProperties"],
            false
        );
    }

    #[test]
    fn names_are_json_escaped_and_duplicates_dropped() {
        let a = json!({"name": "we\"ird"});
        let f = parse(
            &forced_tool_call_grammar(
                ModelFamily::Default,
                &[a.clone(), a],
                None,
                ReasoningSplit::default(),
            )
            .unwrap(),
        );
        let tags = calls(&f)["tags"].as_array().unwrap();
        assert_eq!(tags.len(), 1);
        assert_eq!(
            tags[0]["begin"],
            "<tool_call>\n{\"name\": \"we\\\"ird\", \"arguments\": "
        );
    }

    #[test]
    fn qwen_coder_enforces_wrapper_and_name_only() {
        let f = parse(
            &forced_tool_call_grammar(
                ModelFamily::QwenCoder,
                &[weather()],
                None,
                ReasoningSplit::default(),
            )
            .unwrap(),
        );
        let tag = &calls(&f)["tags"][0];
        assert_eq!(tag["begin"], "<tool_call>\n<function=get_weather>\n");
        assert_eq!(tag["content"], json!({"type": "any_text"}));
        assert_eq!(tag["end"], "</function>\n</tool_call>");
    }

    #[test]
    fn unsupported_dialects_and_empty_tool_lists_get_none() {
        for fam in [ModelFamily::Mistral, ModelFamily::GptOss, ModelFamily::Lfm2] {
            assert!(
                forced_tool_call_grammar(fam, &[weather()], None, ReasoningSplit::default())
                    .is_none(),
                "{fam:?}"
            );
        }
        assert!(
            forced_tool_call_grammar(ModelFamily::Default, &[], None, ReasoningSplit::default())
                .is_none()
        );
        // A named choice that matches nothing (parse_tool_choice already 400s this).
        assert!(
            forced_tool_call_grammar(
                ModelFamily::Default,
                &[weather()],
                Some("nope"),
                ReasoningSplit::default()
            )
            .is_none()
        );
        // Malformed entries are skipped.
        assert!(
            forced_tool_call_grammar(
                ModelFamily::Default,
                &[json!({"type": "function"}), json!({"name": ""})],
                None,
                ReasoningSplit::default()
            )
            .is_none()
        );
    }
}
