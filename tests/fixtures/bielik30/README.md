# Bielik v3.0 (official SpeakLeash template) fixtures

Test fixtures for `src/prompt_builder.rs` (`bielik30_tools_render_matches_hf_with_tojson_indent`). Read with
`include_str!` inside `#[cfg(test)]` only: not compiled into the server binary and not shipped in the release
bundles.

| File | What it is |
|---|---|
| `tools_thinking_off.hf.txt` | A tools request rendered from `templates/bielik.jinja` with `enable_thinking: false` |
| `system_tools_thinking_on.hf.txt` | A system message + tools request rendered with `enable_thinking: true` |
| `gen_expected.py` | Regenerates both with plain `jinja2` in Hugging Face's environment (`trim_blocks`, `lstrip_blocks`, `json.dumps` `tojson`) |

The goldens are kept byte-exact (the test compares them byte for byte), so this note lives here.

## Source and licence

The template (`templates/bielik.jinja`) is the SpeakLeash `bielik-tools` advanced chat template
(`tools/bielik_advanced_chat_template.jinja`, <https://github.com/speakleash/bielik-tools>), MIT License, unmodified
(sha256 `8c6f17d9778354605e5e300c98704fd44f4d0bcbd23b08b0a59db05f54efd78c`). The rendered goldens are derived
from it and are under the same licence. See also `THIRD-PARTY.md` at the repository root.
