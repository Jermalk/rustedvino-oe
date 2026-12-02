# Bielik-11B-v3.1 chat template fixtures

Test fixtures for `src/prompt_builder.rs` (the `bielik31_*` tests). They are read with
`include_str!` inside `#[cfg(test)]` only: not compiled into the server binary and not shipped in
the release bundles.

| File | What it is |
|---|---|
| `chat_template.jinja` | A Bielik-11B-v3.1 chat template, byte-identical to the `chat_template` of the project author's own OpenVINO conversion of the model (see "Source and licence" below; sha256 `0d0cfaab087842e7e87ef0f69858d5f1c8845d389cdf3886c3a9b36071fefd70`). Its first line refers to "Bielik v3.2". |
| `a_plain.hf.txt` … `e_toolcall_history.hf.txt` | Five prompts rendered from that template by Hugging Face `transformers` (the goldens the tests compare against) |

The files are kept byte-exact (the tests compare them byte for byte), so this note lives here rather
than as a header in the files themselves.

## Source and licence

- Source of the template: the `chat_template` of the project author's own OpenVINO conversion of
  Bielik-11B-v3.1, published as
  <https://huggingface.co/jermalk/Bielik-11B-v3.1-Instruct-int8-ov> and
  <https://huggingface.co/jermalk/Bielik-11B-v3.1-Instruct-int4-ov>
- The model: SpeakLeash Bielik-11B-v3.1 (Hugging Face, `speakleash` organisation) —
  <https://huggingface.co/speakleash>
- Bielik is © SpeakLeash Foundation / ACK Cyfronet AGH, licensed under the **Apache License 2.0** —
  <https://www.apache.org/licenses/LICENSE-2.0>

The rendered goldens are derived from the template and are under the same licence. See also
`THIRD-PARTY.md` at the repository root.
