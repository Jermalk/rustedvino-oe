# Third-party notices

RustedVINO itself is licensed under the Apache License 2.0 — see [`LICENSE`](LICENSE).

This file covers the third-party code that ships **inside the pre-built release
bundles** on the [Releases page](https://github.com/Jermalk/rustedvino-oe/releases).
A source checkout of this repository contains none of it; building from source
fetches dependencies from crates.io and links against an OpenVINO runtime you
install yourself. (Two sections are the exception: the Bielik test fixture below is in the
source tree only, not in the bundles; the LFM2 chat template is in the source tree and in the Linux
bundle; the Bielik v3.0 chat template is in the source tree, in the Linux bundle and compiled into
the binary.)

Not every release publishes a bundle for every platform: the notes below on Windows-only
files (the `.dll` runtime, DirectML) apply only to a release that publishes a Windows bundle.

---

## Mozilla Public License 2.0 — Symphonia

The release binary statically links **Symphonia** 0.5.5, used to decode uploaded
audio for the speech-to-text endpoints. Symphonia is licensed under the
**Mozilla Public License 2.0**.

Crates linked (all version 0.5.5):

```
symphonia                symphonia-codec-alac      symphonia-format-mkv
symphonia-bundle-flac    symphonia-codec-pcm       symphonia-format-ogg
symphonia-bundle-mp3     symphonia-codec-vorbis    symphonia-format-riff
symphonia-codec-aac      symphonia-core            symphonia-metadata
symphonia-codec-adpcm    symphonia-format-isomp4   symphonia-utils-xiph
```

- Upstream source: <https://github.com/pdeljanov/Symphonia>
- License text: <https://www.mozilla.org/en-US/MPL/2.0/>
- Exact versions as built: the `[[package]]` entries in [`Cargo.lock`](Cargo.lock) of the release tag

The MPL-2.0 is a file-level copyleft. Symphonia's own source files remain under
the MPL-2.0 and are obtainable from the upstream repository above at the versions
listed; RustedVINO's own source stays under the Apache License 2.0, which the
MPL-2.0 explicitly permits for a larger work (MPL-2.0 §3.3).

---

## Apache License 2.0 — OpenVINO and OpenVINO GenAI

The release bundles ship Intel's **OpenVINO** and **OpenVINO GenAI** runtime
libraries (2026.4.1) so the server runs with no separate OpenVINO installation.
Both are licensed under the **Apache License 2.0**.

- <https://github.com/openvinotoolkit/openvino>
- <https://github.com/openvinotoolkit/openvino.genai>
- <https://github.com/openvinotoolkit/openvino_tokenizers>

The OpenVINO runtime libraries in the bundles (Linux: `lib/`; a Windows bundle, when published: the
`.dll` files beside `rustedvino.exe`) are the unmodified files of Intel's `openvino`, `openvino-genai` and
`openvino-tokenizers` 2026.4.1 Python wheels for that platform, and they bring their own
third-party components, among them **oneTBB** (Apache-2.0), **oneDNN** (Apache-2.0) and **hwloc**
(BSD-3-Clause), each with its copyright notice. Intel's licence files for all of them are in the bundle
under `licenses/openvino/` (look for the `third-party-programs` files).

A Windows bundle is compiled against Intel's Windows OpenVINO GenAI archive (headers and import
libraries), but ships none of its files: that archive's runtime is under Intel's separate
distribution licence, the wheels' identical runtime under Apache-2.0.

---

## Apache License 2.0 — Bielik-11B-v3.1 chat template (test fixture, source tree only)

`tests/fixtures/bielik31/` holds a chat template of **Bielik-11B-v3.1** and five prompts rendered
from it, used by the test suite to check that RustedVINO renders that template exactly as Hugging
Face `transformers` does. The template file is byte-identical to the `chat_template` of the
project author's own OpenVINO conversion of the model, published as
[`jermalk/Bielik-11B-v3.1-Instruct-int8-ov`](https://huggingface.co/jermalk/Bielik-11B-v3.1-Instruct-int8-ov)
and [`jermalk/Bielik-11B-v3.1-Instruct-int4-ov`](https://huggingface.co/jermalk/Bielik-11B-v3.1-Instruct-int4-ov)
(sha256 in the README below); its first line refers to "Bielik v3.2". The model: SpeakLeash
Bielik-11B-v3.1 (Hugging Face, `speakleash` organisation). Bielik is © SpeakLeash Foundation /
ACK Cyfronet AGH and licensed under the **Apache License 2.0**.

These files are test fixtures only: they are in the source tree, not compiled into the binary and
not shipped in the release bundles. Details: `tests/fixtures/bielik31/README.md`.

- <https://huggingface.co/speakleash>
- License text: <https://www.apache.org/licenses/LICENSE-2.0>

---

## LFM Open License v1.0 — LFM2 chat template (source tree and Linux bundle)

`templates/lfm2.jinja` is a chat template derived from the **LiquidAI LFM2-24B-A2B** chat template
(Hugging Face `LiquidAI/LFM2-24B-A2B`, `main`), licensed under the **LFM Open License v1.0**. It is
**modified**: the three edits its header lists (the `{% generation %}` / `{% endgeneration %}`
markers removed; a string tool-call `arguments` parsed with `from_json` instead of raising; the
header itself). It is shipped in the source tree and in the Linux release bundle
(`templates/lfm2.jinja`), for a model's `chat_template` override (CONFIG.md); it is not compiled
into the binary.

- <https://huggingface.co/LiquidAI/LFM2-24B-A2B>
- License text: <https://www.liquid.ai/lfm-license>

---

## MIT License — Bielik v3.0 advanced chat template (source tree, Linux bundle and binary)

`templates/bielik.jinja` is the **SpeakLeash** Bielik advanced chat template from the
`bielik-tools` repository (`tools/bielik_advanced_chat_template.jinja`), licensed under the
**MIT License**. It is **unmodified** (byte for byte; sha256
`8c6f17d9778354605e5e300c98704fd44f4d0bcbd23b08b0a59db05f54efd78c`; upstream revision not
recorded — the latest upstream commit touching the file at check time, 2026-11-28, was
`f207bd47b96663f084c1af1b9ea11c2ac5f904ee` of 2026-11-07). It is shipped in the source tree and in
the Linux release bundle (`templates/bielik.jinja`), and it is also **compiled into the server
binary**: a Bielik v3.0-family model with no `chat_template` override is served with it (CONFIG.md,
`chat_template`). `tests/fixtures/bielik30/` holds prompts rendered from it (test fixtures, source
tree only).

- <https://github.com/speakleash/bielik-tools>
- Licence: MIT, the `LICENSE` file of that repository, reproduced here:

```
MIT License

Copyright (c) 2022 SpeakLeash /ˈspix.lɛʂ/

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## MIT License — ONNX Runtime

The server binary of each release bundle statically links Microsoft's **ONNX Runtime** 1.24.2 (through the
`ort` crate), used for the Kokoro, Piper and VITS text-to-speech voices. ONNX Runtime is licensed under
the **MIT License**. Its licence and its third-party notices are in the bundle under
`licenses/onnxruntime/`.

- <https://github.com/microsoft/onnxruntime>

---

## Community Data License Agreement – Permissive 2.0 — webpki-roots (Linux bundle, `rv-pull`)

The `rv-pull` helper of the Linux bundle (`rv pull`, beta) statically links the **webpki-roots** 1.0.12
crate: a compiled-in copy of the root certificates trusted by Mozilla, which `rv-pull` uses to check the
HTTPS certificates of Hugging Face. The crate's data is derived from the Common CA Database (CCADB) and is
licensed under the **Community Data License Agreement – Permissive, Version 2.0**
(`CDLA-Permissive-2.0`).

- <https://github.com/rustls/webpki-roots>
- License text: the crate's `LICENSE` file (also in `licenses/rust-crates-licenses.txt`)

---

## Microsoft Software License Terms — DirectML (Windows bundle only)

A Windows bundle, when published, ships Microsoft's **DirectML** 1.15.4 (`DirectML.dll`, unmodified), which ONNX
Runtime loads on Windows. DirectML is not open source: it is distributed under the **Microsoft
Software License Terms for Microsoft DirectX Machine Learning (DirectML)**, which allow it to be
redistributed with applications that run on Windows. Those terms, the code licence and Microsoft's
third-party notices are in the bundle under `licenses/directml/`; they apply to `DirectML.dll` only.

- <https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4>

## Rust crates

The server, `rv` and (Linux bundle) `rv-pull` statically link the Rust crates listed in `Cargo.lock`. The licence files of every
one of them are collected in `licenses/rust-crates-licenses.txt` inside the bundle. Releases from 0.8.4 on
are built from the `Cargo.lock` of the tagged source tree, so the list matches the binary.

---

## Not included — espeak-ng

Piper TTS voices and the Kokoro-82M TTS model need **espeak-ng** (GPL-3.0) to turn text into
phonemes. RustedVINO neither links nor ships it: the server runs the `espeak-ng` program you
install yourself (e.g. `apt install espeak-ng`) as a separate process and reads its output.
Without it, Piper voices and Kokoro refuse to load; every other feature works.

---

## Everything else

The remaining Rust dependencies are permissively licensed — predominantly
`MIT OR Apache-2.0`, with some MIT, Apache-2.0, BSD, ISC, Zlib, Unicode-3.0 and
public-domain-equivalent terms. Symphonia above is the only copyleft component, and
DirectML (Windows bundle only) the only one that is not open source.

The authoritative, per-crate list for any given build is that build's
[`Cargo.lock`](Cargo.lock); each crate's license is declared in its own
`Cargo.toml` and published on <https://crates.io>.
