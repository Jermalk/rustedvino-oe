# Testing — RustedVINO 0.9.2

How the 0.9.2 release was tested on real hardware before it shipped, what was measured, and what was not
covered. The release notes summarise the same runs in "How it was tested"; this page has the detail.

0.9.2 is a repair release. Every change is covered by unit tests; the main changes, listed below, were also run
live during development on an Intel Arc 140V laptop, on development builds of the change itself (not a release
bundle). Four release candidates followed, each built as a Linux bundle in the same container as the release
(Ubuntu 24.04, glibc 2.39 floor) and run as a bundle:

| Candidate | What it changed | Where it ran |
|---|---|---|
| rc.1 | the 0.9.2 changes | the 140V laptop: bundle checks, two test-harness scenarios, the rc.1 checks below; Open WebUI against it |
| rc.2 | a load refused only because other programs hold memory right now says it does not fit **now**, with `Retry-After: 5` (rc.1 called it "can never fit", found through Open WebUI) | the 140V laptop (that refusal, on purpose); the Arc Pro B60 desktop, the full test kit twice |
| rc.3 | a Kokoro folder with the Python package's numpy `voices-v1.0.bin` is refused before the load with a `404` naming the file to use (rc.2 failed the load with a `500`, found on the B60 desktop) | the Arc Pro B50 desktop, the full test kit; the Arc Pro B60 desktop, the speech and harness part of the kit |
| rc.4 | the `rv pull` download helper `rv-pull` (beta) ships in the bundle next to `rv`; the server is rc.3's code unchanged, `rv` and `rv-pull` changed only in texts (the missing-helper message, the help) | the 140V laptop: bundle checks (licences included) and the `rv pull` checks below the table |

On rc.4, `rv pull` ran from the bundle on the laptop: `rv-pull --list` showed the catalog of 36 models; a 1.46 GiB
download (21 files) stopped with Ctrl-C and run again continued the unfinished file at 794.2 MiB and verified every
file (4 by sha256, 17 by git sha1); a third run reported nothing to do; with a server started from the bundle,
`rv pull … --yes` added the model to the config and loaded it. `rv` copied without the helper exits 127 with a
one-line message saying where the helper ships, and `rv` reached through a symlink finds it.

Between rc.2 and rc.3, in the server, only the Kokoro voices-file check and its message changed, so the B60
results on rc.2 stand for the released code everywhere else. The released server is rc.3's code, which rc.4
carries unchanged, so the rc.3 results stand for rc.4's server; the release commit after rc.4 changes
documentation only, and the published bundle is rebuilt from the public source of that commit. What did not run is
listed under "Not covered".

## Machines

| Machine | Hardware | Builds | What ran |
|---|---|---|---|
| 140V laptop | Intel Lunar Lake: Arc 140V integrated GPU + NPU, 30 GB memory shared by CPU and GPU | development builds; the rc.1, rc.2, rc.3 and rc.4 bundles | the development live checks, the bundle checks of each candidate, the rc.1 checks, Open WebUI, the rc.2 refusal check, the rc.4 `rv pull` checks |
| Arc Pro B60 desktop | Intel Arc Pro B60 (24 GB) discrete GPU, Core i7-12700K with UHD 770 integrated GPU, 47 GB RAM | rc.2 and rc.3 bundles | the test kit (below) |
| Arc Pro B50 desktop | Intel Arc Pro B50 (16 GB) discrete GPU, Core i3-14100 with UHD 730 integrated GPU, 31 GB RAM | rc.3 bundle | the test kit (below), benchmarks on both GPUs |

On the laptop the development checks ran a separate test server; for the larger runs the machine's own server was
stopped first. For the repeat image runs the server under test was memory-capped at 20 GB (the first 7-image run
was uncapped; see the table).

## Development live checks

### Admission and memory refusals

On the laptop's live budgets (`system_ram_budget_gb` 26, `total_vram_gb` 27, `on_demand_wait_secs` 0):

- **A model that can never fit, on demand** (a 35B model declared at 40 GB): two requests each got an immediate
  `503 insufficient_memory`, no `Retry-After`, no load started; the message ended "— limited by live free memory: the
  system has 24.6 GB available now (`system_ram_budget_gb` = 26.0 GB is not the limit)". A streaming request got the
  same HTTP `503` as JSON, not an SSE frame. `/check` answered `domain: "system"`,
  `refused_by: ["live_free_memory","total_vram_gb"]`; `rv check` printed "refused by: GPU budget and system RAM".
- **A failed background load replayed once:** a model folder with only `config.json`. The first request got
  `503 model_unavailable` + `Retry-After: 5` and started the load, which failed; the next (streaming) request got
  HTTP `404` as JSON, the load's own error (missing files); the third started a new load; the fourth got the new
  failure once.
- **Eviction grace** (`eviction_grace_secs` 120, small budgets): 3 s after qwen3-4b loaded, an admin load of qwen3-8b
  got `503` + `Retry-After: 117` and "… become evictable in 117 s — retry then (nothing was evicted)"; `/check`
  `refused_by: ["eviction_grace"]`. An on-demand chat with `on_demand_wait_secs` 0 got `503 model_unavailable` +
  `Retry-After: 5`, as documented. After the window the load succeeded; the eviction log line and "model evicted"
  were 180 ms apart.
- **A forced unload during a long vision stream** (qwen3.5-9B, thinking, one image, unload 40 s in): the unload
  returned after 120.7 s (the 120 s drain plus 0.6 s teardown) with `{"forced":true,"drained_s":120.047,"aborted":1}`;
  the stream ended with a `model_unloading` error frame and `[DONE]` after 2,813 tokens; the aborted-requests counter
  for vision rose by 1 and the memory was released at once. (On 0.9.1 the same kind of unload waited out its drain
  and failed with `503`.)

### Image tokens and the image limit

- **Image-token estimate against the engine's own count.** InternVL2.5-8B, one image each, text-only baseline 19
  prompt tokens: 2000 × 2000 → 2,583 (image 2,564, the estimate exactly); 448 × 448 → 279 (260, exact);
  1920 × 1080 → 2,327 (2,308; the estimate 2,564 is 256 over, on the safe side). qwen3.5-9B, one 2000 × 2000 image:
  3,989 prompt tokens against an estimate of about 3,848 image tokens plus about 40 of text (about 3 % under).
- **Why the default is 2 images.** qwen3.5-9B (prompt limit 83,442 tokens from a 6 GiB KV pool), 2000 × 2000 PNGs
  in one request, server memory-capped at 20 GB except where noted:

  | Images | Result | Server memory peak | Prompt tokens | Time |
  |---|---|---|---|---|
  | 1 | 200 | 4.4 GB | 3,989 | 57 s |
  | 2 | 200 | 6.3 GB | 7,961 | 203 s |
  | 3 | killed by the kernel's system-wide out-of-memory killer before the cap was reached (the rest is GPU memory, outside the cap on shared memory) | 14 GB + 2 GB swap | — | — |
  | 4 | killed at the 20 GB cap | 20 GB | — | — |
  | 7 | killed (uncapped run) | 24.9 GB + 5.6 GB swap | — | — |

  0.9.1 (its released build, same config) was also killed with 3 images (peak 21.4 GB): not a regression. All
  these requests were admitted correctly by the token count; the memory grows in the vision encoder, which
  admission does not see. `max_images_per_request` 2 is the stopgap (Known issues).

The 3-image refusal (`400 too_many_images` naming `max_images_per_request`) is covered by unit tests; it was not
run against the rc.1 bundle, and it passed on both discrete-GPU desktops (below).

### Stop strings

"Say exactly: Hello, world", temperature 0, each case non-streaming and streaming:

| Model | stop `wor` | stop ` world` | no stop | stop `wor` with `tools` |
|---|---|---|---|---|
| qwen3-8b (Qwen3 reasoning parser, thinking off) | `Hello, ` / `Hello, ` | `Hello,` both | `Hello, world.` both | `Hello, ` / `Hello, ` |
| gpt-oss-20b | content empty, reasoning ends `…Hello, ` both | reasoning ends `…Hello,` both | `Hello, world` both | reasoning ends `…Hello, ` both |
| qwen3-vl-8b (vision, no parser) | `Hello, ` both | `Hello,` both | `Hello, world` both | `Hello, ` both |

The development build before the whitespace fix gave `Hello,` non-streaming on qwen3-8b (stream: `Hello, `). An
earlier run of the same stop logic with seven stop strings per model found no stop string in any field of any reply,
`finish_reason` `stop` on every cut and exactly one finish chunk, usage chunk and `[DONE]` per stream; it also
confirmed the two documented limits (a stop ending in whitespace at a token end, `". "` → `…lake.`; on gpt-oss a
stop `l` matching inside the channel markup → empty content). Every stopped request was counted as a finished
request in `/metrics`; a client that really disconnected still logged `client disconnected`.

On the rc.1 bundle with qwen3-1.7b (Qwen3 reasoning parser, thinking off): stop `wor` → `Hello, ` in both modes,
stop ` world` → `Hello,` in both, no stop → `Hello, world.` in both. With `tools` that model answered with a tool call
instead of text, so the `tools` case of the cut was not exercised on that bundle; it was on both discrete-GPU
desktops (below).

### Speech

- **Kokoro-82M read back by Whisper.** Kokoro on the CPU, its output sent to `/v1/audio/transcriptions` with
  whisper-base (CPU, language `en`), three voices (US female `af_heart`, US male `am_michael`, UK female `bf_emma`),
  five texts each, among them "Which language besides English does speech recognition support, and with which
  model?" and a list of *wh* words. Word errors: **175 of 240 (72.9 %) on the build before the fix, 3 of 240
  (1.25 %) after**; the 3 left are whisper-base's ("wear" for *where*, "wailed" for *whale*, "wheels"). Before the
  fix *the* was read as *while* throughout ("The wild quake brow fox…"); after it, "The quick brown fox jumps over the
  lazy dog. It was not amused." on all three voices. A 717-character input (40.4 s of audio): 0 of 135 word errors
  in 6.0 s; the build before the fix answered the same input with `503` (its Kokoro engine thread panicked). The
  project author also listened to the three voices after the fix.
- **Numbers:** "It costs 3.5 million dollars and takes 1,000 days." came back from Whisper as "It costs $3.5 million
  and takes 1,000 days.", with and without the speech route's text normalisation.
- **Without espeak-ng** (`PATH` with no espeak-ng): a speech request to Kokoro got `500` "model 'kokoro-tts' failed
  to load; see the server log", and the log said "running espeak-ng: No such file or directory … Kokoro voices need
  espeak-ng installed and on PATH".
- **Speech-to-text languages:** whisper-large-v3-turbo listed 100 languages (with `yue`) and whisper-base 99; `yue`
  on whisper-base was a `400 invalid_language` naming the model, on transcriptions, translations and in a realtime
  turn; `pl-PL` and `PL` were accepted as `pl` on v3.

On the rc.1 bundle: the new harness scenario passed 5 of 5 (load; `af_heart`, `am_michael` and `bf_emma`; the
717-character input in 5.7 s). Read back by whisper-base, the "Which language besides English …" sentence came back
word for word on all three voices, and "It costs 3.5 million dollars and takes 1,000 days." came back as "It costs
$3.5 million and takes 1,000 days." on all three.

### Chat templates and tool calls

- **Bielik-11B v3.0 and v3.1:** v3.0 with the shipped SpeakLeash template answered with thinking off by default and
  thought with `enable_thinking: true` (reasoning in `reasoning_content`); v3.1 with `reasoning_effort: low`: the
  reasoning moved from `content` (before) to `reasoning_content` (after), finish `stop`. Tool calls (`tools` auto and
  `required`) gave `get_weather {"city":"Kraków"}` on both, streaming and not. No control-token text in any reply.
- **Mistral:** ministral-3-3b and mistral-small-3.2-24b, six cases each (plain, tools auto, required, two parallel
  calls, `tool_choice: none`, no tools), both modes: correct calls, and no `[TOOL_CALLS]` / `[ARGS]` / `[CALL_ID]`
  text in any reply.
- **No change for other families:** qwen3-8b and gpt-oss-20b plain chat replies, and a `/v1/completions` request,
  were byte-identical before and after the change, streaming and not.

- **Vision chat on the rc.1 bundle** (a 64 × 64 red image, each request non-streaming and streaming): qwen3.5-4b,
  qwen3-vl-8b and InternVL2.5-8B answered a plain image question and one after a tool-call history; a system message
  that is not first was refused by qwen3.5-4b's own template with `400` `invalid_request_error` ("System message must
  be at the beginning.") in both modes, and answered by the other two; a client-typed `<ov_genai_image_0>` in the
  text was treated as text (qwen3-vl-8b repeated it literally; the others named the colour), never as a second image.
  gemma-4-E4B-it as first downloaded (OpenVINO's early export) did not load; OpenVINO's current export of the same
  model, downloaded again, loaded in 30 s and passed the same checks (two models in one server: the early export
  still failed).
- **Bielik-11B v3.1 on the rc.1 bundle** (Polish arithmetic, temperature 0): the same answer in both modes, no
  reasoning, no control-token text; the streamed reply began with a newline the non-streaming one did not have.

### Open WebUI against rc.1

Open WebUI (its image of 2026-11-17) ran against the rc.1 bundle on the laptop, driven through Open WebUI's own API
(model list, chat, title generation), with small text models on the CPU:

- The model list, chat non-streaming and streaming, the title task and an image sent to a text model (`400
  unsupported_content`, passed through cleanly) all worked. With thinking on (Open WebUI sends no `enable_thinking`),
  the stream started with two newlines that the non-streaming reply trims (Known issues).
- Stop `wor` on a thinking model gave an empty answer in both modes: the stop matched inside the reasoning, as
  documented (Known issues).
- **The finding behind rc.2:** with another server holding memory on the same machine, every request got `503
  insufficient_memory` saying the load "can never fit", with no `Retry-After`, although the load could succeed once
  that memory was free. Open WebUI passed the status and the message through unchanged.

### The rc.2 refusal on the laptop

On the rc.2 bundle, beside the laptop's own server (`system_ram_budget_gb` unset): a text model declared large
enough to be short only of the memory free at that moment got `503 insufficient_memory` + `Retry-After: 5` and "…
this load does not fit now: not enough system memory is free now — retry later, nothing was evicted — limited by
live free memory …", non-streaming, streaming (as JSON, not an SSE frame) and on the admin load route; `/check`
`refused_by: ["live_free_memory"]`. A speech-to-text model declared at 40 GB got the same code with no
`Retry-After` and "… this load can never fit … — limited by total system RAM, 30.5 GB less
`system_ram_reservation_gb` = 4.0 GB"; `/check` `refused_by: ["system_memory"]`. No load was started for either.

## Independent runs on two discrete-GPU desktops

Each desktop ran the same test kit: an independent agent session on the machine, started from a USB stick that
carried the bundle, some of the models, the harness and a fixed catalogue of checks (rows) with their
pass criteria, plus a per-machine profile. The session ran the rows against the bundle on a port of its own, kept the
raw evidence (requests, responses, server and kernel logs) and wrote a verdict per row; the raw results were then
re-checked against those files before any result was accepted. The machine's own server was stopped for the run. The
kernel log showed no GPU driver errors and no out-of-memory kills in any run.

| Machine | Candidate | Rows | Passed | Not passed |
|---|---|---|---|---|
| Arc Pro B60 desktop | rc.2, run 1 | 52 | 47 | Bielik v3.0 thinking (Known issue); 3 Kokoro rows (the stick carried the numpy voices file; see below); 1 row whose criterion was wrong (the server side passed when checked directly) |
| Arc Pro B60 desktop | rc.2, run 2 (a full repeat) | 52 | 47 | the same 5; every row had the same result as in run 1 |
| Arc Pro B60 desktop | rc.3 | 9 (speech and harness, the part rc.3 could change) and 2 Bielik rows | 9 and 1 | Bielik v3.0 thinking (Known issue) |
| Arc Pro B50 desktop | rc.3 | 53 | 52 | Bielik v3.0 thinking (Known issue) |

After the rc.2 runs, more checks ran on the B60 desktop at the project author's request: Kokoro with the bincode
`voices.bin` (loaded, three voices read back word for word by whisper-base, the Kokoro harness scenario 5 of 5);
the rc.2 refusal provoked on purpose (a program holding 28.75 GiB of memory; `503 insufficient_memory` +
`Retry-After: 5` and "does not fit now" on chat, stream and admin load, `refused_by: ["live_free_memory"]`; once the
memory was freed the same model loaded and answered `200`); Kokoro with no espeak-ng on `PATH` (the load refused
with a message naming espeak-ng, the server stayed up); and Bielik v3.1 int4.

### What the runs found

- **The Kokoro voices file.** The stick carried the Python kokoro-onnx package's numpy `voices-v1.0.bin` only. rc.2
  accepted it and the load failed with a `500` and a misleading "voice name not UTF-8"; this was so in every release
  with Kokoro. rc.3 refuses such a folder before the load: the first speech request starts the on-demand load and
  gets `503` + `Retry-After: 5`, the next one and an admin load get a `404` with "model 'kokoro-npz' has an unusable
  voices file: … RustedVINO reads only the bincode voices.bin of the Rust Kokoro release (github.com/mzdk100/kokoro,
  release V1.0) — put that voices.bin in the model folder in its place", the same text on both routes, on both
  desktops. With the bincode `voices.bin`, Kokoro passed on both.
- **Bielik v3.0 (Known issue), reproduced on both desktops.** With `enable_thinking: true` the non-streaming answer came
  back as `51</think> \n\n\boxed{51}` in `content`, and the stray `</think>` was in `content` when streaming too. With no thinking field, the non-streaming reply carried
  640 characters of reasoning in `reasoning_content` while `usage.completion_tokens_details.reasoning_tokens` said
  0; the Known issue's wording was corrected to match. Bielik v3.1 int4 and int8 did not show it: with
  `reasoning_effort: "high"` the reasoning arrived in `reasoning_content` and the answer was `51`; `enable_thinking`
  had no effect on v3.1 (Known issue).
- **The reranker on a GPU (Known issue):** 20 short documents took 0.238 s on the B60 (0.242 s on another day)
  against 0.022 s on 0.9.0, and 0.271 s against 0.025 s on the B50. The cause is the one-document-per-call scoring
  that 0.9.1 introduced to avoid an upstream crash.

### Headline checks

On both desktops unless a candidate or machine is named (B60: rc.2; B50: rc.3):

- **Refusals on a discrete GPU.** An on-demand model that can never fit (declared over `total_vram_gb`): three
  requests each got `503 insufficient_memory` within 0.013 s, no `Retry-After`, the stream as an HTTP `503` in JSON,
  "… this load can never fit, nothing was evicted — limited by `total_vram_gb` = 22.0 GB" (B60; 15.0 GB on the B50);
  no load started; `/check` `refused_by: ["total_vram_gb"]`. A failed background load was replayed once (`503
  model_unavailable` + `Retry-After: 5`, then a `404` in JSON for a stream, then a new load). Eviction grace: an
  admin load got `503` + `Retry-After: 120`, `/check` `refused_by: ["eviction_grace"]`, and the load evicted the
  other model once the window ended; with `on_demand_wait_secs` 60 a chat got `503 insufficient_memory` +
  `Retry-After: 120`, a stream the same text in an SSE error frame.
- **Image limit:** qwen3.5-4b with 2 images answered in both modes; 3 images got `400 too_many_images` "too many
  images: at most 2 per request (max_images_per_request)", the stream as JSON.
- **Stop strings:** qwen3-8b (thinking off) stop `wor` → `Hello, `, stop ` world` → `Hello,`, both modes, and stop
  `wor` with `tools` → `Hello, `, no tool call; gpt-oss-20b: the stop matched in the reasoning, `content` empty, the
  stop string in neither field.
- **Special-token neutralising:** a control-token injection to qwen3-8b was answered normally and
  `rustedvino_special_tokens_neutralized_total` rose 0 → 12; harmony tags in gpt-oss-20b's assistant history were
  answered (`OK`) and counted (0 → 4).
- **Kokoro read back by Whisper** on rc.3 on both desktops with espeak-ng 1.51: voices `af_heart`, `am_michael`,
  `bf_emma`, whisper-base returned "which language besides English does speech recognition support and with which
  model." word for word for each; SpeechT5 the same.
- **Speech-to-text languages:** whisper-base listed 99 languages without `yue`, whisper-large-v3-turbo 100; `yue` on
  whisper-base was a `400 invalid_language` without loading the model; `yue` on v3-turbo answered `200`.
- **Tool calls:** Bielik-11B v3.0 int4 (both desktops), v3.1 int4 and int8 (both on rc.3) and
  Mistral-Small-3.2-24B int4 (both; on the B50 it needed 14.0 GB of a 15.0 GB budget): `get_weather {"city":"Hanoi"}`,
  `finish_reason` `tool_calls`, both modes, no control-token text.
- **Vision:** qwen3.5-4b, qwen3-vl-8b and qwen3.5-9B: no `5xx` in any case; no `user` message → `400
  missing_user_message`; a system message not first → `400 template_rejected` before the stream on qwen3.5-4b and
  -9B, answered by qwen3-vl-8b. On the B60 four more vision models (gemma-4-26B-A4B, qwen3-vl-8b int8, qwen3.6-27B,
  qwen3.6-35B-A3B) were added with `rv add` and ran with no `5xx`. gemma-4-E4B-it from OpenVINO's early export
  failed to load as documented (Known issues); the admin load answered it with a `500`.
- **Config upgrade script** on a copy of each machine's real 0.9.1 config: every missing setting written out,
  `neutralize_special_tokens` included, none of the existing values changed; 0.9.2 then started from a copy of the
  upgraded config (port, address, paths and load settings changed for the test) with no startup warning. The
  B50's config wrote out `max_images_per_request: 4`, which the script keeps (the upgrade notes say to lower it);
  the B60's lacked the key and got `2`.
- **Harness scenarios** on rc.3, both desktops: `thinking_budget_and_on_demand` 9 of 9, `kokoro_speech_espeak` 5 of
  5, `qwen_xml_tool_args_typed` 1 of 1.

### Benchmarks against 0.9.0

The same benchmark tool and models as the 0.9.0 measurements on the same machines (0.9.0 → 0.9.2):

| | B50 discrete (rc.3) | B50 integrated UHD 730 (rc.3) | B60 discrete (rc.2) |
|---|---|---|---|
| qwen3-1.7b decode, English (tok/s) | 114.9 → 113.1 | 27.2 → 27.2 | 167.5 → 164.5 |
| qwen3-1.7b decode, Polish (tok/s) | 117.9 → 116.7 | 27.4 → 27.2 | 172.8 → 172.7 |
| qwen3-1.7b prefill (tok/s) | 3,596 → 3,703 | 156.0 → 155.8 | 4,000 → 4,226 |
| qwen3.5-4b image decode (tok/s) | 79.2 → 79.1 | 15.4 → 14.8 | 130.0 → 130.3 |
| reranker, 20 documents (s) | 0.025 → 0.271 | 0.933 → 1.118 | 0.022 → 0.238 |
| qwen3-1.7b load (s) | 3.0 → 3.0 | 3.0 → 6.5 | — |
| qwen3.5-4b load (s) | 6.0 → 5.5 | 6.5 → 15.5 | — |

Decode is at parity (within about 4 %); the reranker is the Known issue above. B60 load times are not compared:
its 0.9.0 baseline loads (13.5 s and 29.5 s) are far above every later run. First-token times are single samples and noisy: the B50's
discrete GPU measured 0.072 s against 0.025 s for English (0.024 s both for Polish), and a B60 run 1 figure of
0.063 s came back as 0.023 s, the same as 0.9.0, in run 2.

**Observation, not yet explained:** on the two desktops' UHD integrated GPUs, loads are slower and hold more memory
than on 0.9.0: qwen3-1.7b 3.0 → 6.5 s (resident memory 474 → 574 MB), qwen3.5-4b 6.5 → 15.5 s (613 → 1,296 MB) on
the B50's UHD 730, both steady on 0.8.4 and 0.9.0; the B60's UHD 770 showed the same on rc.2 (3.5 → 6.0 s and
7.0 → 14.0 s). Decode and prefill there are within about 4 %, and loads on the discrete GPUs are not slower. With
`default_placement` `"auto"` such an integrated GPU is only a last resort; the release bundle's config places
models on the global `device` instead. Diagnosing it is planned for 0.9.3.

## Test counts

Server counts at the rc.3 commit (rc.4 carries that server code unchanged); `rv` and `rv-pull` counts at the rc.4
commit. The release commit after rc.4 changes documentation only:

- **Automated tests in this repository** (run on every build; anyone can rerun them from the source): the server
  2,458 passed, 0 failed, 18 ignored (the ignored ones need model files, a GPU or espeak-ng); the `rv` admin CLI
  273 passed; the `rv pull` download helper `rv-pull` 139 passed. Together **2,870**.
- **Tests of the project's internal tools:** the test harness 36 passed. It is not part of the public source and
  cannot be rerun from this repository. The 0.9.1 notes said
  the harness would be published with 0.9.2; it was not, and it is now planned for 0.9.3.
- **Live scenarios against a running server** (the harness): on the rc.1 bundle on the laptop,
  `thinking_budget_and_on_demand` (the 0.9.1 scenario: on-demand wait, thinking budgets on a text and a vision model,
  `reasoning_effort`) 9 of 9 and the new `kokoro_speech_espeak` 5 of 5; on the rc.3 bundle on both discrete-GPU
  desktops, those two and `qwen_xml_tool_args_typed` (0.9.1): 9 of 9, 5 of 5 and 1 of 1.

## Not covered

- **The Arc Pro B70:** 0.9.2 ran on the Arc Pro B50 and B60 desktops and the 140V laptop only.
- **On the B60 desktop, rc.3 ran only the speech and harness rows** (and the Bielik rows); its other results are
  from rc.2; in the server, only the Kokoro voices-file check and its message changed between the two.
- **`rv pull` (beta)** ran only on the 140V laptop (rc.4), not on the discrete-GPU desktops.
- **Clients:** Open WebUI ran against rc.1 only, on the laptop, with small text models on the CPU, driven through
  its own API rather than its browser interface; vision, tool calls and speech through Open WebUI, and other chat
  clients, were not run.
- **espeak-ng:** Kokoro ran with espeak-ng 1.51 (both desktops) and 1.52 (the laptop) and no other version; Piper
  voices were not run with 1.51. Kokoro and Piper with `espeak-ng.exe` on Windows were not run.
- **Windows:** this release has no Windows bundle yet; nothing ran on Windows.
- **Realtime:** awaiting a model that another session is loading was tested with a mock engine only.
- **The server ending a reply at a stop string itself:** in every development run OpenVINO GenAI matched the stop
  first, so the server's own cut-and-cancel path ran only in tests.
- **A stop string split by a reasoning block** (a Known issue) is from a test with the Qwen3 parser, not seen on
  hardware.
- **Bielik v3.0 with thinking off** was run non-streaming only on the desktops: the reasoning in
  `reasoning_content` with `reasoning_tokens` 0 was seen there; that a stream sends it in `content` (Known issues)
  is read from the code.
- **Load time and memory against 0.9.0 on the Arc 140V** were not measured (the integrated-GPU observation above
  is from the desktops' UHD GPUs only).
- **Speech-to-text English-only (`.en`) models:** none on any test machine.
- **The NPU** with Bielik's or Mistral's special-token handling (no NPU chat model registered on the laptop; the
  desktops have no NPU).
- **Gemma's image-token rule** is read from the model's files, not measured.

Carried over from 0.9.1, not re-tested: on an Intel integrated GPU a `rv resize` shrink refused by the system-RAM
check leaves the model unloaded (`resize_not_restored`); realtime can lose the first word when a client sends very
small audio messages; a worker crash seen once during an eviction on a Lunar Lake laptop; `rv deregister` /
`rv save-defaults` without a terminal need `-y`; unloading the reranker can crash on some CPU setups.
