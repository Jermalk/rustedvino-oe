RustedVINO 1.0.0-ninja.1 — a preview edition built on one nightly of OpenVINO GenAI 2027, so that Qwen4-35B-A3B can run on an Intel Arc Pro B70 today. **Experimental, not for production.** The stable line stays 0.9.x on OpenVINO GenAI 2026.4.1 and is not affected.

## What this is

- **One pinned nightly runtime.** The bundle ships and links OpenVINO 2027.0.0-24178-8337366952c, OpenVINO GenAI 2027.0.0.0-3738-bf116defadf and OpenVINO Tokenizers 2027.0.0.0-764-87947a48e07 (nightly dev20261203), in its `lib/` folder. At startup the server checks that the GenAI library it loaded is the build its headers came from, and exits with code 78 if not. `./rustedvino --version` and `GET /health` (`runtime` object, `edition: "ninja"`) show the pin.
- **Why a nightly:** Qwen4-35B-A3B needs the 2027 runtime, and OpenVINO GenAI 2027.0.0 is not released as stable yet. When it is, RustedVINO **1.0.0** moves to it and the ninja editions end. A newer nightly would be a new edition, `1.0.0-ninja.2`, never a silent update of this one. (Semantic versioning sorts `1.0.0-ninja.N` below `1.0.0`.)
- **Distributed as a binary bundle only**, Linux x86_64. There is no Windows ninja bundle. The "Source code" archives GitHub attaches to every release are not the source of this edition (they show the tagged commit of this repository); the ninja source is not published.
- **The bundled OpenVINO libraries are a nightly build**, redistributed unmodified under their Apache-2.0 licence. Nightly builds are not supported by Intel, and this bundle is not an Intel product.

## Download, don't compile

```bash
sha256sum -c rustedvino-linux-x86_64-v1.0.0-ninja.1.tar.gz.sha256
tar xzf rustedvino-linux-x86_64-v1.0.0-ninja.1.tar.gz
cd rustedvino-linux-x86_64-v1.0.0-ninja.1
./rustedvino --version
```

The bundle needs glibc 2.39 or newer (Ubuntu 24.04 and later). Read `README.txt` first: its opening section is specific to this edition. To serve Qwen4-35B-A3B, put the model folder (`Qwen4-35B-A3B-int4-ov`) under `models/`, copy `config.qwen4-35b-a3b.example.json` to `config.json`, check the GPU name with `./rustedvino --list-devices` (the example uses `GPU.1`, the discrete card on a machine that also has an integrated GPU), and start `./rustedvino`. For every other model, `config.example.json` works as in 0.9.2.

**Installing next to 0.9.x:** unpack it in its own folder and give it its own `ov_cache_dir` (the Qwen4 example uses `./ov-cache-ninja`). OpenVINO's compiled-blob cache is not known to be safe across runtime versions. Start it with `RUSTEDVINO_CONFIG=$PWD/config.json ./rustedvino` (or with `./rv start`): on a machine with a 0.9.x install, `/opt/rustedvino/config.json` takes precedence over the bundle's own `config.json` otherwise. Relative paths in the config (`./models`, `./ov-cache-ninja`) are resolved from the bundle folder, because the `rustedvino` wrapper changes into it before it starts the server.

## Qwen4-35B-A3B

Measured on one machine: Intel Arc Pro B70 (32 GB) as `GPU.1`, 62 GB host RAM as the OS reports it, kernel 7.0.11, xe driver. Greedy decoding. These runs used a development build of this edition (commit 8b237e53, 2026-12-04 and 2026-12-05) with the same runtime and the same example configuration (4 GiB KV pool unless stated). **The shipped binary is not that build.** It adds: validation of `response_format` JSON schemas before a request is admitted, a default `repetition_penalty` of 1.0 for Qwen4 (most runs below used 1.1; one run at 1.0 showed no measurable speed difference), a 60 s default queue wait for Qwen4, and a response header that reports a fitted `reasoning_effort` (`x-reasoning-effort-fitted`; observed on the shipped build as `medium->high` and `none->off`). **The shipped binary was then run on the same B70 from the extracted bundle** (build bc93d4b8, the release tarball, example config, shipped defaults, 2026-12-05), with 39 of 39 acceptance checks passing. The table gives both: the shipped build first where it was measured, then the development build. The long-chat, 129k and recall figures come from the development build only.

| | measured |
|---|---|
| Decode, short to ~15k-token prompts (warm, 256 tokens generated) | **shipped build: 75.3–77.5 tok/s short (36 tokens), 74.1–74.7 at ~8k, 73.4–73.5 at ~14.8k** (n = 2–3 per point, one run). Development build: 70.9–73.6 tok/s at 36 to 14,797 tokens (single lower runs: 66.37 on the first request after load, 68.13 in one run at `repetition_penalty` 1.0) |
| Decode in one growing chat | 70–74 tok/s to 15k tokens, 66.3 at 36k, **57.5–58.4 at 56–60k**, 60.3–61.4 at 67–73k, **~60 at ~90k**, **53.7 at 129,187 tokens** (6 GiB pool) |
| Time to first token, short prompt, warm | shipped build: 112–123 ms; development build: 113–129 ms |
| Load | shipped build: 35.4 s cold (empty blob cache). Development build: 44.0 s cold (in a memory-capped test scope that hit its limit, a likely contributor); later loads 16.6–34 s |
| VRAM | ~22.0–22.15 GiB after load with a 4 GiB KV pool; 26,480 MiB (25.9 GiB) at 129k tokens with a 6 GiB pool |
| Host RAM | 20.55–20.8 GB peak while loading (development build; the conservative figure — on the shipped build the kernel's high-water mark for the whole cold load was 16.4 GB in one run), then ~2.75–3.5 GB when memory is capped and page cache is reclaimed (uncapped, the shipped build showed 19.4 GB of reclaimable file-mapped weights plus 1.1 GB anonymous right after load); grows with context (16.7 GB file-backed at 73k) |

**Context limit = the KV pool you configure.** `kv_cache_gb: 4` (the example) admits prompts up to **89,128** tokens; `kv_cache_gb: 6` (with `cache_size_gb: 6`) up to **133,693**. A longer prompt is refused with **400 `context_length_exceeded`** before the model sees it (measured: on the shipped build, a 101,459-token prompt was refused against the 89,128 limit, streaming and non-streaming, and the model kept serving; on the development build, refused at 91,355 estimated tokens on the 4 GiB pool; the same request was accepted on the 6 GiB pool, and that chat grew to 129,187 tokens). These limits come from a conservative estimate, not from a measured pool overflow (known hazard H8). Decode stays above the project's 60 tok/s target to at least 48k (64.8), dips below it at 56–60k (57.5–58.4), reads 60–61 again from 67k to ~90k, and falls to 53.7 tok/s at 129k.

**Long-context recall** (same machine): a needle test scored 30/30 at prompts up to ~85k tokens, 12/12 with the fact at 1 % and 5 % depth, and 12/12 for a fact planted in the first turn of a long chat. In one long multi-turn chat at `reasoning_effort: low`, the model began to answer "you haven't told me that" about facts given earlier, from 11–24k tokens on, and then repeated its own earlier denials; the facts were in the prompt. That is the model's behaviour, not a server error, but plan for it.

## Not supported, or not yet

- **Linux x86_64 only.** No Windows bundle for this edition.
- **Qwen4-35B-A3B serves one generation at a time** (no continuous batching for it); a second request waits up to 60 s by default, then gets **429**. (The 60 s default was not timed live, also not in the shipped-build run; the 429s measured in testing used the earlier 5 s default.)
- **No MTP / speculative decoding for Qwen4-35B-A3B.**
- **Tested hardware for Qwen4-35B-A3B: the Arc Pro B70 only.** An Arc Pro B60 (24 GB) is untested; the GPU-side weights alone are ~18 GB. 16 GB cards and Lunar Lake laptops are not expected to fit it.
- **Its ~21 GB host-RAM spike while loading, and the host RAM that grows with context, are not in the server's admission accounting.** Do not load it beside other large models on a machine without RAM to spare.
- **Other models:** the code that serves them is the same as 0.9.2's, but on this nightly runtime it was verified live only in part: 21 of 74 harness scenarios, with the same pass counts as 0.9.2 on those 21. Eviction, admin load/unload during chat, config reload, realtime, speculative decoding, NPU and Kokoro were not run on this runtime.

## Known hazards

Every hazard, with its evidence and workaround, is in `dev/ninja/KNOWN_HAZARDS.md` inside the bundle. The ones to read before deploying:

- **H1 (high):** on this nightly, one failed generation step can leave a model refusing every later request while it still reports ready. The one known trigger (a malformed `response_format.json_schema`) is now refused with 400 before it reaches the model: verified live on the CPU with small models and, on the shipped binary, on Qwen4-35B-A3B on the B70: 400 in 7 ms (non-streaming) and before any SSE (streaming), and valid requests were still served afterwards. If it happens: unload and reload the model (`rv unload` / `rv load`), or restart the server.
- **H2 (high):** twice, early in testing, the server crashed while compiling GPU kernels for a cold load. The cause is unknown; 42 later cold launches did not crash, but none of them reproduced the condition of the two crashes. Run the server under its supervisor (`--supervise`) or a service manager, and watch the first cold loads on a new machine.
- **H7 / H8:** the host-RAM and context-limit points above.

## How it was tested

- The release binary was built on Ubuntu 24.04 (glibc 2.39 floor, checked), against the pinned nightly, and the bundled libraries were checked against the recorded sha256 of the pin. From the unpacked bundle, with no OpenVINO on the library path: `--version`, the startup check, `/health` (`edition: "ninja"`, nightly runtime), `/v1/models` and one streaming and one non-streaming chat with a small model on the CPU.
- The release tarball on the B70 with Qwen4-35B-A3B (2026-12-05, from the extracted bundle, example config, shipped defaults): 39 of 39 acceptance checks passed: checksum, clean-environment start, startup check, `/health` and `/v1/models`, streaming and non-streaming chat, `reasoning_effort` (header), tool calls (streaming and not), valid and invalid `json_schema`, the context gate (a 101,459-token prompt refused against 89,128), decode speed, clean SIGTERM shutdown with VRAM released.
- On development builds of this edition: the Qwen4-35B-A3B measurements above; a regression run of 21 harness scenarios against 0.9.2.
- Test suites on the release source (commit bc93d4b8 plus this release's packaging changes, nightly runtime, CPU, 2026-12-05): 2,310 unit tests passed (14 ignored) and 189 integration tests passed, 0 failed.

## Licences

RustedVINO is Apache-2.0. The bundled OpenVINO, OpenVINO GenAI and OpenVINO Tokenizers libraries are the unmodified files of Intel's nightly Python wheels (dev20261203), redistributed under their Apache-2.0 licence, with those wheels' licence and third-party notice files in `licenses/openvino/`. Nightly builds are not supported by Intel; this bundle is not an Intel product. The exact Rust dependency versions are in `licenses/Cargo.lock`. Third-party notices: THIRD-PARTY.md and `licenses/` in the bundle.
