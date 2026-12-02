// ============================================================
// src/metrics.rs — Prometheus /metrics surface (Phase 3.3)
// ============================================================
// Establishes the global `metrics` recorder + the Prometheus text
// exporter, and exposes the state gauges that read values already
// tracked elsewhere in the server (engine capacity counters, ready
// models, configured VRAM). Names mirror vLLM for ecosystem
// compatibility; everything is served same-port on :11437.
//
// TWO FAMILIES OF METRICS LIVE HERE:
//
// 1. PULL MODEL (state gauges): reflect *current* state, so they are set at
//    scrape time by `record_state()` (called from the /metrics handler)
//    rather than pushed on the request hot path.
//
// 2. PUSH MODEL (hot-path counters/histograms, Phase 3.4): tokens, tok/s,
//    TTFT, request duration. These are emitted from inside the cb-engine
//    thread's per-token loop. To keep that loop cheap, the engine caches the
//    metric *handles* once at thread start (see [`HotMetrics`]) — each
//    handle resolves its labels exactly once, so a per-token emit is a single
//    atomic op, not a registry lookup. The handles are no-ops when no global
//    recorder is installed (unit tests), so constructing `HotMetrics` is
//    always safe.
// ============================================================

use metrics::{Counter, Gauge, Histogram, Unit};
use metrics::{counter, describe_counter, describe_gauge, describe_histogram, gauge, histogram};
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder, PrometheusHandle};

use crate::model_manager::{MetricsSnapshot, ModelKind};

// ---- Metric names (vLLM-compatible) ---------------------------------

// State gauges (pull-at-scrape, Phase 3.3).
const REQUESTS_RUNNING: &str = "rustedvino_requests_running";
const REQUESTS_MAX: &str = "rustedvino_requests_max";
const REQUESTS_WAITING: &str = "rustedvino_requests_waiting";
const MODEL_LOADED: &str = "rustedvino_model_loaded";
const GPU_POISONED: &str = "rustedvino_gpu_poisoned";
const KV_GATE_MODE: &str = "rustedvino_kv_gate_mode";
const KV_SCHEDULER_DROP_TOTAL: &str = "rustedvino_kv_scheduler_drop_total";
const VRAM_TOTAL_BYTES: &str = "rustedvino_vram_total_bytes";
const VRAM_USED_BYTES: &str = "rustedvino_vram_used_bytes";

/// The tracker's unit (GiB: the KV pools it books are exact byte counts over 2^30, and the device
/// inventory reports device memory in GiB) to a whole number of bytes for the `*_bytes` gauges. Rounded so accumulated float error shows up as
/// `16722654720`, not `16722654720.000002`, and clamped so an idle tracker
/// reads `0`, not `-0` (Windows pass 2, D14).
fn gb_to_bytes(gb: f64) -> f64 {
    let bytes = (gb * 1_073_741_824.0).round();
    if bytes > 0.0 { bytes } else { 0.0 }
}
const PROCESS_GPU_MEMORY_BYTES: &str = "rustedvino_process_gpu_memory_bytes";

/// Process and host memory (C26, pull-at-scrape, Linux only): the figures the server already reads
/// for admission, exported so an operator can watch RSS and free RAM without a second agent on the
/// box. Absent (never 0) where the OS cannot measure them, like [`PROCESS_GPU_MEMORY_BYTES`].
const PROCESS_RESIDENT_MEMORY_BYTES: &str = "rustedvino_process_resident_memory_bytes";
const PROCESS_RSS_ANON_BYTES: &str = "rustedvino_process_rss_anon_bytes";
const HOST_MEMORY_AVAILABLE_BYTES: &str = "rustedvino_host_memory_available_bytes";
const HOST_MEMORY_TOTAL_BYTES: &str = "rustedvino_host_memory_total_bytes";
const MODEL_GPU_MEMORY_ESTIMATE_BYTES: &str = "rustedvino_model_gpu_memory_estimate_bytes";

/// `OpenVINO` compile-cache disk usage (the project's internal engineering log)
/// — pushed from the background sweep (`ModelManager::prune_ov_cache_if_over_budget`,
/// every `ov_cache_sweep_interval_secs`), not pulled at scrape time: computing
/// it walks every file in `ov_cache_dir` and its `kv-*` subdirectories (thousands of tiny `.cl_cache` files
/// on a long-lived box), too expensive to redo on every `/metrics` scrape.
/// Reported whenever `ov_cache_dir` is configured, regardless of whether
/// `ov_cache_max_gb` bounds it — the original gap this plan set out to close
/// was "no visibility at all," which existed independently of pruning ever
/// being configured.
const OV_CACHE_BYTES: &str = "rustedvino_ov_cache_bytes";
const OV_CACHE_PRUNED_BYTES_TOTAL: &str = "rustedvino_ov_cache_pruned_bytes_total";
const OV_CACHE_PRUNED_FILES_TOTAL: &str = "rustedvino_ov_cache_pruned_files_total";

/// Eviction-policy counters (D3, the project's internal engineering log) — what makes the busy-model rule visible in
/// production, above all the failure mode that got the hard rule reverted on 2026-10-04: loads
/// refused for as long as a client keeps another model busy.
///
/// Evictions that proceeded although the model had requests running (an operator's or a load's
/// `force`, or an automatic recovery); `kind` is the engine kind.
const FORCED_EVICTIONS_TOTAL: &str = "rustedvino_forced_evictions_total";
/// Requests that were still running when a forced eviction's drain deadline passed and were
/// aborted (the count of requests, by engine kind).
const EVICTION_ABORTED_REQUESTS_TOTAL: &str = "rustedvino_eviction_aborted_requests_total";
/// Loads refused rather than evicting a busy model: `reason` = `busy` (the only room is held by
/// models with requests running).
const LOAD_REFUSALS_TOTAL: &str = "rustedvino_load_refusals_total";
/// Evictions that did not happen: `reason` = `busy` (the target has requests running; an admin
/// unload, deregister or resize without force) or `incomplete` (a forced eviction's engine was
/// still running its request when the join deadline passed).
const EVICTION_REFUSALS_TOTAL: &str = "rustedvino_eviction_refusals_total";

// Co-residency Slice 3a sizing/policy gauges (pull-at-scrape).
const KV_CACHE_POOL_GB: &str = "rustedvino_kv_cache_pool_gb";
const MODEL_LOAD_DURATION_SECONDS: &str = "rustedvino_model_load_duration_seconds";
const MODEL_PINNED: &str = "rustedvino_model_pinned";
const MODEL_PRIORITY: &str = "rustedvino_model_priority";
const KV_CACHE_USAGE_PERCENT: &str = "rustedvino_kv_cache_usage_percent";
const KV_CACHE_USAGE_SUPPORTED: &str = "rustedvino_kv_cache_usage_supported";

/// KV-cache pressure flag (the project's internal engineering log) — 1
/// while a model's occupancy has been continuously at/above
/// `kv_pressure_threshold_pct` for at least `kv_pressure_sustained_secs`, 0
/// otherwise. Pull-at-scrape via `record_state`/`MetricsSnapshot`, same as
/// its sibling `KV_CACHE_USAGE_PERCENT`/`KV_CACHE_USAGE_SUPPORTED` — the
/// underlying tracker is updated by a separate periodic sweep
/// (`ModelManager::run_kv_pressure_sweep_once`), but reading its current
/// derived state is a cheap in-memory lookup, unlike `OV_CACHE_BYTES` above
/// which would require a real directory walk if pulled at scrape time.
/// Always 0 while `kv_pressure_monitor_enabled` is off.
const KV_CACHE_PRESSURE_FLAGGED: &str = "rustedvino_kv_cache_pressure_flagged";

/// L0 prompt-length gate rejections (`400 context_length_exceeded`) — pushed
/// from the handler layer (`handlers/chat.rs`'s three gates), not the engine
/// thread, since a rejection never reaches `add_request`/the hot path at all.
/// Previously invisible server-side entirely
/// (the project's internal engineering log).
const CONTEXT_LENGTH_EXCEEDED_TOTAL: &str = "rustedvino_context_length_exceeded_total";

/// Concurrent-admission rejections: a request whose own length is within the
/// model's L0 gate ceiling, but that ceiling assumes single-tenant pool
/// ownership — rejected instead because admitting it alongside requests
/// already in flight would overcommit the model's real KV pool capacity
/// (the project's internal engineering log's root-cause entry). Deliberately a
/// separate metric from `CONTEXT_LENGTH_EXCEEDED_TOTAL`: that one means "this
/// request's own prompt is too long," this one means "this prompt is fine
/// alone, the pool is just busy right now" — conflating them would mislead
/// an operator debugging which failure mode they're actually seeing.
const POOL_CAPACITY_REJECTED_TOTAL: &str = "rustedvino_pool_capacity_rejected_total";

/// W7 (0.9.2): special-token strings found in client text and neutralised before the chat
/// template rendered (`neutralize_special_tokens`), per model — one per occurrence. Pushed from
/// the handler layer (chat and realtime). Shows injection attempts and false positives; no
/// content is ever logged.
const SPECIAL_TOKENS_NEUTRALIZED_TOTAL: &str = "rustedvino_special_tokens_neutralized_total";
const KV_MAX_TOKENS_CLAMPED_TOTAL: &str = "rustedvino_kv_max_tokens_clamped_total";

/// Own-budget admission rejections: a single-slot model (`max_concurrent_streams
/// == 1`) rejecting a request whose own `prompt_tokens + max_tokens` can't fit
/// the KV pool — no other in-flight request involved (the single-slot
/// self-overflow fix). Deliberately a separate metric from
/// `POOL_CAPACITY_REJECTED_TOTAL`: that one means "the pool is busy with other
/// requests right now, retry shortly" (genuinely good advice); this one means
/// "this request's own generation budget can never fit here, retrying the same
/// request will fail identically" — conflating them would give an operator (or
/// a client's retry logic) the wrong advice for this case.
const OWN_BUDGET_REJECTED_TOTAL: &str = "rustedvino_own_budget_rejected_total";

// Per-key request attribution (labeled only by a Bearer key's last 6
// characters — see `record_key_usage`'s doc comment for the full safety
// contract). Two metrics, not one: the counter alone only answers "which
// key has the highest cumulative total since boot," not "which key is
// active *right now*" — this box has no Prometheus `rate()` query running
// against it, so the gauge is what actually makes the counter interpretable
// without a TSDB.
const KEY_USAGE_TOTAL: &str = "rustedvino_key_usage_total";
const KEY_LAST_SEEN_TIMESTAMP_SECONDS: &str = "rustedvino_key_last_seen_timestamp_seconds";

// Hot-path counters/histograms (push from the engine thread, Phase 3.4).
const TOKENS_GENERATED_TOTAL: &str = "rustedvino_tokens_generated_total";
const REQUESTS_TOTAL: &str = "rustedvino_requests_total";
const TOKENS_PER_SECOND: &str = "rustedvino_tokens_per_second";
const TTFT_SECONDS: &str = "rustedvino_ttft_seconds";
const REQUEST_DURATION_SECONDS: &str = "rustedvino_request_duration_seconds";
// 0.9.1 V1-usage: per-request prompt work, reasoning share, prefill speed.
const PROMPT_TOKENS_TOTAL: &str = "rustedvino_prompt_tokens_total";
const REASONING_TOKENS_TOTAL: &str = "rustedvino_reasoning_tokens_total";
const PREFILL_TOKENS_PER_SECOND: &str = "rustedvino_prefill_tokens_per_second";

/// Shortest prompt (in tokens) that records a `rustedvino_prefill_tokens_per_second` sample. A
/// short prompt's first token is dominated by fixed per-request cost (template, scheduling, one
/// decode step), so its rate says nothing about prefill. A hard constant on purpose, not a config
/// key. The prompt and reasoning counters count every finished request regardless.
pub const PREFILL_MIN_PROMPT_TOKENS: usize = 256;

/// STT/TTS real-time factor (processing time ÷ audio duration, dimensionless).
/// Emitted by both offline endpoints (`/v1/audio/transcriptions`,
/// `/v1/audio/speech`) and the realtime voice pipeline — both paths route
/// through the same `SttHandle`/`TtsHandle` engine threads, so one metric
/// covers both without a `path` label.
const RTF_RATIO: &str = "rustedvino_rtf_ratio";

// Realtime voice pipeline metrics (push from realtime.rs, observability pass).
const RT_CONNECTIONS_TOTAL: &str = "rustedvino_realtime_connections_total";
const RT_TURNS_TOTAL: &str = "rustedvino_realtime_turns_total";
const RT_STT_DURATION_SECONDS: &str = "rustedvino_realtime_stt_duration_seconds";
const RT_LLM_DURATION_SECONDS: &str = "rustedvino_realtime_llm_duration_seconds";
const RT_TTS_SENTENCES_TOTAL: &str = "rustedvino_realtime_tts_sentences_total";

/// Histogram buckets for time-to-first-token (seconds). TTFT is dominated by
/// prefill; sub-second is the healthy range, with a long tail for big prompts.
const TTFT_BUCKETS: &[f64] = &[0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0];

/// Histogram buckets for end-to-end request duration (seconds). Spans a short
/// chat reply through a multi-thousand-token generation.
const DURATION_BUCKETS: &[f64] = &[0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0];

/// Histogram buckets for Whisper STT latency (seconds). STT is roughly linear
/// with audio length; typical single-utterance times are 0.1 s–2 s on GPU.
const RT_STT_BUCKETS: &[f64] = &[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0];

/// Histogram buckets for realtime LLM turn duration (seconds). The voice
/// pipeline terminates at first-complete-response, not at stream start, so
/// this spans decode of the full reply (typically 1 s–20 s for 512 tok cap).
const RT_LLM_BUCKETS: &[f64] = &[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0];

/// Histogram buckets for STT/TTS real-time factor. GPU-accelerated inference
/// is typically well under 1.0 (faster than real time); CPU/NPU paths can
/// approach or exceed it.
const RTF_BUCKETS: &[f64] = &[0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0];

/// Histogram buckets for effective prefill speed (prompt tokens per second). Spans an NPU or CPU
/// prefill (tens of tok/s) through a dGPU prefill with prefix-cache hits (thousands), roughly
/// evenly on a log scale so the p50 lands within a factor of ~1.5 anywhere in 10–5,000 tok/s.
const PREFILL_TPS_BUCKETS: &[f64] = &[
    10.0, 25.0, 50.0, 100.0, 200.0, 350.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0, 5000.0,
];

/// Install the global Prometheus recorder and register metric descriptions.
///
/// Returns a [`PrometheusHandle`] whose `render()` produces the text
/// exposition format. Call **once** at startup (the recorder is process-global).
///
/// # Errors
/// Returns an error if a global recorder is already installed.
pub fn install() -> anyhow::Result<PrometheusHandle> {
    // Render the two latency metrics as Prometheus *histograms* (bucketed)
    // rather than the exporter's default *summary* (quantiles): buckets are
    // aggregatable across replicas and are what vLLM dashboards expect.
    let handle = PrometheusBuilder::new()
        .set_buckets_for_metric(Matcher::Full(TTFT_SECONDS.to_owned()), TTFT_BUCKETS)
        .map_err(|e| anyhow::anyhow!("failed to set TTFT buckets: {e}"))?
        .set_buckets_for_metric(
            Matcher::Full(REQUEST_DURATION_SECONDS.to_owned()),
            DURATION_BUCKETS,
        )
        .map_err(|e| anyhow::anyhow!("failed to set duration buckets: {e}"))?
        .set_buckets_for_metric(
            Matcher::Full(RT_STT_DURATION_SECONDS.to_owned()),
            RT_STT_BUCKETS,
        )
        .map_err(|e| anyhow::anyhow!("failed to set realtime STT buckets: {e}"))?
        .set_buckets_for_metric(
            Matcher::Full(RT_LLM_DURATION_SECONDS.to_owned()),
            RT_LLM_BUCKETS,
        )
        .map_err(|e| anyhow::anyhow!("failed to set realtime LLM buckets: {e}"))?
        .set_buckets_for_metric(Matcher::Full(RTF_RATIO.to_owned()), RTF_BUCKETS)
        .map_err(|e| anyhow::anyhow!("failed to set RTF buckets: {e}"))?
        .set_buckets_for_metric(
            Matcher::Full(PREFILL_TOKENS_PER_SECOND.to_owned()),
            PREFILL_TPS_BUCKETS,
        )
        .map_err(|e| anyhow::anyhow!("failed to set prefill buckets: {e}"))?
        .install_recorder()
        .map_err(|e| anyhow::anyhow!("failed to install Prometheus recorder: {e}"))?;
    register_metrics();
    Ok(handle)
}

/// Register `# HELP`/`# TYPE` metadata for every metric.
fn register_metrics() {
    register_state_gauges();
    register_hot_path_metrics();
    register_key_usage_metrics();
    register_client_text_metrics();
    register_eviction_metrics();
    register_ov_cache_metrics();
    register_memory_metrics();
}

/// Process and host memory gauges — see [`PROCESS_RESIDENT_MEMORY_BYTES`].
fn register_memory_metrics() {
    describe_gauge!(
        PROCESS_RESIDENT_MEMORY_BYTES,
        Unit::Bytes,
        "Resident memory of this server process (VmRSS of /proc/self/status: anonymous plus \
         file-backed pages such as mapped model files), read at scrape time (Linux only)"
    );
    describe_gauge!(
        PROCESS_RSS_ANON_BYTES,
        Unit::Bytes,
        "Anonymous resident memory of this server process (RssAnon of /proc/self/status), read at \
         scrape time (Linux only) — the figure the system-RAM admission measures loads with"
    );
    describe_gauge!(
        HOST_MEMORY_AVAILABLE_BYTES,
        Unit::Bytes,
        "Host memory available for new allocations without swapping (MemAvailable of \
         /proc/meminfo), read at scrape time (Linux only) — the live figure the RAM floor checks"
    );
    describe_gauge!(
        HOST_MEMORY_TOTAL_BYTES,
        Unit::Bytes,
        "Total host memory (MemTotal of /proc/meminfo), read at scrape time (Linux only)"
    );
}

/// OV compile-cache disk usage — see [`OV_CACHE_BYTES`]'s doc comment.
fn register_ov_cache_metrics() {
    describe_gauge!(
        OV_CACHE_BYTES,
        Unit::Bytes,
        "Total on-disk size of ov_cache_dir (OpenVINO's compiled-blob cache plus its OpenCL/oneDNN kernel-cache files), as of the last background sweep. Absent entirely when ov_cache_dir is not configured; present but static between sweeps otherwise, regardless of whether ov_cache_max_gb bounds it"
    );
    describe_counter!(
        OV_CACHE_PRUNED_BYTES_TOTAL,
        Unit::Bytes,
        "Cumulative bytes reclaimed by ov_cache pruning since server start. Only increments when ov_cache_max_gb is configured and the cache was over budget at a sweep"
    );
    describe_counter!(
        OV_CACHE_PRUNED_FILES_TOTAL,
        Unit::Count,
        "Cumulative .blob files deleted by ov_cache pruning since server start. Same gating as rustedvino_ov_cache_pruned_bytes_total"
    );
}

/// Eviction-policy counters — see [`FORCED_EVICTIONS_TOTAL`].
fn register_eviction_metrics() {
    describe_counter!(
        FORCED_EVICTIONS_TOTAL,
        Unit::Count,
        "Evictions that went ahead although the model had requests running (a forced load, an \
         admin force, or an automatic recovery eviction). `kind` label: the engine kind. \
         Cumulative since server start."
    );
    describe_counter!(
        EVICTION_ABORTED_REQUESTS_TOTAL,
        Unit::Count,
        "Requests still running when a forced eviction's drain deadline passed, and aborted. \
         `kind` label: the engine kind. Cumulative since server start."
    );
    describe_counter!(
        LOAD_REFUSALS_TOTAL,
        Unit::Count,
        "Loads refused instead of evicting a busy model. `reason` label: busy (the room is held \
         by models with requests running: retry when they finish, or load with force). A \
         sustained rate means clients are keeping other models busy, the failure mode of a \
         hard never-evict-busy rule. Cumulative since server start."
    );
    describe_counter!(
        EVICTION_REFUSALS_TOTAL,
        Unit::Count,
        "Evictions that did not happen. `reason` label: busy (the target has requests running: \
         an admin unload, deregister or resize without force) | incomplete (a forced eviction's \
         engine was still running its request at the join deadline; its memory is released when \
         it exits). Cumulative since server start."
    );
}

/// Per-key request attribution — see [`KEY_USAGE_TOTAL`]'s doc comment.
fn register_key_usage_metrics() {
    describe_counter!(
        KEY_USAGE_TOTAL,
        Unit::Count,
        "Requests attributed to a specific Bearer key, labeled only by its last 6 characters \
         (the full key never appears in any metric). Cumulative since server start, not a \
         rolling window — pair with rustedvino_key_last_seen_timestamp_seconds to tell \
         \"high total, quiet lately\" from \"active right now.\" Only successfully-authenticated \
         requests count: a key under 12 characters is skipped entirely (its last 6 chars would \
         be most/all of the actual secret), and rejected/401/403 attempts are deliberately not \
         counted — counting arbitrary presented (not necessarily valid) tokens here would turn \
         this metric's currently-bounded label cardinality (one series per *configured* key) \
         into an attacker-controlled unbounded one."
    );
    describe_gauge!(
        KEY_LAST_SEEN_TIMESTAMP_SECONDS,
        Unit::Seconds,
        "Unix timestamp of the most recent request attributed to this key suffix (see \
         rustedvino_key_usage_total). Same label, same safety contract, same 12-character floor."
    );
}

/// Client-text safety — see [`SPECIAL_TOKENS_NEUTRALIZED_TOTAL`] (W7).
fn register_client_text_metrics() {
    describe_counter!(
        SPECIAL_TOKENS_NEUTRALIZED_TOTAL,
        Unit::Count,
        "Occurrences of the model's own special-token strings (e.g. <|im_end|>) in client-supplied \
         chat or realtime text that were neutralised (a U+2060 word joiner after the first \
         character) before the chat template rendered, so they could not become control tokens \
         (neutralize_special_tokens). Non-zero means injection attempts or text that merely \
         quotes those strings."
    );
}

/// State gauges (pull-at-scrape) + Co-residency Slice 3a sizing/policy gauges.
fn register_state_gauges() {
    describe_gauge!(
        REQUESTS_RUNNING,
        Unit::Count,
        "Requests admitted to an engine slot and not yet finished (actively running). See requests_waiting for the admission-gate queue"
    );
    describe_gauge!(
        REQUESTS_MAX,
        Unit::Count,
        "Configured maximum concurrent request slots (the 429 capacity gate)"
    );
    describe_gauge!(
        REQUESTS_WAITING,
        Unit::Count,
        "Requests admitted but not yet actively processed: CB counts callers parked at the admission gate; the single-stream VLM counts queued-but-not-running"
    );
    describe_gauge!(
        GPU_POISONED,
        Unit::Count,
        "1 once an out-of-resources failure has poisoned the GPU context (every GPU model is then unusable until the server restarts), 0 otherwise"
    );
    describe_gauge!(
        KV_GATE_MODE,
        Unit::Count,
        "1 for the prompt-length gate mode a loaded text or vision model uses (`mode` label), 0 once it is unloaded. `exact` = from the model's real KV layout and pool, `legacy` = the 0.8.x estimate"
    );
    describe_gauge!(
        MODEL_LOADED,
        Unit::Count,
        "1 if the model is loaded and Ready, 0 otherwise"
    );
    describe_gauge!(
        VRAM_TOTAL_BYTES,
        Unit::Bytes,
        "Total VRAM configured for the inference device"
    );
    describe_gauge!(
        VRAM_USED_BYTES,
        Unit::Bytes,
        "VRAM reserved across all loaded models of every kind (weights + KV pool)"
    );
    describe_gauge!(
        PROCESS_GPU_MEMORY_BYTES,
        Unit::Bytes,
        "Device memory this process actually holds, per DRM driver and region, read from \
         /proc/self/fdinfo (Linux only) — measured, unlike the configured vram_gb accounting"
    );
    describe_gauge!(
        MODEL_GPU_MEMORY_ESTIMATE_BYTES,
        Unit::Bytes,
        "Estimated device memory per loaded model: the measured change across its load plus \
         runtime growth (embedding batch cache); compare with its configured vram_gb"
    );

    // Co-residency Slice 3a: sizing + policy gauges.
    describe_gauge!(
        KV_CACHE_POOL_GB,
        Unit::Gibibytes,
        "KV cache pool reserved for the model at load time (GB); 0 when the model is not loaded"
    );
    describe_gauge!(
        MODEL_PINNED,
        Unit::Count,
        "1 if the model is operator-pinned (never an eviction victim), 0 otherwise"
    );
    describe_gauge!(
        MODEL_PRIORITY,
        Unit::Count,
        "Operator soft eviction-order weight: higher is evicted later"
    );
    describe_gauge!(
        KV_CACHE_USAGE_PERCENT,
        Unit::Percent,
        "Live KV-cache pool occupancy (0-100) from the engine's last step; 0 when idle, unloaded, or (see rustedvino_kv_cache_usage_supported) unmeasurable for this engine kind"
    );
    describe_gauge!(
        KV_CACHE_USAGE_SUPPORTED,
        Unit::Count,
        "1 if rustedvino_kv_cache_usage_percent is a trustworthy live reading for this model, 0 if it's a structurally-unmeasurable value that can't be told apart from a genuinely empty pool (e.g. the VLM engine, which has a real KV pool but no public API to query it) or the model is unloaded"
    );
    describe_gauge!(
        KV_CACHE_PRESSURE_FLAGGED,
        Unit::Count,
        "1 if this model's KV occupancy has been continuously at/above kv_pressure_threshold_pct for at least kv_pressure_sustained_secs, 0 otherwise (including when kv_pressure_monitor_enabled is off). Detect-and-flag only — no eviction/resize is ever triggered by this alone; see POST /v1/admin/models/{id}/resize"
    );
    describe_gauge!(
        MODEL_LOAD_DURATION_SECONDS,
        Unit::Seconds,
        "Wall-clock duration of this model's most recent successful load (engine construction/JIT-compile time only, not admission-check or HTTP overhead). The device label (CPU/GPU/NPU/GPU.1...) is the model's actual resolved silicon, same as every other per-model gauge. Retained across eviction — reports the last-known figure for a model that's since been unloaded rather than the series disappearing"
    );
}

/// Hot-path counters/histograms (Phase 3.4) + realtime voice pipeline metrics.
fn register_hot_path_metrics() {
    describe_counter!(
        KV_SCHEDULER_DROP_TOTAL,
        Unit::Count,
        "Requests the continuous-batching scheduler ignored because the KV pool had no room for them (reported to the client as a retryable 503). A rising count means the prompt-length gate admits more than the pool holds"
    );
    describe_counter!(
        TOKENS_GENERATED_TOTAL,
        Unit::Count,
        "Output tokens generated across all requests (non-empty per-step deltas)"
    );
    describe_counter!(
        REQUESTS_TOTAL,
        Unit::Count,
        "Generation requests accepted by the engine (excludes 404/429/503 rejected before generation). The `modality` label splits text-only requests from image-bearing (multimodal) ones, even on a single VLM engine"
    );
    describe_counter!(
        CONTEXT_LENGTH_EXCEEDED_TOTAL,
        Unit::Count,
        "L0 prompt-length gate rejections (400 context_length_exceeded) before the request ever reached the engine — a clean, expected rejection, not a fault. The `gate` label (cb/vlm/npu) distinguishes which pipeline rejected, since NPU shares the cb path's text_gen kind label"
    );
    describe_counter!(
        KV_MAX_TOKENS_CLAMPED_TOTAL,
        Unit::Count,
        "Vision requests whose max_tokens was lowered so the prompt and the answer fit the KV pool (finish_reason length when the clamp binds): the client asked for more than the pool can hold alongside this prompt. A clean, expected outcome, not a fault"
    );
    describe_counter!(
        POOL_CAPACITY_REJECTED_TOTAL,
        Unit::Count,
        "Concurrent-admission rejections: this request's own prompt is within the model's length gate, but admitting it now would overcommit the KV pool alongside requests already in flight — a clean, expected rejection distinct from context_length_exceeded, not a fault"
    );
    describe_counter!(
        OWN_BUDGET_REJECTED_TOTAL,
        Unit::Count,
        "Own-budget admission rejections on a single-slot model (max_concurrent_streams == 1): this request's own prompt_tokens + max_tokens exceeds the KV pool, with no other in-flight request involved — distinct from pool_capacity_rejected because retrying the identical request will fail identically; the client needs a smaller max_tokens, not a delay"
    );
    describe_gauge!(
        TOKENS_PER_SECOND,
        Unit::CountPerSecond,
        "Exponential moving average of aggregate engine decode throughput (tokens/sec across the live batch)"
    );
    describe_histogram!(
        TTFT_SECONDS,
        Unit::Seconds,
        "Time from request arrival (handler entry) to its first generated token. Carries a `modality` label (text vs multimodal)"
    );
    describe_counter!(
        PROMPT_TOKENS_TOTAL,
        Unit::Count,
        "Prompt (input) tokens of finished generation requests, as the engine counted them (the same figure as usage.prompt_tokens). Carries a `modality` label (text vs multimodal)"
    );
    describe_counter!(
        REASONING_TOKENS_TOTAL,
        Unit::Count,
        "Reasoning tokens of finished generation requests (the same figure as usage.completion_tokens_details.reasoning_tokens): tokens inside the reasoning block, markers included. Exact on text CB models; approximate on VLM/NPU (a tokenizer recount of the reasoning text). Carries a `modality` label"
    );
    describe_histogram!(
        PREFILL_TOKENS_PER_SECOND,
        Unit::CountPerSecond,
        "Prompt tokens per second, effective prefill (prefix-cache hits included): prompt tokens divided by the time from the engine starting this request to its first generated token, excluding queue and admission time. Recorded only for prompts of at least 256 tokens. Under continuous batching the interval also holds other requests' steps. Carries a `modality` label"
    );
    describe_histogram!(
        REQUEST_DURATION_SECONDS,
        Unit::Seconds,
        "End-to-end request duration from handler entry to final token. Carries a `modality` label (text vs multimodal)"
    );
    describe_histogram!(
        RTF_RATIO,
        Unit::Count,
        "STT/TTS real-time factor: processing time divided by audio duration. Below 1.0 is faster than real time. Covers both offline endpoints and the realtime voice pipeline (same engine thread either way); `kind` label is stt or tts"
    );

    // Realtime voice pipeline metrics.
    describe_counter!(
        RT_CONNECTIONS_TOTAL,
        Unit::Count,
        "WebSocket connections accepted on GET /v1/realtime"
    );
    describe_counter!(
        RT_TURNS_TOTAL,
        Unit::Count,
        "Completed voice pipeline turns. `result` label: ok | stt_error | llm_error | cancelled | \
         barge_in | admission_rejected"
    );
    describe_histogram!(
        RT_STT_DURATION_SECONDS,
        Unit::Seconds,
        "Whisper STT latency per voice turn (seconds from wav start to transcript)"
    );
    describe_histogram!(
        RT_LLM_DURATION_SECONDS,
        Unit::Seconds,
        "LLM decode latency per voice turn (seconds from add_request to final token)"
    );
    describe_counter!(
        RT_TTS_SENTENCES_TOTAL,
        Unit::Count,
        "TTS synthesis attempts per sentence. `result` label: ok | dropped"
    );
}

// ---- Hot-path metric handles (Phase 3.4) ----------------------------

/// Per-request input modality — the dimension that distinguishes a text-only
/// request from one carrying image content, **even on the same engine**. `kind`
/// labels the engine (a property of the loaded model); `modality` labels the
/// request (a property of its content). A VLM serves both, so its
/// `requests_total{kind="vision"}` splits into `modality="text"` and
/// `modality="multimodal"`; a text-gen engine only ever emits `modality="text"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modality {
    /// No image content parts — a pure text prompt. Every CB/text-gen request,
    /// and a text-only request served by a VLM.
    Text,
    /// At least one image content part (only reachable on a `Vision` engine).
    Multimodal,
}

impl Modality {
    /// Number of variants — the length of the cached per-request handle array.
    const COUNT: usize = 2;

    /// The Prometheus `modality` label value.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Modality::Text => "text",
            Modality::Multimodal => "multimodal",
        }
    }
}

/// Per-request metric handles for one `(kind, modality)` pair. Cached so a
/// per-request emit is a single handle call, not a label resolution.
struct PerRequestMetrics {
    /// `rustedvino_requests_total` — incremented when a request is accepted.
    requests_total: Counter,
    /// `rustedvino_ttft_seconds` — recorded once per request (first token).
    ttft_seconds: Histogram,
    /// `rustedvino_request_duration_seconds` — recorded once per request (finish).
    request_duration: Histogram,
    /// `rustedvino_prompt_tokens_total` — the engine's prompt count, once per finished request.
    prompt_tokens: Counter,
    /// `rustedvino_reasoning_tokens_total` — the usage reasoning figure, once per finished request.
    reasoning_tokens: Counter,
    /// `rustedvino_prefill_tokens_per_second` — once per request whose prompt clears
    /// [`PREFILL_MIN_PROMPT_TOKENS`].
    prefill_tps: Histogram,
}

/// Cached metric handles for the per-token hot path, owned by the engine
/// thread for its whole life.
///
/// Constructing this resolves each handle's `model`/`device`/`kind` (and, for
/// the per-request family, `modality`) labels exactly once at engine start, so
/// emitting a metric inside the per-token loop is a single atomic operation —
/// no registry lookup, no label rendering per token.
///
/// When no global recorder is installed (unit tests, or a build that never
/// called [`install`]), the `metrics` macros return no-op handles, so
/// [`HotMetrics::new`] is always safe to call.
pub struct HotMetrics {
    /// `rustedvino_tokens_generated_total` — incremented per non-empty token.
    /// Kind-labelled only: a batched step mixes requests, so there is no single
    /// per-token modality.
    tokens_generated: Counter,
    /// `rustedvino_tokens_per_second` — set with the throughput EMA per step.
    /// Kind-labelled only (batch-level, same reason as `tokens_generated`).
    tokens_per_second: Gauge,
    /// Per-request handles indexed by [`Modality`] (`Modality as usize`), so the
    /// `requests_total`/`ttft`/`duration` families split text vs multimodal.
    /// `None` for a modality this engine cannot serve (a text-gen engine has no
    /// `Multimodal` entry), so it never advertises a series it can't increment.
    per_request: [Option<PerRequestMetrics>; Modality::COUNT],
    /// `rustedvino_rtf_ratio` — recorded by STT/TTS engines only (`record_rtf`
    /// is simply never called by other kinds, so their series stay empty).
    rtf: Histogram,
    /// `rustedvino_kv_scheduler_drop_total` - set only by engines that can lose a request to
    /// KV-pool admission (the continuous-batching text engine and the vision engine, via
    /// [`HotMetrics::with_kv_scheduler_drops`]); `None` elsewhere, so no other engine (NPU,
    /// embedding, ...) advertises a series that can never move.
    kv_scheduler_drops: Option<Counter>,
}

impl HotMetrics {
    /// Build the handle cache for one engine (one model of one `kind` on one
    /// device). Every handle carries the same `model`/`device`/`kind` label set,
    /// so per-kind throughput is aggregatable in Prometheus (R2).
    #[must_use]
    pub fn new(kind: ModelKind, model_id: &str, device: &str) -> Self {
        // LFO P5: an engine starting on new labels resets the model's old series at once, scraped
        // or not (see `reset_series`).
        with_last_series(|last| note_labels(last, model_id, device, kind.label()));
        let model = model_id.to_owned();
        let dev = device.to_owned();
        let kind_label = kind.label();
        // Resolve the per-request handles once per applicable modality, so an
        // emit is an array index + handle call — no per-request label
        // resolution. Only the modalities an engine can actually serve are
        // registered: every kind serves text; only a `Vision` engine also
        // serves `multimodal` (image-bearing) requests — so a text-gen model
        // never advertises a `modality="multimodal"` series it can't increment.
        let build = |modality: Modality| {
            let m = modality.label();
            PerRequestMetrics {
                requests_total: counter!(REQUESTS_TOTAL, "model" => model.clone(), "device" => dev.clone(), "kind" => kind_label, "modality" => m),
                ttft_seconds: histogram!(TTFT_SECONDS, "model" => model.clone(), "device" => dev.clone(), "kind" => kind_label, "modality" => m),
                request_duration: histogram!(REQUEST_DURATION_SECONDS, "model" => model.clone(), "device" => dev.clone(), "kind" => kind_label, "modality" => m),
                prompt_tokens: counter!(PROMPT_TOKENS_TOTAL, "model" => model.clone(), "device" => dev.clone(), "kind" => kind_label, "modality" => m),
                reasoning_tokens: counter!(REASONING_TOKENS_TOTAL, "model" => model.clone(), "device" => dev.clone(), "kind" => kind_label, "modality" => m),
                prefill_tps: histogram!(PREFILL_TOKENS_PER_SECOND, "model" => model.clone(), "device" => dev.clone(), "kind" => kind_label, "modality" => m),
            }
        };
        let mut per_request: [Option<PerRequestMetrics>; Modality::COUNT] = [None, None];
        per_request[Modality::Text as usize] = Some(build(Modality::Text));
        if matches!(kind, ModelKind::Vision) {
            per_request[Modality::Multimodal as usize] = Some(build(Modality::Multimodal));
        }
        Self {
            tokens_generated: counter!(TOKENS_GENERATED_TOTAL, "model" => model.clone(), "device" => dev.clone(), "kind" => kind_label),
            tokens_per_second: gauge!(TOKENS_PER_SECOND, "model" => model.clone(), "device" => dev.clone(), "kind" => kind_label),
            per_request,
            rtf: histogram!(RTF_RATIO, "model" => model.clone(), "device" => dev.clone(), "kind" => kind_label),
            kv_scheduler_drops: None,
        }
    }

    /// Registers `rustedvino_kv_scheduler_drop_total{model}` for this engine. Called by the
    /// continuous-batching and vision engines only.
    #[must_use]
    pub fn with_kv_scheduler_drops(mut self, model_id: &str) -> Self {
        self.kv_scheduler_drops =
            Some(counter!(KV_SCHEDULER_DROP_TOTAL, "model" => model_id.to_owned()));
        self
    }

    /// Count one request lost to KV-pool admission (the scheduler ignored it, or the vision
    /// engine wedged on it). No-op for engines that do not register the counter.
    pub fn kv_scheduler_drop(&self) {
        if let Some(c) = &self.kv_scheduler_drops {
            c.increment(1);
        }
    }

    /// Count `count` generated output tokens (per non-empty per-step delta).
    ///
    /// `count` is the real number of tokens the engine reports for that step
    /// — normally `1`, but a speculative-decoding (CB) request can accept
    /// several draft tokens in one verification step, all landing in a
    /// single delta. Callers must pass the engine's own count, not assume
    /// `1` per callback (found live 2026-07-19, see the project's internal engineering log).
    pub fn token_generated(&self, count: u64) {
        self.tokens_generated.increment(count);
    }

    /// Count one request accepted by the engine, tagged by input `modality`.
    /// A no-op if the engine doesn't serve this modality (defensive — the
    /// engines only ever pass a modality they can serve).
    pub fn request_accepted(&self, modality: Modality) {
        if let Some(pr) = &self.per_request[modality as usize] {
            pr.requests_total.increment(1);
        }
    }

    /// Publish the current throughput EMA (tokens/sec).
    pub fn set_tokens_per_second(&self, tps: f64) {
        self.tokens_per_second.set(tps);
    }

    /// Record a request's time-to-first-token, in seconds, tagged by `modality`.
    pub fn record_ttft(&self, modality: Modality, secs: f64) {
        if let Some(pr) = &self.per_request[modality as usize] {
            pr.ttft_seconds.record(secs);
        }
    }

    /// Record a request's end-to-end duration, in seconds, tagged by `modality`.
    pub fn record_duration(&self, modality: Modality, secs: f64) {
        if let Some(pr) = &self.per_request[modality as usize] {
            pr.request_duration.record(secs);
        }
    }

    /// Count a finished generation request's prompt and reasoning tokens (0.9.1 V1-usage): the
    /// same figures its `usage` block reports. Called once per request, at its end.
    pub fn record_request_tokens(
        &self,
        modality: Modality,
        prompt_tokens: usize,
        reasoning_tokens: usize,
    ) {
        if let Some(pr) = &self.per_request[modality as usize] {
            pr.prompt_tokens
                .increment(u64::try_from(prompt_tokens).unwrap_or(u64::MAX));
            pr.reasoning_tokens
                .increment(u64::try_from(reasoning_tokens).unwrap_or(u64::MAX));
        }
    }

    /// Record a request's effective prefill speed: `prompt_tokens` over `prefill` (the engine's
    /// start of this request to its first generated token). A no-op below
    /// [`PREFILL_MIN_PROMPT_TOKENS`] or for a zero interval — see [`prefill_rate`].
    pub fn record_prefill(
        &self,
        modality: Modality,
        prompt_tokens: usize,
        prefill: std::time::Duration,
    ) {
        if let (Some(pr), Some(rate)) = (
            &self.per_request[modality as usize],
            prefill_rate(prompt_tokens, prefill),
        ) {
            pr.prefill_tps.record(rate);
        }
    }

    /// Record a request's real-time factor (processing time ÷ audio duration).
    /// STT/TTS engines only.
    pub fn record_rtf(&self, ratio: f64) {
        self.rtf.record(ratio);
    }
}

/// A request's effective-prefill interval (0.9.1 V1-usage, P2): from the engine's start of the
/// request (`engine_started_at`, after the admission wait and the command queue) to its first
/// token or text chunk (`first_token_at`; `None` when none came → no interval). `requested_at` is
/// the handler entry that TTFT counts from; it is taken only as a floor, so the interval never
/// reaches back into the queue even if the engine start were read before it.
#[must_use]
pub fn prefill_interval(
    requested_at: std::time::Instant,
    engine_started_at: std::time::Instant,
    first_token_at: Option<std::time::Instant>,
) -> Option<std::time::Duration> {
    first_token_at.map(|t| t.saturating_duration_since(engine_started_at.max(requested_at)))
}

/// The effective prefill rate a request records, in prompt tokens per second: `None` when the
/// prompt is shorter than [`PREFILL_MIN_PROMPT_TOKENS`] (no sample) or the interval is zero.
#[must_use]
pub fn prefill_rate(prompt_tokens: usize, prefill: std::time::Duration) -> Option<f64> {
    let secs = prefill.as_secs_f64();
    if prompt_tokens < PREFILL_MIN_PROMPT_TOKENS || secs <= 0.0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)] // prompt counts are far below f64's exact range
    Some(prompt_tokens as f64 / secs)
}

/// Test helper (cb/vlm/npu engine tests, 0.9.1 V1-usage): the value of the first `metric` sample
/// line in a Prometheus render whose labels contain `label`; `None` when the series is absent.
#[cfg(test)]
pub(crate) fn test_sample(rendered: &str, metric: &str, label: &str) -> Option<f64> {
    rendered
        .lines()
        .filter(|l| !l.starts_with('#'))
        .find(|l| l.starts_with(metric) && l[metric.len()..].starts_with('{') && l.contains(label))
        .and_then(|l| l.rsplit(' ').next())
        .and_then(|v| v.parse().ok())
}

/// `(device, kind)` label values each model's per-model state series were last written with.
type SeriesLabels = std::collections::HashMap<String, (String, &'static str)>;

/// Run `f` on the [`SeriesLabels`] of this process. Under `cfg(test)` the map is per thread:
/// libtest runs each test on its own thread with its own local recorder, and a shared map would
/// write one test's resets into another test's render.
fn with_last_series<R>(f: impl FnOnce(&mut SeriesLabels) -> R) -> R {
    #[cfg(not(test))]
    {
        static LAST: std::sync::LazyLock<std::sync::Mutex<SeriesLabels>> =
            std::sync::LazyLock::new(Default::default);
        // A panic while the map was held leaves it consistent (single inserts), so a poisoned
        // lock is still usable.
        let mut guard = LAST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut guard)
    }
    #[cfg(test)]
    {
        thread_local! {
            static LAST: std::cell::RefCell<SeriesLabels> = std::cell::RefCell::default();
        }
        LAST.with_borrow_mut(f)
    }
}

/// LFO P5: a model that moved to another device (or was re-registered as another kind) would
/// otherwise keep its old `(model, device, kind)` series at their last values forever (a stale
/// `model_loaded 1`, a stale decode gauge). `metrics-exporter-prometheus` 0.16 cannot remove a
/// single series, so the old label set's gauges are reset to 0 once, when the change is first
/// seen: by an engine starting on the new labels ([`HotMetrics::new`], so a move between two
/// scrapes, or on a box nobody scrapes, is caught too) or by a scrape. Counters and histograms
/// are cumulative history and are left alone, as is the last-known
/// `model_load_duration_seconds` (retained by design).
fn reset_series(model: &str, device: &str, kind: &'static str) {
    for name in [
        REQUESTS_RUNNING,
        REQUESTS_MAX,
        REQUESTS_WAITING,
        MODEL_LOADED,
        KV_CACHE_POOL_GB,
        MODEL_PINNED,
        MODEL_PRIORITY,
        KV_CACHE_USAGE_PERCENT,
        KV_CACHE_USAGE_SUPPORTED,
        KV_CACHE_PRESSURE_FLAGGED,
        MODEL_GPU_MEMORY_ESTIMATE_BYTES,
        TOKENS_PER_SECOND,
    ] {
        gauge!(name, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(0.0);
    }
    // The gate-mode gauge has no device label and is written only for a text model off the NPU
    // (`record_state`): when the old labels had it, zero it, or a move to the NPU (no KV gate)
    // would leave a mode at 1. A scrape that follows rewrites it for a new non-NPU placement.
    if matches!(kind, "text_gen" | "vision") && !device.starts_with("NPU") {
        for mode in ["legacy", "exact"] {
            gauge!(KV_GATE_MODE, "model" => model.to_owned(), "mode" => mode).set(0.0);
        }
    }
    tracing::info!(
        model = %model,
        old_device = %device,
        old_kind = kind,
        "model moved device or kind (or left the registry): the old series' gauges are reset to 0"
    );
}

/// Record `(device, kind)` as `model`'s current labels in `last`, resetting the old label set's
/// gauges when they differ.
fn note_labels(last: &mut SeriesLabels, model: &str, device: &str, kind: &'static str) {
    let now = (device.to_owned(), kind);
    if let Some(old) = last.insert(model.to_owned(), now.clone())
        && old != now
    {
        reset_series(model, &old.0, old.1);
    }
}

/// The scrape's part of [`reset_series`]: every model in `snap` is noted with its labels, and a
/// noted model that is no longer in `snap` (re-registered and not loaded since, typically on a
/// new device, or removed) has its last series reset and is forgotten.
///
/// It compares label sets by string: the request handlers label their series with
/// `ModelManager::record_device` (the record's `device`) and `m.device` is the same field, so
/// the strings agree today. A series labelled with another spelling of the same device (the
/// engine's own `GPU` vs the record's `GPU.0`) would read as a move and have its still-live
/// gauges reset (h1 N2).
fn reset_stale_series(last: &mut SeriesLabels, snap: &MetricsSnapshot) {
    for m in &snap.models {
        note_labels(last, &m.id, &m.device, m.kind.label());
    }
    let gone: Vec<String> = last
        .keys()
        .filter(|id| !snap.models.iter().any(|m| &m.id == *id))
        .cloned()
        .collect();
    for id in gone {
        if let Some((device, kind)) = last.remove(&id) {
            reset_series(&id, &device, kind);
        }
    }
}

/// Set the state gauges from a live [`MetricsSnapshot`].
///
/// Called by the `/metrics` handler immediately before rendering, so the
/// scrape reflects the current request counts.
// Request counts and slot caps are small; the usize→f64 casts cannot lose
// meaningful precision for any realistic value.
#[allow(clippy::cast_precision_loss)]
pub fn record_state(snap: &MetricsSnapshot) {
    // `snap.models` carries every model loaded at least once — Ready *and*
    // evicted. Evicted models report `loaded == false` with zero counters, so
    // emitting them here resets their gauges to 0 instead of leaving the stale
    // `1`/last-count a Ready scrape wrote. The series keeps the same
    // model/device/kind label set it had while loaded.
    //
    // Phase C1: the `device` label is per-model (`m.device`), not the global
    // `snap.device`. A model placed off the primary device (an iGPU embedder, a
    // CPU model) is now labelled with its *actual* device. The VRAM gauges below
    // remain keyed by the primary `snap.device` (the box-level pool figure).
    // The label map stays locked through the resets AND the writes, so two concurrent scrapes
    // around a move cannot interleave a reset of one with the writes of the other.
    with_last_series(|last| {
        reset_stale_series(last, snap);
        record_models(snap);
    });
    gauge!(GPU_POISONED).set(f64::from(u8::from(snap.gpu_poisoned)));
    // Box-level aggregate VRAM gauges (backward-compat, single-domain view).
    let primary = snap.device.as_str();
    gauge!(VRAM_TOTAL_BYTES, "device" => primary.to_owned()).set(gb_to_bytes(snap.total_vram_gb));
    gauge!(VRAM_USED_BYTES, "device" => primary.to_owned()).set(gb_to_bytes(snap.used_vram_gb));
    // Measured process-wide device memory, read live at scrape time.
    for ((driver, pdev, region), bytes) in crate::gpu_memory::read_process().unwrap_or_default() {
        #[allow(clippy::cast_precision_loss)]
        gauge!(PROCESS_GPU_MEMORY_BYTES, "driver" => driver, "pdev" => pdev, "region" => region)
            .set(bytes as f64);
    }
    // Per-domain gauges (multi-GPU: each domain gets its own labelled series).
    for (domain, total_gb, used_gb) in &snap.domain_vram {
        gauge!(VRAM_TOTAL_BYTES, "domain" => domain.clone()).set(gb_to_bytes(*total_gb));
        gauge!(VRAM_USED_BYTES, "domain" => domain.clone()).set(gb_to_bytes(*used_gb));
    }
    record_memory(&MemoryReadings::read());
}

/// The per-model state gauges of [`record_state`].
#[allow(clippy::cast_precision_loss)]
fn record_models(snap: &MetricsSnapshot) {
    for m in &snap.models {
        let model = m.id.as_str();
        let device = m.device.as_str();
        let kind = m.kind.label();
        gauge!(REQUESTS_RUNNING, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(m.active as f64);
        gauge!(REQUESTS_MAX, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(m.max_seqs as f64);
        gauge!(REQUESTS_WAITING, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(m.waiting as f64);
        gauge!(MODEL_LOADED, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(f64::from(u8::from(m.loaded)));
        // Co-residency Slice 3a: sizing + policy gauges. Pool follows the live
        // reservation (0 when evicted); pinned/priority are static policy.
        gauge!(KV_CACHE_POOL_GB, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(m.kv_cache_pool_gb);
        gauge!(MODEL_PINNED, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(f64::from(u8::from(m.pinned)));
        gauge!(MODEL_PRIORITY, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(f64::from(m.priority));
        // NPU models have no KV-pool gate (their limit is the compiled prompt shape).
        // Both series are written so a model that switches mode (a reload under another
        // `kv_gate_mode`, a model the exact gate cannot describe) never leaves both reading 1.
        if matches!(m.kind, ModelKind::TextGen | ModelKind::Vision) && !device.starts_with("NPU") {
            for mode in ["legacy", "exact"] {
                gauge!(KV_GATE_MODE, "model" => model.to_owned(), "mode" => mode)
                    .set(f64::from(u8::from(m.loaded && m.kv_gate_mode == mode)));
            }
        }
        gauge!(KV_CACHE_USAGE_PERCENT, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(m.kv_cache_usage_pct);
        gauge!(KV_CACHE_USAGE_SUPPORTED, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(f64::from(u8::from(m.kv_cache_usage_supported)));
        gauge!(KV_CACHE_PRESSURE_FLAGGED, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(f64::from(u8::from(m.kv_pressure_flagged)));
        // `None` only in the narrow window before this model's first load has
        // ever completed — skip the series entirely rather than emit a
        // misleading 0.0 (a real load never completes in ~0s).
        // Measured estimate while loaded; NaN while loaded but unknown (the
        // measurement overlapped another load/eviction) so the series never
        // shows a stale figure; 0 once evicted.
        let estimate = match (m.gpu_memory_estimate_bytes, m.loaded) {
            (Some(bytes), _) => bytes,
            (None, true) => f64::NAN,
            (None, false) => 0.0,
        };
        gauge!(MODEL_GPU_MEMORY_ESTIMATE_BYTES, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
            .set(estimate);
        if let Some(secs) = m.load_duration_secs {
            gauge!(MODEL_LOAD_DURATION_SECONDS, "model" => model.to_owned(), "device" => device.to_owned(), "kind" => kind)
                .set(secs);
        }
    }
}

/// One scrape's process and host memory readings in bytes (C26). `None` = the OS could not
/// measure it; its gauge is then not written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MemoryReadings {
    /// `VmRSS` of `/proc/self/status`.
    process_resident: Option<u64>,
    /// `RssAnon` of `/proc/self/status`.
    process_rss_anon: Option<u64>,
    /// `MemAvailable` of `/proc/meminfo`.
    host_available: Option<u64>,
    /// `MemTotal` of `/proc/meminfo`.
    host_total: Option<u64>,
}

impl MemoryReadings {
    /// Read all four figures live (two small `/proc` reads on Linux; all `None` elsewhere).
    fn read() -> Self {
        let (host_total, host_available) = crate::os_memory::host_memory_bytes();
        let (process_resident, process_rss_anon) = crate::os_memory::process_memory_bytes();
        Self {
            process_resident,
            process_rss_anon,
            host_available,
            host_total,
        }
    }
}

/// Write the process and host memory gauges, skipping each figure that is `None` so an
/// unmeasurable value is absent from the exposition instead of a misleading 0.
///
/// Limit: a gauge that had a value keeps it if a later read fails (only possible if `/proc`
/// becomes unreadable mid-run). `metrics-exporter-prometheus` 0.16 cannot remove one series; its
/// only removal is a global idle timeout per metric kind, which would also drop the gauges that are
/// set rarely on purpose (`rustedvino_ov_cache_bytes`, the per-key last-seen gauge).
// Byte counts of a host's RAM are far under f64's exact-integer ceiling (2^53).
#[allow(clippy::cast_precision_loss)]
fn record_memory(r: &MemoryReadings) {
    for (name, value) in [
        (PROCESS_RESIDENT_MEMORY_BYTES, r.process_resident),
        (PROCESS_RSS_ANON_BYTES, r.process_rss_anon),
        (HOST_MEMORY_AVAILABLE_BYTES, r.host_available),
        (HOST_MEMORY_TOTAL_BYTES, r.host_total),
    ] {
        if let Some(bytes) = value {
            gauge!(name).set(bytes as f64);
        }
    }
}

/// Record one L0 prompt-length gate rejection (`400 context_length_exceeded`)
/// — see [`CONTEXT_LENGTH_EXCEEDED_TOTAL`]'s description. Called from the
/// handler layer (`handlers/chat.rs`'s `gate_prompt`/`gate_vlm_admission`/
/// `gate_npu_prompt`), not the engine thread — a registry lookup per call is
/// fine here (these are rare relative to the token hot path `HotMetrics`
/// caches handles for). `gate` is `"cb"`/`"vlm"`/`"npu"`.
pub(crate) fn record_context_length_exceeded(model_id: &str, gate: &'static str) {
    counter!(CONTEXT_LENGTH_EXCEEDED_TOTAL, "model" => model_id.to_owned(), "gate" => gate)
        .increment(1);
}

/// See [`KV_MAX_TOKENS_CLAMPED_TOTAL`]'s description.
pub(crate) fn record_kv_max_tokens_clamped(model_id: &str) {
    counter!(KV_MAX_TOKENS_CLAMPED_TOTAL, "model" => model_id.to_owned()).increment(1);
}

/// See [`POOL_CAPACITY_REJECTED_TOTAL`]'s description.
pub(crate) fn record_pool_capacity_rejected(model_id: &str) {
    counter!(POOL_CAPACITY_REJECTED_TOTAL, "model" => model_id.to_owned()).increment(1);
}

/// Add `occurrences` neutralised special-token strings for `model_id` (W7); nothing when `0`.
/// See [`SPECIAL_TOKENS_NEUTRALIZED_TOTAL`]'s description.
pub(crate) fn record_special_tokens_neutralized(model_id: &str, occurrences: usize) {
    if occurrences == 0 {
        return;
    }
    counter!(SPECIAL_TOKENS_NEUTRALIZED_TOTAL, "model" => model_id.to_owned())
        .increment(u64::try_from(occurrences).unwrap_or(u64::MAX));
}

/// See [`OWN_BUDGET_REJECTED_TOTAL`]'s description.
pub(crate) fn record_own_budget_rejected(model_id: &str) {
    counter!(OWN_BUDGET_REJECTED_TOTAL, "model" => model_id.to_owned()).increment(1);
}

/// An eviction went ahead although the model had requests running — see
/// [`FORCED_EVICTIONS_TOTAL`]. `kind` is [`ModelKind::label`].
pub(crate) fn record_forced_eviction(kind: &'static str) {
    counter!(FORCED_EVICTIONS_TOTAL, "kind" => kind).increment(1);
}

/// `aborted` requests were still running when a forced eviction's drain deadline passed — see
/// [`EVICTION_ABORTED_REQUESTS_TOTAL`].
pub(crate) fn record_eviction_aborted_requests(kind: &'static str, aborted: usize) {
    counter!(EVICTION_ABORTED_REQUESTS_TOTAL, "kind" => kind)
        .increment(u64::try_from(aborted).unwrap_or(u64::MAX));
}

/// A load was refused instead of evicting a busy model — see [`LOAD_REFUSALS_TOTAL`]. `reason`
/// is `busy`.
pub(crate) fn record_load_refusal(reason: &'static str) {
    counter!(LOAD_REFUSALS_TOTAL, "reason" => reason).increment(1);
}

/// An eviction did not happen — see [`EVICTION_REFUSALS_TOTAL`]. `reason` is `busy` or
/// `incomplete`.
pub(crate) fn record_eviction_refusal(reason: &'static str) {
    counter!(EVICTION_REFUSALS_TOTAL, "reason" => reason).increment(1);
}

/// Records one request attributed to `key_suffix` — see [`KEY_USAGE_TOTAL`]'s
/// doc comment for the full metric semantics. `key_suffix` must already be
/// exactly the last 6 characters of a key that matched a configured one;
/// this function trusts its caller rather than re-deriving or validating the
/// fragment, because `require_bearer_auth`'s `key_suffix` helper in `lib.rs`
/// is the *only* thing in this codebase that is ever allowed to turn a full
/// Bearer key into something shorter — duplicating that logic here would
/// create a second place a full key could accidentally leak through.
/// Called from `lib.rs` per matched request, not per token — a registry
/// lookup + `String` alloc here each time is the same tradeoff
/// `record_context_length_exceeded` above already makes for the same reason.
pub(crate) fn record_key_usage(key_suffix: &str) {
    counter!(KEY_USAGE_TOTAL, "key_suffix" => key_suffix.to_owned()).increment(1);
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    gauge!(KEY_LAST_SEEN_TIMESTAMP_SECONDS, "key_suffix" => key_suffix.to_owned()).set(now_secs);
}

/// Records `ov_cache_dir`'s current on-disk size — see [`OV_CACHE_BYTES`]'s
/// doc comment. Called once per background sweep
/// (`ModelManager::prune_ov_cache_if_over_budget`), unconditionally whenever
/// `ov_cache_dir` is configured — before any `ov_cache_max_gb` budget check,
/// so a box that never bounds its cache still gets basic visibility into it.
// Byte counts here are far under f64's exact-integer ceiling.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn record_ov_cache_bytes(total_bytes: u64) {
    gauge!(OV_CACHE_BYTES).set(total_bytes as f64);
}

/// Records one prune pass that actually deleted something — see
/// [`OV_CACHE_PRUNED_BYTES_TOTAL`]'s doc comment. Not called when a sweep
/// finds nothing to delete (unbounded cache, or already under budget), so
/// these counters only move on a real reclaim.
pub(crate) fn record_ov_cache_pruned(freed_bytes: u64, deleted_files: u64) {
    counter!(OV_CACHE_PRUNED_BYTES_TOTAL).increment(freed_bytes);
    counter!(OV_CACHE_PRUNED_FILES_TOTAL).increment(deleted_files);
}

// ============================================================
// Unit tests
// ============================================================
#[cfg(test)]
mod tests {
    use super::*;

    /// D3-S1.F5: the four eviction-policy counters render with their labels and add up.
    #[test]
    fn eviction_policy_counters_render_with_their_labels() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            record_forced_eviction("text_gen");
            record_forced_eviction("text_gen");
            record_eviction_aborted_requests("text_gen", 3);
            record_load_refusal("busy");
            record_load_refusal("busy");
            record_eviction_refusal("busy");
            record_eviction_refusal("incomplete");
            let out = handle.render();
            let line = |needle: &str| {
                out.lines()
                    .find(|l| l.starts_with(needle))
                    .and_then(|l| l.rsplit(' ').next())
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or_else(|| panic!("no series `{needle}` in:\n{out}"))
            };
            assert!(
                (line("rustedvino_forced_evictions_total{kind=\"text_gen\"}") - 2.0).abs()
                    < f64::EPSILON
            );
            assert!(
                (line("rustedvino_eviction_aborted_requests_total{kind=\"text_gen\"}") - 3.0).abs()
                    < f64::EPSILON
            );
            assert!(
                (line("rustedvino_load_refusals_total{reason=\"busy\"}") - 2.0).abs()
                    < f64::EPSILON
            );
            assert!(
                (line("rustedvino_eviction_refusals_total{reason=\"busy\"}") - 1.0).abs()
                    < f64::EPSILON
            );
            assert!(
                (line("rustedvino_eviction_refusals_total{reason=\"incomplete\"}") - 1.0).abs()
                    < f64::EPSILON
            );
        });
    }

    /// D14: byte gauges are whole, non-negative numbers.
    #[test]
    fn gb_to_bytes_rounds_and_never_goes_negative_zero() {
        // 16722654720 bytes expressed as GB with accumulated float error.
        let noisy_gb = 16_722_654_720.0_f64 / 1_073_741_824.0 + 2e-15;
        assert!((gb_to_bytes(noisy_gb) - 16_722_654_720.0).abs() < f64::EPSILON);
        assert!(
            (gb_to_bytes(noisy_gb).fract()).abs() < f64::EPSILON,
            "whole bytes"
        );
        let zero = gb_to_bytes(-0.0);
        assert!(
            zero == 0.0 && zero.is_sign_positive(),
            "idle reads +0, got {zero:?}"
        );
        assert!(gb_to_bytes(-1e-12).is_sign_positive());
    }

    /// Constructing `HotMetrics` and emitting through every handle must be safe
    /// with **no global recorder installed** — the engine thread always builds
    /// one, and unit/integration tests run without calling [`install`]. The
    /// `metrics` macros fall back to no-op handles, so none of this panics.
    #[test]
    fn hot_metrics_are_noop_safe_without_recorder() {
        let m = HotMetrics::new(ModelKind::TextGen, "qwen3-8b-int4-ov", "GPU.1");
        m.request_accepted(Modality::Text);
        m.request_accepted(Modality::Multimodal);
        m.token_generated(1);
        m.set_tokens_per_second(62.5);
        m.record_ttft(Modality::Text, 0.12);
        m.record_duration(Modality::Multimodal, 3.4);
        m.record_rtf(0.4);
        // Reaching here without a panic is the assertion.
    }

    /// `record_context_length_exceeded` actually increments the counter, with
    /// the `gate` label distinguishing which pipeline rejected — the fix for
    /// a clean L0-gate rejection being fully invisible server-side
    /// (the project's internal engineering log).
    /// W7: the neutralised-occurrence counter adds per model, and a request without any adds
    /// no series.
    #[test]
    fn special_tokens_neutralized_counter_adds_occurrences_per_model() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            record_special_tokens_neutralized("qwen3-4b-int4-ov", 2);
            record_special_tokens_neutralized("qwen3-4b-int4-ov", 3);
            record_special_tokens_neutralized("gemma-4-e4b-it-int8-ov", 0);
        });
        let rendered = handle.render();
        assert!(
            rendered.contains(
                "rustedvino_special_tokens_neutralized_total{model=\"qwen3-4b-int4-ov\"} 5"
            ),
            "{rendered}"
        );
        assert!(!rendered.contains("gemma-4-e4b-it-int8-ov"), "{rendered}");
    }

    #[test]
    fn context_length_exceeded_counter_increments_per_gate() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            record_context_length_exceeded("qwen3-4b-int4-ov", "cb");
            record_context_length_exceeded("qwen3-4b-int4-ov", "cb");
            record_context_length_exceeded("qwen3.5-9B-int4-ov", "vlm");
        });
        let rendered = handle.render();
        assert!(
            rendered.contains(
                "rustedvino_context_length_exceeded_total{model=\"qwen3-4b-int4-ov\",gate=\"cb\"} 2"
            ),
            "cb gate must count 2 rejections for its model:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "rustedvino_context_length_exceeded_total{model=\"qwen3.5-9B-int4-ov\",gate=\"vlm\"} 1"
            ),
            "vlm gate must count its own rejection separately:\n{rendered}"
        );
    }

    /// Hot-path metrics render with a `kind` label that distinguishes a
    /// text-generation engine from a vision engine (R2). Uses a *local*
    /// recorder so the test never touches the process-global recorder and can
    /// run in parallel with the rest of the suite.
    #[test]
    fn exposition_carries_kind_label_per_kind() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let text = HotMetrics::new(ModelKind::TextGen, "qwen3-8b-int4-ov", "GPU.1");
            text.request_accepted(Modality::Text);
            text.token_generated(1);
            let vision = HotMetrics::new(ModelKind::Vision, "qwen2.5-vl-7b-int4-ov", "GPU.1");
            vision.request_accepted(Modality::Multimodal);
            vision.token_generated(1);
        });
        let rendered = handle.render();
        assert!(
            rendered.contains("kind=\"text_gen\""),
            "text-gen metrics must carry kind=\"text_gen\":\n{rendered}"
        );
        assert!(
            rendered.contains("kind=\"vision\""),
            "vision metrics must carry kind=\"vision\":\n{rendered}"
        );
        // The two kinds are distinct series on the same metric name.
        assert!(rendered.contains("rustedvino_tokens_generated_total"));
        assert!(rendered.contains("model=\"qwen2.5-vl-7b-int4-ov\""));
    }

    /// A single VLM engine (`kind="vision"`) splits `requests_total` into
    /// `modality="text"` and `modality="multimodal"` — the per-request label
    /// that `kind` alone cannot express (a text-only query to a VLM is still a
    /// vision-engine request). TTFT/duration carry the same label.
    #[test]
    fn requests_split_by_modality_on_one_engine() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let vlm = HotMetrics::new(ModelKind::Vision, "qwen2.5-vl-7b-int4-ov", "GPU.1");
            vlm.request_accepted(Modality::Text);
            vlm.request_accepted(Modality::Text);
            vlm.request_accepted(Modality::Multimodal);
            vlm.record_ttft(Modality::Multimodal, 0.2);
            vlm.record_duration(Modality::Multimodal, 1.0);
        });
        let r = handle.render();

        // requests_total is two series on the same engine, distinguished by modality.
        let req_line = |modality: &str| {
            r.lines()
                .find(|l| {
                    l.starts_with("rustedvino_requests_total")
                        && l.contains(&format!("modality=\"{modality}\""))
                })
                .unwrap_or_else(|| panic!("no requests_total for modality={modality}:\n{r}"))
        };
        assert!(
            req_line("text").ends_with(" 2"),
            "two text requests: {}",
            req_line("text")
        );
        assert!(
            req_line("multimodal").ends_with(" 1"),
            "one multimodal request: {}",
            req_line("multimodal")
        );
        // Both carry kind="vision" (same engine).
        assert!(req_line("text").contains("kind=\"vision\""));
        // ttft histogram is also modality-tagged.
        assert!(
            r.lines().any(|l| l.starts_with("rustedvino_ttft_seconds")
                && l.contains("modality=\"multimodal\"")),
            "ttft must carry modality:\n{r}"
        );
    }

    /// A text-gen engine can never serve image content (the handler 400s it
    /// first), so it must NOT register a `modality="multimodal"` series — only
    /// `modality="text"`. Pins the kind-aware registration.
    #[test]
    fn text_gen_engine_has_no_multimodal_series() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let llm = HotMetrics::new(ModelKind::TextGen, "qwen3-8b-int4-ov", "GPU.1");
            llm.request_accepted(Modality::Text);
            // Even if a (buggy) caller passed Multimodal, it must be a silent
            // no-op — no series created.
            llm.request_accepted(Modality::Multimodal);
        });
        let r = handle.render();
        assert!(
            r.contains("modality=\"text\""),
            "text series must exist:\n{r}"
        );
        assert!(
            !r.contains("modality=\"multimodal\""),
            "a text-gen engine must NOT advertise a multimodal series:\n{r}"
        );
    }

    /// Build a one-model snapshot for the state-gauge tests.
    fn snap_with(loaded: bool, active: usize, max_seqs: usize) -> MetricsSnapshot {
        MetricsSnapshot {
            gpu_poisoned: false,
            device: "GPU.1".to_owned(),
            total_vram_gb: 22.5,
            used_vram_gb: if loaded { 5.5 } else { 0.0 },
            domain_vram: vec![("GPU.1".to_owned(), 22.5, if loaded { 5.5 } else { 0.0 })],
            models: vec![crate::model_manager::ModelMetrics {
                id: "qwen3-8b-int4-ov".to_owned(),
                device: "GPU.1".to_owned(),
                kind: ModelKind::TextGen,
                loaded,
                active,
                max_seqs,
                waiting: 0,
                // Pool follows the live reservation (0 when evicted); pinned/
                // priority are static policy and report loaded or not.
                kv_cache_pool_gb: if loaded { 4.0 } else { 0.0 },
                kv_gate_mode: if loaded { "legacy" } else { "" },
                pinned: true,
                priority: 100,
                // Live occupancy only reads non-zero on a Ready engine.
                kv_cache_usage_pct: if loaded { 42.0 } else { 0.0 },
                kv_cache_usage_supported: loaded,
                // Retained across eviction — reports the last-known load time
                // regardless of `loaded`, same as production behaviour.
                load_duration_secs: Some(12.5),
                // Monitor disabled in these tests — always false, same as
                // production default.
                kv_pressure_flagged: false,
                // Measured only while loaded (None once evicted).
                gpu_memory_estimate_bytes: loaded.then_some(3.2e9),
            }],
        }
    }

    /// The `model="qwen3-8b-int4-ov"` line for `metric` in a Prometheus render.
    fn series_value(rendered: &str, metric: &str) -> f64 {
        rendered
            .lines()
            .find(|l| l.starts_with(metric) && l.contains("qwen3-8b-int4-ov"))
            .and_then(|l| l.rsplit(' ').next())
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("no `{metric}` series for qwen3-8b-int4-ov in:\n{rendered}"))
    }

    /// U-25 (Stage 0 part): the gate-mode gauge reads 1 for `legacy` while a text model is
    /// loaded and 0 once it is evicted, and the scheduler-drop counter exists for text engines
    /// only and counts per model.
    #[test]
    fn kv_max_tokens_clamped_counter_counts_per_model() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            record_kv_max_tokens_clamped("vlm-a");
            record_kv_max_tokens_clamped("vlm-a");
            record_kv_max_tokens_clamped("vlm-b");
        });
        let text = handle.render();
        assert!(
            text.contains("rustedvino_kv_max_tokens_clamped_total{model=\"vlm-a\"} 2"),
            "{text}"
        );
        assert!(
            text.contains("rustedvino_kv_max_tokens_clamped_total{model=\"vlm-b\"} 1"),
            "{text}"
        );
    }

    #[test]
    fn kv_gate_mode_gauge_and_scheduler_drop_counter() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            record_state(&snap_with(true, 0, 16));
            let loaded = handle.render();
            assert!(
                loaded.contains(
                    "rustedvino_kv_gate_mode{model=\"qwen3-8b-int4-ov\",mode=\"legacy\"} 1"
                )
            );
            record_state(&snap_with(false, 0, 0));
            assert!(
                handle.render().contains(
                    "rustedvino_kv_gate_mode{model=\"qwen3-8b-int4-ov\",mode=\"legacy\"} 0"
                ),
                "evicted model must read 0"
            );

            // A model that switches to the exact gate flips both series, never leaves both at 1.
            let mut exact = snap_with(true, 0, 16);
            exact.models[0].kv_gate_mode = "exact";
            record_state(&exact);
            let text = handle.render();
            assert!(text.contains("kv_gate_mode{model=\"qwen3-8b-int4-ov\",mode=\"exact\"} 1"));
            assert!(text.contains("kv_gate_mode{model=\"qwen3-8b-int4-ov\",mode=\"legacy\"} 0"));

            // An NPU-placed model carries no gate-mode series.
            let mut npu = snap_with(true, 0, 16);
            npu.models[0].id = "npu-model".to_owned();
            npu.models[0].device = "NPU".to_owned();
            record_state(&npu);
            assert!(!handle.render().contains("kv_gate_mode{model=\"npu-model\""));

            let text = HotMetrics::new(ModelKind::TextGen, "m-text", "GPU.1")
                .with_kv_scheduler_drops("m-text");
            let embed = HotMetrics::new(ModelKind::Embedding, "m-embed", "GPU.0");
            text.kv_scheduler_drop();
            text.kv_scheduler_drop();
            embed.kv_scheduler_drop();
            let out = handle.render();
            assert!(
                out.lines()
                    .any(|l| l == "rustedvino_kv_scheduler_drop_total{model=\"m-text\"} 2"),
                "{out}"
            );
            assert!(
                !out.contains("kv_scheduler_drop_total{model=\"m-embed"),
                "{out}"
            );
        });
    }

    /// The per-model measured-memory gauge reports the estimate while loaded
    /// and resets to 0 on eviction instead of holding a stale figure.
    #[test]
    fn model_gpu_memory_estimate_gauge_follows_load_state() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            record_state(&snap_with(true, 0, 16));
            let loaded = handle.render();
            assert!((series_value(&loaded, MODEL_GPU_MEMORY_ESTIMATE_BYTES) - 3.2e9).abs() < 1.0);
            record_state(&snap_with(false, 0, 0));
            let evicted = handle.render();
            assert!(series_value(&evicted, MODEL_GPU_MEMORY_ESTIMATE_BYTES).abs() < f64::EPSILON);
        });
    }

    /// `record_state` must drive `model_loaded` (and the request gauges) back to
    /// 0 when a model that was Ready becomes evicted — the snapshot keeps
    /// reporting it with `loaded == false`, so the stale `1` is overwritten.
    /// (Regression: evicted models used to drop out of the snapshot entirely,
    /// leaving the gauge stuck at its last value.)
    #[test]
    fn model_loaded_gauge_resets_to_zero_on_eviction() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            // Scrape 1: model Ready, mid-flight requests.
            record_state(&snap_with(true, 3, 16));
            let loaded = handle.render();
            assert!((series_value(&loaded, MODEL_LOADED) - 1.0).abs() < f64::EPSILON);
            assert!((series_value(&loaded, REQUESTS_RUNNING) - 3.0).abs() < f64::EPSILON);
            assert!((series_value(&loaded, REQUESTS_MAX) - 16.0).abs() < f64::EPSILON);

            // Scrape 2: same model now evicted (loaded=false, zeroed counters).
            record_state(&snap_with(false, 0, 0));
            let evicted = handle.render();
            assert!(
                series_value(&evicted, MODEL_LOADED).abs() < f64::EPSILON,
                "model_loaded must read 0 after eviction:\n{evicted}"
            );
            assert!(
                series_value(&evicted, REQUESTS_RUNNING).abs() < f64::EPSILON,
                "requests_running must reset to 0 after eviction"
            );
            assert!(
                series_value(&evicted, REQUESTS_MAX).abs() < f64::EPSILON,
                "requests_max must reset to 0 after eviction"
            );
        });
    }

    /// Co-residency Slice 3a: `record_state` must emit the sizing/policy gauges
    /// per model. The pool follows the live reservation (0 once evicted) while
    /// `pinned`/`priority` are static policy and persist across eviction.
    #[test]
    fn coresidency_sizing_and_policy_gauges_render() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            // Ready: pool reserved, policy reported.
            record_state(&snap_with(true, 1, 16));
            let ready = handle.render();
            assert!((series_value(&ready, KV_CACHE_POOL_GB) - 4.0).abs() < f64::EPSILON);
            assert!((series_value(&ready, MODEL_PINNED) - 1.0).abs() < f64::EPSILON);
            assert!((series_value(&ready, MODEL_PRIORITY) - 100.0).abs() < f64::EPSILON);
            assert!((series_value(&ready, KV_CACHE_USAGE_PERCENT) - 42.0).abs() < f64::EPSILON);
            assert!(
                (series_value(&ready, KV_CACHE_USAGE_SUPPORTED) - 1.0).abs() < f64::EPSILON,
                "a Ready model whose engine supports the reading must report supported=1"
            );

            // Evicted: pool + live occupancy drop to 0; policy gauges hold their
            // static value.
            record_state(&snap_with(false, 0, 0));
            let evicted = handle.render();
            assert!(
                series_value(&evicted, KV_CACHE_POOL_GB).abs() < f64::EPSILON,
                "kv pool must read 0 once the model is evicted:\n{evicted}"
            );
            assert!(
                series_value(&evicted, KV_CACHE_USAGE_PERCENT).abs() < f64::EPSILON,
                "kv usage must read 0 once the model is evicted:\n{evicted}"
            );
            assert!(
                series_value(&evicted, KV_CACHE_USAGE_SUPPORTED).abs() < f64::EPSILON,
                "an evicted model's usage reading must report supported=0, not just the \
                 percent gauge dropping to 0:\n{evicted}"
            );
            assert!((series_value(&evicted, MODEL_PINNED) - 1.0).abs() < f64::EPSILON);
            assert!((series_value(&evicted, MODEL_PRIORITY) - 100.0).abs() < f64::EPSILON);
        });
    }

    /// The value of `metric` on the series whose labels contain `labels` (`None`: absent).
    fn labelled(rendered: &str, metric: &str, labels: &str) -> Option<f64> {
        rendered
            .lines()
            .find(|l| l.starts_with(&format!("{metric}{{")) && l.contains(labels))
            .and_then(|l| l.rsplit(' ').next())
            .and_then(|v| v.parse().ok())
    }

    /// LFO P5: when a model moves device, the old `(model, device)` series stop reporting the
    /// last values (a stale `model_loaded 1` and decode gauge); the new device's series carry
    /// the live ones, and a later scrape on the same device resets nothing.
    #[test]
    fn device_change_resets_the_old_series() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let old = r#"device="GPU.1",kind="text_gen""#;
        let new = r#"device="NPU",kind="text_gen""#;
        metrics::with_local_recorder(&recorder, || {
            record_state(&snap_with(true, 2, 16));
            HotMetrics::new(ModelKind::TextGen, "qwen3-8b-int4-ov", "GPU.1")
                .set_tokens_per_second(41.0);
            let before = handle.render();
            assert_eq!(labelled(&before, MODEL_LOADED, old), Some(1.0), "{before}");
            assert_eq!(labelled(&before, TOKENS_PER_SECOND, old), Some(41.0));

            let mut moved = snap_with(true, 1, 8);
            moved.models[0].device = "NPU".to_owned();
            record_state(&moved);
            HotMetrics::new(ModelKind::TextGen, "qwen3-8b-int4-ov", "NPU")
                .set_tokens_per_second(17.0);
            let after = handle.render();
            for metric in [
                MODEL_LOADED,
                TOKENS_PER_SECOND,
                REQUESTS_RUNNING,
                REQUESTS_MAX,
                KV_CACHE_POOL_GB,
                MODEL_PINNED,
                MODEL_GPU_MEMORY_ESTIMATE_BYTES,
            ] {
                assert_eq!(
                    labelled(&after, metric, old),
                    Some(0.0),
                    "{metric}:\n{after}"
                );
            }
            // History is kept: the load duration is a past event.
            assert_eq!(
                labelled(&after, MODEL_LOAD_DURATION_SECONDS, old),
                Some(12.5),
                "{after}"
            );
            assert_eq!(labelled(&after, MODEL_LOADED, new), Some(1.0), "{after}");
            assert_eq!(labelled(&after, REQUESTS_RUNNING, new), Some(1.0));

            // A second scrape on the same device leaves the live decode gauge alone.
            record_state(&moved);
            let again = handle.render();
            assert_eq!(
                labelled(&again, TOKENS_PER_SECOND, new),
                Some(17.0),
                "{again}"
            );
            assert_eq!(labelled(&again, MODEL_LOADED, new), Some(1.0));
        });
    }

    /// R1: a move between two scrapes (or with no scrape at all) is caught when the engine starts
    /// on the new device: the old decode gauge is reset without any `record_state`, and so is the
    /// way back (A -> B -> A).
    #[test]
    fn an_engine_on_a_new_device_resets_the_old_series_without_a_scrape() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let gpu = r#"model="m",device="GPU.1",kind="text_gen""#;
        let npu = r#"model="m",device="NPU",kind="text_gen""#;
        metrics::with_local_recorder(&recorder, || {
            HotMetrics::new(ModelKind::TextGen, "m", "GPU.1").set_tokens_per_second(30.0);
            HotMetrics::new(ModelKind::TextGen, "m", "NPU").set_tokens_per_second(12.0);
            let r = handle.render();
            assert_eq!(labelled(&r, TOKENS_PER_SECOND, gpu), Some(0.0), "{r}");
            assert_eq!(labelled(&r, TOKENS_PER_SECOND, npu), Some(12.0), "{r}");
            HotMetrics::new(ModelKind::TextGen, "m", "GPU.1").set_tokens_per_second(31.0);
            let r = handle.render();
            assert_eq!(labelled(&r, TOKENS_PER_SECOND, npu), Some(0.0), "{r}");
            assert_eq!(labelled(&r, TOKENS_PER_SECOND, gpu), Some(31.0), "{r}");
            // A second engine on the same labels resets nothing.
            let _again = HotMetrics::new(ModelKind::TextGen, "m", "GPU.1");
            assert_eq!(
                labelled(&handle.render(), TOKENS_PER_SECOND, gpu),
                Some(31.0)
            );
        });
    }

    /// R2: a model that leaves the snapshot (re-registered on a new device and not loaded yet,
    /// or removed) has its last series reset by the next scrape, not only after a later load.
    #[test]
    fn a_model_gone_from_the_snapshot_has_its_series_reset() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let old = r#"device="GPU.1",kind="text_gen""#;
        metrics::with_local_recorder(&recorder, || {
            record_state(&snap_with(true, 1, 16));
            assert_eq!(labelled(&handle.render(), MODEL_LOADED, old), Some(1.0));
            let mut none = snap_with(false, 0, 0);
            none.models.clear();
            record_state(&none);
            let r = handle.render();
            for metric in [MODEL_LOADED, REQUESTS_MAX, KV_CACHE_POOL_GB, MODEL_PINNED] {
                assert_eq!(labelled(&r, metric, old), Some(0.0), "{metric}:\n{r}");
            }
            assert!(
                r.contains("rustedvino_kv_gate_mode{model=\"qwen3-8b-int4-ov\",mode=\"legacy\"} 0"),
                "{r}"
            );
        });
    }

    /// R3: a text model that moves from a GPU (KV gate mode 1) to the NPU (no KV gate) does not
    /// keep a mode at 1.
    #[test]
    fn a_move_to_the_npu_clears_the_kv_gate_mode() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let mut exact = snap_with(true, 0, 16);
            exact.models[0].kv_gate_mode = "exact";
            record_state(&exact);
            assert!(
                handle.render().contains(
                    "rustedvino_kv_gate_mode{model=\"qwen3-8b-int4-ov\",mode=\"exact\"} 1"
                )
            );
            let mut npu = snap_with(true, 0, 16);
            npu.models[0].device = "NPU".to_owned();
            npu.models[0].kv_gate_mode = "";
            record_state(&npu);
            let r = handle.render();
            for mode in ["exact", "legacy"] {
                assert!(
                    r.contains(&format!(
                        "rustedvino_kv_gate_mode{{model=\"qwen3-8b-int4-ov\",mode=\"{mode}\"}} 0"
                    )),
                    "{mode}:\n{r}"
                );
            }
        });
    }

    /// `rustedvino_model_load_duration_seconds` reports the last-known load
    /// time and keeps reporting it after eviction — unlike `kv_cache_pool_gb`
    /// (resets to 0) it behaves like `pinned`/`priority` (static, persists),
    /// because it describes a past event, not current live reservation.
    #[test]
    fn load_duration_gauge_persists_across_eviction() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            record_state(&snap_with(true, 1, 16));
            let ready = handle.render();
            assert!(
                (series_value(&ready, MODEL_LOAD_DURATION_SECONDS) - 12.5).abs() < f64::EPSILON,
                "a Ready model must report its last load duration:\n{ready}"
            );

            record_state(&snap_with(false, 0, 0));
            let evicted = handle.render();
            assert!(
                (series_value(&evicted, MODEL_LOAD_DURATION_SECONDS) - 12.5).abs() < f64::EPSILON,
                "load duration must persist after eviction, not reset to 0:\n{evicted}"
            );
        });
    }

    /// `record_key_usage` renders both the counter and the last-seen gauge,
    /// labeled by the exact fragment it was given — this test only ever
    /// passes it a 6-character fragment, matching `key_suffix`'s contract
    /// (see `lib.rs`); this function itself does no length checking, that's
    /// the caller's job (see its own doc comment).
    #[test]
    fn key_usage_renders_counter_and_last_seen_gauge() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            record_key_usage("b7c4e9");
        });
        let rendered = handle.render();
        assert!(
            rendered.contains("rustedvino_key_usage_total"),
            "must render the counter:\n{rendered}"
        );
        assert!(
            rendered.contains("rustedvino_key_last_seen_timestamp_seconds"),
            "must render the last-seen gauge:\n{rendered}"
        );
        assert!(
            rendered.contains("key_suffix=\"b7c4e9\""),
            "both series must carry the exact suffix given:\n{rendered}"
        );
        let ts: f64 = rendered
            .lines()
            .find(|l| l.starts_with(KEY_LAST_SEEN_TIMESTAMP_SECONDS))
            .and_then(|l| l.rsplit(' ').next())
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| {
                panic!("no `{KEY_LAST_SEEN_TIMESTAMP_SECONDS}` series in:\n{rendered}")
            });
        assert!(
            ts > 1_700_000_000.0,
            "last-seen must be a real current Unix timestamp, not 0 or a placeholder: {ts}"
        );
    }

    /// Two different key suffixes are two distinct series, not merged into
    /// one — the whole point of labeling by suffix instead of a single
    /// unlabeled counter.
    #[test]
    fn key_usage_distinguishes_suffixes() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            record_key_usage("aaaaaa");
            record_key_usage("aaaaaa");
            record_key_usage("bbbbbb");
        });
        let rendered = handle.render();
        assert!(rendered.contains("key_suffix=\"aaaaaa\""));
        assert!(rendered.contains("key_suffix=\"bbbbbb\""));
    }

    /// The value of the unlabelled series `metric` in a render, or `None` when it is absent.
    fn bare_series(rendered: &str, metric: &str) -> Option<f64> {
        rendered
            .lines()
            .find_map(|l| l.strip_prefix(metric)?.strip_prefix(' '))
            .and_then(|v| v.parse().ok())
    }

    const MEMORY_GAUGES: [&str; 4] = [
        PROCESS_RESIDENT_MEMORY_BYTES,
        PROCESS_RSS_ANON_BYTES,
        HOST_MEMORY_AVAILABLE_BYTES,
        HOST_MEMORY_TOTAL_BYTES,
    ];

    /// C26: each memory gauge renders its reading in bytes, with HELP and TYPE gauge lines.
    #[test]
    fn memory_gauges_render_their_readings_in_bytes() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            register_metrics();
            record_memory(&MemoryReadings {
                process_resident: Some(2_000_000_000),
                process_rss_anon: Some(1_500_000_000),
                host_available: Some(20_000_000_000),
                host_total: Some(32_000_000_000),
            });
        });
        let r = handle.render();
        let expect = [2e9, 1.5e9, 2e10, 3.2e10];
        for (name, want) in MEMORY_GAUGES.iter().zip(expect) {
            let got = bare_series(&r, name).unwrap_or_else(|| panic!("no `{name}` in:\n{r}"));
            assert!((got - want).abs() < 1.0, "{name}: {got} != {want}");
            assert!(
                r.contains(&format!("# TYPE {name} gauge")),
                "TYPE line for {name}:\n{r}"
            );
            assert!(
                r.contains(&format!("# HELP {name} ")),
                "HELP line for {name}:\n{r}"
            );
        }
    }

    /// C26: a figure the OS cannot measure is absent from the exposition, never 0 — each gauge
    /// on its own, the others still written.
    #[test]
    fn memory_gauge_is_absent_when_its_reader_returns_none() {
        let full = MemoryReadings {
            process_resident: Some(1),
            process_rss_anon: Some(2),
            host_available: Some(3),
            host_total: Some(4),
        };
        let blanks: [fn(&mut MemoryReadings); 4] = [
            |r| r.process_resident = None,
            |r| r.process_rss_anon = None,
            |r| r.host_available = None,
            |r| r.host_total = None,
        ];
        for (i, blank) in blanks.iter().enumerate() {
            let mut readings = full;
            blank(&mut readings);
            let recorder = PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            metrics::with_local_recorder(&recorder, || record_memory(&readings));
            let r = handle.render();
            for (j, name) in MEMORY_GAUGES.iter().enumerate() {
                assert_eq!(
                    bare_series(&r, name).is_some(),
                    i != j,
                    "`{name}` presence with reading {i} blanked:\n{r}"
                );
            }
        }
        // Nothing measurable (a non-Linux host): none of the four series.
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || record_memory(&MemoryReadings::default()));
        let r = handle.render();
        assert!(
            MEMORY_GAUGES.iter().all(|n| !r.contains(n)),
            "all absent:\n{r}"
        );
    }

    /// C26: on Linux a scrape (`record_state`) carries all four gauges with plausible values.
    #[cfg(target_os = "linux")]
    #[test]
    fn memory_gauges_appear_on_linux_with_plausible_values() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || record_state(&snap_with(false, 0, 0)));
        let r = handle.render();
        let v = |name: &str| bare_series(&r, name).unwrap_or_else(|| panic!("no `{name}`:\n{r}"));
        let (rss, anon) = (v(PROCESS_RESIDENT_MEMORY_BYTES), v(PROCESS_RSS_ANON_BYTES));
        let (avail, total) = (v(HOST_MEMORY_AVAILABLE_BYTES), v(HOST_MEMORY_TOTAL_BYTES));
        assert!(anon > 0.0 && rss > 0.0, "RSS {rss}, RssAnon {anon}");
        assert!(rss < total && anon < total, "process within host RAM");
        assert!(
            avail > 0.0 && avail <= total,
            "MemAvailable {avail} vs MemTotal {total}"
        );
        assert!(
            total.fract() == 0.0 && (total % 1024.0) == 0.0,
            "whole kB in bytes: {total}"
        );
    }

    // ---- 0.9.1 V1-usage: prompt / reasoning / prefill series ----

    /// `/metrics` renders the three series with their HELP lines (the prefill HELP names the
    /// "effective prefill" caveat and the floor constant's value; the reasoning HELP says
    /// approximate on VLM/NPU), as a histogram with the chosen buckets, labelled like TTFT.
    #[test]
    #[allow(clippy::unwrap_used)]
    fn v1_usage_series_render_with_help_and_buckets() {
        let recorder = PrometheusBuilder::new()
            .set_buckets_for_metric(
                Matcher::Full(PREFILL_TOKENS_PER_SECOND.to_owned()),
                PREFILL_TPS_BUCKETS,
            )
            .unwrap()
            .build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            register_metrics();
            let m = HotMetrics::new(ModelKind::Vision, "vl", "GPU.1");
            m.record_request_tokens(Modality::Multimodal, 1_000, 40);
            m.record_prefill(
                Modality::Multimodal,
                1_000,
                std::time::Duration::from_millis(500),
            );
        });
        let r = handle.render();
        let help = |name: &str| {
            r.lines()
                .find(|l| l.starts_with(&format!("# HELP {name} ")))
                .unwrap_or_else(|| panic!("no HELP for {name}:\n{r}"))
                .to_owned()
        };
        assert!(help(PROMPT_TOKENS_TOTAL).contains("usage.prompt_tokens"));
        assert!(help(REASONING_TOKENS_TOTAL).contains("approximate on VLM/NPU"));
        let prefill = help(PREFILL_TOKENS_PER_SECOND);
        assert!(
            prefill.contains("effective prefill (prefix-cache hits included)"),
            "{prefill}"
        );
        assert!(
            prefill.contains(&format!("at least {PREFILL_MIN_PROMPT_TOKENS} tokens")),
            "HELP and the constant must agree: {prefill}"
        );
        assert!(r.contains(&format!("# TYPE {PREFILL_TOKENS_PER_SECOND} histogram")));
        let labels = r#"model="vl",device="GPU.1",kind="vision",modality="multimodal""#;
        assert!(
            r.contains(&format!("{PROMPT_TOKENS_TOTAL}{{{labels}}} 1000")),
            "{r}"
        );
        assert!(
            r.contains(&format!("{REASONING_TOKENS_TOTAL}{{{labels}}} 40")),
            "{r}"
        );
        assert!(
            r.contains(&format!(
                r#"{PREFILL_TOKENS_PER_SECOND}_bucket{{{labels},le="2000"}} 1"#
            )),
            "2,000 tok/s lands in the 2000 bucket: {r}"
        );
        assert!(
            r.contains(&format!(
                r#"{PREFILL_TOKENS_PER_SECOND}_bucket{{{labels},le="1500"}} 0"#
            )),
            "{r}"
        );
    }

    #[test]
    fn prefill_rate_floor_and_buckets() {
        let d = std::time::Duration::from_secs(1);
        assert_eq!(prefill_rate(PREFILL_MIN_PROMPT_TOKENS - 1, d), None);
        assert_eq!(prefill_rate(PREFILL_MIN_PROMPT_TOKENS, d), Some(256.0));
        assert_eq!(prefill_rate(1_000, std::time::Duration::ZERO), None);
        assert!(PREFILL_TPS_BUCKETS.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(PREFILL_TPS_BUCKETS.first(), Some(&10.0));
        assert_eq!(PREFILL_TPS_BUCKETS.last(), Some(&5000.0));
    }

    /// metrics-09: the key-usage HELP text names no internal function.
    #[test]
    #[allow(clippy::unwrap_used)]
    fn key_usage_help_names_no_internal_function() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            register_metrics();
            record_key_usage("abcdef");
        });
        let r = handle.render();
        let help = r
            .lines()
            .find(|l| l.starts_with(&format!("# HELP {KEY_USAGE_TOTAL} ")))
            .unwrap();
        assert!(
            !help.contains("require_bearer_auth") && !help.contains("helper"),
            "{help}"
        );
        assert!(help.contains("last 6 characters"), "{help}");
    }

    /// R-3: the interval starts at the engine start, not the handler entry (queue excluded), and
    /// there is none without a first token.
    #[test]
    fn prefill_interval_excludes_the_queue() {
        use std::time::{Duration, Instant};
        let requested = Instant::now();
        let engine = requested + Duration::from_secs(5);
        let first = engine + Duration::from_millis(400);
        assert_eq!(
            prefill_interval(requested, engine, Some(first)),
            Some(Duration::from_millis(400))
        );
        assert_eq!(prefill_interval(requested, engine, None), None);
        // An engine start read before the handler entry is floored at the entry.
        assert_eq!(
            prefill_interval(engine, requested, Some(first)),
            Some(Duration::from_millis(400))
        );
        // A first token before the start saturates to zero (then `prefill_rate` records nothing).
        assert_eq!(
            prefill_interval(requested, first, Some(engine)),
            Some(Duration::ZERO)
        );
        assert_eq!(prefill_rate(1_000, Duration::ZERO), None);
    }
}
