// ============================================================
// src/pipelines/tts.rs — text-to-speech engine threads + shared handle (Phase 5.2)
// ============================================================
// Three TTS backends share the same `TtsHandle` submit surface:
//
//   SpeechT5 (5.2a) — OpenVINO Text2SpeechPipeline, 16 kHz mono f32.
//     `spawn_tts_engine(engine, …)` — dedicated OS thread; OV C++ calls block it.
//
//   Kokoro-82M (5.2b) — direct `ort` session, 24 kHz mono f32.
//     `spawn_kokoro_engine(onnx_path, voices_path, …)` — dedicated OS thread, fully
//     synchronous ORT calls. Phonemes come from the operator-installed espeak-ng run
//     as a separate program (`crate::pipelines::kokoro`, 0.9.2; it replaced the
//     removed `kokoro-tts` crate, whose built-in G2P garbled English).
//
//   Coqui `pl/mai_female/vits` (5.2c, Polish) — direct `ort` session, 22.05 kHz
//     mono f32. `spawn_coqui_vits_engine(onnx_path, tokens_path, …)` — dedicated
//     OS thread, fully synchronous ORT calls (as Kokoro and Piper). Character-based model (no phonemizer) — see the project's internal engineering log for
//     why this replaced an earlier Piper/espeak-ng prototype (GPL-3.0, incompatible
//     with RustedVINO's BSL→Apache-2.0 licensing plan).
//
// All three return `(TtsHandle, std::thread::JoinHandle<()>)`.  The handle carries
// the backend's sample rate so the HTTP layer writes the correct WAV header
// without knowing which engine is behind it.
// ============================================================

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc::Sender, oneshot};

use crate::cb_engine::AdmitError;
use crate::metrics::{HotMetrics, Modality};
use crate::model_manager::{ManagedEngine, ModelKind};
use crate::ov_tts::OvTtsEngine;

/// TTS admission-gate size (also the reported `max_concurrency`): up to this
/// many requests may be queued/synthesizing before the gate returns
/// [`AdmitError::AtCapacity`]. Mirrors `cb_engine`/`vlm_engine`'s admission
/// pattern (the project's internal engineering log) — a permit is acquired
/// *before* a command is sent and held by the engine thread until it replies,
/// so `active()` is honest occupancy rather than the old `in_flight`
/// approximation.
pub(crate) const TTS_CHANNEL_CAP: usize = 4;

/// Output sample rate of `SpeechT5` (and the mock engine). 16 kHz mono f32.
pub const TTS_SAMPLE_RATE: u32 = 16_000;

/// Output sample rate of Kokoro-82M. 24 kHz mono f32.
pub const KOKORO_SAMPLE_RATE: u32 = 24_000;

/// Output sample rate of the Coqui `pl/mai_female/vits` model. 22.05 kHz mono f32.
pub const COQUI_VITS_PL_SAMPLE_RATE: u32 = 22_050;

// ── Commands ────────────────────────────────────────────────────────────────

pub(crate) enum TtsCommand {
    /// Synthesise speech for `text`.
    Synthesize {
        text: String,
        /// Voice name — unused by `SpeechT5` (default speaker embedding);
        /// one of the served Kokoro voice names (unknown → `af_heart`) for Kokoro.
        voice: Option<String>,
        /// Playback speed multiplier (0.25–4.0).  `SpeechT5` ignores this;
        /// Kokoro passes it as the per-voice speed parameter; Coqui VITS maps
        /// it to `length_scale = 1.0 / speed` (VITS's own rate control —
        /// smaller `length_scale` stretches phoneme duration *down*, i.e.
        /// faster speech, so the mapping inverts).
        speed: f32,
        reply: oneshot::Sender<anyhow::Result<Vec<f32>>>,
        started_at: Instant,
        /// Admission-gate permit (shared: one per HTTP request, across all its
        /// pieces — see [`TtsHandle::synthesize_pieces`]), held until this synthesis finishes. The
        /// engine thread drops its share just before it sends its reply
        /// ([`crate::in_flight::finish`]). See [`TtsHandle::synthesize`].
        permit: Arc<OwnedSemaphorePermit>,
    },
}

// ── Handle ──────────────────────────────────────────────────────────────────

/// Cloneable submit handle for any TTS engine thread.
///
/// `synthesize` is request/response: sends the text and awaits the PCM reply.
/// The engine thread processes one job at a time.
#[derive(Clone, Debug)]
pub struct TtsHandle {
    tx: Sender<TtsCommand>,
    model_id: Arc<str>,
    /// Admission-gate permits — `cap` of them. Mirrors `cb_engine::EngineHandle`'s
    /// `sem` field exactly.
    sem: Arc<Semaphore>,
    /// Channel capacity = the semaphore's permit count = [`TTS_CHANNEL_CAP`].
    cap: usize,
    /// Maximum time [`synthesize`](Self::synthesize) waits for a permit before
    /// returning [`AdmitError::AtCapacity`] (→ HTTP 429). Distinct from the
    /// fixed 10-minute ceiling on the synthesis reply itself, below.
    queue_timeout: Duration,
    /// Callers currently parked in [`synthesize`](Self::synthesize) awaiting an
    /// admission permit — the engine's honest `rustedvino_requests_waiting`.
    waiting: Arc<AtomicUsize>,
    /// PCM sample rate of this engine's output (`16_000` for `SpeechT5`, `24_000` for Kokoro).
    sample_rate: u32,
    /// Language the model speaks (`"en"`, `"pl"`, `"vi"`, ...), when it is fixed
    /// by the checkpoint: the default for text normalisation on
    /// `/v1/audio/speech` when the request names none. `None` = unknown.
    language: Option<Arc<str>>,
    /// Longest input, in characters, the engine reads well in one synthesis call:
    /// `Some(200)` for `SpeechT5` only (0.9.1 T1), whose `/v1/audio/speech` input is
    /// split into sentence pieces of at most this size ([`crate::tts_split`]).
    /// `None` = the engine takes the whole input in one call (Kokoro, Coqui VITS, Piper).
    segment_cap: Option<usize>,
    /// Set (`SeqCst`) by `begin_evict` before it reads `active()`; checked after the admission
    /// permit is held. Shared by every clone of this handle; a reload builds a new engine with a
    /// clear flag. See `cb_engine::EngineHandle::closing`. D3-S1.D3a; nothing sets it yet.
    closing: Arc<AtomicBool>,
    /// Set (`SeqCst`) once an eviction of this model has committed (forced, or
    /// non-forced past the busy check): [`synthesize_pieces`](Self::synthesize_pieces)
    /// then stops a split request before its next piece with
    /// [`AdmitError::Closing`] (0.9.1 T1 N1). Unlike `closing`, a refused
    /// non-forced eviction never sets it, so it never cuts a request that the
    /// eviction left running. Shared by every clone; a reload builds a new
    /// engine with it clear.
    eviction_committed: Arc<AtomicBool>,
}

impl TtsHandle {
    /// The model ID of the loaded TTS model.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Sample rate of the PCM output (Hz). Use this to build the WAV header —
    /// different backends output different rates.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Language the loaded model speaks, if known (see the field doc).
    #[must_use]
    pub fn language(&self) -> Option<&str> {
        self.language.as_deref()
    }

    /// The per-call input cap this engine needs, if any (see the field doc).
    #[must_use]
    pub fn segment_cap(&self) -> Option<usize> {
        self.segment_cap
    }

    /// Build a handle around an existing command channel — test seam only.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn from_sender(tx: Sender<TtsCommand>, model_id: &str) -> Self {
        let cap = 1000; // generous test cap — never hits the admission gate
        Self {
            tx,
            model_id: Arc::from(model_id),
            sem: Arc::new(Semaphore::new(cap)),
            cap,
            queue_timeout: Duration::from_secs(30),
            waiting: Arc::new(AtomicUsize::new(0)),
            closing: Arc::new(AtomicBool::new(false)),
            eviction_committed: Arc::new(AtomicBool::new(false)),
            sample_rate: TTS_SAMPLE_RATE,
            language: None,
            segment_cap: None,
        }
    }

    /// Creates a test handle with an explicit cap and timeout. Used by
    /// admission-gate tests that need to observe `AtCapacity` behaviour.
    #[cfg(test)]
    pub(crate) fn from_sender_with_cap(
        tx: Sender<TtsCommand>,
        model_id: &str,
        cap: usize,
        queue_timeout_ms: u64,
    ) -> Self {
        Self {
            tx,
            model_id: Arc::from(model_id),
            sem: Arc::new(Semaphore::new(cap)),
            cap,
            queue_timeout: Duration::from_millis(queue_timeout_ms),
            waiting: Arc::new(AtomicUsize::new(0)),
            closing: Arc::new(AtomicBool::new(false)),
            eviction_committed: Arc::new(AtomicBool::new(false)),
            sample_rate: TTS_SAMPLE_RATE,
            language: None,
            segment_cap: None,
        }
    }

    /// Synthesise speech for `text`. Returns mono f32 PCM at `self.sample_rate()`.
    ///
    /// `voice` selects the Kokoro voice (e.g. `"af_heart"`); `SpeechT5` ignores it.
    /// `speed` is the playback rate multiplier (0.25–4.0); `SpeechT5` ignores it.
    ///
    /// Waits up to `queue_timeout` for an admission permit before returning
    /// [`AdmitError::AtCapacity`] (→ HTTP 429). Returns [`AdmitError::EngineDead`]
    /// if the engine thread has exited (→ HTTP 503) or the 10-minute synthesis
    /// ceiling below lapses, or [`AdmitError::Failed`] if the pipeline call itself
    /// failed.
    ///
    /// # Errors
    /// See the variants above: [`AdmitError::AtCapacity`],
    /// [`AdmitError::EngineDead`], [`AdmitError::Failed`].
    pub async fn synthesize(
        &self,
        text: String,
        voice: Option<String>,
        speed: f32,
    ) -> Result<Vec<f32>, AdmitError> {
        self.synthesize_pieces(vec![text], voice, speed).await
    }

    /// Synthesise `pieces` in order under **one** admission permit and return
    /// their PCM joined (0.9.1 T1: a `SpeechT5` request split by
    /// [`crate::tts_split`]). The permit is taken once, before the first piece,
    /// and is held until the last piece is done, so `active()` counts the
    /// request between pieces (a non-forced eviction is refused, not let in
    /// mid-request) and a long request never re-queues behind later arrivals.
    /// The closing flag is checked once, at admission, as for a single call;
    /// between pieces only a *committed* eviction stops the request
    /// ([`ManagedEngine::mark_eviction_committed`]) with [`AdmitError::Closing`].
    ///
    /// The permit travels to the engine with each piece as a shared
    /// `Arc`: it is released only when both this caller and the engine are
    /// done with it, so a caller that disconnects mid-piece still leaves the
    /// slot counted until the engine finishes that piece. [`synthesize`](Self::synthesize)
    /// is this with one piece.
    ///
    /// # Errors
    /// As [`synthesize`](Self::synthesize); the first failing piece ends the
    /// request (later pieces are not sent) and releases the permit.
    pub async fn synthesize_pieces(
        &self,
        pieces: Vec<String>,
        voice: Option<String>,
        speed: f32,
    ) -> Result<Vec<f32>, AdmitError> {
        // `InFlightGuard` (not just an increment) so a cancelled caller — an
        // HTTP client disconnecting while parked at the gate — still
        // decrements: its `Drop` runs even if this `.await` is torn down
        // mid-poll, unlike a bare `fetch_sub` placed after the await.
        let permit_result = {
            let _waiting_guard = crate::in_flight::InFlightGuard::new(&self.waiting);
            tokio::time::timeout(self.queue_timeout, Arc::clone(&self.sem).acquire_owned()).await
        };
        let permit = match permit_result {
            Ok(Ok(p)) => Arc::new(p),
            Ok(Err(_)) => return Err(AdmitError::EngineDead), // semaphore closed (shouldn't happen)
            Err(_) => return Err(AdmitError::AtCapacity),     // timed out waiting for a permit
        };

        // The eviction may have started while this caller waited for (or just took) its permit.
        // Checked AFTER holding it: `begin_evict` sets `closing` before reading `active()`, so
        // either it counted this permit (and drains it) or this check sees the flag.
        if self.closing.load(Ordering::SeqCst) {
            drop(permit);
            return Err(AdmitError::Closing);
        }

        let mut joined: Vec<f32> = Vec::new();
        for (i, text) in pieces.into_iter().enumerate() {
            // Every piece carries a share; this caller keeps its own until it has
            // the last reply, so the request stays counted from admission to the
            // end, between pieces too (the engine drops its share after replying).
            let piece_permit = Arc::clone(&permit);
            // N1: an eviction that has committed (not a refused one) stops the
            // request between pieces, so a forced eviction does not wait out
            // the rest of a long split request. The first piece was admitted
            // under the closing check above.
            if i > 0 && self.eviction_committed.load(Ordering::SeqCst) {
                return Err(AdmitError::Closing);
            }
            let samples = self
                .synthesize_one(text, voice.clone(), speed, piece_permit)
                .await?;
            if joined.is_empty() {
                joined = samples;
            } else {
                joined.extend_from_slice(&samples);
            }
        }
        drop(permit);
        Ok(joined)
    }

    /// Send one piece to the engine with a share of the request's permit and
    /// await its PCM.
    async fn synthesize_one(
        &self,
        text: String,
        voice: Option<String>,
        speed: f32,
        permit: Arc<OwnedSemaphorePermit>,
    ) -> Result<Vec<f32>, AdmitError> {
        let started_at = Instant::now();
        let (reply_tx, reply_rx) = oneshot::channel();

        let sent = self
            .tx
            .send(TtsCommand::Synthesize {
                text,
                voice,
                speed,
                reply: reply_tx,
                started_at,
                permit,
            })
            .await;
        if sent.is_err() {
            return Err(AdmitError::EngineDead);
        }

        // 10-minute hard ceiling per piece — SpeechT5 decoder can loop indefinitely on
        // pathological input (no EOS). First call on a new device triggers OV
        // kernel compilation (~6 min); subsequent calls are 2–8 s. The engine
        // thread stays stuck until the C++ call returns, but the realtime
        // handler gets an error and moves on.
        let result = tokio::time::timeout(Duration::from_mins(10), reply_rx)
            .await
            .map_err(|_| AdmitError::EngineDead)?
            .map_err(|_| AdmitError::EngineDead)?;
        result.map_err(AdmitError::Failed)
    }
}

impl ManagedEngine for TtsHandle {
    fn kind(&self) -> ModelKind {
        ModelKind::Tts
    }

    fn set_closing(&self, closing: bool) {
        self.closing.store(closing, Ordering::SeqCst);
    }

    fn mark_eviction_committed(&self) {
        self.eviction_committed.store(true, Ordering::SeqCst);
    }

    /// Accepted-but-unfinished requests (queued + the one synthesizing) —
    /// derived from the semaphore: real occupancy, not an approximation.
    fn active(&self) -> usize {
        self.cap.saturating_sub(self.sem.available_permits())
    }

    fn max_concurrency(&self) -> usize {
        self.cap
    }

    /// Callers currently parked in [`synthesize`](Self::synthesize) awaiting an
    /// admission permit. Mirrors `cb_engine::EngineHandle::waiting` exactly.
    fn waiting(&self) -> usize {
        self.waiting.load(Ordering::Relaxed)
    }
}

// ── SpeechT5 engine thread ────────────────────────────────────────────────────

/// Spawn a dedicated OS thread owning `engine` and return a [`TtsHandle`].
///
/// The thread exits cleanly when all handle clones are dropped (channel closes).
///
/// # Errors
/// Only propagates thread-spawn errors (rare OS resource exhaustion).
pub fn spawn_tts_engine(
    engine: OvTtsEngine,
    model_id: &str,
    device: &str,
    queue_timeout: Duration,
) -> anyhow::Result<(TtsHandle, std::thread::JoinHandle<()>)> {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<TtsCommand>(TTS_CHANNEL_CAP);
    let sem = Arc::new(Semaphore::new(TTS_CHANNEL_CAP));
    let model_id_arc: Arc<str> = Arc::from(model_id);
    let model_id_owned = model_id.to_owned();
    let device = device.to_owned();

    let metrics = HotMetrics::new(ModelKind::Tts, model_id, &device);

    let thread = std::thread::Builder::new()
        .name(format!("tts-engine-{model_id_owned}"))
        .spawn(move || {
            // W6a: own altstack so a stack overflow here is still reported.
            #[cfg(target_os = "linux")]
            crate::crash_handler::prepare_engine_thread();
            tracing::info!(
                model_id = %model_id_owned,
                kind = ModelKind::Tts.label(),
                device = %device,
                "SpeechT5 TTS engine thread started"
            );
            while let Some(TtsCommand::Synthesize {
                text,
                voice: _voice,
                speed: _speed,
                reply,
                started_at,
                permit,
            }) = rx.blocking_recv()
            {
                metrics.request_accepted(Modality::Text);
                let result = engine.synthesize(&text);
                let elapsed = started_at.elapsed();
                metrics.record_duration(Modality::Text, elapsed.as_secs_f64());
                if let Ok(ref samples) = result {
                    #[allow(clippy::cast_precision_loss)]
                    // len() << 2^53; precision loss negligible
                    let duration_s = samples.len() as f64 / f64::from(TTS_SAMPLE_RATE);
                    let rtf = elapsed.as_secs_f64() / duration_s.max(0.001);
                    metrics.record_rtf(rtf);
                    tracing::info!(
                        model_id = %model_id_owned,
                        elapsed_ms = elapsed.as_millis(),
                        audio_s = format!("{duration_s:.2}"),
                        rtf = format!("{rtf:.2}"),
                        "SpeechT5 synthesis complete"
                    );
                }
                // Balance the handle's admission acquire, whatever the outcome —
                // releases the slot for the next waiting caller — and then reply
                // (0.9.1 C2: release before reply).
                crate::in_flight::finish(permit, reply, result);
            }
            tracing::info!(
                model_id = %model_id_owned,
                kind = ModelKind::Tts.label(),
                "SpeechT5 TTS engine thread exiting — all handles dropped"
            );
        })?;

    Ok((
        TtsHandle {
            tx,
            model_id: model_id_arc,
            sem,
            cap: TTS_CHANNEL_CAP,
            queue_timeout,
            waiting: Arc::new(AtomicUsize::new(0)),
            closing: Arc::new(AtomicBool::new(false)),
            eviction_committed: Arc::new(AtomicBool::new(false)),
            sample_rate: TTS_SAMPLE_RATE,
            language: Some(Arc::from("en")),
            segment_cap: Some(crate::tts_split::SPEECHT5_SEGMENT_CAP),
        },
        thread,
    ))
}

// ── Kokoro-82M engine thread ──────────────────────────────────────────────────

/// Spawn a dedicated OS thread owning an `ort` session for Kokoro-82M.
///
/// Before accepting requests it runs [`crate::pipelines::kokoro::self_check`]:
/// espeak-ng missing, or phonemizing the reference sentence differently from
/// the reference front end (`kokoro_onnx` on espeak-ng 1.52), fails the load (as
/// for Piper). The voice packs (`voices.bin`) are decoded here too, so a bad file,
/// or one without the fallback voice `af_heart`, fails the load.
///
/// Blocks the caller until the model finishes loading (the session is built
/// inside the spawned thread, which signals back via a sync channel), then
/// returns the handle. Synthesis is fully synchronous on that thread.
///
/// # Errors
/// The self-check, voice-pack and model-load errors, and thread-spawn errors.
pub fn spawn_kokoro_engine(
    onnx_path: String,
    voices_path: &str,
    model_id: &str,
    device: &str,
    queue_timeout: Duration,
) -> anyhow::Result<(TtsHandle, std::thread::JoinHandle<()>)> {
    use crate::pipelines::kokoro;
    kokoro::self_check(&kokoro::espeak_cli)?;
    tracing::info!(model_id, "Kokoro espeak-ng self-check passed");
    let voices = kokoro::VoicePacks::decode(
        &std::fs::read(voices_path)
            .with_context(|| format!("reading Kokoro voices {voices_path}"))?,
    )
    .with_context(|| format!("decoding Kokoro voices {voices_path}"))?;
    voices.require_voice(kokoro::FALLBACK_VOICE)?;

    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel::<TtsCommand>(TTS_CHANNEL_CAP);
    let sem = Arc::new(Semaphore::new(TTS_CHANNEL_CAP));
    // Sync channel: the engine thread signals load success/failure to this thread.
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<anyhow::Result<()>>();

    let model_id_arc: Arc<str> = Arc::from(model_id);
    let model_id_owned = model_id.to_owned();
    let device_owned = device.to_owned();
    let metrics = HotMetrics::new(ModelKind::Tts, model_id, device);

    let thread = std::thread::Builder::new()
        .name(format!("kokoro-tts-{model_id_owned}"))
        .spawn(move || {
            // W6a: own altstack so a stack overflow here is still reported.
            #[cfg(target_os = "linux")]
            crate::crash_handler::prepare_engine_thread();
            let mut session = match ort::session::Session::builder()
                .and_then(|mut b| b.commit_from_file(&onnx_path))
                .with_context(|| format!("Kokoro load: ONNX model {onnx_path}"))
            {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            tracing::info!(
                model_id = %model_id_owned,
                device = %device_owned,
                espeak_voice = kokoro::ESPEAK_VOICE,
                "Kokoro TTS engine loaded"
            );
            let _ = ready_tx.send(Ok(()));

            while let Some(TtsCommand::Synthesize {
                text,
                voice,
                speed,
                reply,
                started_at,
                permit,
            }) = cmd_rx.blocking_recv()
            {
                metrics.request_accepted(Modality::Text);
                let result = kokoro_synthesize(
                    &mut session,
                    &voices,
                    voice_from_str(voice.as_deref()),
                    &text,
                    speed,
                    &kokoro::espeak_cli,
                );
                let elapsed = started_at.elapsed();
                metrics.record_duration(Modality::Text, elapsed.as_secs_f64());
                if let Ok(ref samples) = result {
                    #[allow(clippy::cast_precision_loss)]
                    let duration_s = samples.len() as f64 / f64::from(KOKORO_SAMPLE_RATE);
                    let rtf = elapsed.as_secs_f64() / duration_s.max(0.001);
                    metrics.record_rtf(rtf);
                    tracing::info!(
                        model_id = %model_id_owned,
                        elapsed_ms = elapsed.as_millis(),
                        audio_s = format!("{duration_s:.2}"),
                        rtf = format!("{rtf:.2}"),
                        "Kokoro synthesis complete"
                    );
                }
                crate::in_flight::finish(permit, reply, result); // release, then reply (0.9.1 C2)
            }
            tracing::info!(
                model_id = %model_id_owned,
                "Kokoro TTS engine thread exiting — all handles dropped"
            );
        })?;

    // Block until load succeeds or fails.  `recv` errors if the thread panicked
    // before sending — treat that as a load failure.
    ready_rx
        .recv()
        .map_err(|_| anyhow::anyhow!("Kokoro engine exited before signaling ready"))??;

    Ok((
        TtsHandle {
            tx: cmd_tx,
            model_id: model_id_arc,
            sem,
            cap: TTS_CHANNEL_CAP,
            queue_timeout,
            waiting: Arc::new(AtomicUsize::new(0)),
            closing: Arc::new(AtomicBool::new(false)),
            eviction_committed: Arc::new(AtomicBool::new(false)),
            sample_rate: KOKORO_SAMPLE_RATE,
            language: Some(Arc::from("en")),
            segment_cap: None,
        },
        thread,
    ))
}

/// The Kokoro voices served (the v1.0 English set, unchanged since 0.5.2b).
const KOKORO_VOICES: [&str; 27] = [
    "af_heart",
    "af_bella",
    "af_nicole",
    "af_sky",
    "af_kore",
    "af_aoede",
    "af_nova",
    "af_sarah",
    "af_jessica",
    "af_alloy",
    "af_river",
    "bf_emma",
    "bf_isabella",
    "bf_alice",
    "bf_lily",
    "am_adam",
    "am_michael",
    "am_echo",
    "am_eric",
    "am_liam",
    "am_onyx",
    "am_puck",
    "am_fenrir",
    "bm_george",
    "bm_lewis",
    "bm_daniel",
    "bm_fable",
];

/// Map an `Option<&str>` `OpenAI` voice name to a served Kokoro voice name.
///
/// Defaults to `af_heart` (American Female, natural) when the name is absent or
/// unrecognised. Unknown names emit a `warn` log rather than an error so callers
/// get audio even with a typo.
fn voice_from_str(name: Option<&str>) -> &'static str {
    use crate::pipelines::kokoro::FALLBACK_VOICE;
    let name = name.unwrap_or(FALLBACK_VOICE);
    KOKORO_VOICES
        .iter()
        .find(|v| **v == name)
        .copied()
        .unwrap_or_else(|| {
            tracing::warn!(voice = %name, "unknown Kokoro voice — falling back to af_heart");
            FALLBACK_VOICE
        })
}

/// One Kokoro synthesis: espeak-ng phonemes ([`crate::pipelines::kokoro::phonemize`]),
/// split into runs the voice pack covers, one ONNX run per run, audio concatenated.
fn kokoro_synthesize(
    session: &mut ort::session::Session,
    voices: &crate::pipelines::kokoro::VoicePacks,
    voice: &str,
    text: &str,
    speed: f32,
    espeak: &crate::pipelines::piper::EspeakFn,
) -> anyhow::Result<Vec<f32>> {
    use crate::pipelines::kokoro::{MAX_PHONEMES, phonemize, split_batches, token_ids};
    let phonemes = phonemize(text, espeak)?;
    anyhow::ensure!(!phonemes.text.is_empty(), "no speakable text in input");
    // A run of n tokens takes pack row n, so it may be at most rows - 1 long.
    let rows = voices
        .rows(voice)
        .ok_or_else(|| anyhow::anyhow!("Kokoro voice '{voice}' is not in voices.bin"))?;
    let limit = (MAX_PHONEMES - 1).min(rows.saturating_sub(1));
    let mut audio = Vec::new();
    for batch in split_batches(&phonemes.text, limit) {
        let ids = token_ids(&batch);
        let style = voices.style(voice, ids.len())?;
        audio.extend(kokoro_run(session, &ids, style, speed)?);
    }
    Ok(audio)
}

/// One Kokoro-82M ONNX run: `tokens` = `[0, ids…, 0]`, `style` = one voice-pack row,
/// `speed`; returns `audio` (24 kHz mono f32).
fn kokoro_run(
    session: &mut ort::session::Session,
    ids: &[i64],
    style: &[f32],
    speed: f32,
) -> anyhow::Result<Vec<f32>> {
    let mut tokens = Vec::with_capacity(ids.len() + 2);
    tokens.push(0_i64);
    tokens.extend_from_slice(ids);
    tokens.push(0);
    let len = i64::try_from(tokens.len()).context("input text too long")?;
    let width = i64::try_from(style.len()).context("style row too wide")?;
    let tokens = ort::value::Tensor::<i64>::from_array(([1_i64, len], tokens))
        .context("building `tokens` tensor")?;
    let style = ort::value::Tensor::<f32>::from_array(([1_i64, width], style.to_vec()))
        .context("building `style` tensor")?;
    let speed = ort::value::Tensor::<f32>::from_array(([1_i64], vec![speed]))
        .context("building `speed` tensor")?;
    let outputs = session
        .run(ort::inputs![
            "tokens" => tokens,
            "style" => style,
            "speed" => speed,
        ])
        .context("Kokoro ORT session run failed")?;
    let (_shape, samples) = outputs
        .get("audio")
        .context("Kokoro model has no `audio` output — not a Kokoro v1.0 ONNX file")?
        .try_extract_tensor::<f32>()
        .context("extracting Kokoro audio tensor")?;
    Ok(samples.to_vec())
}

// ── Coqui `pl/mai_female/vits` engine thread (Polish) ─────────────────────────

/// VITS `add_blank` token — interleaved between every input token (and at the
/// start), matching this model's own export convention (`add_blank=1` in the
/// ONNX's embedded metadata) and empirically verified against the real model.
const COQUI_VITS_BLANK_ID: i64 = 3;

/// Default inference scales for the `pl/mai_female/vits` checkpoint, taken from
/// its own training config (`model_args.inference_noise_scale{,_dp}`, `length_scale`)
/// — not the generic VITS/Piper defaults, which differ per voice.
///
/// `length_scale` is the checkpoint's *default* pace, applied when the caller
/// asks for `speed: 1.0`; the request's `speed` field scales it at call time
/// (see [`coqui_vits_synthesize`]) rather than baking in one fixed rate.
const COQUI_VITS_NOISE_SCALE: f32 = 0.3;
const COQUI_VITS_LENGTH_SCALE: f32 = 1.0;
const COQUI_VITS_NOISE_SCALE_DP: f32 = 0.3;

/// Coqui's own `multilingual_cleaners(text)` (the cleaner this model was trained
/// with, `lang=None`), reimplemented: lowercase; `;`/`:` → `,`; `-` → ` `; strip
/// `<>()[]"`; collapse and trim whitespace. See `TTS/tts/utils/text/cleaners.py`
/// in `coqui-ai/TTS` (MPL-2.0, referenced only as documentation of the exact
/// preprocessing contract — no code taken from it).
fn clean_text(text: &str) -> String {
    let normalized: String = text
        .to_lowercase()
        .chars()
        .map(|c| match c {
            ';' | ':' => ',',
            '-' => ' ',
            other => other,
        })
        .filter(|c| !matches!(c, '<' | '>' | '(' | ')' | '[' | ']' | '"'))
        .collect();
    normalized.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Load the `tokens.txt` vocab (`"<char-or-tag> <id>"` per line, one entry per
/// line) shipped alongside the ONNX model. Multi-character entries (`<PAD>`,
/// `<EOS>`, `<BOS>`, `<BLNK>`) are skipped — this model's `add_blank` scheme only
/// ever needs [`COQUI_VITS_BLANK_ID`], not the other special tokens.
fn load_coqui_vits_vocab(path: &Path) -> anyhow::Result<HashMap<char, i64>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut map = HashMap::new();
    for line in text.lines() {
        let Some((token, id_str)) = line.rsplit_once(' ') else {
            continue;
        };
        let Ok(id) = id_str.parse::<i64>() else {
            continue;
        };
        let mut chars = token.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            map.insert(ch, id);
        }
    }
    anyhow::ensure!(
        !map.is_empty(),
        "no character entries found in {}",
        path.display()
    );
    Ok(map)
}

/// Map cleaned text to token ids, interleaving [`COQUI_VITS_BLANK_ID`] the same
/// way this model's own ONNX export does (verified against the real model:
/// `[blank, id_0, blank, id_1, blank, …]`). Characters absent from the vocab are
/// dropped silently (matches Coqui's own tokenizer behavior for out-of-vocab
/// characters).
fn coqui_vits_text_to_ids(vocab: &HashMap<char, i64>, text: &str) -> Vec<i64> {
    let cleaned = clean_text(text);
    let mut ids = Vec::with_capacity(cleaned.len() * 2 + 1);
    ids.push(COQUI_VITS_BLANK_ID);
    for ch in cleaned.chars() {
        if let Some(&id) = vocab.get(&ch) {
            ids.push(id);
            ids.push(COQUI_VITS_BLANK_ID);
        }
    }
    ids
}

/// Run one synthesis pass through the loaded ORT session.
///
/// `speed` is the OpenAI-style request multiplier (0.25–4.0; 1.0 = the
/// checkpoint's trained default pace). VITS's own rate knob is
/// `length_scale`, which moves *opposite* to speed — doubling `length_scale`
/// halves the rate — so it's derived as `COQUI_VITS_LENGTH_SCALE / speed`.
/// Clamped defensively in case a caller sends 0 or a negative value (the
/// public field is `f32`, not validated at the HTTP boundary).
fn coqui_vits_synthesize(
    session: &mut ort::session::Session,
    vocab: &HashMap<char, i64>,
    text: &str,
    speed: f32,
) -> anyhow::Result<Vec<f32>> {
    let ids = coqui_vits_text_to_ids(vocab, text);
    anyhow::ensure!(!ids.is_empty(), "no recognized characters in input text");
    let input_len =
        i64::try_from(ids.len()).context("input text too long (token count overflows i64)")?;

    let length_scale = COQUI_VITS_LENGTH_SCALE / speed.clamp(0.25, 4.0);
    let input_t = ort::value::Tensor::<i64>::from_array(([1_i64, input_len], ids))
        .context("building `input` tensor")?;
    let lengths_t = ort::value::Tensor::<i64>::from_array(([1_i64], vec![input_len]))
        .context("building `input_lengths` tensor")?;
    let scales_t = ort::value::Tensor::<f32>::from_array((
        [3_i64],
        vec![
            COQUI_VITS_NOISE_SCALE,
            length_scale,
            COQUI_VITS_NOISE_SCALE_DP,
        ],
    ))
    .context("building `scales` tensor")?;
    // Single-speaker, single-language model (`n_speakers=0`) — the graph still
    // declares `sid`/`langid` as required inputs, so both are always supplied
    // as index 0 (verified against the real model).
    let sid_t = ort::value::Tensor::<i64>::from_array(([1_i64], vec![0_i64]))
        .context("building `sid` tensor")?;
    let langid_t = ort::value::Tensor::<i64>::from_array(([1_i64], vec![0_i64]))
        .context("building `langid` tensor")?;

    let outputs = session
        .run(ort::inputs![input_t, lengths_t, scales_t, sid_t, langid_t])
        .context("ORT session run failed")?;
    let (_shape, audio) = outputs[0]
        .try_extract_tensor::<f32>()
        .context("extracting `output` tensor")?;
    Ok(audio.to_vec())
}

/// Spawn a dedicated OS thread owning an `ort` session for the Coqui
/// `pl/mai_female/vits` model.
///
/// Blocks the caller until the model finishes loading (mirrors
/// [`spawn_kokoro_engine`]'s ready-signal pattern), then returns the handle.
/// Unlike Kokoro, synthesis here is fully synchronous — no embedded tokio
/// runtime is needed inside the thread.
///
/// # Errors
/// Propagates vocab/model load errors and thread-spawn errors.
pub fn spawn_coqui_vits_engine(
    onnx_path: String,
    tokens_path: String,
    model_id: &str,
    device: &str,
    queue_timeout: Duration,
) -> anyhow::Result<(TtsHandle, std::thread::JoinHandle<()>)> {
    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel::<TtsCommand>(TTS_CHANNEL_CAP);
    let sem = Arc::new(Semaphore::new(TTS_CHANNEL_CAP));
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<anyhow::Result<()>>();

    let model_id_arc: Arc<str> = Arc::from(model_id);
    let model_id_owned = model_id.to_owned();
    let device_owned = device.to_owned();
    let metrics = HotMetrics::new(ModelKind::Tts, model_id, device);

    let thread = std::thread::Builder::new()
        .name(format!("coqui-vits-tts-{model_id_owned}"))
        .spawn(move || {
            // W6a: own altstack so a stack overflow here is still reported.
            #[cfg(target_os = "linux")]
            crate::crash_handler::prepare_engine_thread();
            let vocab = match load_coqui_vits_vocab(Path::new(&tokens_path)) {
                Ok(v) => v,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let mut session = match ort::session::Session::builder()
                .and_then(|mut b| b.commit_from_file(&onnx_path))
                .with_context(|| format!("loading Coqui VITS ONNX model {onnx_path}"))
            {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            tracing::info!(
                model_id = %model_id_owned,
                device = %device_owned,
                "Coqui VITS (Polish) TTS engine loaded"
            );
            let _ = ready_tx.send(Ok(()));

            while let Some(TtsCommand::Synthesize {
                text,
                voice: _voice,
                speed,
                reply,
                started_at,
                permit,
            }) = cmd_rx.blocking_recv()
            {
                metrics.request_accepted(Modality::Text);
                let result = coqui_vits_synthesize(&mut session, &vocab, &text, speed);
                let elapsed = started_at.elapsed();
                metrics.record_duration(Modality::Text, elapsed.as_secs_f64());
                if let Ok(ref samples) = result {
                    #[allow(clippy::cast_precision_loss)]
                    let duration_s = samples.len() as f64 / f64::from(COQUI_VITS_PL_SAMPLE_RATE);
                    let rtf = elapsed.as_secs_f64() / duration_s.max(0.001);
                    metrics.record_rtf(rtf);
                    tracing::info!(
                        model_id = %model_id_owned,
                        elapsed_ms = elapsed.as_millis(),
                        audio_s = format!("{duration_s:.2}"),
                        rtf = format!("{rtf:.2}"),
                        "Coqui VITS synthesis complete"
                    );
                }
                crate::in_flight::finish(permit, reply, result); // release, then reply (0.9.1 C2)
            }
            tracing::info!(
                model_id = %model_id_owned,
                "Coqui VITS TTS engine thread exiting — all handles dropped"
            );
        })?;

    ready_rx
        .recv()
        .map_err(|_| anyhow::anyhow!("Coqui VITS engine exited before signaling ready"))??;

    Ok((
        TtsHandle {
            tx: cmd_tx,
            model_id: model_id_arc,
            sem,
            cap: TTS_CHANNEL_CAP,
            queue_timeout,
            waiting: Arc::new(AtomicUsize::new(0)),
            closing: Arc::new(AtomicBool::new(false)),
            eviction_committed: Arc::new(AtomicBool::new(false)),
            sample_rate: COQUI_VITS_PL_SAMPLE_RATE,
            language: Some(Arc::from("pl")),
            segment_cap: None,
        },
        thread,
    ))
}

// ── Piper VITS (espeak-ng phonemes, e.g. vi_VN vais1000) ─────────────────────

/// One Piper synthesis: phonemize (external espeak-ng), then one ONNX run per
/// sentence, audio concatenated. `speed` maps to `length_scale / speed`, as
/// for Coqui VITS.
fn piper_synthesize(
    session: &mut ort::session::Session,
    cfg: &crate::pipelines::piper::PiperConfig,
    text: &str,
    speed: f32,
) -> anyhow::Result<Vec<f32>> {
    use crate::pipelines::piper::{espeak_cli, phonemes_to_ids, phonemize};
    let sentences = phonemize(&cfg.espeak.voice, &clean_text_for_piper(text), &espeak_cli)?;
    anyhow::ensure!(!sentences.is_empty(), "no speakable text in input");
    let length_scale = cfg.inference.length_scale / speed.clamp(0.25, 4.0);
    let mut audio = Vec::new();
    for phonemes in &sentences {
        let ids = phonemes_to_ids(phonemes, &cfg.phoneme_id_map);
        let len = i64::try_from(ids.len()).context("input text too long")?;
        let input = ort::value::Tensor::<i64>::from_array(([1_i64, len], ids))
            .context("building `input` tensor")?;
        let lengths = ort::value::Tensor::<i64>::from_array(([1_i64], vec![len]))
            .context("building `input_lengths` tensor")?;
        let scales = ort::value::Tensor::<f32>::from_array((
            [3_i64],
            vec![
                cfg.inference.noise_scale,
                length_scale,
                cfg.inference.noise_w,
            ],
        ))
        .context("building `scales` tensor")?;
        let outputs = if cfg.num_speakers > 1 {
            let sid = ort::value::Tensor::<i64>::from_array(([1_i64], vec![0_i64]))
                .context("building `sid` tensor")?;
            session.run(ort::inputs![input, lengths, scales, sid])
        } else {
            session.run(ort::inputs![input, lengths, scales])
        }
        .context("ORT session run failed")?;
        let (_shape, samples) = outputs[0]
            .try_extract_tensor::<f32>()
            .context("extracting audio tensor")?;
        audio.extend_from_slice(samples);
    }
    Ok(audio)
}

/// Light text cleanup for espeak-ng input: [`crate::tts_normalize`]'s symbol
/// substitutions are English-oriented, so for Piper only whitespace is
/// collapsed — espeak-ng reads the text in the voice's own language.
fn clean_text_for_piper(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Spawn a dedicated OS thread owning an `ort` session for a Piper voice
/// (`<name>.onnx` + `<name>.onnx.json`).
///
/// Before accepting requests it runs [`crate::pipelines::piper::self_check`]:
/// espeak-ng missing, or phonemizing the voice's reference sentence
/// differently from Piper, fails the load — otherwise the voice would be
/// mispronounced without any error.
///
/// # Errors
/// Config/model load errors, the self-check, and thread-spawn errors.
pub fn spawn_piper_engine(
    onnx_path: String,
    config_path: &str,
    model_id: &str,
    device: &str,
    queue_timeout: Duration,
) -> anyhow::Result<(TtsHandle, std::thread::JoinHandle<()>)> {
    let cfg = crate::pipelines::piper::load_config(Path::new(config_path))?;
    let language: Arc<str> = Arc::from(cfg.espeak.voice.as_str());
    let verified = crate::pipelines::piper::self_check(
        &cfg.espeak.voice,
        &crate::pipelines::piper::espeak_cli,
    )?;
    if verified {
        tracing::info!(model_id, voice = %cfg.espeak.voice, "Piper espeak-ng self-check passed");
    } else {
        tracing::warn!(
            model_id,
            voice = %cfg.espeak.voice,
            "no espeak-ng self-check reference for this voice's language — pronunciation not verified"
        );
    }
    let sample_rate = cfg.audio.sample_rate;
    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel::<TtsCommand>(TTS_CHANNEL_CAP);
    let sem = Arc::new(Semaphore::new(TTS_CHANNEL_CAP));
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<anyhow::Result<()>>();

    let model_id_arc: Arc<str> = Arc::from(model_id);
    let model_id_owned = model_id.to_owned();
    let device_owned = device.to_owned();
    let metrics = HotMetrics::new(ModelKind::Tts, model_id, device);

    let thread = std::thread::Builder::new()
        .name(format!("piper-tts-{model_id_owned}"))
        .spawn(move || {
            // W6a: own altstack so a stack overflow here is still reported.
            #[cfg(target_os = "linux")]
            crate::crash_handler::prepare_engine_thread();
            let mut session = match ort::session::Session::builder()
                .and_then(|mut b| b.commit_from_file(&onnx_path))
                .with_context(|| format!("loading Piper ONNX model {onnx_path}"))
            {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            tracing::info!(
                model_id = %model_id_owned,
                device = %device_owned,
                voice = %cfg.espeak.voice,
                sample_rate,
                "Piper TTS engine loaded"
            );
            let _ = ready_tx.send(Ok(()));

            while let Some(TtsCommand::Synthesize {
                text,
                speed,
                reply,
                started_at,
                permit,
                ..
            }) = cmd_rx.blocking_recv()
            {
                metrics.request_accepted(Modality::Text);
                let result = piper_synthesize(&mut session, &cfg, &text, speed);
                let elapsed = started_at.elapsed();
                metrics.record_duration(Modality::Text, elapsed.as_secs_f64());
                if let Ok(ref samples) = result {
                    #[allow(clippy::cast_precision_loss)]
                    let duration_s = samples.len() as f64 / f64::from(sample_rate);
                    metrics.record_rtf(elapsed.as_secs_f64() / duration_s.max(0.001));
                }
                crate::in_flight::finish(permit, reply, result); // release, then reply (0.9.1 C2)
            }
            tracing::info!(
                model_id = %model_id_owned,
                "Piper TTS engine thread exiting — all handles dropped"
            );
        })?;

    ready_rx
        .recv()
        .map_err(|_| anyhow::anyhow!("Piper engine exited before signaling ready"))??;

    Ok((
        TtsHandle {
            tx: cmd_tx,
            model_id: model_id_arc,
            sem,
            cap: TTS_CHANNEL_CAP,
            queue_timeout,
            waiting: Arc::new(AtomicUsize::new(0)),
            closing: Arc::new(AtomicBool::new(false)),
            eviction_committed: Arc::new(AtomicBool::new(false)),
            sample_rate,
            language: Some(language),
            segment_cap: None,
        },
        thread,
    ))
}

// ── Mock engine (tests only) ──────────────────────────────────────────────────

/// Spawn a GPU-free mock TTS engine — the `Tts` analogue of `spawn_mock_stt`.
///
/// Answers each request with one second of 16 kHz silence so that handler
/// tests yield a valid PCM → WAV response without touching a GPU.
#[cfg(test)]
pub(crate) fn spawn_mock_tts(model_id: &str) -> (TtsHandle, std::thread::JoinHandle<()>) {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<TtsCommand>(TTS_CHANNEL_CAP);
    let sem = Arc::new(Semaphore::new(TTS_CHANNEL_CAP));

    let thread = std::thread::spawn(move || {
        while let Some(TtsCommand::Synthesize { reply, permit, .. }) = rx.blocking_recv() {
            // One second of 16 kHz silence, released then replied as the real threads do.
            crate::in_flight::finish(permit, reply, Ok(vec![0.0_f32; TTS_SAMPLE_RATE as usize]));
        }
    });

    (
        TtsHandle {
            tx,
            model_id: Arc::from(model_id),
            sem,
            cap: TTS_CHANNEL_CAP,
            queue_timeout: Duration::from_secs(30),
            waiting: Arc::new(AtomicUsize::new(0)),
            closing: Arc::new(AtomicBool::new(false)),
            eviction_committed: Arc::new(AtomicBool::new(false)),
            sample_rate: TTS_SAMPLE_RATE,
            language: None,
            segment_cap: None,
        },
        thread,
    )
}

/// One mock sample per character of `text`, encoding the character, so a test
/// can read the text back out of joined audio (and so see the piece order).
#[cfg(test)]
#[allow(clippy::cast_precision_loss)] // values < 128
pub(crate) fn mock_samples_for(text: &str) -> Vec<f32> {
    text.chars()
        .map(|c| (u32::from(c) % 128) as f32 / 256.0)
        .collect()
}

/// A piece containing this word makes [`spawn_mock_speecht5_tts`] fail it.
#[cfg(test)]
pub(crate) const MOCK_FAIL_MARKER: &str = "mockfailpiece";

/// A piece containing this word makes [`spawn_mock_speecht5_tts`] take
/// [`MOCK_SLOW_PIECE_MS`] (so a test can act while a split request runs).
#[cfg(test)]
pub(crate) const MOCK_SLOW_MARKER: &str = "mockslowpiece";

/// How long a [`MOCK_SLOW_MARKER`] piece takes in the mock engine.
#[cfg(test)]
pub(crate) const MOCK_SLOW_PIECE_MS: u64 = 300;

/// Pieces each [`spawn_mock_speecht5_tts`] engine has received, by model id
/// (a test that counts uses a model id of its own; tests run in parallel).
#[cfg(test)]
static MOCK_PIECES_SEEN: std::sync::LazyLock<std::sync::Mutex<HashMap<String, usize>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

/// How many pieces the `SpeechT5` mock for `model_id` has received so far.
#[cfg(test)]
pub(crate) fn mock_pieces_seen(model_id: &str) -> usize {
    MOCK_PIECES_SEEN
        .lock()
        .map_or(0, |m| m.get(model_id).copied().unwrap_or(0))
}

/// A mock engine that behaves like `SpeechT5` towards the handler: it carries
/// the `SpeechT5` segment cap and answers each piece with
/// [`mock_samples_for`] that piece. The manager's mock factory uses it for a
/// model whose name contains `speecht5`.
#[cfg(test)]
pub(crate) fn spawn_mock_speecht5_tts(model_id: &str) -> (TtsHandle, std::thread::JoinHandle<()>) {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<TtsCommand>(TTS_CHANNEL_CAP);
    let sem = Arc::new(Semaphore::new(TTS_CHANNEL_CAP));

    let seen_key = model_id.to_owned();
    let thread = std::thread::spawn(move || {
        while let Some(TtsCommand::Synthesize {
            text,
            reply,
            permit,
            ..
        }) = rx.blocking_recv()
        {
            if let Ok(mut seen) = MOCK_PIECES_SEEN.lock() {
                *seen.entry(seen_key.clone()).or_insert(0) += 1;
            }
            if text.contains(MOCK_SLOW_MARKER) {
                std::thread::sleep(Duration::from_millis(MOCK_SLOW_PIECE_MS));
            }
            let result = if text.contains(MOCK_FAIL_MARKER) {
                Err(anyhow::anyhow!("mock SpeechT5 piece failed"))
            } else {
                Ok(mock_samples_for(&text))
            };
            crate::in_flight::finish(permit, reply, result);
        }
    });

    (
        TtsHandle {
            tx,
            model_id: Arc::from(model_id),
            sem,
            cap: TTS_CHANNEL_CAP,
            queue_timeout: Duration::from_secs(30),
            waiting: Arc::new(AtomicUsize::new(0)),
            closing: Arc::new(AtomicBool::new(false)),
            eviction_committed: Arc::new(AtomicBool::new(false)),
            sample_rate: TTS_SAMPLE_RATE,
            language: Some(Arc::from("en")),
            segment_cap: Some(crate::tts_split::SPEECHT5_SEGMENT_CAP),
        },
        thread,
    )
}

// ============================================================
// Unit tests (no GPU)
// ============================================================
#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::cast_possible_truncation
    )]
    use super::*;

    #[test]
    fn clean_text_lowercases_and_maps_symbols() {
        assert_eq!(clean_text("Cześć; jak-się: masz?"), "cześć, jak się, masz?");
    }

    #[test]
    fn clean_text_strips_aux_symbols_and_collapses_whitespace() {
        assert_eq!(clean_text("Hello  <world>   (test)"), "hello world test");
    }

    #[test]
    fn coqui_vits_text_to_ids_interleaves_blank_and_skips_unknown_chars() {
        let mut vocab = HashMap::new();
        vocab.insert('a', 10);
        vocab.insert('b', 11);
        // '#' is not in the vocab and must be dropped silently.
        let ids = coqui_vits_text_to_ids(&vocab, "a#b");
        assert_eq!(
            ids,
            vec![
                COQUI_VITS_BLANK_ID,
                10,
                COQUI_VITS_BLANK_ID,
                11,
                COQUI_VITS_BLANK_ID,
            ]
        );
    }

    #[test]
    fn load_coqui_vits_vocab_parses_chars_and_skips_multi_char_tokens() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tokens.txt");
        std::fs::write(&path, "<PAD> 0\n<EOS> 1\na 4\nA 4\nb 5\n").expect("write tokens.txt");
        let vocab = load_coqui_vits_vocab(&path).expect("load vocab");
        assert_eq!(vocab.get(&'a'), Some(&4));
        assert_eq!(vocab.get(&'A'), Some(&4));
        assert_eq!(vocab.get(&'b'), Some(&5));
        assert_eq!(vocab.len(), 3, "special multi-char tokens must be skipped");
    }

    #[test]
    fn idle_handle_reports_zero_active_and_waiting() {
        let (tx, _rx) = tokio::sync::mpsc::channel::<TtsCommand>(TTS_CHANNEL_CAP);
        let h = TtsHandle::from_sender(tx, "test-tts");
        assert_eq!(h.active(), 0);
        assert_eq!(h.waiting(), 0, "idle engine has nothing queued");
        assert_eq!(h.max_concurrency(), 1000, "test handle uses the test cap");
    }

    /// `from_sender` is the mock/test-seam constructor (used by SpeechT5/mock
    /// tests) and always reports [`TTS_SAMPLE_RATE`] — it never touches
    /// `spawn_kokoro_engine`/`spawn_coqui_vits_engine`, which assign
    /// [`KOKORO_SAMPLE_RATE`]/[`COQUI_VITS_PL_SAMPLE_RATE`] at their own
    /// `TtsHandle` construction sites. Those two functions block on a real
    /// ONNX model load before returning a handle at all (`ready_rx.recv()`,
    /// e.g. `spawn_kokoro_engine` above), so their sample-rate wiring can't
    /// be exercised without live model fixtures — verified instead by a live
    /// smoke test (README "Setup" §5), same as every other real OV/ONNX
    /// backend in this codebase.
    #[test]
    fn from_sender_handle_reports_speecht5_sample_rate() {
        let (tx, _rx) = tokio::sync::mpsc::channel::<TtsCommand>(TTS_CHANNEL_CAP);
        let h = TtsHandle::from_sender(tx, "test-tts");
        assert_eq!(h.sample_rate(), TTS_SAMPLE_RATE, "mock/SpeechT5 = 16 kHz");
    }

    /// The three backend sample-rate constants must be pairwise distinct —
    /// a duplicate would silently produce a wrong WAV header for whichever
    /// backend shares another's rate.
    #[test]
    fn backend_sample_rate_constants_are_distinct() {
        let rates = [
            TTS_SAMPLE_RATE,
            KOKORO_SAMPLE_RATE,
            COQUI_VITS_PL_SAMPLE_RATE,
        ];
        let unique: std::collections::BTreeSet<u32> = rates.iter().copied().collect();
        assert_eq!(unique.len(), rates.len(), "sample rates must all differ");
    }

    #[tokio::test]
    async fn mock_tts_round_trips() {
        let (handle, _thread) = spawn_mock_tts("mock-tts");
        let samples = handle
            .synthesize("Hello world.".to_owned(), None, 1.0)
            .await
            .expect("mock synthesize");
        assert_eq!(samples.len(), TTS_SAMPLE_RATE as usize);
        assert!(samples.iter().all(|s| *s == 0.0), "mock returns silence");
        assert_eq!(handle.active(), 0, "counter settled back to zero");
    }

    /// A dropped engine (closed channel) reports `EngineDead`, not a generic
    /// error — the caller should respond 503, not 429.
    #[tokio::test]
    async fn synthesize_returns_engine_dead_when_channel_closed() {
        let (tx, rx) = tokio::sync::mpsc::channel::<TtsCommand>(TTS_CHANNEL_CAP);
        let handle = TtsHandle::from_sender(tx, "dead-tts");
        drop(rx);
        let result = handle.synthesize("hi".to_owned(), None, 1.0).await;
        assert!(matches!(result, Err(AdmitError::EngineDead)));
        assert_eq!(handle.active(), 0, "no permit was ever held");
    }

    /// When a slot opens (the first request's permit is released), a waiting
    /// `synthesize` completes instead of returning `AtCapacity`.
    #[tokio::test]
    async fn synthesize_waits_and_succeeds_when_slot_opens() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<TtsCommand>(4);
        let handle = TtsHandle::from_sender_with_cap(tx, "test-tts", 1, 500);

        tokio::spawn(async move {
            let mut first = true;
            while let Some(TtsCommand::Synthesize { reply, permit, .. }) = rx.recv().await {
                if first {
                    first = false;
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                let _ = reply.send(Ok(vec![0.0_f32; 10]));
                drop(permit);
            }
        });

        let h2 = handle.clone();
        let first_call =
            tokio::spawn(async move { h2.synthesize("a".to_owned(), None, 1.0).await });
        tokio::time::sleep(Duration::from_millis(10)).await;

        let second = handle.synthesize("b".to_owned(), None, 1.0).await;
        assert!(
            second.is_ok(),
            "second call must wait for the slot and then succeed, got {second:?}"
        );
        assert!(first_call.await.unwrap().is_ok());
    }

    /// When no slot opens within `queue_timeout`, `synthesize` returns
    /// `AtCapacity` (→ HTTP 429) rather than waiting forever.
    #[tokio::test]
    async fn synthesize_returns_at_capacity_after_timeout() {
        let (tx, rx) = tokio::sync::mpsc::channel::<TtsCommand>(4);
        let handle = TtsHandle::from_sender_with_cap(tx, "test-tts", 1, 50);

        let h2 = handle.clone();
        let _first = tokio::spawn(async move { h2.synthesize("a".to_owned(), None, 1.0).await });
        tokio::time::sleep(Duration::from_millis(20)).await;

        let result = handle.synthesize("b".to_owned(), None, 1.0).await;
        assert!(
            matches!(result, Err(AdmitError::AtCapacity)),
            "must 429 after timeout, got {result:?}"
        );
        drop(rx);
    }
}

// ── D3-S1.A0: `active()` contract tests ─────────────────────────────────────
// Characterization of the busy signal that eviction reads (`ManagedEngine::active`).
// Behaviour-neutral: tests only. See the project's internal engineering log.
#[cfg(test)]
mod active_contract_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::model_manager::engine::ManagedEngine;

    /// A request that reached the engine keeps `active()` at 1 (its admission permit travels in
    /// the command) even after the caller is abandoned, and releases when the engine drops the command.
    #[tokio::test]
    async fn active_holds_for_a_tts_request_until_the_engine_is_done() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<TtsCommand>(8);
        let h = TtsHandle::from_sender(tx, "t-tts");
        assert_eq!(h.active(), 0, "idle");

        let caller = tokio::spawn({
            let h = h.clone();
            async move {
                h.synthesize("a".to_owned(), None, 1.0).await.ok();
            }
        });
        let cmd = rx.recv().await.unwrap();
        assert_eq!(h.active(), 1, "request delivered to the engine");

        caller.abort();
        let _ = caller.await;
        assert_eq!(
            h.active(),
            1,
            "abandoned caller: the engine still holds the permit"
        );

        drop(cmd);
        assert_eq!(h.active(), 0, "engine finished (command dropped)");
    }

    /// D3-S1.D3a: with the closing flag set, a submit that already holds its permit is refused
    /// (retryable `AdmitError::Closing`) and the permit is released; cleared again, it is accepted.
    #[tokio::test]
    async fn closing_refuses_a_submit_and_releases_its_permit() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<TtsCommand>(8);
        let h = TtsHandle::from_sender(tx, "t-tts");

        ManagedEngine::set_closing(&h, true);
        let refused = h.synthesize("a".to_owned(), None, 1.0).await;
        assert!(matches!(refused, Err(AdmitError::Closing)), "{refused:?}");
        assert_eq!(h.active(), 0, "the refused submit's permit is released");
        assert!(rx.try_recv().is_err(), "nothing reached the engine");

        ManagedEngine::set_closing(&h, false);
        let caller = tokio::spawn({
            let h = h.clone();
            async move { h.synthesize("a".to_owned(), None, 1.0).await.ok() }
        });
        let cmd = rx.recv().await.unwrap();
        assert_eq!(h.active(), 1, "accepted: the command reached the engine");
        drop(cmd);
        let _ = caller.await;
    }

    // ── T1 F1/F2: one admission per multi-piece request ───────────────────

    /// Wait (bounded) until every share of the request's permit is dropped.
    async fn settle_active(h: &TtsHandle) -> usize {
        for _ in 0..200 {
            if h.active() == 0 {
                return 0;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        h.active()
    }

    #[tokio::test]
    async fn a_failing_piece_ends_the_request_and_releases_its_one_permit() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<TtsCommand>(8);
        let h = TtsHandle::from_sender_with_cap(tx, "t-tts", 4, 500);
        let seen = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_engine = Arc::clone(&seen);
        tokio::spawn(async move {
            while let Some(TtsCommand::Synthesize {
                text,
                reply,
                permit,
                ..
            }) = rx.recv().await
            {
                let r = if text == "two" {
                    Err(anyhow::anyhow!("piece failed"))
                } else {
                    Ok(vec![0.5_f32; 3])
                };
                seen_engine.lock().unwrap().push(text);
                let _ = reply.send(r);
                drop(permit);
            }
        });
        let pieces = ["one", "two", "three"].map(str::to_owned).to_vec();
        let r = h.synthesize_pieces(pieces, None, 1.0).await;
        assert!(matches!(r, Err(AdmitError::Failed(_))), "{r:?}");
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["one", "two"],
            "piece 3 is never sent"
        );
        assert_eq!(
            settle_active(&h).await,
            0,
            "the request's permit is released"
        );
    }

    #[tokio::test]
    async fn pieces_are_joined_in_order_under_one_permit() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<TtsCommand>(8);
        let h = TtsHandle::from_sender_with_cap(tx, "t-tts", 4, 500);
        let h_engine = h.clone();
        tokio::spawn(async move {
            while let Some(TtsCommand::Synthesize {
                text,
                reply,
                permit,
                ..
            }) = rx.recv().await
            {
                // N2: drop the engine's share of the permit FIRST, then look: one
                // admission per request means the caller still holds its share, so
                // the slot stays taken (per-piece admission would read 0 here).
                drop(permit);
                assert_eq!(h_engine.active(), 1, "the request holds its slot");
                let _ = reply.send(Ok(mock_samples_for(&text)));
            }
        });
        let out = h
            .synthesize_pieces(vec!["ab".into(), "cd".into(), "e".into()], None, 1.0)
            .await
            .unwrap();
        assert_eq!(out, mock_samples_for("abcde"));
        assert_eq!(settle_active(&h).await, 0);
    }

    /// The reviewer's live failure, in miniature: a 3-piece request admitted
    /// first must not lose its slot to a later arrival between its pieces.
    /// Cap 1; the mock takes 1 ms per character. A (3 × 100 chars) starts at
    /// t=0, B (190 chars) arrives at t=20 ms, queue timeout 140 ms. Per-piece
    /// admission let B in after A's first piece and timed A out (A waited
    /// ~190 ms); one admission per request keeps A's slot until it is done, so
    /// B is the one that waits past the timeout.
    #[tokio::test]
    async fn the_first_arriving_long_request_is_not_the_one_rejected() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<TtsCommand>(8);
        let h = TtsHandle::from_sender_with_cap(tx, "t-tts", 1, 140);
        tokio::spawn(async move {
            while let Some(TtsCommand::Synthesize {
                text,
                reply,
                permit,
                ..
            }) = rx.recv().await
            {
                tokio::time::sleep(Duration::from_millis(text.len() as u64)).await;
                let _ = reply.send(Ok(vec![0.0_f32; 1]));
                drop(permit);
            }
        });
        let a = tokio::spawn({
            let h = h.clone();
            async move {
                let pieces = vec!["a".repeat(100), "a".repeat(100), "a".repeat(100)];
                h.synthesize_pieces(pieces, None, 1.0).await
            }
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        let b = h.synthesize("b".repeat(190), None, 1.0).await;
        let a = a.await.unwrap();
        assert!(a.is_ok(), "the first, long request completes: {a:?}");
        assert!(matches!(b, Err(AdmitError::AtCapacity)), "{b:?}");
        assert_eq!(settle_active(&h).await, 0);
    }

    /// A mock engine that pauses after piece 1: it drops its permit share,
    /// signals `at_gap`, waits for `go`, then replies. Every piece's text is
    /// recorded.
    fn gap_engine(
        mut rx: tokio::sync::mpsc::Receiver<TtsCommand>,
    ) -> (
        oneshot::Receiver<()>,
        oneshot::Sender<()>,
        Arc<std::sync::Mutex<Vec<String>>>,
    ) {
        let (at_gap_tx, at_gap_rx) = oneshot::channel::<()>();
        let (go_tx, go_rx) = oneshot::channel::<()>();
        let seen = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_engine = Arc::clone(&seen);
        tokio::spawn(async move {
            let mut at_gap = Some(at_gap_tx);
            let mut go = Some(go_rx);
            while let Some(TtsCommand::Synthesize {
                text,
                reply,
                permit,
                ..
            }) = rx.recv().await
            {
                seen_engine.lock().unwrap().push(text.clone());
                drop(permit);
                if let (Some(signal), Some(wait)) = (at_gap.take(), go.take()) {
                    let _ = signal.send(());
                    let _ = wait.await;
                }
                let _ = reply.send(Ok(mock_samples_for(&text)));
            }
        });
        (at_gap_rx, go_tx, seen)
    }

    /// No eviction gap between pieces (F2, discriminating since N2): with the
    /// engine's share of piece 1's permit already dropped, `active()` still
    /// reads 1 — so a non-forced `begin_evict` in that gap is refused. Such a
    /// refused eviction (closing raised, then cleared) does not cut the request.
    #[tokio::test]
    async fn the_request_stays_counted_between_pieces() {
        let (tx, rx) = tokio::sync::mpsc::channel::<TtsCommand>(8);
        let h = TtsHandle::from_sender_with_cap(tx, "t-tts", 4, 500);
        let (at_gap, go, seen) = gap_engine(rx);
        let caller = tokio::spawn({
            let h = h.clone();
            async move {
                h.synthesize_pieces(vec!["one".into(), "two".into()], None, 1.0)
                    .await
            }
        });
        at_gap.await.unwrap();
        assert_eq!(h.active(), 1, "counted between pieces");
        // What `begin_evict` does on a refused, non-forced eviction: raise
        // `closing`, read `active()` (> 0: refused), clear `closing`. The flag is
        // held raised across the piece boundary here, so the request would see it
        // if it (wrongly) checked `closing` between pieces.
        ManagedEngine::set_closing(&h, true);
        assert!(h.active() > 0);
        go.send(()).unwrap();
        let out = caller.await.unwrap();
        ManagedEngine::set_closing(&h, false);
        assert_eq!(
            out.unwrap(),
            mock_samples_for("onetwo"),
            "a refused eviction cuts nothing"
        );
        assert_eq!(*seen.lock().unwrap(), vec!["one", "two"]);
        assert_eq!(settle_active(&h).await, 0);
    }

    /// N1: once an eviction has committed, a split request stops before its
    /// next piece with `Closing`, and releases its slot.
    #[tokio::test]
    async fn a_committed_eviction_stops_the_request_between_pieces() {
        let (tx, rx) = tokio::sync::mpsc::channel::<TtsCommand>(8);
        let h = TtsHandle::from_sender_with_cap(tx, "t-tts", 4, 500);
        let (at_gap, go, seen) = gap_engine(rx);
        let caller = tokio::spawn({
            let h = h.clone();
            async move {
                h.synthesize_pieces(vec!["one".into(), "two".into(), "three".into()], None, 1.0)
                    .await
            }
        });
        at_gap.await.unwrap();
        // What `begin_evict` does once it proceeds (forced, or past the busy check).
        ManagedEngine::set_closing(&h, true);
        ManagedEngine::mark_eviction_committed(&h);
        go.send(()).unwrap();
        let out = caller.await.unwrap();
        assert!(matches!(out, Err(AdmitError::Closing)), "{out:?}");
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["one"],
            "no piece after the commit"
        );
        assert_eq!(settle_active(&h).await, 0);
    }

    #[test]
    fn kokoro_voice_names_keep_the_served_set() {
        assert_eq!(voice_from_str(None), "af_heart");
        assert_eq!(voice_from_str(Some("bm_fable")), "bm_fable");
        assert_eq!(voice_from_str(Some("am_michael")), "am_michael");
        // A voice in voices.bin but never served (e.g. Japanese) still falls back.
        assert_eq!(voice_from_str(Some("jf_alpha")), "af_heart");
        assert_eq!(voice_from_str(Some("nope")), "af_heart");
    }

    // ── r092-k1 measurement probes (need the Kokoro model and/or espeak-ng) ──

    /// The Kokoro model dir for the probes: `RV_KOKORO_DIR` (kokoro-v1.0*.onnx + voices.bin).
    fn kokoro_probe_files() -> (String, String) {
        let dir = std::path::PathBuf::from(std::env::var("RV_KOKORO_DIR").unwrap());
        let onnx = [
            "kokoro-v1.0.int8.onnx",
            "kokoro-v1.0.fp16.onnx",
            "kokoro-v1.0.onnx",
        ]
        .into_iter()
        .map(|n| dir.join(n))
        .find(|p| p.is_file())
        .unwrap();
        (
            onnx.to_string_lossy().into_owned(),
            dir.join("voices.bin").to_string_lossy().into_owned(),
        )
    }

    /// Render a WAV offline with our engine path (for the listening check), optionally
    /// with another espeak-ng voice than en-us (comparison only — the server always uses
    /// en-us). `RV_KOKORO_DIR=… RV_KOKORO_VOICE=bf_emma RV_KOKORO_ESPEAK=en-gb
    /// RV_KOKORO_TEXT=… RV_KOKORO_OUT=out.wav cargo test kokoro_render_wav -- --ignored`
    #[test]
    #[ignore = "needs the Kokoro model and espeak-ng; run with --ignored"]
    fn kokoro_render_wav() {
        let (onnx, voices_path) = kokoro_probe_files();
        let voices =
            crate::pipelines::kokoro::VoicePacks::decode(&std::fs::read(&voices_path).unwrap())
                .unwrap();
        let espeak_voice = std::env::var("RV_KOKORO_ESPEAK").unwrap_or_else(|_| "en-us".into());
        let espeak = move |_: &str, t: &str| crate::pipelines::kokoro::espeak_cli(&espeak_voice, t);
        let voice = std::env::var("RV_KOKORO_VOICE").unwrap_or_else(|_| "af_heart".into());
        let text = std::env::var("RV_KOKORO_TEXT").unwrap();
        let mut session = ort::session::Session::builder()
            .and_then(|mut b| b.commit_from_file(&onnx))
            .unwrap();
        let audio = kokoro_synthesize(&mut session, &voices, &voice, &text, 1.0, &espeak).unwrap();
        let mut wav = Vec::with_capacity(44 + audio.len() * 2);
        let data_len = u32::try_from(audio.len() * 2).unwrap();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&KOKORO_SAMPLE_RATE.to_le_bytes());
        wav.extend_from_slice(&(KOKORO_SAMPLE_RATE * 2).to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for s in audio {
            #[allow(clippy::cast_possible_truncation)]
            let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            wav.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(std::env::var("RV_KOKORO_OUT").unwrap(), wav).unwrap();
    }
}
