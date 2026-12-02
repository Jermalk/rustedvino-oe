// ============================================================
// src/streaming.rs — inference → SSE channel bridge
// ============================================================
// This module owns the data flow between the OV inference thread
// and the axum SSE handler. It is the core of the performance case:
//
//   Python today:
//     OV callback → call_soon_threadsafe(queue.put_nowait)
//     → asyncio wake-up → GIL grab → json.dumps → TCP write
//     ≈ 7 ms per token
//
//   Rust (this module):
//     OV callback → tx.blocking_send(token)     ← one channel write
//     → ReceiverStream wakes the axum handler    ← no GIL, no wake-up
//     → serde_json → TCP write
//     ≈ 0.5–1 ms per token (target)
//
// CRASH COURSE — tokio::sync::mpsc:
//   mpsc = "multi-producer, single-consumer".
//   Sender<T>: cloneable, can be moved across tasks/threads.
//   Receiver<T>: one owner only (not Clone).
//   channel(N): N = capacity before backpressure (send blocks).
//
//   Two flavours:
//     send().await      — async send; yields if channel full.
//     blocking_send()   — sync send for non-async contexts.
//                         Used by the OV callback (inside
//                         spawn_blocking, never inside async fn).
//
//   The OV callback fires on a C++ thread managed by the runtime.
//   blocking_send is the only safe choice there.
// ============================================================

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::mpsc;

use crate::ov_cb::FinishReason;

// ---- Channel types --------------------------------------------------

/// Capacity of the in-flight token buffer.
///
/// 256 tokens ≈ 1 KB of string data. Negligible RAM cost.
/// Large enough that the inference thread never blocks waiting
/// for the SSE handler to flush to the client.
pub const CHANNEL_CAPACITY: usize = 256;

/// Events flowing from the inference thread to the SSE handler.
///
/// The OV Streamer callback produces these; the axum chat handler
/// consumes them and converts to SSE frames.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// The exact prompt token count for this request, counted by the engine
    /// thread (which owns the tokenizer) right after the request is accepted.
    /// Sent once, before any `Token`. The non-streaming collector folds it into
    /// `usage.prompt_tokens`; the SSE path drops it (until `stream_options
    /// .include_usage`, Phase 3.7). Absent on the mock path (no tokenizer).
    PromptTokens(usize),
    /// A generated token (or sub-word piece) plus how many real tokens this
    /// delta represents. Plain decoding: always `1`. Speculative decoding
    /// (CB engine, draft attached): can be `>1` — one verification step can
    /// accept several draft tokens at once, landing in the same delta. Usage
    /// accounting must sum this field, not count `Token` events — counting
    /// events silently undercounts `usage.completion_tokens` under
    /// speculative decoding (found live 2026-07-19, see the project's internal engineering log).
    Token(String, usize),
    /// The engine's exact generated-token count for the whole request, sent at
    /// most once, after the last `Token` and before `Done`. Usage accounting
    /// must use it in place of the running `Token` sum when present. Sent by
    /// engines whose text chunks don't map to known token counts (the NPU
    /// `LLMPipeline` streamer can pack several tokens into one chunk), so each
    /// chunk can go out immediately and the count is corrected here instead.
    CompletionTokens(usize),
    /// The request's reasoning-token count (`usage.completion_tokens_details.reasoning_tokens`),
    /// sent at most once by the engine after the last `Token` and before `Done` (0.9.1
    /// V1-usage). Exact on the text CB engine (per-delta token counts); a tokenizer recount of
    /// the reasoning text on VLM / NPU, clamped to the generated total, so approximate there.
    /// Absent → 0.
    ReasoningTokens(usize),
    /// Normal end of generation. Carries why generation stopped so the
    /// `OpenAI` `finish_reason` field reflects EOS vs the token budget.
    Done(FinishReason),
    /// Inference failed. The SSE stream will include the error and close.
    // Constructed by the OV error path in Phase 1b; defined now so
    // stream_event_to_sse() handles it and tests can exercise it.
    #[allow(dead_code)]
    Error(String),
}

/// The sending half of the token channel.
///
/// Moved into the inference closure; the engines `try_send` into it (it derefs to the
/// `tokio` sender). Besides the channel it carries the request's "ended by the server" mark
/// ([`TokenReceiver::end_by_server`]), so an engine that finds the receiver gone can tell a
/// server-side stop cut from a client disconnect (r092-rp item 2).
#[derive(Debug, Clone)]
pub struct TokenSender {
    inner: mpsc::Sender<StreamEvent>,
    ended_by_server: Arc<AtomicBool>,
}

impl TokenSender {
    /// Whether the handler dropped the receiver because the reply was complete (a client
    /// `stop` string cut it before the engine's own end), not because the client went away.
    /// Meaningful once a send found the channel closed (or `is_closed()` is true).
    #[must_use]
    pub fn ended_by_server(&self) -> bool {
        self.ended_by_server.load(Ordering::SeqCst)
    }
}

impl std::ops::Deref for TokenSender {
    type Target = mpsc::Sender<StreamEvent>;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// The receiving half of the token channel (derefs to the `tokio` receiver).
#[derive(Debug)]
pub struct TokenReceiver {
    inner: mpsc::Receiver<StreamEvent>,
    ended_by_server: Arc<AtomicBool>,
}

impl TokenReceiver {
    /// Drop the receiver because the reply is complete — the server cut it at a client `stop`
    /// string before the engine's own end (r092-rcB P1). The mark is set BEFORE the drop closes
    /// the channel, so an engine that then sees the channel closed reads it as set: it records
    /// the request as finished and logs at DEBUG, not as a client disconnect.
    pub fn end_by_server(self) {
        self.ended_by_server.store(true, Ordering::SeqCst);
        drop(self);
    }
}

impl std::ops::Deref for TokenReceiver {
    type Target = mpsc::Receiver<StreamEvent>;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// `recv` needs `&mut` on the tokio receiver. Note (review n3): this also exposes its `close()`,
/// which closes the channel WITHOUT the server-ended mark — the engines would read it as a
/// client disconnect. A handler that ends a reply itself calls
/// [`end_by_server`](TokenReceiver::end_by_server), never `close()`.
impl std::ops::DerefMut for TokenReceiver {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

/// Creates a (sender, receiver) pair for one inference request.
///
/// Call once per request; do not share across requests.
#[must_use]
pub fn stream_channel() -> (TokenSender, TokenReceiver) {
    let (tx, rx) = mpsc::channel(CHANNEL_CAPACITY);
    let ended_by_server = Arc::new(AtomicBool::new(false));
    (
        TokenSender {
            inner: tx,
            ended_by_server: Arc::clone(&ended_by_server),
        },
        TokenReceiver {
            inner: rx,
            ended_by_server,
        },
    )
}

/// Whether the client of a request has gone (its receiver is dropped) before a blocking engine
/// (vision, NPU) starts generating for it; logged at INFO when so (r092-rcA O1). Those engines'
/// one generate call cannot be stopped during its prefill — the token callback that notices a
/// disconnect fires only on decoded text — so this check, right before the call, is the one
/// cancel point a queued request has.
pub fn client_gone_before_generate(token_tx: &TokenSender, model_id: &str, engine: &str) -> bool {
    let gone = token_tx.is_closed();
    if gone {
        tracing::info!(
            model_id,
            engine,
            "client disconnected before its generation started — skipped"
        );
    }
    gone
}

/// The events of one request as a `Stream` that ends right after the terminal `Done` — not when
/// the engine drops its sender. A stalled engine's thread never drops it (0.9.1 S1): the verdict's
/// `Error` + `Done` are the last events the request gets, and its response must end there.
pub fn until_done(rx: TokenReceiver) -> impl futures_util::Stream<Item = StreamEvent> {
    futures_util::stream::unfold((rx, false), |(mut rx, done)| async move {
        if done {
            return None;
        }
        let event = rx.recv().await?;
        let done = matches!(event, StreamEvent::Done(_));
        Some((event, (rx, done)))
    })
}

/// [`until_done`] mapped through `step`, which turns each event into frames and says whether the
/// response is complete. The stream ends after the terminal `Done`, or right after the event
/// `step` marks as the end (r092-rcB P1: a client stop cut the reply) — and then the receiver
/// is dropped at once, so the engine sees a closed channel and stops generating (the CB
/// closed-channel sweep; the vision / NPU token callback's stop on a failed send).
pub fn frames_until_end<S, T, F>(
    rx: TokenReceiver,
    state: S,
    step: F,
) -> impl futures_util::Stream<Item = Vec<T>>
where
    F: FnMut(&mut S, StreamEvent) -> (Vec<T>, bool),
{
    futures_util::stream::unfold(Some((rx, state, step)), |slot| async move {
        let (mut rx, mut state, mut step) = slot?;
        let event = rx.recv().await?;
        let done = matches!(event, StreamEvent::Done(_));
        let (frames, end) = step(&mut state, event);
        // On the end, `rx` and `state` drop here, before the frames reach the client. A step's
        // end before `Done` is a server-side stop cut: the receiver goes marked (r092-rp item 2).
        if end && !done {
            rx.end_by_server();
            return Some((frames, None));
        }
        let next = (!done).then_some((rx, state, step));
        Some((frames, next))
    })
}

// ============================================================
// Unit tests
// ============================================================

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    // CRASH COURSE — #[tokio::test]:
    //   Identical to #[test] but spins up a Tokio runtime for the
    //   test function. Required whenever the test uses .await.
    //   Without it: "async fn used as test without runtime" compile error.

    /// r092-rp item 2: `end_by_server` closes the channel with the mark set; a plain drop (a
    /// client disconnect) closes it unmarked.
    #[test]
    fn end_by_server_marks_the_closed_channel_and_a_drop_does_not() {
        let (tx, rx) = stream_channel();
        assert!(!tx.ended_by_server());
        rx.end_by_server();
        assert!(tx.is_closed() && tx.ended_by_server());
        assert!(
            tx.clone().ended_by_server(),
            "every sender clone sees the mark"
        );
        let (tx, rx) = stream_channel();
        drop(rx);
        assert!(tx.is_closed() && !tx.ended_by_server());
    }

    /// r092-rp item 2: `frames_until_end` marks the receiver when a step ends the response
    /// before `Done` (a stop cut); a response that ends at `Done`, or whose stream the client
    /// dropped, leaves it unmarked.
    #[tokio::test]
    async fn frames_until_end_marks_only_a_step_end_before_done() {
        use futures_util::StreamExt;
        for (cut_at, want) in [(Some(1), true), (None, false)] {
            let (tx, rx) = stream_channel();
            for t in ["a", "b", "c"] {
                tx.send(StreamEvent::Token(t.into(), 1)).await.unwrap();
            }
            tx.send(StreamEvent::Done(FinishReason::Stop))
                .await
                .unwrap();
            let mut seen = 0usize;
            let frames: Vec<Vec<usize>> = frames_until_end(rx, (), move |(), _| {
                seen += 1;
                (vec![seen], cut_at == Some(seen))
            })
            .collect()
            .await;
            assert_eq!(frames.len(), cut_at.unwrap_or(4));
            assert!(tx.is_closed());
            assert_eq!(tx.ended_by_server(), want, "cut_at {cut_at:?}");
        }
        // The client drops the response stream mid-way: unmarked.
        let (tx, rx) = stream_channel();
        tx.send(StreamEvent::Token("a".into(), 1)).await.unwrap();
        let mut s = Box::pin(frames_until_end(rx, (), |(), _| (vec![()], false)));
        assert!(s.next().await.is_some());
        drop(s);
        assert!(tx.is_closed() && !tx.ended_by_server());
    }

    /// Tokens sent on the sender arrive on the receiver in order.
    ///
    /// This verifies the core channel plumbing before wiring in OV.
    /// If this test fails, nothing else will work.
    #[tokio::test]
    async fn channel_delivers_tokens_in_order() {
        let (tx, mut rx) = stream_channel();

        tx.send(StreamEvent::Token("Hello".into(), 1))
            .await
            .unwrap();
        tx.send(StreamEvent::Token(" world".into(), 1))
            .await
            .unwrap();
        tx.send(StreamEvent::Done(FinishReason::Stop))
            .await
            .unwrap();

        // CRASH COURSE — `if let Some(x) = option`:
        //   Pattern-match on Option<T>. If it's Some, bind x and
        //   execute the block. The None branch is silently skipped.
        //   Equivalent to Python's `if (x := option) is not None`.
        let first = rx.recv().await.unwrap();
        assert!(
            matches!(first, StreamEvent::Token(t, _) if t == "Hello"),
            "first event must be Token(\"Hello\")"
        );

        let second = rx.recv().await.unwrap();
        assert!(
            matches!(second, StreamEvent::Token(t, _) if t == " world"),
            "second event must be Token(\" world\")"
        );

        let third = rx.recv().await.unwrap();
        assert!(
            matches!(third, StreamEvent::Done(FinishReason::Stop)),
            "third event must be Done(Stop)"
        );
    }

    /// When the sender is dropped, the receiver returns None (channel closed).
    ///
    /// This is the normal shutdown path: the OV thread finishes and drops tx.
    /// The SSE handler's `ReceiverStream` terminates naturally — no explicit
    /// "close" signal needed. The channel closing IS the signal.
    #[tokio::test]
    async fn channel_closes_when_sender_dropped() {
        let (tx, mut rx) = stream_channel();

        tx.send(StreamEvent::Token("last".into(), 1)).await.unwrap();
        drop(tx); // sender gone — channel will drain then close

        let event = rx.recv().await.unwrap();
        assert!(matches!(event, StreamEvent::Token(t, _) if t == "last"));

        // After the sender drops, recv() returns None
        let after_close = rx.recv().await;
        assert!(
            after_close.is_none(),
            "recv() must return None after sender is dropped"
        );
    }

    /// `blocking_send` works from a `std::thread` (simulates the OV callback).
    ///
    /// The OV Streamer callback fires on a thread managed by the C++
    /// runtime — not a tokio task. `blocking_send` is the correct API there.
    /// This test proves it works before we wire in real OV.
    #[tokio::test]
    async fn blocking_send_from_std_thread_delivers_token() {
        let (tx, mut rx) = stream_channel();

        // Spawn a plain OS thread — no tokio runtime, no async
        let handle = std::thread::spawn(move || {
            // This is what the OV Streamer callback looks like
            tx.blocking_send(StreamEvent::Token("from_thread".into(), 1))
                .unwrap();
        });

        handle.join().unwrap();

        let event = rx.recv().await.unwrap();
        assert!(
            matches!(event, StreamEvent::Token(t, _) if t == "from_thread"),
            "token sent via blocking_send must arrive on the async receiver"
        );
    }

    /// r092-rcA O1: the vision/NPU pre-generate check sees a dropped receiver, and only that.
    #[test]
    fn client_gone_before_generate_sees_only_a_dropped_receiver() {
        let (tx, rx) = stream_channel();
        assert!(!client_gone_before_generate(&tx, "m", "vision"));
        drop(rx);
        assert!(client_gone_before_generate(&tx, "m", "vision"));
    }
}
