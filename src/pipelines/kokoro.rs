// ============================================================
// src/pipelines/kokoro.rs — Kokoro-82M front end: espeak-ng phonemes, vocab, voice packs
// ============================================================
// Kokoro-82M is fed espeak-ng IPA (with stress marks and punctuation) — the front end
// of the reference Python package `kokoro_onnx` that stormVINO ran: `phonemizer` on the
// espeak-ng library, `en-us` for every voice, characters outside the model's vocab
// dropped, at most 510 phonemes per run, split at `. , ! ? ;`. (Which G2P produced
// the model's training phonemes is not established here; this reproduces the
// reference package, which measured clean.)
//
// Here espeak-ng runs as an **external program** (the same runner as Piper,
// `crate::pipelines::piper::run_espeak` — GPL-3.0, never linked). The command-line
// espeak-ng drops punctuation and breaks lines at clauses, so this module does what
// `phonemizer` does around the library: split the text at phonemizer's punctuation
// runs, phonemize each chunk, put the marks back verbatim. A load-time self-check
// (as for Piper) proves the installed espeak-ng reproduces `kokoro_onnx`'s phonemes
// for a reference sentence; a mismatch or a missing espeak-ng refuses the load.
//
// Known, accepted difference from the library: a clause that is a single function
// word ("What?", "When.") gets primary stress from the CLI, secondary from the library.
// ============================================================

use std::collections::{BTreeMap, HashMap};
use std::sync::LazyLock;

use crate::pipelines::piper::EspeakFn;

/// espeak-ng voice for every Kokoro voice, `b*` included — as `kokoro_onnx` did for stormVINO.
pub const ESPEAK_VOICE: &str = "en-us";

/// Most phonemes one model run takes (`kokoro_onnx` `MAX_PHONEME_LENGTH`); one more is
/// the voice pack's row count, so a run carries at most `MAX_PHONEMES - 1`.
pub const MAX_PHONEMES: usize = 510;

/// The default voice, and the one an unknown voice name falls back to; a `voices.bin`
/// without it is refused at load.
pub const FALLBACK_VOICE: &str = "af_heart";

/// Width of one voice-pack style row.
pub const STYLE_DIM: usize = 256;

/// phonemizer's default punctuation marks (`punctuation.py` `_DEFAULT_MARKS`).
const MARKS: &str = ";:,.!?¡¿—…\"«»“”(){}[]";

/// Kokoro-82M's phoneme vocabulary, `(symbol, token id)` — the model's `config.json` vocab
/// as shipped in `kokoro_onnx` 0.5.0.
#[rustfmt::skip]
const VOCAB: [(char, i64); 114] = [
    (';', 1), (':', 2), (',', 3), ('.', 4), ('!', 5), ('?', 6),
    ('—', 9), ('…', 10), ('"', 11), ('(', 12), (')', 13), ('“', 14),
    ('”', 15), (' ', 16), ('\u{0303}', 17), ('ʣ', 18), ('ʥ', 19), ('ʦ', 20),
    ('ʨ', 21), ('ᵝ', 22), ('\u{AB67}', 23), ('A', 24), ('I', 25), ('O', 31),
    ('Q', 33), ('S', 35), ('T', 36), ('W', 39), ('Y', 41), ('ᵊ', 42),
    ('a', 43), ('b', 44), ('c', 45), ('d', 46), ('e', 47), ('f', 48),
    ('h', 50), ('i', 51), ('j', 52), ('k', 53), ('l', 54), ('m', 55),
    ('n', 56), ('o', 57), ('p', 58), ('q', 59), ('r', 60), ('s', 61),
    ('t', 62), ('u', 63), ('v', 64), ('w', 65), ('x', 66), ('y', 67),
    ('z', 68), ('ɑ', 69), ('ɐ', 70), ('ɒ', 71), ('æ', 72), ('β', 75),
    ('ɔ', 76), ('ɕ', 77), ('ç', 78), ('ɖ', 80), ('ð', 81), ('ʤ', 82),
    ('ə', 83), ('ɚ', 85), ('ɛ', 86), ('ɜ', 87), ('ɟ', 90), ('ɡ', 92),
    ('ɥ', 99), ('ɨ', 101), ('ɪ', 102), ('ʝ', 103), ('ɯ', 110), ('ɰ', 111),
    ('ŋ', 112), ('ɳ', 113), ('ɲ', 114), ('ɴ', 115), ('ø', 116), ('ɸ', 118),
    ('θ', 119), ('œ', 120), ('ɹ', 123), ('ɾ', 125), ('ɻ', 126), ('ʁ', 128),
    ('ɽ', 129), ('ʂ', 130), ('ʃ', 131), ('ʈ', 132), ('ʧ', 133), ('ʊ', 135),
    ('ʋ', 136), ('ʌ', 138), ('ɣ', 139), ('ɤ', 140), ('χ', 142), ('ʎ', 143),
    ('ʒ', 147), ('ʔ', 148), ('ˈ', 156), ('ˌ', 157), ('ː', 158), ('ʰ', 162),
    ('ʲ', 164), ('↓', 169), ('→', 171), ('↗', 172), ('↘', 173), ('ᵻ', 177),
];

static VOCAB_MAP: LazyLock<HashMap<char, i64>> = LazyLock::new(|| VOCAB.into_iter().collect());

/// The espeak-ng runner for Kokoro: Piper's runner, with Kokoro named in the
/// "espeak-ng missing" error.
///
/// # Errors
/// espeak-ng missing from PATH, exiting non-zero, or not answering in time.
pub fn espeak_cli(voice: &str, text: &str) -> anyhow::Result<String> {
    crate::pipelines::piper::run_espeak(voice, text, "Kokoro voices")
}

// ── Phonemization ────────────────────────────────────────────────────────────

/// One phonemized input: the vocab-only phoneme string and what was dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phonemes {
    /// Phonemes, every character in the model's vocab, trimmed.
    pub text: String,
    /// Symbols espeak-ng (or the text's marks) produced that the vocab lacks, with counts.
    pub dropped: BTreeMap<char, usize>,
}

/// A piece of the input: words to phonemize, or a punctuation run kept verbatim.
#[derive(Debug, PartialEq, Eq)]
enum Piece {
    Words(String),
    Marks(String),
}

/// Split `text` like phonemizer's `Punctuation.preserve`: a mark run is a maximal run of
/// marks and whitespace that holds at least one mark (`(\s*[marks]+\s*)+`), kept with
/// its spaces; everything between runs is words. Exception: a `.` or `,` between two
/// ASCII digits stays in the words (numbers are read whole).
fn split_marks(text: &str) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let mut words = String::new();
    let mut run = String::new();
    let mut run_has_mark = false;
    let flush_run = |pieces: &mut Vec<Piece>, words: &mut String, run: &mut String, has: bool| {
        if has {
            if !words.is_empty() {
                pieces.push(Piece::Words(std::mem::take(words)));
            }
            pieces.push(Piece::Marks(std::mem::take(run)));
        } else {
            words.push_str(run);
            run.clear();
        }
    };
    let chars: Vec<char> = text.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        // A `.` or `,` between two digits belongs to the number ("3.5", "1,000"), so
        // espeak-ng reads it as one — a deliberate deviation from phonemizer/kokoro_onnx,
        // which split there and read "3.5" as "three . five".
        let in_number = matches!(ch, '.' | ',')
            && i > 0
            && chars[i - 1].is_ascii_digit()
            && chars.get(i + 1).is_some_and(char::is_ascii_digit);
        let is_mark = !in_number && MARKS.contains(ch);
        if is_mark || ch.is_whitespace() {
            run.push(ch);
            run_has_mark |= is_mark;
        } else {
            if !run.is_empty() {
                flush_run(&mut pieces, &mut words, &mut run, run_has_mark);
                run_has_mark = false;
            }
            words.push(ch);
        }
    }
    if !run.is_empty() {
        flush_run(&mut pieces, &mut words, &mut run, run_has_mark);
    }
    if !words.is_empty() {
        pieces.push(Piece::Words(words));
    }
    pieces
}

/// Text → Kokoro phonemes, as `kokoro_onnx` 0.5.0 `Tokenizer.phonemize(text, "en-us")`:
/// whitespace collapsed; each words-chunk phonemized by espeak-ng (lines joined, `(lang)`
/// flags removed); punctuation runs kept verbatim between chunks; symbols outside the
/// vocab dropped (counted, logged at DEBUG); trimmed. Deliberate deviations: whitespace
/// (newlines included) is collapsed first, `(lang)` flags are dropped, and a `.`/`,`
/// between digits is not a split point, so "3.5" and "1,000" are read as numbers.
///
/// # Errors
/// espeak-ng errors.
pub fn phonemize(text: &str, espeak: &EspeakFn) -> anyhow::Result<Phonemes> {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut raw = String::with_capacity(text.len() * 2);
    for piece in split_marks(&text) {
        match piece {
            Piece::Marks(m) => raw.push_str(&m),
            Piece::Words(w) => {
                let w = w.trim();
                if !w.is_empty() {
                    let ipa = espeak(ESPEAK_VOICE, w)?;
                    raw.push_str(&crate::pipelines::piper::clean_ipa(ESPEAK_VOICE, &ipa));
                }
            }
        }
    }
    let mut dropped = BTreeMap::new();
    let kept: String = raw
        .chars()
        .filter(|c| {
            let known = VOCAB_MAP.contains_key(c);
            if !known {
                *dropped.entry(*c).or_insert(0) += 1;
            }
            known
        })
        .collect();
    if !dropped.is_empty() {
        tracing::debug!(
            dropped = ?dropped,
            count = dropped.values().sum::<usize>(),
            "Kokoro: phoneme symbols not in the model vocab were dropped"
        );
    }
    Ok(Phonemes {
        text: kept.trim().to_owned(),
        dropped,
    })
}

/// Split a phoneme string into runs of at most `limit` phonemes, as `kokoro_onnx`
/// `_split_phonemes`: parts at `. , ! ? ;` (marks attached without a space, words joined
/// by one space), a new batch once `len + part + 1` would exceed `limit`. Unlike
/// `kokoro_onnx`, a single part longer than `limit` is split at spaces (then hard)
/// instead of being truncated, and no empty batch is produced.
#[must_use]
pub fn split_batches(phonemes: &str, limit: usize) -> Vec<String> {
    let limit = limit.max(1);
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in phonemes.chars() {
        if matches!(ch, '.' | ',' | '!' | '?' | ';') {
            parts.push(std::mem::take(&mut cur));
            parts.push(ch.to_string());
        } else {
            cur.push(ch);
        }
    }
    parts.push(cur);

    let mut batches = Vec::new();
    let mut batch = String::new();
    let len = |s: &str| s.chars().count();
    for part in parts {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if len(&batch) + len(part) + 1 > limit {
            if !batch.trim().is_empty() {
                batches.push(batch.trim().to_owned());
            }
            batch.clear();
            if len(part) > limit {
                let mut pieces = split_long(part, limit);
                // The last piece starts the next batch.
                if let Some(last) = pieces.pop() {
                    batches.extend(pieces);
                    batch = last;
                }
                continue;
            }
            batch.push_str(part);
        } else if part.len() == 1 && ".,!?;".contains(part) {
            batch.push_str(part);
        } else {
            if !batch.is_empty() {
                batch.push(' ');
            }
            batch.push_str(part);
        }
    }
    if !batch.trim().is_empty() {
        batches.push(batch.trim().to_owned());
    }
    batches
}

/// Split one over-long part at spaces into pieces of at most `limit` characters; a word
/// longer than `limit` is cut hard.
fn split_long(part: &str, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for word in part.split(' ').filter(|w| !w.is_empty()) {
        let wl = word.chars().count();
        let cl = cur.chars().count();
        if cl > 0 && cl + 1 + wl > limit {
            out.push(std::mem::take(&mut cur));
        }
        if wl > limit {
            let chars: Vec<char> = word.chars().collect();
            for c in chars.chunks(limit) {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                cur = c.iter().collect();
            }
            continue;
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(word);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Phonemes (all in the vocab) → token ids, unpadded. A symbol outside the vocab is
/// skipped (cannot happen after [`phonemize`]).
#[must_use]
pub fn token_ids(phonemes: &str) -> Vec<i64> {
    phonemes
        .chars()
        .filter_map(|c| VOCAB_MAP.get(&c).copied())
        .collect()
}

// ── Voice packs (`voices.bin`) ───────────────────────────────────────────────

/// Bytes of a voices file's start that [`is_numpy_voices`] needs.
pub const VOICES_MAGIC_LEN: usize = 6;

/// The fix the numpy-voices refusal ends with. A completeness gap ending with it names its own
/// fix, so the load error leaves out the generic "re-run the conversion/export" advice
/// (`crate::model_manager::files_incomplete_message`). "In its place" reads right whether the
/// numpy file is named `voices-v1.0.bin` or `voices.bin`.
pub const NUMPY_VOICES_FIX: &str = "put that voices.bin in the model folder in its place";

/// Whether a voices file's first bytes are a numpy file: a zip (`PK\x03\x04`, the `.npz` of the
/// Python kokoro-onnx package, shipped as `voices-v1.0.bin`) or a bare `.npy` (`\x93NUMPY`).
/// [`VoicePacks::decode`] cannot read either. A real bincode pack cannot start this way: its
/// first bytes are the voice count and the first voice name's length, and these magics would
/// mean 80 voices whose first name starts with the control bytes `03 04`, or 147 voices whose
/// first name starts with `UMPY`. A shorter `header` (an empty or truncated file) is not numpy.
#[must_use]
pub fn is_numpy_voices(header: &[u8]) -> bool {
    header.starts_with(b"PK\x03\x04") || header.starts_with(b"\x93NUMPY")
}

/// Kokoro voice packs: per voice name, one [`STYLE_DIM`]-wide style row per input length.
#[derive(Debug, Default)]
pub struct VoicePacks {
    packs: HashMap<String, Vec<Vec<f32>>>,
}

impl VoicePacks {
    /// The style row for a run of `n_tokens` (unpadded) tokens, as `kokoro_onnx`
    /// (`voice[len(tokens)]`).
    ///
    /// # Errors
    /// Unknown voice, or `n_tokens` beyond the pack.
    pub fn style(&self, voice: &str, n_tokens: usize) -> anyhow::Result<&[f32]> {
        let pack = self
            .packs
            .get(voice)
            .ok_or_else(|| anyhow::anyhow!("Kokoro voice '{voice}' is not in voices.bin"))?;
        pack.get(n_tokens).map(Vec::as_slice).ok_or_else(|| {
            anyhow::anyhow!(
                "Kokoro: {n_tokens} phonemes exceed voice '{voice}' pack ({} rows)",
                pack.len()
            )
        })
    }

    /// Rows in a voice's pack (the longest run it takes is one less).
    #[must_use]
    pub fn rows(&self, voice: &str) -> Option<usize> {
        self.packs.get(voice).map(Vec::len)
    }

    /// Refuse a pack file without `voice` (the load checks the fallback voice
    /// [`FALLBACK_VOICE`], which every unknown voice name maps to).
    ///
    /// # Errors
    /// `voice` is not in the file.
    pub fn require_voice(&self, voice: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.packs.contains_key(voice),
            "Kokoro voices.bin has no '{voice}' voice (the default and fallback voice) — \
             re-download the model's voices.bin"
        );
        Ok(())
    }

    /// Decode a `voices.bin` (the format of the Rust Kokoro release, mzdk100/kokoro: bincode 2
    /// `standard()` `HashMap<String, Vec<Vec<Vec<f32>>>>` — varint lengths, little-endian
    /// `f32`); keeps the first inner vector of each row (each holds exactly one).
    ///
    /// # Errors
    /// Truncated or malformed data, or a style row not [`STYLE_DIM`] wide.
    pub fn decode(bytes: &[u8]) -> anyhow::Result<Self> {
        let mut r = Reader { bytes, pos: 0 };
        let n_voices = r.len()?;
        let mut packs = HashMap::with_capacity(n_voices.min(1024));
        for _ in 0..n_voices {
            let name_len = r.len()?;
            let name = std::str::from_utf8(r.take(name_len)?)
                .map_err(|e| anyhow::anyhow!("voices.bin: voice name not UTF-8: {e}"))?
                .to_owned();
            let n_rows = r.len()?;
            let mut rows = Vec::with_capacity(n_rows.min(4096));
            for _ in 0..n_rows {
                let n_inner = r.len()?;
                let mut first: Option<Vec<f32>> = None;
                for _ in 0..n_inner {
                    let n = r.len()?;
                    let raw = r.take(n.checked_mul(4).ok_or_else(|| {
                        anyhow::anyhow!("voices.bin: row length {n} overflows")
                    })?)?;
                    if first.is_none() {
                        first = Some(
                            raw.as_chunks::<4>()
                                .0
                                .iter()
                                .map(|b| f32::from_le_bytes(*b))
                                .collect(),
                        );
                    }
                }
                let row = first.ok_or_else(|| {
                    anyhow::anyhow!("voices.bin: voice '{name}' has an empty style row")
                })?;
                anyhow::ensure!(
                    row.len() == STYLE_DIM,
                    "voices.bin: voice '{name}' style row is {} wide, expected {STYLE_DIM}",
                    row.len()
                );
                rows.push(row);
            }
            packs.insert(name, rows);
        }
        anyhow::ensure!(
            r.pos == bytes.len(),
            "voices.bin: {} trailing bytes — not a bincode Kokoro voices.bin",
            bytes.len() - r.pos
        );
        Ok(Self { packs })
    }
}

/// A bounds-checked cursor over `voices.bin`.
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| anyhow::anyhow!("voices.bin: truncated at byte {}", self.pos))?;
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    /// A bincode-2 varint `u64` length: `0..=250` one byte; `251`/`252`/`253` + u16/u32/u64 LE.
    fn len(&mut self) -> anyhow::Result<usize> {
        let first = self.take(1)?[0];
        let v = match first {
            0..=250 => u64::from(first),
            251 => {
                let b = self.take(2)?;
                u64::from(u16::from_le_bytes([b[0], b[1]]))
            }
            252 => {
                let b = self.take(4)?;
                u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            253 => {
                let b = self.take(8)?;
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            }
            other => anyhow::bail!("voices.bin: bad length marker {other} at byte {}", self.pos),
        };
        let v =
            usize::try_from(v).map_err(|_| anyhow::anyhow!("voices.bin: length {v} too big"))?;
        // Every element takes at least one byte, so a length beyond the rest is corrupt.
        anyhow::ensure!(
            v <= self.bytes.len() - self.pos,
            "voices.bin: length {v} at byte {} exceeds the file",
            self.pos
        );
        Ok(v)
    }
}

// ── Self-check ───────────────────────────────────────────────────────────────

/// Reference sentence and its phonemes from `kokoro_onnx` 0.5.0
/// (`Tokenizer().phonemize(sentence, "en-us")`, phonemizer 3.3.2 on espeak-ng 1.52.0),
/// captured 2026-11-30 (kept in the project's internal test log); the espeak-ng 1.52.0 CLI
/// through [`phonemize`] gives the identical string. Holds the "wh-" words the old front
/// end garbled (`which`, `white`).
const SELF_CHECK: (&str, &str) = (
    "Which way is the station? Turn left, then walk to the white house.",
    "wˌɪtʃ wˈeɪ ɪz ðə stˈeɪʃən? tˈɜːn lˈɛft, ðˈɛn wˈɔːk tə ðə wˈaɪt hˈaʊs.",
);

/// Prove the installed espeak-ng + this module reproduce `kokoro_onnx`'s phonemes for the
/// reference sentence.
///
/// # Errors
/// espeak-ng missing/failing (the runner's error names espeak-ng and how to install it),
/// or a phonemization mismatch (names both strings).
pub fn self_check(espeak: &EspeakFn) -> anyhow::Result<()> {
    let (sentence, want) = SELF_CHECK;
    let got = phonemize(sentence, espeak)?.text;
    anyhow::ensure!(
        got == want,
        "espeak-ng self-check failed for Kokoro: this espeak-ng build phonemizes the reference \
         sentence differently from the tested one (espeak-ng 1.52; check yours with \
         `espeak-ng --version`), so speech could be mispronounced. Reference sentence: \
         \"{sentence}\"\n  expected: {want}\n  got:      {got}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// A canned espeak-ng: the CLI's real output (one clause per line, leading space,
    /// no punctuation) for the chunks the tests use.
    fn canned(voice: &str, text: &str) -> anyhow::Result<String> {
        assert_eq!(
            voice, "en-us",
            "Kokoro must phonemize every voice with en-us"
        );
        Ok(match text {
            "Which way is the station" => " wˌɪtʃ wˈeɪ ɪz ðə stˈeɪʃən\n",
            "Turn left" => " tˈɜːn lˈɛft\n",
            "then walk to the white house" => " ðˈɛn wˈɔːk tə ðə wˈaɪt hˈaʊs\n",
            "She said" => " ʃiː sˈɛd\n",
            "Don't worry" => " dˈoʊnt wˈʌɹi\n",
            "it's fine" => " ɪts fˈaɪn\n",
            "really" => " ɹˈiəli\n",
            "Paris" => " (fr)paʁi(en)\n",
            "odd" => " ˈɑːd ʍ2|\n",
            // Real CLI output for the number chunks (espeak-ng 1.52.0).
            "Version 3.5" => " vˈɜːʒən θɹˈiː pɔɪnt fˈaɪv\n",
            "then 4" => " ðˈɛn fˈɔːɹ\n",
            "In 1,000 days" => " ɪn wˈʌn θˈaʊzənd dˈeɪz\n",
            other => anyhow::bail!("unexpected chunk {other:?}"),
        }
        .to_owned())
    }

    fn missing(_: &str, _: &str) -> anyhow::Result<String> {
        anyhow::bail!(
            "running espeak-ng: No such file or directory — Kokoro voices need espeak-ng \
             installed and on PATH"
        )
    }

    #[test]
    fn vocab_is_the_models_table() {
        assert_eq!(VOCAB_MAP.len(), 114, "no duplicate symbols");
        assert_eq!(VOCAB_MAP[&' '], 16);
        assert_eq!(VOCAB_MAP[&'ˈ'], 156);
        assert_eq!(VOCAB_MAP[&'ᵻ'], 177);
        assert!(
            !VOCAB_MAP.contains_key(&'ʍ'),
            "Kokoro has no ʍ; espeak en-us emits w"
        );
    }

    #[test]
    fn marks_are_split_like_phonemizer() {
        assert_eq!(
            split_marks("She said: \"Don't worry — it's fine…\" (really?)"),
            vec![
                Piece::Words("She said".into()),
                Piece::Marks(": \"".into()),
                Piece::Words("Don't worry".into()),
                Piece::Marks(" — ".into()),
                Piece::Words("it's fine".into()),
                Piece::Marks("…\" (".into()),
                Piece::Words("really".into()),
                Piece::Marks("?)".into()),
            ]
        );
        assert_eq!(split_marks("a b"), vec![Piece::Words("a b".into())]);
        assert_eq!(split_marks("?!"), vec![Piece::Marks("?!".into())]);
    }

    /// A `.`/`,` between digits is part of the number, not a split point; the same marks
    /// elsewhere still split.
    #[test]
    fn numbers_are_not_split_at_their_point_or_comma() {
        assert_eq!(
            split_marks("Version 3.5, then 4."),
            vec![
                Piece::Words("Version 3.5".into()),
                Piece::Marks(", ".into()),
                Piece::Words("then 4".into()),
                Piece::Marks(".".into()),
            ]
        );
        assert_eq!(
            split_marks("In 1,000 days."),
            vec![
                Piece::Words("In 1,000 days".into()),
                Piece::Marks(".".into()),
            ]
        );
        // Not between two digits: still marks.
        assert_eq!(
            split_marks("4. 5"),
            vec![
                Piece::Words("4".into()),
                Piece::Marks(". ".into()),
                Piece::Words("5".into()),
            ]
        );
        assert_eq!(
            split_marks("a.5,b"),
            vec![
                Piece::Words("a".into()),
                Piece::Marks(".".into()),
                Piece::Words("5".into()),
                Piece::Marks(",".into()),
                Piece::Words("b".into()),
            ]
        );
        assert_eq!(split_marks("1,000"), vec![Piece::Words("1,000".into())]);
        assert_eq!(
            phonemize("Version 3.5, then 4.", &canned).unwrap().text,
            "vˈɜːʒən θɹˈiː pɔɪnt fˈaɪv, ðˈɛn fˈɔːɹ."
        );
        assert_eq!(
            phonemize("In 1,000 days.", &canned).unwrap().text,
            "ɪn wˈʌn θˈaʊzənd dˈeɪz."
        );
    }

    /// Marks restored verbatim between chunks (the `kokoro_onnx` output for this input).
    #[test]
    fn phonemize_restores_punctuation() {
        let p = phonemize("She said: \"Don't worry — it's fine…\" (really?)", &canned).unwrap();
        assert_eq!(p.text, "ʃiː sˈɛd: \"dˈoʊnt wˈʌɹi — ɪts fˈaɪn…\" (ɹˈiəli?)");
        assert!(p.dropped.is_empty());
    }

    /// Language-switch flags are removed; symbols outside the vocab are dropped and counted.
    #[test]
    fn phonemize_drops_flags_and_unknown_symbols() {
        let p = phonemize("Paris", &canned).unwrap();
        assert_eq!(p.text, "paʁi");
        let p = phonemize("  odd  ", &canned).unwrap();
        assert_eq!(p.text, "ˈɑːd");
        assert_eq!(p.dropped, BTreeMap::from([('2', 1), ('|', 1), ('ʍ', 1)]));
    }

    #[test]
    fn batches_split_at_punctuation_within_limit() {
        // Short input: one batch, spacing as kokoro_onnx rebuilds it.
        assert_eq!(split_batches("a b, c d. e!", 509), vec!["a b, c d. e!"]);
        // Limit 8: the "." would make "aaa, bbb." 9 > 8, so it opens the next batch — the
        // kokoro_onnx rule (`len + part + 1 >= 510` with limit 509), kept as is.
        assert_eq!(split_batches("aaa, bbb. ccc", 8), vec!["aaa, bbb", ". ccc"]);
        // Every batch fits the limit (the voice pack must have a row for it).
        let long = "wˈɪtʃ wˈeɪ, ".repeat(100);
        let b = split_batches(&long, 509);
        assert!(b.len() > 1);
        assert!(b.iter().all(|s| s.chars().count() <= 509), "{b:?}");
        assert_eq!(b.concat().matches('ʃ').count(), 100);
    }

    #[test]
    fn over_long_part_is_split_not_truncated() {
        let part = "ab ".repeat(10); // 10 words, no punctuation
        let b = split_batches(&part, 7);
        assert!(b.iter().all(|s| s.chars().count() <= 7), "{b:?}");
        assert_eq!(b.join(" ").split(' ').count(), 10);
        let b = split_batches(&"x".repeat(20), 7);
        assert_eq!(b.concat().len(), 20);
        assert!(b.iter().all(|s| s.chars().count() <= 7));
        assert!(split_batches("", 7).is_empty());
        assert!(split_batches(" . , ", 7).iter().all(|s| !s.is_empty()));
    }

    #[test]
    fn token_ids_map_the_vocab() {
        assert_eq!(token_ids("wˈɪ"), vec![65, 156, 102]);
    }

    #[test]
    fn self_check_passes_mismatches_and_reports_missing_espeak() {
        self_check(&canned).unwrap();
        let wrong = |v: &str, t: &str| {
            canned(v, t).map(|s| s.replace("wˈaɪt", "ʍˈaɪt").replace("wˌɪtʃ", "ʍˌɪtʃ"))
        };
        let e = self_check(&wrong).unwrap_err().to_string();
        assert!(e.contains("self-check failed for Kokoro"), "{e}");
        assert!(e.contains("expected:") && e.contains("got:"), "{e}");
        assert!(
            e.contains("espeak-ng --version") && e.contains("1.52"),
            "{e}"
        );
        let e = self_check(&missing).unwrap_err().to_string();
        assert!(e.contains("espeak-ng") && e.contains("installed"), "{e}");
    }

    /// A minimal `voices.bin`: one voice, `rows` rows of `width` floats.
    fn voices_bin(rows: usize, width: usize) -> Vec<u8> {
        let mut b = vec![1_u8, 3];
        b.extend_from_slice(b"v_x");
        b.push(u8::try_from(rows).unwrap());
        for r in 0..rows {
            b.push(1);
            b.push(251);
            b.extend_from_slice(&u16::try_from(width).unwrap().to_le_bytes());
            for i in 0..width {
                #[allow(clippy::cast_precision_loss)]
                b.extend_from_slice(&((r * 1000 + i) as f32).to_le_bytes());
            }
        }
        b
    }

    #[test]
    fn voices_without_the_fallback_voice_are_refused() {
        let v = VoicePacks::decode(&voices_bin(2, STYLE_DIM)).unwrap();
        let e = v.require_voice(FALLBACK_VOICE).unwrap_err().to_string();
        assert!(e.contains("af_heart") && e.contains("voices.bin"), "{e}");
        v.require_voice("v_x").unwrap();
    }

    #[test]
    fn voices_decode_and_style_lookup() {
        let v = VoicePacks::decode(&voices_bin(2, STYLE_DIM)).unwrap();
        assert_eq!(v.rows("v_x"), Some(2));
        let s = v.style("v_x", 1).unwrap();
        assert_eq!(s.len(), STYLE_DIM);
        assert!((s[3] - 1003.0).abs() < f32::EPSILON);
        assert!(
            v.style("v_x", 2).is_err(),
            "beyond the pack is an error, not a panic"
        );
        assert!(v.style("nope", 0).is_err());
    }

    #[test]
    fn voices_decode_rejects_bad_files() {
        let good = voices_bin(2, STYLE_DIM);
        assert!(
            VoicePacks::decode(&good[..good.len() - 1]).is_err(),
            "truncated"
        );
        let mut extra = good.clone();
        extra.push(0);
        assert!(VoicePacks::decode(&extra).is_err(), "trailing bytes");
        assert!(
            VoicePacks::decode(&voices_bin(1, 8)).is_err(),
            "wrong width"
        );
        assert!(VoicePacks::decode(&[0xff]).is_err(), "bad marker");
        assert!(VoicePacks::decode(&[]).is_err(), "empty");
    }

    #[test]
    fn numpy_voices_magic() {
        assert!(is_numpy_voices(b"PK\x03\x04\x14\x00"));
        assert!(is_numpy_voices(b"\x93NUMPY\x01\x00"));
        assert!(!is_numpy_voices(b""), "empty file");
        assert!(!is_numpy_voices(b"PK\x03"), "shorter than the magic");
        assert!(!is_numpy_voices(&voices_bin(2, STYLE_DIM)));
    }

    /// A valid bincode pack passes the numpy refusal at detection and decodes.
    #[test]
    fn valid_voices_bin_passes_detection_and_decodes() {
        use crate::model_manager::lifecycle::{TtsBackend, detect_tts_backend};
        let dir = tempfile::tempdir().unwrap();
        let pack = voices_bin(2, STYLE_DIM);
        std::fs::write(dir.path().join("voices.bin"), &pack).unwrap();
        std::fs::write(dir.path().join("kokoro-v1.0.onnx"), b"").unwrap();
        assert_eq!(
            detect_tts_backend(dir.path()).unwrap(),
            TtsBackend::Kokoro {
                onnx_name: "kokoro-v1.0.onnx",
                voices_name: "voices.bin",
            }
        );
        let bytes = std::fs::read(dir.path().join("voices.bin")).unwrap();
        assert_eq!(VoicePacks::decode(&bytes).unwrap().rows("v_x"), Some(2));
    }

    /// Needs espeak-ng installed: the real CLI passes the self-check and phonemizes the
    /// R20 sentence like `kokoro_onnx`. Run with `--ignored`.
    #[test]
    #[ignore = "needs espeak-ng; run with --ignored"]
    fn real_espeak_matches_kokoro_onnx() {
        self_check(&espeak_cli).unwrap();
        let p = phonemize(
            "Which language besides English does speech recognition support, and with which model?",
            &espeak_cli,
        )
        .unwrap();
        assert_eq!(
            p.text,
            "wˌɪtʃ lˈæŋɡwɪdʒ bᵻsˌaɪdz ˈɪŋɡlɪʃ dˈʌz spˈiːtʃ ɹˌɛkəɡnˈɪʃən səpˈɔːɹt, ænd wɪð wˌɪtʃ mˈɑːdəl?"
        );
    }
}
