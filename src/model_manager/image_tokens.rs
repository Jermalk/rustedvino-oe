//! What one image costs a vision model in prompt tokens, from its dimensions alone (0.9.2), so
//! a vision request is admitted on its images too, before any pixel is decoded.
//!
//! Why: an image-heavy request was admitted on its text alone; 7 photos of 4 MP each on a B70
//! (qwen3.6-27b, ~27k image tokens against a 13k prompt limit) ran the engine's vision encoder
//! out of host memory and the kernel killed the server (0.9.1 release testing, extended test
//! X4). The same model with 4 such images measured 15,912 prompt tokens, which the Qwen rule
//! below predicts (4 × 3,844 image tokens + text and template).
//!
//! Families, from the model's own processor files (read once, at registration):
//! - **Qwen2-VL family** (`image_processor_type` `Qwen2VLImageProcessor*`: Qwen2/2.5-VL, Qwen3-VL,
//!   Qwen3.5/3.6): `smart_resize` to multiples of `patch_size × merge_size` within
//!   `[min_pixels, max_pixels]` (`size.shortest_edge` / `size.longest_edge` in newer files), then
//!   one token per `factor²` pixels, plus the two vision start/end markers.
//! - **Gemma** (`Gemma3ImageProcessor` / `Gemma4ImageProcessor`, or `mm_tokens_per_image` in
//!   `config.json`): a fixed count per image (`mm_tokens_per_image`, `max_soft_tokens` /
//!   `image_seq_length` as an upper bound), plus markers.
//! - **`InternVL`** (`config.json` `model_type` `internvl_chat` / `InternVLChatModel`): the
//!   reference `dynamic_preprocess` tiling — the `min_dynamic_patch..=max_dynamic_patch` grid whose
//!   aspect ratio is closest to the image's (ties to the larger grid when the image is big enough),
//!   plus one thumbnail tile when `use_thumbnail` and more than one tile — times the tokens per
//!   448-px tile (`num_image_token`, else `(image_size / patch_size)² × downsample_ratio²`, 256 for
//!   `InternVL2.5`), plus markers. Exact tiling, from the reference Python logic (fix round M5).
//! - **Anything else** (Phi, `LLaVA`, an unreadable file): a generic fallback, one token per
//!   28 × 28 pixels of the (already downscaled) image (patch 14, merge 2) with no upper cap, plus
//!   markers. Not checked against any model: such admissions still count as low-confidence
//!   (`uncounted_image_admissions`).
//!
//! Estimates, not tokenizer counts. Verified against a measurement: Qwen3.6 (one B70 data point,
//! within ~3 % below the measured total, which also holds text and template). Read from the
//! model's files but not measured: the Gemma fixed count, `InternVL`'s tiling. The fallback is a
//! guess.

use std::path::Path;

/// Markers around one image's tokens (Qwen `<|vision_start|>` / `<|vision_end|>`, Gemma
/// `<start_of_image>` / `<end_of_image>` and their newlines): charged generously.
const MARKER_TOKENS: usize = 4;

/// The fallback's pixels per token side (patch 14 × merge 2).
const FALLBACK_FACTOR: u32 = 28;

/// How a model turns an image into prompt tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImageTokenRule {
    /// Qwen2-VL family `smart_resize`: `factor = patch_size × merge_size`.
    QwenVl {
        /// Pixels per token side.
        factor: u32,
        /// The resize keeps at least this many pixels.
        min_pixels: u64,
        /// The resize keeps at most this many pixels.
        max_pixels: u64,
    },
    /// A fixed number of tokens per image (Gemma).
    Fixed(usize),
    /// `InternVL` dynamic tiling.
    InternVl {
        /// Tile side, pixels (`force_image_size` / vision `image_size`).
        tile: u32,
        /// Tokens per tile.
        tokens_per_tile: usize,
        /// Fewest tiles of the grid.
        min_tiles: u32,
        /// Most tiles of the grid (`max_dynamic_patch`); `1` when dynamic tiling is off.
        max_tiles: u32,
        /// A thumbnail tile is added to a multi-tile grid.
        thumbnail: bool,
    },
    /// No family known: [`FALLBACK_FACTOR`], no cap.
    Fallback,
}

/// Python's `round` for a non-negative ratio (half to even), as `smart_resize` uses it.
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc() - 0.5).abs() < f64::EPSILON && r % 2.0 != 0.0 {
        r - 1.0
    } else {
        r
    }
}

impl ImageTokenRule {
    /// The rule for the vision model in `dir` (its `preprocessor_config.json` and
    /// `config.json`); [`Self::Fallback`] when neither names a known family.
    #[must_use]
    pub fn from_model_dir(dir: &Path) -> Self {
        let read = |name: &str| -> Option<serde_json::Value> {
            let text = std::fs::read_to_string(dir.join(name)).ok()?;
            serde_json::from_str(&text).ok()
        };
        Self::from_files(
            read("preprocessor_config.json").as_ref(),
            read("config.json").as_ref(),
        )
    }

    /// [`Self::from_model_dir`] on parsed files (pure).
    #[must_use]
    pub fn from_files(pre: Option<&serde_json::Value>, cfg: Option<&serde_json::Value>) -> Self {
        let num = |v: Option<&serde_json::Value>, k: &str| -> Option<u64> {
            v.and_then(|v| v.get(k)).and_then(serde_json::Value::as_u64)
        };
        let kind = pre
            .and_then(|p| p.get("image_processor_type"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if kind.starts_with("Qwen2VLImageProcessor") {
            let patch = num(pre, "patch_size").unwrap_or(14);
            let merge = num(pre, "merge_size").unwrap_or(2);
            let size = pre.and_then(|p| p.get("size"));
            // N1: a `0` in the file is "not set", as `transformers` treats a falsy value.
            let positive = |v: Option<u64>| v.filter(|&n| n > 0);
            let min_pixels = positive(num(pre, "min_pixels"))
                .or_else(|| positive(num(size, "shortest_edge")))
                .unwrap_or(56 * 56);
            let max_pixels = positive(num(pre, "max_pixels"))
                .or_else(|| positive(num(size, "longest_edge")))
                .unwrap_or(28 * 28 * 1280);
            let factor = u32::try_from((patch * merge).max(1)).unwrap_or(FALLBACK_FACTOR);
            return Self::QwenVl {
                factor,
                min_pixels,
                max_pixels,
            };
        }
        if let Some(rule) = Self::internvl_from_config(cfg) {
            return rule;
        }
        let fixed = num(cfg, "mm_tokens_per_image")
            .or_else(|| num(pre, "max_soft_tokens"))
            .or_else(|| num(pre, "image_seq_length"));
        // A fixed count wherever a file declares one (Gemma 3 / 4); a Gemma processor without one
        // falls back like any unknown model.
        if let Some(n) = fixed.and_then(|n| usize::try_from(n).ok()) {
            return Self::Fixed(n);
        }
        Self::Fallback
    }

    /// The `InternVL` rule from its `config.json`, `None` for any other model.
    fn internvl_from_config(cfg: Option<&serde_json::Value>) -> Option<Self> {
        let cfg = cfg?;
        let is_internvl = cfg.get("model_type").and_then(serde_json::Value::as_str)
            == Some("internvl_chat")
            || cfg
                .get("architectures")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("InternVLChatModel")));
        if !is_internvl {
            return None;
        }
        let num = |v: Option<&serde_json::Value>, k: &str| -> Option<u64> {
            v.and_then(|v| v.get(k))
                .and_then(serde_json::Value::as_u64)
                .filter(|&n| n > 0)
        };
        let vision = cfg.get("vision_config");
        let tile = num(Some(cfg), "force_image_size")
            .or_else(|| num(vision, "image_size"))
            .unwrap_or(448);
        let patch = num(vision, "patch_size").unwrap_or(14);
        let downsample = cfg
            .get("downsample_ratio")
            .and_then(serde_json::Value::as_f64)
            .filter(|r| *r > 0.0)
            .unwrap_or(0.5);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )] // a few hundred tokens per tile
        let tokens_per_tile = num(Some(cfg), "num_image_token").map_or_else(
            || {
                let side = (tile / patch.max(1)) as f64 * downsample;
                (side * side).round() as usize
            },
            |n| usize::try_from(n).unwrap_or(256),
        );
        let dynamic = cfg
            .get("dynamic_image_size")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let min_tiles =
            u32::try_from(num(Some(cfg), "min_dynamic_patch").unwrap_or(1)).unwrap_or(1);
        let max_tiles = if dynamic {
            u32::try_from(num(Some(cfg), "max_dynamic_patch").unwrap_or(12)).unwrap_or(12)
        } else {
            1
        };
        Some(Self::InternVl {
            tile: u32::try_from(tile).unwrap_or(448),
            tokens_per_tile,
            min_tiles: min_tiles.min(max_tiles),
            max_tiles,
            thumbnail: cfg
                .get("use_thumbnail")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
        })
    }

    /// Prompt tokens for one image of `width × height` pixels (the size the engine gets, i.e.
    /// after the server's `max_image_pixels` downscale), markers included.
    #[must_use]
    pub fn tokens(&self, width: u32, height: u32) -> usize {
        let body = match self {
            Self::Fixed(n) => *n,
            Self::QwenVl {
                factor,
                min_pixels,
                max_pixels,
            } => qwen_tokens(width, height, *factor, *min_pixels, *max_pixels),
            Self::InternVl {
                tile,
                tokens_per_tile,
                min_tiles,
                max_tiles,
                thumbnail,
            } => {
                let tiles =
                    internvl_tiles(width, height, *tile, *min_tiles, *max_tiles, *thumbnail);
                tokens_per_tile.saturating_mul(tiles as usize)
            }
            Self::Fallback => {
                let f = u64::from(FALLBACK_FACTOR);
                let side = |v: u32| u64::from(v.max(1)).div_ceil(f);
                usize::try_from(side(width) * side(height)).unwrap_or(usize::MAX)
            }
        };
        body.saturating_add(MARKER_TOKENS)
    }
}

/// `InternVL`'s `dynamic_preprocess` tile count: the `(cols, rows)` grid with
/// `min_tiles <= cols × rows <= max_tiles` whose ratio is closest to the image's; on a tie the
/// later (larger) grid wins when the image area exceeds half of that grid's pixels (the reference
/// `find_closest_aspect_ratio`). Grids are visited by tile count, then `(cols, rows)`. Plus the
/// thumbnail when the grid has more than one tile.
#[allow(clippy::cast_precision_loss)] // image sides and grid sizes are small
fn internvl_tiles(
    width: u32,
    height: u32,
    tile: u32,
    min_tiles: u32,
    max_tiles: u32,
    thumbnail: bool,
) -> u32 {
    let (w, h) = (f64::from(width.max(1)), f64::from(height.max(1)));
    let aspect = w / h;
    let area = w * h;
    let mut grids: Vec<(u32, u32)> = (1..=max_tiles.max(1))
        .flat_map(|i| (1..=max_tiles.max(1)).map(move |j| (i, j)))
        .filter(|&(i, j)| i * j >= min_tiles.max(1) && i * j <= max_tiles.max(1))
        .collect();
    grids.sort_by_key(|&(i, j)| (i * j, i, j));
    let side = f64::from(tile.max(1));
    let mut best = (1, 1);
    let mut best_diff = f64::INFINITY;
    for (i, j) in grids {
        let diff = (aspect - f64::from(i) / f64::from(j)).abs();
        if diff < best_diff {
            best_diff = diff;
            best = (i, j);
        } else if (diff - best_diff).abs() < f64::EPSILON
            && area > 0.5 * side * side * f64::from(i * j)
        {
            best = (i, j);
        }
    }
    let blocks = best.0 * best.1;
    if thumbnail && blocks != 1 {
        blocks + 1
    } else {
        blocks
    }
}

/// `smart_resize` (`transformers` Qwen2-VL image processor) and its token grid.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)] // image sides and pixel counts are far below 2^52; the results are non-negative
fn qwen_tokens(width: u32, height: u32, factor: u32, min_pixels: u64, max_pixels: u64) -> usize {
    let f = f64::from(factor.max(1));
    let (h, w) = (f64::from(height.max(1)), f64::from(width.max(1)));
    let mut h_bar = (round_half_even(h / f) * f).max(f);
    let mut w_bar = (round_half_even(w / f) * f).max(f);
    if h_bar * w_bar > max_pixels as f64 {
        let beta = (h * w / max_pixels as f64).sqrt();
        h_bar = ((h / beta / f).floor() * f).max(f);
        w_bar = ((w / beta / f).floor() * f).max(f);
    } else if h_bar * w_bar < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    ((h_bar / f) as usize).saturating_mul((w_bar / f) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The shipped Qwen3.5 / 3.6 / Qwen3-VL processor file (patch 16, merge 2, size edges).
    fn qwen35() -> ImageTokenRule {
        ImageTokenRule::from_files(
            Some(
                &json!({"image_processor_type": "Qwen2VLImageProcessorFast", "merge_size": 2,
                         "patch_size": 16,
                         "size": {"longest_edge": 16_777_216, "shortest_edge": 65_536}}),
            ),
            None,
        )
    }

    #[test]
    fn qwen_family_is_read_from_the_processor_file() {
        assert_eq!(
            qwen35(),
            ImageTokenRule::QwenVl {
                factor: 32,
                min_pixels: 65_536,
                max_pixels: 16_777_216
            }
        );
        // Qwen2.5-VL style keys.
        let r = ImageTokenRule::from_files(
            Some(
                &json!({"image_processor_type": "Qwen2VLImageProcessor", "patch_size": 14,
                         "merge_size": 2, "min_pixels": 3136, "max_pixels": 12_845_056}),
            ),
            None,
        );
        assert_eq!(
            r,
            ImageTokenRule::QwenVl {
                factor: 28,
                min_pixels: 3136,
                max_pixels: 12_845_056
            }
        );
    }

    /// The B70 X4 evidence: qwen3.6-27b, 2000 × 2000 after the 4 MP downscale → 62 × 62 = 3,844
    /// tokens (+ markers); 4 images measured 15,912 prompt tokens in total with the text.
    #[test]
    fn qwen_2000px_matches_the_b70_evidence() {
        let t = qwen35().tokens(2000, 2000);
        assert_eq!(t, 3844 + MARKER_TOKENS);
        assert!(4 * t <= 15_912 && 4 * t > 15_000, "{}", 4 * t);
        // Seven of them: far over that model's 13,111-token prompt limit.
        assert!(7 * t > 13_111);
    }

    #[test]
    fn qwen_small_and_huge_images_are_clamped_by_min_and_max_pixels() {
        let r = qwen35();
        // 64 × 64 is below 65,536 px: scaled up to 256 × 256 = 8 × 8 tokens.
        assert_eq!(r.tokens(64, 64), 64 + MARKER_TOKENS);
        // 8192 × 8192 is above 16.7 MP: scaled down to 4096 × 4096 = 128 × 128 tokens.
        assert_eq!(r.tokens(8192, 8192), 128 * 128 + MARKER_TOKENS);
    }

    #[test]
    fn gemma_is_a_fixed_count_and_unknown_models_fall_back() {
        let g4 = ImageTokenRule::from_files(
            Some(
                &json!({"image_processor_type": "Gemma4ImageProcessor", "max_soft_tokens": 280,
                         "image_seq_length": 280, "patch_size": 16}),
            ),
            None,
        );
        assert_eq!(g4, ImageTokenRule::Fixed(280));
        assert_eq!(g4.tokens(4000, 3000), 280 + MARKER_TOKENS);
        let g3 = ImageTokenRule::from_files(
            Some(&json!({"image_processor_type": "Gemma3ImageProcessor"})),
            Some(&json!({"mm_tokens_per_image": 256})),
        );
        assert_eq!(g3, ImageTokenRule::Fixed(256));
        // A CLIP processor with no family in config.json, and no files at all: the fallback.
        let clip = ImageTokenRule::from_files(
            Some(&json!({"image_processor_type": "CLIPImageProcessor"})),
            None,
        );
        assert_eq!(clip, ImageTokenRule::Fallback);
        assert_eq!(
            ImageTokenRule::from_files(None, None),
            ImageTokenRule::Fallback
        );
        // 2000 × 2000: ceil(2000 / 28)² = 72².
        assert_eq!(clip.tokens(2000, 2000), 72 * 72 + MARKER_TOKENS);
    }

    /// The `internvl2.5-8b` config.json on this fleet (max 12 tiles, thumbnail, 448 px, patch 14,
    /// downsample 0.5 → 256 tokens a tile).
    fn internvl25() -> ImageTokenRule {
        ImageTokenRule::from_files(
            Some(&json!({"image_processor_type": "CLIPImageProcessor"})),
            Some(
                &json!({"architectures": ["InternVLChatModel"], "model_type": "internvl_chat",
                         "max_dynamic_patch": 12, "min_dynamic_patch": 1, "use_thumbnail": true,
                         "force_image_size": 448, "downsample_ratio": 0.5,
                         "dynamic_image_size": true,
                         "vision_config": {"image_size": 448, "patch_size": 14}}),
            ),
        )
    }

    /// Fix round M5: `InternVL` tiling, worked by hand from the reference `dynamic_preprocess`.
    #[test]
    fn internvl_tiles_follow_the_reference_dynamic_preprocess() {
        let r = internvl25();
        assert_eq!(
            r,
            ImageTokenRule::InternVl {
                tile: 448,
                tokens_per_tile: 256,
                min_tiles: 1,
                max_tiles: 12,
                thumbnail: true
            }
        );
        // Square, large: ratio 1 → (1,1) first, then (2,2) and (3,3) tie at diff 0 and win
        // because the image is big (2000² > half of 3×3 tiles of 448²) → 9 tiles + thumbnail.
        assert_eq!(r.tokens(2000, 2000), 10 * 256 + MARKER_TOKENS);
        // Square, small (448²): (2,2) needs area > 2 × 448²: no → 1 tile, no thumbnail.
        assert_eq!(r.tokens(448, 448), 256 + MARKER_TOKENS);
        // 16:9 1920 × 1080 (1.78): closest of the ≤ 12-tile grids is (4,2) = 2.0 vs (3,2) = 1.5
        // → |0.22| < |0.28| → 8 tiles + thumbnail.
        assert_eq!(r.tokens(1920, 1080), 9 * 256 + MARKER_TOKENS);
        // Never above (12 + 1) tiles.
        assert!(r.tokens(4000, 300) <= 13 * 256 + MARKER_TOKENS);
        // Above the generic fallback for a small image, below it for a big one: per-family.
        assert!(r.tokens(2000, 2000) < ImageTokenRule::Fallback.tokens(2000, 2000));
    }

    /// N1: a `max_pixels` / `min_pixels` of 0 is "not set" (the defaults apply).
    #[test]
    fn zero_pixel_bounds_are_unset() {
        let r = ImageTokenRule::from_files(
            Some(
                &json!({"image_processor_type": "Qwen2VLImageProcessor", "patch_size": 14,
                         "merge_size": 2, "min_pixels": 0, "max_pixels": 0}),
            ),
            None,
        );
        assert_eq!(
            r,
            ImageTokenRule::QwenVl {
                factor: 28,
                min_pixels: 56 * 56,
                max_pixels: 28 * 28 * 1280
            }
        );
    }

    #[test]
    fn half_even_rounding_matches_python() {
        assert!((round_half_even(62.5) - 62.0).abs() < f64::EPSILON);
        assert!((round_half_even(63.5) - 64.0).abs() < f64::EPSILON);
        assert!((round_half_even(2.4) - 2.0).abs() < f64::EPSILON);
    }

    /// The real files on this box, when present (skipped elsewhere).
    #[test]
    fn real_processor_files_when_present() {
        let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
        let Some(models) = home.map(|h| h.join("models")) else {
            return;
        };
        let dir = models.join("qwen3.5-4b-int8-ov");
        if dir.join("preprocessor_config.json").is_file() {
            assert!(matches!(
                ImageTokenRule::from_model_dir(&dir),
                ImageTokenRule::QwenVl { factor: 32, .. }
            ));
        }
        let dir = models.join("internvl2.5-8b-int4-ov");
        if dir.join("config.json").is_file() {
            assert_eq!(ImageTokenRule::from_model_dir(&dir), internvl25());
        }
    }
}
