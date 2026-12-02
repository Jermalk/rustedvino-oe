//! `rv-pull` — the `RustedVINO` model downloader behind `rv pull`.
//!
//! Resolves a curated short name or any Hugging Face `org/repo`, downloads the revision's files
//! into a model folder with resume (`Range`) and retries, and verifies every LFS file against
//! Hugging Face's sha256 (size for the small ones) before it is renamed into place. Like `rv`,
//! it never links `OpenVINO`. The exit-code contract is in this crate's `README.md`.

pub mod catalog;
pub mod check;
pub mod exit;
pub mod fetch;
pub mod hf;
pub mod localio;
pub mod manifest;
pub mod pull;
pub mod signal;
pub mod takeover;
pub mod ui;
