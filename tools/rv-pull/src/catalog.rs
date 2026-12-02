//! The curated model catalog (compiled in from `catalog.json`) and name resolution:
//! a catalog id (`qwen3-0.6b`) or any Hugging Face `org/repo`.

use serde::{Deserialize, Serialize};

use crate::exit::{Exit, PullError};

/// The catalog compiled into the binary.
pub const BUILTIN: &str = include_str!("../catalog.json");

/// The user's own catalog file, read from next to the active server config (same format).
pub const USER_FILE: &str = "rv-pull-catalog.json";

/// One curated model. Keys this rv-pull does not know are kept in [`Entry::extra`] (warned
/// about, never acted on), so a catalog written for a newer rv-pull still loads.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Entry {
    /// Short name users type (`rv pull qwen3-0.6b`).
    pub id: String,
    /// Hugging Face `org/repo`.
    pub repo: String,
    /// Directory name under `models_dir` (default: the repo's name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
    /// The commit to pull: a full 40-character lower-case hex sha (the curated commit). A
    /// `--revision` on the command line overrides it. Unpinned: the repo's `main`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// The server model kind it registers as (informational; the server auto-detects).
    pub kind: String,
    /// Approximate download size in GB.
    pub size_gb: f64,
    /// Licence id from the repo card.
    pub licence: String,
    /// One line about the model.
    #[serde(default)]
    pub about: String,
    /// Keys this rv-pull does not know (ignored; see [`Catalog::unknown_keys`]). Never written
    /// back: `--list --json` prints only the known keys.
    #[serde(flatten, skip_serializing)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// A parsed catalog.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Catalog {
    /// Schema version: 1. Unknown keys do not need a new version (they are warned about and
    /// ignored); any other version is refused, because a version bump is reserved for a
    /// change an older rv-pull would get wrong.
    pub version: u32,
    /// The entries.
    pub models: Vec<Entry>,
    /// Lower-case ids of the entries that came from the user's catalog file (not part of the
    /// file format: never read, never written).
    #[serde(skip)]
    pub user: std::collections::HashSet<String>,
    /// Top-level keys this rv-pull does not know (ignored; see [`Catalog::unknown_keys`]).
    #[serde(flatten, skip_serializing)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// What a name resolves to.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Resolution {
    /// What the user typed.
    pub name: String,
    /// Hugging Face `org/repo`.
    pub repo: String,
    /// Directory name under `models_dir`.
    pub folder: String,
    /// Whether the repo is in the curated catalog.
    pub curated: bool,
    /// The catalog kind, when curated.
    pub kind: Option<String>,
    /// The catalog licence, when curated.
    pub licence: Option<String>,
    /// The commit the catalog entry pins (`null` in the `--resolve` JSON when it pins none, or
    /// when the repo is not curated). What `--revision` asks for is not part of it.
    pub revision: Option<String>,
    /// Whether the entry came from the user's catalog file (not in the `--resolve` JSON).
    #[serde(skip)]
    pub user: bool,
}

impl Catalog {
    /// Parses and checks a catalog: version 1, unique ids, valid repo ids and folders.
    ///
    /// # Errors
    /// Malformed JSON, an unknown version, a duplicate id, or a bad repo/folder.
    pub fn parse(text: &str) -> Result<Self, String> {
        let c: Self = serde_json::from_str(text).map_err(|e| format!("catalog JSON: {e}"))?;
        if c.version != 1 {
            return Err(format!(
                "catalog version {} is not supported (1)",
                c.version
            ));
        }
        let mut seen = std::collections::HashSet::new();
        for e in &c.models {
            if !seen.insert(e.id.to_lowercase()) {
                return Err(format!("catalog: duplicate id '{}'", e.id));
            }
            if !valid_segment(&e.id) {
                return Err(format!(
                    "catalog: id '{}' must be a short name (letters, digits, '-', '_', '.')",
                    crate::ui::clean(&e.id)
                ));
            }
            if !e.size_gb.is_finite() || e.size_gb < 0.0 {
                return Err(format!(
                    "catalog: '{}' has an invalid size_gb ({})",
                    e.id, e.size_gb
                ));
            }
            let texts = [&e.kind, &e.licence, &e.about];
            if let Some(bad) = texts.into_iter().find(|s| s.chars().any(char::is_control)) {
                return Err(format!(
                    "catalog: '{}' holds a control character ('{}')",
                    e.id,
                    crate::ui::clean(bad)
                ));
            }
            if !valid_repo(&e.repo) {
                return Err(format!("catalog: '{}' is not an org/repo", e.repo));
            }
            if let Some(f) = e.folder.as_deref().filter(|f| !valid_segment(f)) {
                return Err(format!(
                    "catalog: folder '{f}' is not a plain directory name"
                ));
            }
            if let Some(r) = e.revision.as_deref().filter(|r| !valid_commit(r)) {
                return Err(format!(
                    "catalog: '{}' has revision '{}', which is not a full commit sha (40 \
                     lower-case hex characters)",
                    e.id,
                    crate::ui::clean(r)
                ));
            }
        }
        Ok(c)
    }

    /// The keys of this catalog that rv-pull does not know, one phrase each (`unknown key 'x'`,
    /// `unknown key 'x' in entry 'id'`), control characters escaped. Empty for the built-in
    /// catalog (a unit test guards it).
    #[must_use]
    pub fn unknown_keys(&self) -> Vec<String> {
        let top = self
            .extra
            .keys()
            .map(|k| format!("unknown key '{}'", crate::ui::clean(k)));
        let entries = self.models.iter().flat_map(|e| {
            e.extra
                .keys()
                .map(move |k| format!("unknown key '{}' in entry '{}'", crate::ui::clean(k), e.id))
        });
        top.chain(entries).collect()
    }

    /// Adds the user's entries on top: an entry whose id (case-insensitive) is already here
    /// replaces it in place, the others are appended. Returns the replaced ids.
    pub fn merge_user(&mut self, user: Catalog) -> Vec<String> {
        let mut replaced = Vec::new();
        for e in user.models {
            let key = e.id.to_lowercase();
            if let Some(slot) = self.models.iter_mut().find(|x| x.id.to_lowercase() == key) {
                replaced.push(e.id.clone());
                *slot = e;
            } else {
                self.models.push(e);
            }
            self.user.insert(key);
        }
        replaced
    }

    /// Whether the entry with this id came from the user's catalog file.
    #[must_use]
    pub fn is_user(&self, id: &str) -> bool {
        self.user.contains(&id.to_lowercase())
    }

    /// The built-in catalog.
    ///
    /// # Errors
    /// Only if the compiled-in JSON is broken (a unit test guards it).
    pub fn builtin() -> Result<Self, String> {
        Self::parse(BUILTIN)
    }

    /// Resolves a catalog id (case-insensitive) or an `org/repo`. A repo that is also in the
    /// catalog counts as curated.
    ///
    /// # Errors
    /// [`Exit::NotFound`] for an unknown short name, [`Exit::Usage`] for a malformed repo id.
    pub fn resolve(&self, name: &str) -> Result<Resolution, PullError> {
        let lower = name.to_lowercase();
        let by_id = self.models.iter().find(|e| e.id.to_lowercase() == lower);
        // The user's entries win on repo too, as they do on id.
        let by_repo = self
            .models
            .iter()
            .filter(|e| e.repo.to_lowercase() == lower)
            .max_by_key(|e| self.is_user(&e.id));
        if let Some(e) = by_id.or(by_repo) {
            return Ok(Resolution {
                name: name.to_owned(),
                repo: e.repo.clone(),
                folder: e
                    .folder
                    .clone()
                    .unwrap_or_else(|| repo_name(&e.repo).to_owned()),
                curated: true,
                kind: Some(e.kind.clone()),
                licence: Some(e.licence.clone()),
                revision: e.revision.clone(),
                user: self.is_user(&e.id),
            });
        }
        if name.contains('/') {
            if !valid_repo(name) {
                return Err(PullError::new(
                    Exit::Usage,
                    format!("'{name}' is not a Hugging Face repo id; use the form org/repo"),
                ));
            }
            return Ok(Resolution {
                name: name.to_owned(),
                repo: name.to_owned(),
                folder: repo_name(name).to_owned(),
                curated: false,
                kind: None,
                licence: None,
                revision: None,
                user: false,
            });
        }
        Err(PullError::new(
            Exit::NotFound,
            format!(
                "'{}' is not in the catalog; `{}` shows the curated models, or give any Hugging \
                 Face org/repo",
                crate::ui::clean(name),
                list_command(std::env::var("RV_PULL_RERUN").is_ok_and(|s| !s.is_empty()))
            ),
        ))
    }
}

/// The command that lists the catalog: `rv pull --list` under `rv pull` (which sets
/// `RV_PULL_RERUN` on every call that can fail this way), `rv-pull --list` on its own.
#[must_use]
pub fn list_command(under_rv: bool) -> &'static str {
    if under_rv {
        "rv pull --list"
    } else {
        "rv-pull --list"
    }
}

/// The part after the `/` of `org/repo`.
fn repo_name(repo: &str) -> &str {
    repo.rsplit('/').next().unwrap_or(repo)
}

/// One path segment Hugging Face allows in an org or repo name, and that is safe as a directory
/// name: ASCII letters, digits, `-`, `_`, `.`; not starting with `.` or `-`; at most 96 chars.
#[must_use]
pub fn valid_segment(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 96
        && !s.starts_with('.')
        && !s.starts_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Whether `s` is a full git commit sha as the Hub reports it: exactly 40 lower-case hex digits.
#[must_use]
pub fn valid_commit(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Whether `s` is `org/repo` with two valid segments.
#[must_use]
pub fn valid_repo(s: &str) -> bool {
    let mut parts = s.split('/');
    matches!(
        (parts.next(), parts.next(), parts.next()),
        (Some(a), Some(b), None) if valid_segment(a) && valid_segment(b)
    )
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_list_hint_names_the_command_of_the_context() {
        assert_eq!(list_command(true), "rv pull --list");
        assert_eq!(list_command(false), "rv-pull --list");
    }

    #[test]
    fn the_builtin_catalog_parses_and_every_entry_is_complete() {
        // The catalog rule: models tested on the project's own machines, from the OpenVINO or
        // jermalk Hugging Face accounts; Bielik is included (cleared with its publisher).
        let c = Catalog::builtin().expect("builtin catalog");
        assert_eq!(c.models.len(), 36);
        let kinds = [
            "text_gen",
            "vision",
            "image_gen",
            "embedding",
            "reranking",
            "stt",
            "tts",
        ];
        for e in &c.models {
            assert!(!e.licence.is_empty(), "{} has no licence", e.id);
            assert!(e.size_gb > 0.0, "{} has no size", e.id);
            assert!(!e.about.is_empty(), "{} has no about line", e.id);
            assert!(
                kinds.contains(&e.kind.as_str()),
                "{}: kind '{}' is not one the server knows",
                e.id,
                e.kind
            );
            assert!(
                e.repo.starts_with("OpenVINO/") || e.repo.starts_with("jermalk/"),
                "{}: {} — built-in entries come from the OpenVINO or jermalk HF accounts (the \
                 catalog rule); for another account, change the rule first",
                e.id,
                e.repo
            );
        }
    }

    #[test]
    fn builtin_ids_repos_and_folders_are_unique() {
        // Two entries sharing a folder under models_dir would refuse each other's pulls.
        let c = Catalog::builtin().expect("builtin catalog");
        let mut ids = std::collections::HashSet::new();
        let mut repos = std::collections::HashSet::new();
        let mut folders = std::collections::HashSet::new();
        for e in &c.models {
            assert!(ids.insert(e.id.to_lowercase()), "duplicate id {}", e.id);
            assert!(
                repos.insert(e.repo.to_lowercase()),
                "duplicate repo {}",
                e.repo
            );
            let folder = c.resolve(&e.id).expect("id").folder;
            assert!(
                folders.insert(folder.to_lowercase()),
                "duplicate folder {folder}"
            );
            // A folder is given only where it differs from the repo's own name.
            assert_ne!(e.folder.as_deref(), Some(repo_name(&e.repo)), "{}", e.id);
        }
    }

    #[test]
    fn every_builtin_entry_pins_a_commit() {
        let c = Catalog::builtin().expect("builtin");
        for e in &c.models {
            let r = e
                .revision
                .as_deref()
                .unwrap_or_else(|| panic!("{} is unpinned", e.id));
            assert!(valid_commit(r), "{}: {r}", e.id);
            assert_eq!(c.resolve(&e.id).expect("id").revision.as_deref(), Some(r));
            assert_eq!(
                c.resolve(&e.repo).expect("repo").revision.as_deref(),
                Some(r)
            );
        }
        // Every id with its repo and commit, nothing missing, nothing extra (order-free).
        let pins: std::collections::BTreeMap<String, (String, String)> = c
            .models
            .iter()
            .map(|e| {
                (
                    e.id.clone(),
                    (e.repo.clone(), e.revision.clone().unwrap_or_default()),
                )
            })
            .collect();
        let want: std::collections::BTreeMap<String, (String, String)> = PINS
            .iter()
            .map(|(i, repo, r)| ((*i).to_owned(), ((*repo).to_owned(), (*r).to_owned())))
            .collect();
        assert_eq!(want.len(), PINS.len(), "no duplicate id in the list");
        assert_eq!(pins, want);
    }

    /// The pinned revisions of 2026-11-20 (each checked against the Hub's API that day): id,
    /// repo, commit.
    const PINS: [(&str, &str, &str); 36] = [
        (
            "qwen3-0.6b",
            "OpenVINO/Qwen3-0.6B-int4-ov",
            "f864c6106efb6c7f7b4ef274a78a98e37210dddd",
        ),
        (
            "qwen3-0.6b-int8",
            "OpenVINO/Qwen3-0.6B-int8-ov",
            "ac8e917fb8350f528ada41b02c60ea3a2853955f",
        ),
        (
            "qwen3-1.7b",
            "jermalk/qwen3-1.7b-int4-ov",
            "41ce3ab677383a07b1fc0e9ad926f777c6b85bc3",
        ),
        (
            "qwen3-4b",
            "OpenVINO/Qwen3-4B-int4-ov",
            "b467368d16b75df14055562fe927ae8e1f15f7ef",
        ),
        (
            "qwen3-8b",
            "OpenVINO/Qwen3-8B-int4-ov",
            "5c47abf4b8e12ebe8e99745bb0c1ec17e0c0abcc",
        ),
        (
            "qwen3-8b-int4-cw",
            "OpenVINO/Qwen3-8B-int4-cw-ov",
            "27ae5b116eb7e6df79bac2ca7b7c0c9f63f79cb7",
        ),
        (
            "qwen3-8b-int8",
            "OpenVINO/Qwen3-8B-int8-ov",
            "f82c978d714abc9c398efa361827a76d3cae5473",
        ),
        (
            "qwen3-8b-fp16",
            "OpenVINO/Qwen3-8B-fp16-ov",
            "0e0e2ae01f19d2946ce30146fded0bf30ed72a62",
        ),
        (
            "qwen3-14b",
            "OpenVINO/Qwen3-14B-int4-ov",
            "f66026cfbcb3dac3e26d24f208a6bb79ab4b0754",
        ),
        (
            "qwen3-14b-int8",
            "OpenVINO/Qwen3-14B-int8-ov",
            "113ab7f326d163ff226a4d0613108678b7d10f85",
        ),
        (
            "gpt-oss-20b",
            "OpenVINO/gpt-oss-20b-int4-ov",
            "720be2cec117d8578e5c47e747c32b658c8facca",
        ),
        (
            "qwen3-coder-30b-a3b",
            "OpenVINO/Qwen3-Coder-30B-A3B-Instruct-int4-ov",
            "21140c68a63012da511fe50656319e00be2f6542",
        ),
        (
            "qwen3.6-35b-a3b",
            "OpenVINO/Qwen3.6-35B-A3B-int4-ov",
            "0403b0e96d49e6a32494dd766c601493e9e0ef87",
        ),
        (
            "bielik-11b-v3",
            "jermalk/Bielik-11B-v3.0-Instruct-int4-ov",
            "d13ba9a32fd38a6e56b815ce3ad812b820381129",
        ),
        (
            "bielik-11b-v3-int8",
            "jermalk/Bielik-11B-v3.0-Instruct-int8-ov",
            "bb506b6ea8d2854e3f3acde525b22f57faf92ab5",
        ),
        (
            "bespoke-nimble-9b",
            "jermalk/Bespoke-Nimble-9B-decision-int8-ov",
            "ad972cb6d9f2c4849d529ca634f86feccaa5d482",
        ),
        (
            "qwen3.5-4b",
            "jermalk/qwen3.5-4b-int4-ov",
            "4bec6444e890870fc7e8acacd7e0214c9b237a1a",
        ),
        (
            "qwen3.5-4b-int8",
            "OpenVINO/Qwen3.5-4B-int8-ov",
            "afd35214d0423cfe4292136c5d81bcf909bb0e16",
        ),
        (
            "qwen3.5-9b",
            "OpenVINO/Qwen3.5-9B-int4-ov",
            "ee5a3761d4524966dd6c1f1037694ebc581cb196",
        ),
        (
            "qwen3-vl-8b",
            "OpenVINO/Qwen3-VL-8B-Instruct-int4-ov",
            "f3d0bc7e798a324a7cbb017de566f84d25cea0a4",
        ),
        (
            "qwen3.6-27b",
            "OpenVINO/Qwen3.6-27B-int4-ov",
            "423882015f31bcc8a376400ba2f9f5a4d53ab4c5",
        ),
        (
            "qwen3.8-27b",
            "OpenVINO/Qwen3.8-27B-int4-ov",
            "d15f4d91eccd11dd44f615ffdb539c61bf1f1e6e",
        ),
        (
            "gemma-4-26b-a4b",
            "OpenVINO/gemma-4-26b-a4b-it-int4-ov",
            "7b3cbc98e24a9946e561f82c752ae26cd53fc660",
        ),
        (
            "phi-3.5-vision",
            "OpenVINO/Phi-3.5-vision-instruct-int4-ov",
            "e3ffacff38fd5554ac1f1ea769a81a7c69d1022b",
        ),
        (
            "flux-schnell",
            "OpenVINO/FLUX.1-schnell-int4-ov",
            "67f2ca1b786f707a3c1a7a1f0ae179641249f0c2",
        ),
        (
            "lcm-dreamshaper-v7",
            "OpenVINO/LCM_Dreamshaper_v7-fp16-ov",
            "dd6f0cf47b09e43f23125dbc3c79c7a3c3416309",
        ),
        (
            "sdxl",
            "OpenVINO/stable-diffusion-xl-base-1.0-fp16-ov",
            "8f44f7f88c800f26b037768b4e51cdfb6c6b9527",
        ),
        (
            "e5-large",
            "jermalk/multilingual-e5-large-int8-ov",
            "00930977336d37c7e148f21c37162850f791f516",
        ),
        (
            "bge-reranker",
            "jermalk/bge-reranker-v2-m3-int8-ov",
            "7c97eda8e0bbb7a7e0594216b7c150b430c925cf",
        ),
        (
            "whisper-turbo",
            "jermalk/whisper-large-v3-turbo-int8-ov",
            "aa89539d1c61d6df75164dea96ccf906f1da4da2",
        ),
        (
            "whisper-large-v3",
            "OpenVINO/whisper-large-v3-int8-ov",
            "5603442ef51120fc1d5bb6c8749d01592b14acb5",
        ),
        (
            "whisper-base",
            "OpenVINO/whisper-base-fp16-ov",
            "84fbe975a79a8c996fd32c036558f29e2db6670f",
        ),
        (
            "phowhisper-small",
            "jermalk/PhoWhisper-small-int8-ov",
            "e78f4b6d40349691867c940e3e0e0fefd4e15066",
        ),
        (
            "phowhisper-medium",
            "jermalk/PhoWhisper-medium-int8-ov",
            "1dbb1bd4a6bc080e5cef69ae9abfd84de8a747e2",
        ),
        (
            "phowhisper-large",
            "jermalk/PhoWhisper-large-int8-ov",
            "24770926819f1daf347bef2c7762a646585a494a",
        ),
        (
            "speecht5",
            "jermalk/speecht5-tts-ov",
            "8b3781b22a39099bd4dc0ea4cc4602323d5057d1",
        ),
    ];

    #[test]
    fn the_known_folder_names_are_kept() {
        // `rv add` and existing configs name these folders; a catalog folder must match them.
        let c = Catalog::builtin().expect("builtin");
        for (id, folder) in [
            ("qwen3-0.6b", "qwen3-0.6b-int4-ov"),
            ("qwen3-0.6b-int8", "qwen3-0.6b-int8-ov"),
            ("qwen3-1.7b", "qwen3-1.7b-int4-ov"),
            ("qwen3-4b", "qwen3-4b-int4-ov"),
            ("qwen3-8b", "qwen3-8b-int4-ov"),
            ("qwen3-8b-int4-cw", "qwen3-8b-int4-cw-ov"),
            ("qwen3-8b-int8", "qwen3-8b-int8-ov"),
            ("qwen3-8b-fp16", "qwen3-8b-fp16-ov"),
            ("qwen3-14b", "qwen3-14b-int4-ov"),
            ("qwen3-14b-int8", "qwen3-14b-int8-ov"),
            ("gpt-oss-20b", "gpt-oss-20b-int4-ov"),
            ("qwen3-coder-30b-a3b", "qwen3-coder-30b-a3b-int4-ov"),
            ("qwen3.6-35b-a3b", "qwen3.6-35b-a3b-int4-ov"),
            ("bielik-11b-v3", "bielik-11b-v3-int4-ov"),
            ("bielik-11b-v3-int8", "bielik-11b-v3-int8-ov"),
            ("bespoke-nimble-9b", "Bespoke-Nimble-9B-decision-int8-ov"),
            ("qwen3.5-4b-int8", "qwen3.5-4b-int8-ov"),
            ("qwen3.5-9b", "qwen3.5-9B-int4-ov"),
            ("qwen3-vl-8b", "qwen3-vl-8b-int4-ov"),
            ("qwen3.6-27b", "qwen3.6-27b-int4-ov"),
            ("qwen3.8-27b", "qwen3.8-27b-int4-ov"),
            ("gemma-4-26b-a4b", "gemma-4-26b-a4b-it-int4-ov"),
            ("phi-3.5-vision", "phi-3.5-vision-int4-ov"),
            ("flux-schnell", "flux-schnell-int4-ov"),
            ("lcm-dreamshaper-v7", "lcm_dreamshaper_v7-fp16-ov"),
            ("sdxl", "sdxl-fp16-ov"),
            ("whisper-large-v3", "whisper-large-v3-int8-ov"),
            ("whisper-base", "whisper-base-fp16-ov"),
            ("phowhisper-small", "PhoWhisper-small-int8-ov"),
            ("phowhisper-medium", "PhoWhisper-medium-int8-ov"),
            ("phowhisper-large", "PhoWhisper-large-int8-ov"),
        ] {
            assert_eq!(c.resolve(id).expect(id).folder, folder, "{id}");
        }
    }

    #[test]
    fn a_revision_must_be_a_full_lower_case_commit_sha() {
        let entry = |rev: &str| {
            format!(
                r#"{{"version":1,"models":[{{"id":"a","repo":"o/r","kind":"t","size_gb":1,"licence":"mit","revision":{rev}}}]}}"#
            )
        };
        let ok = Catalog::parse(&entry(r#""0123456789abcdef0123456789abcdef01234567""#))
            .expect("40 hex");
        assert_eq!(
            ok.resolve("a").expect("a").revision.as_deref(),
            Some("0123456789abcdef0123456789abcdef01234567")
        );
        for bad in [
            r#""main""#,
            r#""v1.0""#,
            r#""f864c61""#,
            r#""F864C6106EFB6C7F7B4EF274A78A98E37210DDDD""#,
            r#""f864c6106efb6c7f7b4ef274a78a98e37210ddd""#,
            r#""f864c6106efb6c7f7b4ef274a78a98e37210dddd0""#,
            r#""g864c6106efb6c7f7b4ef274a78a98e37210dddd""#,
            r#"" f864c6106efb6c7f7b4ef274a78a98e37210ddd""#,
            r#""f864c6106efb6c7f7b4ef274a78a98e37210ddd\u001b""#,
            r#""""#,
        ] {
            let e = Catalog::parse(&entry(bad)).expect_err(bad);
            assert!(e.contains("not a full commit sha"), "{bad}: {e}");
            assert!(!e.contains('\u{1b}'), "escaped: {e:?}");
        }
        for not_a_string in ["1", "null"] {
            let parsed = Catalog::parse(&entry(not_a_string));
            assert_eq!(parsed.is_ok(), not_a_string == "null", "{not_a_string}");
        }
        // Not curated, or curated without a pin: no revision.
        assert_eq!(ok.resolve("x/y").expect("x/y").revision, None);
        let unpinned = Catalog::parse(
            r#"{"version":1,"models":[{"id":"a","repo":"o/r","kind":"t","size_gb":1,"licence":"m"}]}"#,
        )
        .expect("unpinned");
        assert_eq!(unpinned.resolve("a").expect("a").revision, None);
        let line = serde_json::to_string(&unpinned.resolve("a").expect("a")).expect("json");
        assert!(line.contains(r#""revision":null"#), "{line}");
    }

    #[test]
    fn names_resolve_by_id_or_repo_case_insensitively() {
        let c = Catalog::builtin().expect("builtin");
        let r = c.resolve("Qwen3-0.6B").expect("id");
        assert_eq!(r.repo, "OpenVINO/Qwen3-0.6B-int4-ov");
        assert_eq!(r.folder, "qwen3-0.6b-int4-ov");
        assert!(r.curated);
        let r = c.resolve("openvino/qwen3-0.6b-int4-ov").expect("repo");
        assert!(r.curated);
        assert_eq!(r.folder, "qwen3-0.6b-int4-ov");
        let r = c
            .resolve("jermalk/multilingual-e5-large-int8-ov")
            .expect("repo");
        assert_eq!(r.folder, "multilingual-e5-large-int8-ov");
        assert_eq!(r.kind.as_deref(), Some("embedding"));
    }

    #[test]
    fn any_org_repo_is_accepted_uncurated_and_bad_ones_are_usage_errors() {
        let c = Catalog::builtin().expect("builtin");
        let r = c.resolve("someone/Some-Model_1.0").expect("repo");
        assert!(!r.curated);
        assert_eq!(r.folder, "Some-Model_1.0");
        for bad in [
            "a/b/c",
            "../x",
            "a/..",
            "a/.hidden",
            "/x",
            "x/",
            "a/b c",
            "a/-x",
        ] {
            assert_eq!(
                c.resolve(bad).map_err(|e| e.exit),
                Err(Exit::Usage),
                "{bad}"
            );
        }
        let e = c.resolve("nosuchmodel").expect_err("unknown");
        assert_eq!(e.exit, Exit::NotFound);
        // A pointer to the list, not the list itself (36 ids made one 636-character line).
        assert!(
            e.msg.starts_with(
                "'nosuchmodel' is not in the catalog; `rv-pull --list` shows the curated \
                 models, or give any Hugging Face org/repo"
            ) || e.msg.contains("`rv pull --list` shows the curated models"),
            "{}",
            e.msg
        );
        assert!(!e.msg.contains("qwen3-0.6b"), "{}", e.msg);
        assert!(e.msg.len() < 120, "{}", e.msg);
    }

    #[test]
    fn a_user_catalog_overrides_by_id_and_adds_new_entries() {
        let mut c = Catalog::builtin().expect("builtin");
        let n = c.models.len();
        let user = Catalog::parse(
            r#"{"version":1,"models":[
            {"id":"QWEN3-0.6B","repo":"me/my-qwen","kind":"text_gen","size_gb":0.5,"licence":"mit"},
            {"id":"mine","repo":"me/mine-ov","folder":"mine","kind":"embedding","size_gb":1,
             "licence":"apache-2.0"}]}"#,
        )
        .expect("user catalog");
        assert_eq!(c.merge_user(user), vec!["QWEN3-0.6B".to_owned()]);
        assert_eq!(c.models.len(), n + 1, "one replaced in place, one added");
        let r = c.resolve("qwen3-0.6b").expect("overridden");
        assert_eq!(r.repo, "me/my-qwen");
        assert_eq!(r.folder, "my-qwen");
        assert!(r.user && r.curated);
        let r = c.resolve("mine").expect("added");
        assert!(r.user);
        assert_eq!(r.folder, "mine");
        assert!(!c.resolve("e5-large").expect("builtin").user);
        assert!(c.is_user("Mine") && !c.is_user("e5-large"));
        // The marks are not part of the format: --list --json and --resolve stay as they were.
        let json = serde_json::to_string(&c).expect("json");
        assert!(!json.contains("\"user\""), "{json}");
        let line = serde_json::to_string(&c.resolve("mine").expect("r")).expect("json");
        assert!(!line.contains("\"user\""), "{line}");
        // A `user` key in a file is an unknown key like any other: it marks nothing.
        let marked = Catalog::parse(r#"{"version":1,"models":[],"user":["x"]}"#).expect("parse");
        assert!(marked.user.is_empty());
        assert_eq!(marked.unknown_keys(), ["unknown key 'user'"]);
    }

    #[test]
    fn user_entries_win_on_repo_too() {
        let mut c = Catalog::builtin().expect("builtin");
        let user = Catalog::parse(
            r#"{"version":1,"models":[{"id":"my-e5","repo":"jermalk/multilingual-e5-large-int8-ov",
            "folder":"e5-mine","kind":"embedding","size_gb":0.6,"licence":"mit"}]}"#,
        )
        .expect("user");
        c.merge_user(user);
        let r = c
            .resolve("jermalk/multilingual-e5-large-int8-ov")
            .expect("repo");
        assert_eq!(r.folder, "e5-mine");
        assert!(r.user);
        assert_eq!(
            c.resolve("e5-large").expect("id").folder,
            "multilingual-e5-large-int8-ov"
        );
    }

    #[test]
    fn control_characters_bad_ids_and_bad_sizes_are_refused() {
        let entry = |id: &str, kind: &str, size: &str| {
            format!(
                r#"{{"version":1,"models":[{{"id":{id},"repo":"o/r","kind":{kind},"size_gb":{size},"licence":"mit"}}]}}"#
            )
        };
        for (text, why) in [
            (
                entry(r#""a\u001b[31m""#, r#""t""#, "1"),
                "must be a short name",
            ),
            (entry(r#""a b""#, r#""t""#, "1"), "must be a short name"),
            (entry(r#""-a""#, r#""t""#, "1"), "must be a short name"),
            (
                entry(r#""a""#, r#""t\nx""#, "1"),
                "holds a control character",
            ),
            (
                entry(r#""a""#, r#""t\u001b""#, "1"),
                "holds a control character",
            ),
            (entry(r#""a""#, r#""t""#, "-1"), "invalid size_gb"),
            (entry(r#""a""#, r#""t""#, "1e999"), ""),
        ] {
            let e = Catalog::parse(&text).expect_err(&text);
            assert!(e.contains(why), "{text}: {e}");
            assert!(!e.contains('\u{1b}') && !e.contains('\n'), "escaped: {e:?}");
        }
        let lic = r#"{"version":1,"models":[{"id":"a","repo":"o/r","kind":"t","size_gb":1,"licence":"m","about":"x\u0007"}]}"#;
        assert!(
            Catalog::parse(lic)
                .unwrap_err()
                .contains("control character")
        );
    }

    #[test]
    fn a_broken_catalog_is_refused_with_the_reason() {
        let dup = r#"{"version":1,"models":[
            {"id":"a","repo":"o/r","kind":"text_gen","size_gb":1,"licence":"mit"},
            {"id":"A","repo":"o/s","kind":"text_gen","size_gb":1,"licence":"mit"}]}"#;
        assert!(Catalog::parse(dup).unwrap_err().contains("duplicate"));
        let ver = r#"{"version":2,"models":[]}"#;
        assert!(Catalog::parse(ver).unwrap_err().contains("version 2"));
        let bad_folder = r#"{"version":1,"models":[
            {"id":"a","repo":"o/r","folder":"../x","kind":"t","size_gb":1,"licence":"mit"}]}"#;
        assert!(Catalog::parse(bad_folder).unwrap_err().contains("folder"));
        let ver = r#"{"version":"1","models":[]}"#;
        assert!(Catalog::parse(ver).is_err(), "the version is a number");
    }

    #[test]
    fn the_builtin_catalog_has_no_unknown_keys() {
        let c = Catalog::builtin().expect("builtin");
        assert_eq!(c.unknown_keys(), Vec::<String>::new());
    }

    #[test]
    fn unknown_keys_load_are_named_and_never_written_back() {
        let text = r#"{"version":1,"generated":"2026-11-20","models":[
            {"id":"a","repo":"o/r","kind":"t","size_gb":1,"licence":"mit","add_args":["--x"],
             "sha256_of_everything":"ab\u001b[31m"},
            {"id":"b","repo":"o/s","kind":"t","size_gb":1,"licence":"mit","new\u001bkey":1}]}"#;
        let c = Catalog::parse(text).expect("unknown keys are not an error");
        assert_eq!(
            c.unknown_keys(),
            [
                "unknown key 'generated'",
                "unknown key 'add_args' in entry 'a'",
                "unknown key 'sha256_of_everything' in entry 'a'",
                "unknown key 'new\\u{1b}key' in entry 'b'",
            ]
        );
        assert!(c.unknown_keys().iter().all(|w| !w.contains('\u{1b}')));
        // --list --json is the template for a user file: only the known keys, and it re-parses
        // without a warning.
        let json = serde_json::to_string(&c).expect("json");
        for k in ["generated", "add_args", "sha256_of_everything", "new"] {
            assert!(!json.contains(k), "{k} in {json}");
        }
        let again = Catalog::parse(&json).expect("round trip");
        assert!(again.unknown_keys().is_empty(), "{json}");
        assert_eq!(again.models.len(), 2);
    }
}
