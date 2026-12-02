//! `rv list` and `rv ps`.

use serde_json::Value;

use crate::ctx::Ctx;
use crate::format::table;
use crate::metrics::{self, Sample};
use crate::order;

/// Raw fetch of the registry. No "missing key" messaging: that is the caller's
/// job (`list` and `ps` word the same condition differently). `None` silently
/// when there is no key to try; prints and returns `None` when a key was sent
/// but the call still failed, since that is a real, distinct error.
fn fetch_admin_models(ctx: &Ctx) -> Option<Vec<Value>> {
    if !ctx.res.admin_usable() {
        return None;
    }
    let r = ctx.api.get("/v1/admin/models");
    if let Some(models) = r
        .json()
        .filter(|_| r.code == Some(200))
        .and_then(|b| b.get("models"))
        .and_then(Value::as_array)
    {
        if r.json()
            .is_some_and(|b| b["server"]["gpu_poisoned"].as_bool().unwrap_or(false))
        {
            eprintln!(
                "{}",
                ctx.style.red(
                    "GPU CONTEXT POISONED — an earlier out-of-resources failure wedged the GPU; \
                     every GPU model below is unusable and loads/unloads are refused. \
                     Restart the server (graceful stop) to recover."
                )
            );
        }
        return Some(models.clone());
    }
    eprintln!(
        "{}",
        ctx.style.red(&format!(
            "error: could not reach /v1/admin/models — {}",
            r.err.unwrap_or_else(|| crate::commands::code_text(r.code))
        ))
    );
    None
}

fn s<'a>(m: &'a Value, k: &str) -> &'a str {
    m.get(k).and_then(Value::as_str).unwrap_or("?")
}

fn gb(m: &Value, k: &str) -> String {
    format!("{:.1} GB", m.get(k).and_then(Value::as_f64).unwrap_or(0.0))
}

/// The memory-budget cell: on a CPU placement the figure is a system-RAM
/// budget, not VRAM, so say so (0.8.3, F6).
pub(crate) fn mem_cell(device: &str, gb_text: String) -> String {
    if device.eq_ignore_ascii_case("cpu") {
        format!("{gb_text} (RAM)")
    } else {
        gb_text
    }
}

/// The memory-held cell beside the configured budget (r092-rp item 6): what a loaded model holds
/// on its device, from the admin fields the server already reports.
///
/// - `gpu_memory_estimate_gb` (measured across the load, whole KV pool included) is shown
///   whenever the server reports it, in any state — it reports it only for a loaded model.
/// - Else the weights measured at the last load plus the booked KV pool (`vram_measured_mib` +
///   `kv_pool_mib`, marked `~`), but only for a `ready` model or one that still books a pool
///   (`kv_pool_mib > 0`): `vram_measured_mib` outlives the load, so for any other state
///   (`unavailable …` after an unload, `not_loaded`, evicting) it is stale (review m2).
/// - `-` otherwise, and for a model with no measurement (a CPU model, an unmeasured load, a
///   non-Linux server).
pub(crate) fn held_cell(m: &Value) -> String {
    if let Some(est) = m.get("gpu_memory_estimate_gb").and_then(Value::as_f64) {
        return format!("{est:.1} GB");
    }
    let pool = m.get("kv_pool_mib").and_then(Value::as_u64).unwrap_or(0);
    if s(m, "state") != "ready" && pool == 0 {
        return "-".to_owned();
    }
    match m.get("vram_measured_mib").and_then(Value::as_u64) {
        Some(weights) => {
            #[allow(clippy::cast_precision_loss)] // far below 2^52 MiB
            let total = weights.saturating_add(pool) as f64 / 1024.0;
            format!("{total:.1} GB~")
        }
        None => "-".to_owned(),
    }
}

/// The context-limit cell: `max_prompt_tokens` as a plain number below 10,000,
/// else rounded thousands with `k`. `*` marks a limit that follows free device
/// memory (`device_headroom`), `~` an estimate (legacy gate), and a trailing `!` a vision
/// model that has admitted image requests whose images the limit did not count
/// (`kv_admission_low_confidence`, F2-S-5). `-` when unknown.
pub(crate) fn ctx_cell(m: &Value) -> String {
    let n = m
        .get("max_prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if n == 0 {
        return "-".to_owned();
    }
    let mut out = if n < 10_000 {
        n.to_string()
    } else {
        format!("{}k", (n + 500) / 1000)
    };
    if m.get("limit_clamped_by").and_then(Value::as_str) == Some("device_headroom") {
        out.push('*');
    } else if m.get("kv_gate_mode").and_then(Value::as_str) == Some("legacy") {
        out.push('~');
    }
    if m.get("kv_admission_low_confidence")
        .and_then(Value::as_bool)
        == Some(true)
    {
        out.push('!');
    }
    out
}

/// The KV pool cell: GiB with the whole MiB the server booked (`1.21 GiB (1239 MiB)`), from the
/// admin `kv_pool_mib`; the old one-decimal `cache_size_gb` figure when the server does not report
/// it, and `-` for a model with no pool.
pub(crate) fn kv_pool_cell(m: &Value) -> String {
    match m.get("kv_pool_mib").and_then(Value::as_u64) {
        Some(0) => "-".to_owned(),
        #[allow(clippy::cast_precision_loss)] // a pool is far below 2^52 MiB
        Some(mib) => format!("{:.2} GiB ({mib} MiB)", mib as f64 / 1024.0),
        None => gb(m, "cache_size_gb"),
    }
}

/// The KV-cache precision cell, e.g. `u4 (auto)`; `-` when not reported.
pub(crate) fn kv_prec_cell(m: &Value) -> String {
    let Some(prec) = m.get("kv_cache_precision").and_then(Value::as_str) else {
        return "-".to_owned();
    };
    let tag = match m.get("kv_precision_source").and_then(Value::as_str) {
        Some("auto_rule") => " (auto)",
        Some("global") => " (global)",
        Some("per_model") => " (model)",
        Some("ir_hint") => " (ir)",
        _ => "",
    };
    format!("{prec}{tag}")
}

/// `running/waiting/max` on the model's current `device`, or `n/a` unless all three metrics exist.
fn req_triplet(rows: &[Sample], model: &str, device: Option<&str>) -> String {
    let get = |name| metrics::by_model_on_device(rows, name, model, device);
    match (
        get("rustedvino_requests_running"),
        get("rustedvino_requests_waiting"),
        get("rustedvino_requests_max"),
    ) {
        #[allow(clippy::cast_possible_truncation)]
        (Some(r), Some(w), Some(m)) => format!("{}/{}/{}", r as i64, w as i64, m as i64),
        _ => "n/a".into(),
    }
}

/// The KV% cell. `n/a` when the percent metric is missing, and also when the
/// server says the reading is not measurable for this model
/// (`rustedvino_kv_cache_usage_supported == 0`, e.g. the VLM engine): that
/// percent is a permanent `0` that cannot be told from an empty pool (C21). A
/// server without the `supported` series keeps the plain reading. Both read the model's current
/// `device` ([`metrics::by_model_on_device`]).
fn kv_percent(rows: &[Sample], model: &str, device: Option<&str>) -> String {
    let get = |name| metrics::by_model_on_device(rows, name, model, device);
    // A 0/1 gauge: compare against the midpoint, not with float equality.
    if get("rustedvino_kv_cache_usage_supported").is_some_and(|v| v < 0.5) {
        return "n/a".into();
    }
    get("rustedvino_kv_cache_usage_percent").map_or_else(|| "n/a".into(), |kv| format!("{kv:.0}%"))
}

/// The device a model's metric cells read: its admin-list `device`, else the device of its only
/// `rustedvino_model_loaded == 1` series (as `rv metrics` does), else `None`.
fn cell_device(rows: &[Sample], model: &str, admin_device: Option<&str>) -> Option<String> {
    admin_device
        .filter(|d| !d.is_empty() && *d != "?")
        .map(str::to_owned)
        .or_else(|| crate::commands::metrics::sole_loaded_device(rows, model))
}

/// The manifest `rv-pull` keeps in each model folder it fills (`complete: true` once every file
/// is verified). rv only reads it; the format belongs to rv-pull.
pub const PULL_MANIFEST: &str = ".rv-pull.json";

/// For a model folder that `rv-pull` started but did not finish (its manifest is not
/// `complete: true`, or cannot be read): what to put after `rv pull` to continue it — the repo,
/// plus `--revision <r>` when the manifest's `requested_revision` is a branch or tag, i.e.
/// neither `main` nor the folder's own commit (`sha`) (empty when the repo is unknown). `None`
/// for a finished pull or a folder rv-pull did not make.
///
/// A typed branch or tag is repeated because a bare rerun asks for the catalog's pin (or
/// `main`), which rv-pull refuses when the folder holds another commit. A `main` start and a
/// full-sha start (a catalog pin, or a typed sha) are left bare: an ordinary interrupted
/// curated pull continues with the bare command, no 40-character sha is shown that the user
/// never typed, and when a pin has moved on, rv-pull's refusal names the working command.
#[must_use]
pub fn incomplete_pull(folder: &std::path::Path) -> Option<String> {
    let path = folder.join(PULL_MANIFEST);
    // Present but unreadable (permissions, a directory, a dangling link) counts as incomplete.
    std::fs::symlink_metadata(&path).ok()?;
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let v: Option<Value> = serde_json::from_str(&text).ok();
    let complete = v
        .as_ref()
        .and_then(|v| v.get("complete"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if complete {
        return None;
    }
    let quote = crate::commands::pull::shell_quote;
    let Some(repo) = v
        .as_ref()
        .and_then(|v| v.get("repo"))
        .and_then(Value::as_str)
        .filter(|r| quote(r) == *r)
    else {
        return Some(String::new());
    };
    let field = |k: &str| v.as_ref().and_then(|v| v.get(k)).and_then(Value::as_str);
    let sha = field("sha");
    let revision =
        field("requested_revision").filter(|r| !r.is_empty() && *r != "main" && Some(*r) != sha);
    Some(match revision {
        // Quoted for the shell; a revision with control characters is never echoed.
        Some(r) if !r.chars().any(char::is_control) => format!("{repo} --revision {}", quote(r)),
        Some(_) => format!("{repo} --revision <revision>"),
        None => repo.to_owned(),
    })
}

/// The POLICY cell of a registered row, plus the half-pulled mark when its folder is one.
fn policy_cell(ctx: &Ctx, id: &str, models_path: &std::path::Path) -> String {
    let mut policy = ctx.policy_flags(id);
    if let Some(r) = (!id.is_empty())
        .then(|| incomplete_pull(&models_path.join(id)))
        .flatten()
    {
        if !policy.is_empty() {
            policy.push_str(", ");
        }
        policy.push_str(&incomplete_mark(&r));
    }
    policy
}

/// The `rv list` mark for a half-pulled folder.
fn incomplete_mark(repo: &str) -> String {
    let what = if repo.is_empty() { "<name>" } else { repo };
    format!("incomplete — rerun `rv pull {what}`")
}

/// `rv list --json`. `on_disk_incomplete`: the `on_disk` folders that are half-pulled.
fn print_list_json(
    registered: Option<&Vec<Value>>,
    disk_dirs: Option<&Vec<String>>,
    models_path: &std::path::Path,
) {
    let half: Option<Vec<&String>> = disk_dirs.map(|ds| {
        ds.iter()
            .filter(|d| incomplete_pull(&models_path.join(d)).is_some())
            .collect()
    });
    let v = serde_json::json!({
        "registered": registered,
        "on_disk": disk_dirs,
        "on_disk_incomplete": half,
    });
    println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
}

/// `rv list`'s registered-model table: kind then id ([`order::sort_values`]), POLICY with the
/// half-pulled mark ([`policy_cell`]).
fn print_registered(ctx: &Ctx, reg: &[Value], models_path: &std::path::Path) {
    let st = ctx.style;
    let mut sorted: Vec<&Value> = reg.iter().collect();
    order::sort_values(&mut sorted);
    let rows: Vec<Vec<String>> = sorted
        .iter()
        .map(|m| {
            let id = s(m, "id");
            let policy = policy_cell(ctx, id, models_path);
            vec![
                id.to_owned(),
                s(m, "state").to_owned(),
                s(m, "device").to_owned(),
                mem_cell(s(m, "device"), gb(m, "vram_gb")),
                held_cell(m),
                s(m, "kind").to_owned(),
                policy,
            ]
        })
        .collect();
    println!("{}", st.bold(&format!("{} model(s) registered", reg.len())));
    print!(
        "{}",
        table(
            st,
            &["ID", "STATE", "DEVICE", "VRAM", "HELD", "KIND", "POLICY"],
            &rows,
            Some(1)
        )
    );
}

/// Runs `rv list`: the registry (needs an admin key) beside a local scan of
/// `models_dir` (needs none). Neither alone answers "what is available".
#[must_use]
pub fn list(ctx: &Ctx) -> i32 {
    ctx.warn_if_open();
    let registered = fetch_admin_models(ctx);
    let disk_dirs = ctx.list_model_dirs();
    let st = ctx.style;
    let models_path = std::path::Path::new(ctx.res.models_dir.as_deref().unwrap_or(""));
    let incomplete = |d: &str| incomplete_pull(&models_path.join(d));

    if ctx.json {
        print_list_json(registered.as_ref(), disk_dirs.as_ref(), models_path);
        return i32::from(registered.is_none() && disk_dirs.is_none());
    }

    let reg_ids: Vec<&str> = registered
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|m| s(m, "id"))
        .collect();
    if let Some(reg) = &registered {
        print_registered(ctx, reg, models_path);
    } else {
        println!(
            "{} registered-model state unavailable (no admin key) — showing on-disk directories \
             only, load state unknown for all of them",
            st.warn()
        );
    }

    println!();
    let models_dir = ctx.res.models_dir.as_deref().unwrap_or("");
    let mark = |d: &str| {
        incomplete(d).map_or_else(String::new, |r| {
            format!("  {}", st.yellow(&incomplete_mark(&r)))
        })
    };
    if let Some(dirs) = &disk_dirs {
        if registered.is_some() {
            let mut unregistered: Vec<&String> = dirs
                .iter()
                .filter(|d| !reg_ids.contains(&d.as_str()))
                .collect();
            unregistered.sort_by(|a, b| order::cmp_ids(a, b));
            println!(
                "{}{}",
                st.bold(&format!(
                    "{} more on disk, not registered",
                    unregistered.len()
                )),
                st.dim(&format!("  ({models_dir})"))
            );
            for d in &unregistered {
                println!("  {d}{}", mark(d));
            }
            if unregistered.is_empty() {
                println!(
                    "{}",
                    st.dim("  (every directory under models_dir is already registered)")
                );
            }
        } else {
            let noun = if dirs.len() == 1 { "y" } else { "ies" };
            println!(
                "{}{}",
                st.bold(&format!("{} model director{noun} on disk", dirs.len())),
                st.dim(&format!("  ({models_dir})"))
            );
            let mut sorted: Vec<&String> = dirs.iter().collect();
            sorted.sort_by(|a, b| order::cmp_ids(a, b));
            for d in sorted {
                println!("  {d}{}", mark(d));
            }
        }
    } else {
        println!(
            "{} models_dir unknown or unreadable — couldn't read 'models_dir' from {}, or the \
             path doesn't exist",
            st.warn(),
            ctx.res.config_file.display()
        );
    }
    i32::from(registered.is_none() && disk_dirs.is_none())
}

/// Runs `rv ps`: loaded (`ready`) models with live KV and request load.
#[must_use]
pub fn ps(ctx: &Ctx) -> i32 {
    if !ctx.require_admin_key() {
        return 1;
    }
    let Some(all) = fetch_admin_models(ctx) else {
        return 1;
    };
    let mut ready: Vec<Value> = all
        .into_iter()
        // A GPU model on a poisoned context ("unavailable (gpu_poisoned)") is still
        // resident in VRAM, so it stays in the table; the state column says why.
        .filter(|m| s(m, "state") == "ready" || s(m, "state").starts_with("unavailable"))
        .collect();
    let rows_m = ctx
        .api
        .get("/metrics")
        .body
        .and_then(|b| b.text().map(metrics::parse))
        .unwrap_or_default();
    if ctx.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&ready).unwrap_or_default()
        );
        return 0;
    }
    // After the `--json` print: that keeps the server's order.
    order::sort_models(&mut ready, |m| {
        (
            m.get("kind").and_then(Value::as_str),
            m.get("id").and_then(Value::as_str).unwrap_or(""),
        )
    });
    let rows: Vec<Vec<String>> = ready
        .iter()
        .map(|m| {
            let id = s(m, "id");
            let (kv, req) = load_cells(&rows_m, id, Some(s(m, "device")));
            vec![
                id.to_owned(),
                s(m, "device").to_owned(),
                s(m, "kind").to_owned(),
                mem_cell(s(m, "device"), gb(m, "vram_gb")),
                held_cell(m),
                kv_pool_cell(m),
                ctx_cell(m),
                kv_prec_cell(m),
                kv,
                req,
                ctx.policy_flags(id),
            ]
        })
        .collect();
    println!(
        "{}",
        ctx.style.bold(&format!("{} model(s) loaded", ready.len()))
    );
    print!(
        "{}",
        table(
            ctx.style,
            &[
                "ID",
                "DEVICE",
                "KIND",
                "VRAM",
                "HELD",
                "KV POOL",
                "CTX",
                "KV PREC",
                "KV%",
                "RUN/WAIT/MAX",
                "POLICY"
            ],
            &rows,
            None
        )
    );
    0
}

/// Per-model request/KV cells shared with `status`, read on the model's current device:
/// `admin_device` (the admin list's `device`; `None` or `?` when unknown), else the device of its
/// only loaded series.
#[must_use]
pub fn load_cells(rows: &[Sample], model: &str, admin_device: Option<&str>) -> (String, String) {
    let device = cell_device(rows, model, admin_device);
    (
        kv_percent(rows, model, device.as_deref()),
        req_triplet(rows, model, device.as_deref()),
    )
}

#[cfg(test)]
mod mem_cell_tests {
    use super::{held_cell, mem_cell};

    #[test]
    fn cpu_budget_is_labelled_ram() {
        assert_eq!(mem_cell("CPU", "3.3 GB".into()), "3.3 GB (RAM)");
        assert_eq!(mem_cell("GPU.1", "3.3 GB".into()), "3.3 GB");
    }

    /// r092-rp item 6: HELD = the measured estimate (pool included); else weights + booked
    /// pool, marked `~`; `-` when not loaded or not measured. The live examples from the plan:
    /// qwen3.5-4b budget 4.0 GB holding 9.4 GB, e5 3.5 GB holding 0.55 GB.
    #[test]
    fn held_shows_measured_memory_beside_the_budget() {
        let m = |v: serde_json::Value| held_cell(&v);
        assert_eq!(
            m(serde_json::json!({"state": "ready", "vram_gb": 4.0,
                "gpu_memory_estimate_gb": 9.4, "vram_measured_mib": 3000, "kv_pool_mib": 6000})),
            "9.4 GB"
        );
        assert_eq!(
            m(serde_json::json!({"state": "ready", "gpu_memory_estimate_gb": 0.55})),
            "0.6 GB"
        );
        assert_eq!(
            m(
                serde_json::json!({"state": "ready", "vram_measured_mib": 3072, "kv_pool_mib": 6553})
            ),
            "9.4 GB~"
        );
        assert_eq!(
            m(serde_json::json!({"state": "ready", "vram_measured_mib": 512})),
            "0.5 GB~"
        );
        assert_eq!(
            m(serde_json::json!({"state": "unavailable (gpu_poisoned)",
                "gpu_memory_estimate_gb": 2.0})),
            "2.0 GB"
        );
        assert_eq!(m(serde_json::json!({"state": "ready"})), "-", "unmeasured");
        assert_eq!(
            m(serde_json::json!({"state": "not_loaded", "vram_measured_mib": 3072})),
            "-",
            "a stale measurement of an evicted model is not shown"
        );
        // Review m2: an unavailable model after its unload keeps a stale `vram_measured_mib`
        // and books no pool — not shown; one that still books a pool is shown.
        assert_eq!(
            m(serde_json::json!({"state": "unavailable (gpu_poisoned)",
                "vram_measured_mib": 3072, "kv_pool_mib": 0})),
            "-",
            "a stale measurement of an unloaded unavailable model is not shown"
        );
        assert_eq!(
            m(serde_json::json!({"state": "unavailable (gpu_poisoned)",
                "vram_measured_mib": 3072, "kv_pool_mib": 1024})),
            "4.0 GB~"
        );
        // The estimate is shown in any state the server reports it in.
        for state in ["stalled", "evicting", "loading"] {
            assert_eq!(
                m(serde_json::json!({"state": state, "gpu_memory_estimate_gb": 7.25})),
                "7.2 GB",
                "{state}"
            );
        }
    }
}

#[cfg(test)]
mod kv_cell_tests {
    use super::{ctx_cell, kv_percent, kv_pool_cell, kv_prec_cell, load_cells};
    use crate::metrics;
    use serde_json::json;

    /// C21: an unmeasurable pool reads `n/a`, not `0%`; a measurable one keeps
    /// its percentage; a server without the `supported` series keeps the reading.
    #[test]
    fn kv_percent_is_na_when_unsupported() {
        let rows = metrics::parse(
            "rustedvino_kv_cache_usage_percent{model=\"vlm\",device=\"GPU\",kind=\"vlm\"} 0\n\
             rustedvino_kv_cache_usage_supported{model=\"vlm\",device=\"GPU\",kind=\"vlm\"} 0\n\
             rustedvino_kv_cache_usage_percent{model=\"cb\",device=\"GPU\",kind=\"text_gen\"} 23.8\n\
             rustedvino_kv_cache_usage_supported{model=\"cb\",device=\"GPU\",kind=\"text_gen\"} 1\n\
             rustedvino_kv_cache_usage_percent{model=\"old\"} 7\n",
        );
        assert_eq!(kv_percent(&rows, "vlm", None), "n/a");
        assert_eq!(kv_percent(&rows, "cb", None), "24%");
        assert_eq!(kv_percent(&rows, "cb", Some("GPU")), "24%");
        assert_eq!(kv_percent(&rows, "old", None), "7%");
        assert_eq!(kv_percent(&rows, "old", Some("GPU")), "7%");
        assert_eq!(kv_percent(&rows, "absent", None), "n/a");
    }

    /// A model that moved CPU → `GPU.0`: the server keeps the CPU series (listed first here, so a
    /// first-match read would show it). Round LFO P4.
    const MOVED: &str = "\
rustedvino_model_loaded{model=\"m\",device=\"CPU\",kind=\"text_gen\"} 0\n\
rustedvino_model_loaded{model=\"m\",device=\"GPU.0\",kind=\"text_gen\"} 1\n\
rustedvino_kv_cache_usage_percent{model=\"m\",device=\"CPU\",kind=\"text_gen\"} 81\n\
rustedvino_kv_cache_usage_supported{model=\"m\",device=\"CPU\",kind=\"text_gen\"} 1\n\
rustedvino_kv_cache_usage_percent{model=\"m\",device=\"GPU.0\",kind=\"text_gen\"} 12\n\
rustedvino_kv_cache_usage_supported{model=\"m\",device=\"GPU.0\",kind=\"text_gen\"} 1\n\
rustedvino_requests_running{model=\"m\",device=\"CPU\",kind=\"text_gen\"} 0\n\
rustedvino_requests_waiting{model=\"m\",device=\"CPU\",kind=\"text_gen\"} 0\n\
rustedvino_requests_max{model=\"m\",device=\"CPU\",kind=\"text_gen\"} 4\n\
rustedvino_requests_running{model=\"m\",device=\"GPU.0\",kind=\"text_gen\"} 3\n\
rustedvino_requests_waiting{model=\"m\",device=\"GPU.0\",kind=\"text_gen\"} 1\n\
rustedvino_requests_max{model=\"m\",device=\"GPU.0\",kind=\"text_gen\"} 16\n";

    #[test]
    fn two_devices_the_current_device_picks_the_cells() {
        let rows = metrics::parse(MOVED);
        assert_eq!(
            load_cells(&rows, "m", Some("GPU.0")),
            ("12%".to_owned(), "3/1/16".to_owned())
        );
        assert_eq!(
            load_cells(&rows, "m", Some("CPU")),
            ("81%".to_owned(), "0/0/4".to_owned())
        );
        // No admin device: the only `model_loaded == 1` series names it.
        assert_eq!(
            load_cells(&rows, "m", None),
            ("12%".to_owned(), "3/1/16".to_owned())
        );
        assert_eq!(
            load_cells(&rows, "m", Some("?")),
            ("12%".to_owned(), "3/1/16".to_owned())
        );
    }

    #[test]
    fn two_devices_without_a_series_on_the_current_one_read_na() {
        let rows = metrics::parse(MOVED);
        // Just moved to GPU.1, nothing exported there yet: not the old devices' figures.
        assert_eq!(
            load_cells(&rows, "m", Some("GPU.1")),
            ("n/a".to_owned(), "n/a".to_owned())
        );
        // Unknown current device and two loaded series: ambiguous, so `n/a`, never one at random.
        let both = metrics::parse(&MOVED.replace(
            "model_loaded{model=\"m\",device=\"CPU\",kind=\"text_gen\"} 0",
            "model_loaded{model=\"m\",device=\"CPU\",kind=\"text_gen\"} 1",
        ));
        assert_eq!(
            load_cells(&both, "m", None),
            ("n/a".to_owned(), "n/a".to_owned())
        );
    }

    #[test]
    fn kv_pool_shows_gib_and_mib() {
        assert_eq!(
            kv_pool_cell(&json!({"kv_pool_mib": 1239})),
            "1.21 GiB (1239 MiB)"
        );
        assert_eq!(kv_pool_cell(&json!({"kv_pool_mib": 0})), "-");
        assert_eq!(kv_pool_cell(&json!({"cache_size_gb": 2.0})), "2.0 GB");
    }

    #[test]
    fn ctx_formats() {
        assert_eq!(ctx_cell(&json!({})), "-");
        assert_eq!(ctx_cell(&json!({"max_prompt_tokens": 0})), "-");
        assert_eq!(ctx_cell(&json!({"max_prompt_tokens": 4096})), "4096");
        assert_eq!(ctx_cell(&json!({"max_prompt_tokens": 10000})), "10k");
        assert_eq!(ctx_cell(&json!({"max_prompt_tokens": 193_116})), "193k");
        assert_eq!(ctx_cell(&json!({"max_prompt_tokens": 86381})), "86k");
        // F2-S-5: images admitted uncounted mark the cell, after the headroom mark.
        assert_eq!(
            ctx_cell(
                &json!({"max_prompt_tokens": 86381, "limit_clamped_by": "device_headroom",
                             "kv_admission_low_confidence": true})
            ),
            "86k*!"
        );
        assert_eq!(ctx_cell(&json!({"max_prompt_tokens": 104_500})), "105k");
    }

    #[test]
    fn ctx_flags() {
        let hr = json!({"max_prompt_tokens": 104_500, "limit_clamped_by": "device_headroom"});
        assert_eq!(ctx_cell(&hr), "105k*");
        let lg = json!({"max_prompt_tokens": 27_000, "kv_gate_mode": "legacy"});
        assert_eq!(ctx_cell(&lg), "27k~");
        let pool = json!({"max_prompt_tokens": 27_000, "limit_clamped_by": "pool", "kv_gate_mode": "exact"});
        assert_eq!(ctx_cell(&pool), "27k");
    }

    #[test]
    fn kv_prec_formats() {
        let c = |p: &str, s: &str| {
            kv_prec_cell(&json!({"kv_cache_precision": p, "kv_precision_source": s}))
        };
        assert_eq!(c("u4", "auto_rule"), "u4 (auto)");
        assert_eq!(c("i8", "global"), "i8 (global)");
        assert_eq!(c("f16", "ir_hint"), "f16 (ir)");
        assert_eq!(c("u4", "per_model"), "u4 (model)");
        assert_eq!(c("auto", "passthrough"), "auto");
        assert_eq!(kv_prec_cell(&json!({"kv_cache_precision": "i8"})), "i8");
        assert_eq!(kv_prec_cell(&json!({})), "-");
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)] // fixtures: a failed setup should fail the test loudly
mod pull_mark_tests {
    use super::{PULL_MANIFEST, incomplete_mark, incomplete_pull};

    #[test]
    fn half_pulled_folders_are_told_from_finished_and_hand_made_ones() {
        let d = tempfile::tempdir().expect("tempdir");
        let f = |name: &str, manifest: Option<&str>| {
            let p = d.path().join(name);
            std::fs::create_dir(&p).expect("mkdir");
            if let Some(m) = manifest {
                std::fs::write(p.join(PULL_MANIFEST), m).expect("manifest");
            }
            p
        };
        let half = f("half", Some(r#"{"repo":"o/r","complete":false}"#));
        let done = f("done", Some(r#"{"repo":"o/r","complete":true}"#));
        let hand = f("hand", None);
        let broken = f("broken", Some(""));
        let odd = f("odd", Some(r#"{"repo":"o/r; rm -rf ~","complete":false}"#));
        assert_eq!(incomplete_pull(&half).as_deref(), Some("o/r"));
        assert_eq!(incomplete_pull(&done), None);
        assert_eq!(incomplete_pull(&hand), None);
        assert_eq!(incomplete_pull(&broken).as_deref(), Some(""));
        let unreadable = f("unreadable", None);
        std::fs::create_dir(unreadable.join(PULL_MANIFEST)).expect("dir as manifest");
        assert_eq!(
            incomplete_pull(&unreadable).as_deref(),
            Some(""),
            "read error"
        );
        assert_eq!(
            incomplete_pull(&odd).as_deref(),
            Some(""),
            "never echo an unsafe repo"
        );
        // A pinned (or typed full-sha) start: requested == the folder's sha, the bare command.
        let pinned = f(
            "pinned",
            Some(
                r#"{"repo":"o/r","requested_revision":"f864c6106efb6c7f7b4ef274a78a98e37210dddd",
                "sha":"f864c6106efb6c7f7b4ef274a78a98e37210dddd","complete":false}"#,
            ),
        );
        assert_eq!(incomplete_pull(&pinned).as_deref(), Some("o/r"));
        // A typed branch or tag is repeated.
        let branch = f(
            "branch",
            Some(
                r#"{"repo":"o/r","requested_revision":"v2",
                "sha":"f864c6106efb6c7f7b4ef274a78a98e37210dddd","complete":false}"#,
            ),
        );
        assert_eq!(
            incomplete_pull(&branch).as_deref(),
            Some("o/r --revision v2")
        );
        let main = f(
            "main",
            Some(r#"{"repo":"o/r","requested_revision":"main","complete":false}"#),
        );
        assert_eq!(incomplete_pull(&main).as_deref(), Some("o/r"));
        let spaced = f(
            "spaced",
            Some(r#"{"repo":"o/r","requested_revision":"v 2","complete":false}"#),
        );
        assert_eq!(
            incomplete_pull(&spaced).as_deref(),
            Some("o/r --revision 'v 2'")
        );
        let nasty = f(
            "nasty",
            Some(r#"{"repo":"o/r","requested_revision":"v\u001b[2J","complete":false}"#),
        );
        assert_eq!(
            incomplete_pull(&nasty).as_deref(),
            Some("o/r --revision <revision>")
        );
        assert_eq!(incomplete_mark("o/r"), "incomplete — rerun `rv pull o/r`");
        assert_eq!(
            incomplete_mark("o/r --revision v2"),
            "incomplete — rerun `rv pull o/r --revision v2`"
        );
        assert_eq!(incomplete_mark(""), "incomplete — rerun `rv pull <name>`");
    }
}
