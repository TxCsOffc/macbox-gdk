//! mac: a live settings file, read again while the title runs (the counterpart of DXMT's `live.txt`).
//!
//! The file is `MACBOX_LIVE_FILE` (default `Z:\tmp\macbox-live.txt`, that is `/tmp/macbox-live.txt` on the Mac), one
//! `key value` per line, `#` starts a comment. It is looked at again at most every half second, and only read when
//! its modification time changed; a missing file means no keys. Nothing here costs more than an atomic load when the
//! file has no key a call site asks for.
//!
//! Keys read at any time:
//! - `skip_ps <hex hash> ...`: draws whose pixel shader hash is listed are not recorded.
//! - `skip_vs <hex hash> ...`: the same for the vertex (or mesh) shader hash.
//!
//! - `skip_indirect 1`: indirect draws (ExecuteIndirect that is not a dispatch) are not recorded.
//! - `quad_mask 0|1`: the title's quad sample mask is ignored (0) or honoured (1), from now on.
//!
//! Keys that take effect at the next start: any `MACBOX_<NAME> <value>` line is set as that environment variable
//! when the program starts ([`apply_env`]; the file wins over the launch command), for every switch the code reads
//! once.
//!
//! The hashes are the ones the logs name (`MACBOX_MASK_COUNT=1`, `MACBOX_DRAW_HIST=1`). Use it to find out which
//! draws make a picture: take a pipeline out while the title runs and look. [`value`], [`flag`] and [`text`] let any
//! other switch that is read when it is used (not once at start) follow the file.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::object::This;

/// Whether some `skip_*` key is set (one atomic load for every draw).
static ANY_SKIP: AtomicBool = AtomicBool::new(false);
/// The file's `quad_mask` key: -1 absent, 0 off, 1 on (read on every draw, so an atomic).
static QUAD_MASK: AtomicI8 = AtomicI8::new(-1);
/// Draws left out since the last frame line.
static SKIPPED: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct State {
    values: HashMap<String, String>,
    text: Option<String>,
    last_poll: Option<Instant>,
    skip_ps: HashSet<u64>,
    skip_vs: HashSet<u64>,
    /// The pipeline each list has bound (kept while a `skip_*` key is set).
    lists: HashMap<usize, usize>,
    /// A pipeline's (pixel, vertex or mesh) shader hashes.
    hashes: HashMap<usize, (u64, u64)>,
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    static STATE: Mutex<Option<State>> = Mutex::new(None);
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    poll(state);
    f(state)
}

fn path() -> String {
    std::env::var("MACBOX_LIVE_FILE").unwrap_or_else(|_| r"Z:\tmp\macbox-live.txt".into())
}

fn hashes_of(text: &str) -> HashSet<u64> {
    text.split(|c: char| c.is_whitespace() || c == ',')
        .filter_map(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok())
        .filter(|h| *h != 0)
        .collect()
}

fn poll(state: &mut State) {
    let now = Instant::now();
    if state.last_poll.is_some_and(|t| now.duration_since(t) < Duration::from_millis(500)) {
        return;
    }
    let first = state.last_poll.is_none();
    state.last_poll = Some(now);
    let path = path();
    // The content itself is compared: a modification time is not reliable under Wine.
    let read = std::fs::read_to_string(&path);
    if first && let Err(e) = &read {
        tracing::info!(target: "gdk_gpu::live", "live file {path}: not read ({e}); it is looked at every 0.5 s");
    }
    let text = read.ok();
    if text == state.text && !first {
        return;
    }
    state.text = text.clone();
    let mut values = HashMap::new();
    for line in text.as_deref().unwrap_or("").lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        values.insert(key.to_string(), rest.trim().to_string());
    }
    state.skip_ps = values.get("skip_ps").map(|v| hashes_of(v)).unwrap_or_default();
    state.skip_vs = values.get("skip_vs").map(|v| hashes_of(v)).unwrap_or_default();
    state.hashes.clear();
    QUAD_MASK.store(
        values
            .get("quad_mask")
            .map_or(-1, |v| i8::from(!matches!(v.as_str(), "0" | "off" | "false"))),
        Relaxed,
    );
    let any = !state.skip_ps.is_empty() || !state.skip_vs.is_empty();
    ANY_SKIP.store(any, Relaxed);
    if !any {
        state.lists.clear();
    }
    tracing::info!(
        target: "gdk_gpu::live",
        "live file {path}: {} key(s), {} pixel / {} vertex shader hash(es) skipped",
        values.len(),
        state.skip_ps.len(),
        state.skip_vs.len()
    );
    state.values = values;
}

/// At start: every `MACBOX_*` key of the live file becomes an environment variable of the process (the file wins over
/// the environment it was started with), so any switch the code reads once at start can be set from the file too,
/// without retyping the launch command. Call before any other thread exists and before the first switch is read.
pub fn apply_env() {
    let path = path();
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    let mut applied = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        if key.starts_with("MACBOX_") {
            // SAFETY: called at the very start of `main`, before any other thread exists.
            unsafe { std::env::set_var(key, rest.trim()) };
            applied.push(format!("{key}={}", rest.trim()));
        }
    }
    if !applied.is_empty() {
        eprintln!("live file {path}: set at start: {}", applied.join(" "));
    }
}

/// The file's `quad_mask` key, if it has one.
pub(crate) fn quad_mask() -> Option<bool> {
    match QUAD_MASK.load(Relaxed) {
        -1 => None,
        v => Some(v != 0),
    }
}

/// The raw text of `key`, if the file has it.
#[allow(dead_code)]
pub(crate) fn text(key: &str) -> Option<String> {
    with(|s| s.values.get(key).cloned())
}

/// `key` as a number, `default` when the file does not have it or it is not a number.
#[allow(dead_code)]
pub(crate) fn value(key: &str, default: f32) -> f32 {
    with(|s| s.values.get(key).and_then(|v| v.parse().ok()).unwrap_or(default))
}

/// `key` as an on/off switch: `0`, `off` and `false` are off, any other value on, `default` when absent.
#[allow(dead_code)]
pub(crate) fn flag(key: &str, default: bool) -> bool {
    with(|s| {
        s.values
            .get(key)
            .map_or(default, |v| !matches!(v.as_str(), "0" | "off" | "false"))
    })
}

/// `SetPipelineState`: remembers the pipeline of `list` while a `skip_*` key is set.
pub(crate) fn bind(list: This, pipeline: This) {
    // The file is looked at on every bind too, so a key set while the title runs takes effect.
    with(|s| {
        if ANY_SKIP.load(Relaxed) {
            s.lists.insert(list as usize, pipeline as usize);
        }
    });
}

/// Whether a draw recorded into `list` is left out by `skip_ps` or `skip_vs`.
pub(crate) fn skip_draw(list: This) -> bool {
    if !ANY_SKIP.load(Relaxed) {
        // Cheap path; the file is looked at when pipelines are bound.
        return false;
    }
    let skipped = with(|s| {
        let Some(&pipeline) = s.lists.get(&(list as usize)) else {
            return false;
        };
        let (ps, vs) = *s.hashes.entry(pipeline).or_insert_with(|| {
            let hash = |stages: &[&str]| {
                stages
                    .iter()
                    .find_map(|stage| crate::pipeline::stage_hash(pipeline as This, stage))
                    .unwrap_or(0)
            };
            (hash(&["pixel"]), hash(&["vertex", "mesh"]))
        });
        (ps != 0 && s.skip_ps.contains(&ps)) || (vs != 0 && s.skip_vs.contains(&vs))
    });
    if skipped {
        SKIPPED.fetch_add(1, Relaxed);
    }
    skipped
}

/// At the frame line: how many draws the live file left out since the last one.
pub(crate) fn log(frames: f64) {
    let skipped = SKIPPED.swap(0, Relaxed);
    if skipped != 0 {
        tracing::info!(
            target: "gdk_gpu::live",
            "live file: {:.1} draws/frame left out by skip_ps / skip_vs",
            skipped as f64 / frames.max(1.0)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::hashes_of;

    #[test]
    fn hashes_are_hex_words_split_by_space_or_comma() {
        let h = hashes_of("d2ab1fbdac212672, 0x5A8D 0 zz");
        assert!(h.contains(&0xd2ab_1fbd_ac21_2672));
        assert!(h.contains(&0x5a8d));
        assert_eq!(h.len(), 2);
    }
}
