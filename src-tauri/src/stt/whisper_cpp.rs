//! The default engine: whisper.cpp through `whisper-rs`, running locally.
//!
//! Local is the right default here. Audio never leaves the machine, it is continuous, and the
//! lag is invisible because the user reads the transcript as scrollback rather than waiting on
//! it — which is what buys the six-second window [`WINDOW_MS`] needs to be accurate. The model
//! is fetched once on first use into the app data dir.
// The model catalog and the segment rules are consumed by the inference path, which is behind
// the `whisper` feature. Without it they are still compiled and tested, just unused.
#![cfg_attr(not(feature = "whisper"), allow(dead_code))]

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use super::vad::{VadConfig, VadSegmenter, PAUSE_DEFAULT_MS, PAUSE_MAX_MS, PAUSE_MIN_MS};
use super::window::{Chunk, OVERLAP_MS, WINDOW_MS};
use super::{EventSink, Feed, Intake, Running, SttConfig, SttEngine};

/// Where the quantized ggml models live. Verified file names, not guessed.
const MODEL_BASE_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";

pub const DEFAULT_MODEL: &str = "base.en";

/// One entry per choice in the "Whisper model" dropdown. Sizes are the real download sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Model {
    /// Stored in settings.
    pub id: &'static str,
    /// The quantized ggml file this maps to.
    pub file: &'static str,
    pub bytes: u64,
    pub note: &'static str,
}

pub const MODELS: &[Model] = &[
    Model {
        id: "tiny.en",
        file: "ggml-tiny.en-q5_1.bin",
        bytes: 32_166_155,
        note: "Fastest, least accurate. Fine on an older laptop.",
    },
    Model {
        id: "base.en",
        file: "ggml-base.en-q5_1.bin",
        bytes: 59_721_011,
        note: "The default: the most accurate of the three that still keeps up.",
    },
    Model {
        id: "small.en",
        file: "ggml-small.en-q5_1.bin",
        bytes: 190_098_681,
        note: "Noticeably better on accents; needs a recent CPU to keep up.",
    },
];

pub fn model(id: &str) -> Result<&'static Model, String> {
    MODELS.iter().find(|model| model.id == id).ok_or_else(|| {
        let known: Vec<&str> = MODELS.iter().map(|m| m.id).collect();
        format!(
            "\"{id}\" isn't a Whisper model TableSide AI knows. Pick one of: {}.",
            known.join(", ")
        )
    })
}

/// Where the model is downloaded from.
pub fn download_url(model: &Model) -> String {
    format!("{MODEL_BASE_URL}/{}", model.file)
}

/// Where it is cached. Relative to the app data dir, which Tauri resolves per platform.
pub fn model_path(model: &Model) -> String {
    format!("models/{}", model.file)
}

/// Text for the progress toast, so the user knows why the first session is slow.
pub fn download_notice(model: &Model) -> String {
    format!(
        "Downloading the {} speech model ({} MB). This happens once.",
        model.id,
        model.bytes / 1_000_000
    )
}

/// How many words back to look for a repeat. Half a second of speech is a handful of words;
/// searching further invites a false match on an ordinary repetition like "yes, yes".
const MAX_REPEAT_WORDS: usize = 10;

/// Words as the comparison sees them: lowercase, no punctuation. "Bridges." and "bridges"
/// are the same word said twice, and the model is not consistent about the full stop.
fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|word| {
            word.chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

/// The part of `text` that was not already said at the end of `previous`.
///
/// Windows overlap by half a second, so the model re-transcribes that tail and a window's text
/// usually opens by repeating how the last one ended. This drops the longest such repeat and
/// returns what is left, or `None` when the window said nothing new.
///
/// This replaced a timestamp test (`segment_start_ms >= overlap_ms`), which looked reasonable
/// and was wrong: whisper's segment timestamps are relative to the window it was given, so a
/// segment covering a whole window starts at ~0 ms. Every window after the first was therefore
/// inside the overlap and thrown away, and a 10-second recording transcribed to its first two
/// seconds. Only a run against real audio showed it.
pub fn strip_repeat(previous: &str, text: &str) -> Option<String> {
    let new_words: Vec<&str> = text.split_whitespace().collect();
    if new_words.is_empty() {
        return None;
    }

    let previous_norm = words(previous);
    let new_norm = words(text);
    let reach = MAX_REPEAT_WORDS.min(previous_norm.len()).min(new_norm.len());

    // Longest first: "the second sentence" beats "the".
    let mut repeated = 0;
    for len in (1..=reach).rev() {
        if previous_norm[previous_norm.len() - len..] == new_norm[..len] {
            repeated = len;
            break;
        }
    }

    if repeated == 0 {
        return Some(text.trim().to_string());
    }

    // `words` drops punctuation-only tokens, so walk the original words to skip the same count.
    let mut skipped = 0;
    let mut rest = Vec::new();
    for word in new_words {
        if skipped < repeated && !words(word).is_empty() {
            skipped += 1;
            continue;
        }
        if skipped >= repeated {
            rest.push(word);
        }
    }

    let rest = rest.join(" ").trim().to_string();
    (!rest.is_empty()).then_some(rest)
}

/// Remembers what a lane last said, so [`strip_repeat`] has something to compare against.
/// One per speaker: the two streams are transcribed independently.
#[derive(Debug, Default)]
pub struct Dedup {
    previous: String,
}

impl Dedup {
    /// The new part of this window's text, or `None` if it only repeated the last one.
    pub fn accept(&mut self, text: &str) -> Option<String> {
        let fresh = strip_repeat(&self.previous, text)?;
        // Compare the next window against this whole window, not just the part kept: the
        // repeat it opens with is of what the model said, not of what we chose to emit.
        self.previous = text.trim().to_string();
        Some(fresh)
    }

    /// Replaces history without stripping words — used when a chunk starts after a clean
    /// silence pause (zero overlap), so genuine repeated opening words aren't dropped.
    pub fn observe(&mut self, text: &str) {
        self.previous = text.trim().to_string();
    }
}

/// Downloads the model on first use and returns where it sits on disk.
#[cfg(feature = "whisper")]
async fn ensure_model(
    app: &tauri::AppHandle,
    model: &'static Model,
    sink: &EventSink,
    stop: &AtomicBool,
) -> Result<std::path::PathBuf, String> {
    use std::io::Write;
    use std::sync::atomic::Ordering;

    use futures_util::StreamExt;
    use tauri::Manager;

    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Couldn't find a place to keep the speech model: {e}"))?;
    let path = dir.join(model_path(model));

    // A truncated earlier download would be the wrong length, so the size is the check.
    if std::fs::metadata(&path).is_ok_and(|meta| meta.len() == model.bytes) {
        return Ok(path);
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Couldn't create {}: {e}", parent.display()))?;
    }

    crate::toast(app, &download_notice(model));
    sink.note(download_notice(model));
    let catalog_id = format!("whisper-{}", model.id.replace('.', "-"));
    crate::models::emit_progress(app, &catalog_id, 0, model.bytes, 0, "starting", None);

    let client = crate::stream_http_client()?;
    let response = match client.get(download_url(model)).send().await {
        Ok(resp) => resp,
        Err(e) => {
            let msg = format!("Couldn't start the speech model download: {e}");
            crate::models::emit_progress(app, &catalog_id, 0, model.bytes, 0, "error", Some(msg.clone()));
            return Err(msg);
        }
    };
    if !response.status().is_success() {
        let msg = format!(
            "The speech model download failed ({}). Try again, or pick Deepgram in the Live \
Call settings.",
            response.status().as_u16()
        );
        crate::models::emit_progress(app, &catalog_id, 0, model.bytes, 0, "error", Some(msg.clone()));
        return Err(msg);
    }

    let partial = path.with_extension("part");
    let mut file = std::fs::File::create(&partial)
        .map_err(|e| format!("Couldn't write to {}: {e}", partial.display()))?;

    let mut written: u64 = 0;
    let mut announced = 0;
    let mut last_percent: u64 = 0;
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        if stop.load(Ordering::Relaxed) {
            drop(file);
            let _ = std::fs::remove_file(&partial);
            crate::models::emit_progress(
                app,
                &catalog_id,
                0,
                model.bytes,
                0,
                "error",
                Some("Speech model download cancelled.".to_string()),
            );
            return Err("Speech model download cancelled.".to_string());
        }
        let chunk = chunk.map_err(|e| format!("The speech model download broke off: {e}"))?;
        file.write_all(&chunk)
            .map_err(|e| format!("Couldn't write the speech model: {e}"))?;
        written += chunk.len() as u64;

        let percent = (written * 100 / model.bytes.max(1)).min(99);
        if percent > last_percent {
            last_percent = percent;
            crate::models::emit_progress(
                app,
                &catalog_id,
                written,
                model.bytes,
                percent as u8,
                "downloading",
                None,
            );
        }
        if percent >= announced + 25 && percent < 100 {
            announced = percent / 25 * 25;
            sink.note(format!("Speech model {announced}% downloaded\u{2026}"));
        }
    }
    drop(file);

    // Only becomes the real file once it is complete, so a crash can't leave a half model.
    std::fs::rename(&partial, &path)
        .map_err(|e| format!("Couldn't finish the speech model download: {e}"))?;
    crate::models::emit_progress(app, &catalog_id, written, written, 100, "done", None);
    sink.note("Speech model ready.");
    Ok(path)
}

/// Owns the whisper context and both windowers. Runs on its own thread: inference is blocking
/// Sends whisper.cpp's and ggml's own logging into the `log` crate, which has no backend wired
/// up here, so it goes nowhere.
///
/// Without this, every model load writes dozens of `ggml_metal_library_compile_pipeline` lines
/// to stderr. The `set_print_*` params on [`FullParams`] do not reach them: that output comes
/// from ggml loading Metal kernels, not from the whisper decoder. Idempotent inside whisper-rs,
/// so calling it once per session is fine.
#[cfg(feature = "whisper")]
fn silence_whisper_logging() {
    whisper_rs::install_logging_hooks();
}

#[cfg(feature = "whisper")]
fn condition_samples_for_whisper(samples: &[f32]) -> Vec<f32> {
    const EDGE_PAD_SAMPLES: usize = 2_400; // 150ms silence padding so boundary phonemes stay intact

    if samples.is_empty() {
        return Vec::new();
    }

    let mut filtered = Vec::with_capacity(samples.len());
    let mut x_prev = 0.0_f32;
    let mut y_prev = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    let mut max_abs = 0.0_f32;

    // Lightweight high-pass (~20 Hz DC/rumble blocker) keeps sub-bass hum from skewing mel norms.
    for &x in samples {
        let y = 0.992 * (y_prev + x - x_prev);
        x_prev = x;
        y_prev = y;
        filtered.push(y);
        sum_sq += (y as f64) * (y as f64);
        let a = y.abs();
        if a > max_abs {
            max_abs = a;
        }
    }

    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    let gain = if rms > 0.004 && rms < 0.08 && max_abs > 1e-4 {
        (0.09 / rms).min(0.92 / max_abs).min(10.0).max(1.0)
    } else {
        1.0
    };

    let mut out = vec![0.0_f32; samples.len() + EDGE_PAD_SAMPLES * 2];
    let fade = 80.min(filtered.len() / 4);
    for (i, sample) in filtered.into_iter().enumerate() {
        let mut val = sample * gain;
        if fade > 0 {
            if i < fade {
                val *= i as f32 / fade as f32;
            } else if i >= samples.len() - fade {
                val *= (samples.len() - 1 - i) as f32 / fade as f32;
            }
        }
        out[EDGE_PAD_SAMPLES + i] = val.clamp(-0.95, 0.95);
    }
    out
}

#[cfg(feature = "whisper")]
fn decode_samples_raw(
    state: &mut whisper_rs::WhisperState,
    samples: &[f32],
) -> Result<Option<(i64, String)>, String> {
    use whisper_rs::{FullParams, SamplingStrategy};

    #[cfg(target_os = "macos")]
    let strategy = SamplingStrategy::BeamSearch {
        beam_size: 2,
        patience: -1.0,
    };
    #[cfg(not(target_os = "macos"))]
    let strategy = SamplingStrategy::Greedy { best_of: 2 };

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 6) as i32)
        .unwrap_or(4);

    let mut params = FullParams::new(strategy);
    params.set_n_threads(threads);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_suppress_blank(true);
    params.set_suppress_nst(true);
    // Windows overlap, so carrying context between them makes the model repeat itself.
    params.set_no_context(true);
    params.set_language(Some("en"));

    let conditioned = condition_samples_for_whisper(samples);
    state
        .full(params, &conditioned)
        .map_err(|error| error.to_string())?;

    let mut first_start_ms: Option<i64> = None;
    let mut parts: Vec<String> = Vec::new();
    for segment in state.as_iter() {
        let start_ms = segment.start_timestamp() * 10;
        let Ok(text) = segment.to_str() else { continue };
        let text = text.trim();
        // whisper marks non-speech like this when the gate lets through noise.
        if text.is_empty() || text.starts_with('[') || text.starts_with('(') {
            continue;
        }
        first_start_ms.get_or_insert(start_ms);
        parts.push(text.to_string());
    }

    if parts.is_empty() {
        return Ok(None);
    }
    Ok(Some((first_start_ms.unwrap_or(0).max(0), parts.join(" "))))
}

/// One window through the model, with noise markers dropped and optional overlap de-duplication.
///
/// Split out of [`transcribe`] so it can be driven from a recording without an audio device:
/// the offline test below and the live session call the same inference, not two copies of it.
#[cfg(all(test, feature = "whisper"))]
pub(crate) fn decode_chunk(
    state: &mut whisper_rs::WhisperState,
    chunk: &super::window::Chunk,
    speaker: crate::transcript::Speaker,
    speaker_label: Option<String>,
    dedup: &mut Dedup,
) -> Result<Vec<crate::transcript::TranscriptEvent>, String> {
    decode_chunk_inner(state, chunk, speaker, speaker_label, dedup, true)
}

#[cfg(feature = "whisper")]
fn decode_chunk_inner(
    state: &mut whisper_rs::WhisperState,
    chunk: &super::window::Chunk,
    speaker: crate::transcript::Speaker,
    speaker_label: Option<String>,
    dedup: &mut Dedup,
    check_overlap: bool,
) -> Result<Vec<crate::transcript::TranscriptEvent>, String> {
    use crate::transcript::TranscriptEvent;

    let Some((first_start_ms, combined)) = decode_samples_raw(state, &chunk.samples)? else {
        return Ok(Vec::new());
    };

    let emitted = if check_overlap {
        // Deduplicate once per overlapping window rather than per segment so multi-segment
        // utterances in a single window never strip words from each other.
        let Some(fresh) = dedup.accept(&combined) else {
            return Ok(Vec::new());
        };
        fresh
    } else {
        dedup.observe(&combined);
        combined
    };

    Ok(vec![TranscriptEvent {
        t_ms: chunk.t_ms + first_start_ms as u64,
        speaker,
        speaker_label,
        text: emitted,
        is_final: true,
    }])
}

/// Non-mutating live preview decode for in-flight utterances before a pause.
#[cfg(feature = "whisper")]
fn decode_preview(
    state: &mut whisper_rs::WhisperState,
    chunk: &super::window::Chunk,
    dedup: &Dedup,
) -> Option<String> {
    let (_, combined) = decode_samples_raw(state, &chunk.samples).ok()??;
    strip_repeat(&dedup.previous, &combined)
}

enum Chunker {
    Vad(VadSegmenter),
    Fixed(super::window::Windower),
}

impl Chunker {
    fn push(&mut self, samples: &[f32]) -> Vec<Chunk> {
        match self {
            Chunker::Vad(vad) => vad.push(samples),
            Chunker::Fixed(windower) => windower.push(samples),
        }
    }

    fn peek_active(&self) -> Option<Chunk> {
        match self {
            Chunker::Vad(vad) => vad.peek_active(),
            Chunker::Fixed(_) => None,
        }
    }

    fn flush(&mut self) -> Option<Chunk> {
        match self {
            Chunker::Vad(vad) => vad.flush(),
            Chunker::Fixed(windower) => windower.flush(),
        }
    }

    fn needs_rms_gate(&self) -> bool {
        matches!(self, Chunker::Fixed(_))
    }
}

/// CPU work, and keeping it off the async runtime means a slow window never stalls the UI.
#[cfg(feature = "whisper")]
fn transcribe(
    path: &std::path::Path,
    use_vad: bool,
    vad_pause_ms: u32,
    mut feed: Feed,
    sink: EventSink,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    use std::sync::atomic::Ordering;

    use tableside_ai_audio::{rms_dbfs, TARGET_RATE};
    use whisper_rs::{WhisperContext, WhisperContextParameters};

    use super::window::{is_speech, Windower};
    use super::PUMP_INTERVAL;
    use crate::transcript::Speaker;

    silence_whisper_logging();

    let context = WhisperContext::new_with_params(path, WhisperContextParameters::default())
        .map_err(|e| {
            format!(
                "Couldn't load the speech model at {} ({e}). Delete it and it will download again.",
                path.display()
            )
        })?;
    let mut state = context
        .create_state()
        .map_err(|e| format!("Couldn't start the speech model: {e}"))?;

    struct Lane {
        speaker: Speaker,
        chunker: Chunker,
        dedup: Dedup,
        tracker: super::diarize::SpeakerTracker,
        last_chunk_end_ms: u64,
        last_preview_samples: usize,
        last_preview_at: std::time::Instant,
    }

    let make_chunker = || {
        if use_vad {
            Chunker::Vad(VadSegmenter::new(VadConfig {
                rate: TARGET_RATE,
                pause_ms: vad_pause_ms,
                ..VadConfig::default()
            }))
        } else {
            Chunker::Fixed(Windower::new(TARGET_RATE, WINDOW_MS, OVERLAP_MS))
        }
    };

    let now = std::time::Instant::now();
    let mut lanes = [
        Lane {
            speaker: Speaker::You,
            chunker: make_chunker(),
            dedup: Dedup::default(),
            tracker: super::diarize::SpeakerTracker::new(Speaker::You),
            last_chunk_end_ms: 0,
            last_preview_samples: 0,
            last_preview_at: now,
        },
        Lane {
            speaker: Speaker::Them,
            chunker: make_chunker(),
            dedup: Dedup::default(),
            tracker: super::diarize::SpeakerTracker::new(Speaker::Them),
            last_chunk_end_ms: 0,
            last_preview_samples: 0,
            last_preview_at: now,
        },
    ];

    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(PUMP_INTERVAL);
        for problem in feed.new_errors() {
            sink.note(problem);
        }
        let (mic, system) = feed.drain();

        for (lane, samples) in lanes.iter_mut().zip([mic, system]) {
            let mut emitted_final = false;
            for chunk in lane.chunker.push(&samples) {
                if lane.chunker.needs_rms_gate() && !is_speech(rms_dbfs(&chunk.samples)) {
                    continue;
                }

                let has_overlap = chunk.t_ms < lane.last_chunk_end_ms;
                let chunk_end_ms = chunk.t_ms + (chunk.samples.len() as u64 * 1000 / TARGET_RATE as u64);
                let detected_label = lane.tracker.identify(&chunk.samples);
                match decode_chunk_inner(
                    &mut state,
                    &chunk,
                    lane.speaker,
                    Some(detected_label),
                    &mut lane.dedup,
                    has_overlap,
                ) {
                    Ok(events) => {
                        lane.last_chunk_end_ms = lane.last_chunk_end_ms.max(chunk_end_ms);
                        for event in events {
                            sink.emit(event);
                            emitted_final = true;
                        }
                    }
                    Err(error) => sink.note(format!(
                        "The speech model failed on a {} window ({error}). Still listening.",
                        lane.speaker.label()
                    )),
                }
            }

            if emitted_final {
                lane.last_preview_samples = 0;
                lane.last_preview_at = std::time::Instant::now();
                continue;
            }

            if let Some(active) = lane.chunker.peek_active() {
                let new_samples = active.samples.len().saturating_sub(lane.last_preview_samples);
                // Decode partial captions on macOS (Metal GPU is sub-150ms). On CPU-only targets
                // (Windows/Linux), running partial Whisper inference mid-utterance steals the
                // worker thread and overflows the capture ring; emit a lightweight indicator.
                if (lane.last_preview_samples == 0 || new_samples >= (TARGET_RATE as usize * 3 / 4))
                    && lane.last_preview_at.elapsed() >= std::time::Duration::from_millis(800)
                {
                    let preview_label = lane.tracker.peek_label(&active.samples);
                    #[cfg(target_os = "macos")]
                    let preview_text = decode_preview(&mut state, &active, &lane.dedup)
                        .unwrap_or_else(|| "speaking\u{2026}".to_string());
                    #[cfg(not(target_os = "macos"))]
                    let preview_text = "speaking\u{2026}".to_string();

                    sink.emit(crate::transcript::TranscriptEvent {
                        t_ms: active.t_ms,
                        speaker: lane.speaker,
                        speaker_label: Some(preview_label),
                        text: preview_text,
                        is_final: false,
                    });
                    lane.last_preview_samples = active.samples.len();
                    lane.last_preview_at = std::time::Instant::now();
                }
            } else if lane.last_preview_samples > 0 {
                lane.last_preview_samples = 0;
                sink.emit(crate::transcript::TranscriptEvent {
                    t_ms: 0,
                    speaker: lane.speaker,
                    speaker_label: None,
                    text: String::new(),
                    is_final: false,
                });
            }
        }
    }

    // The session stopped with a partial utterance buffered on each lane. Without this the last
    // thing said on the call never reaches the transcript.
    for lane in lanes.iter_mut() {
        let Some(chunk) = lane.chunker.flush() else {
            continue;
        };
        if lane.chunker.needs_rms_gate() && !is_speech(rms_dbfs(&chunk.samples)) {
            continue;
        }
        let has_overlap = chunk.t_ms < lane.last_chunk_end_ms;
        let detected_label = lane.tracker.identify(&chunk.samples);
        if let Ok(events) = decode_chunk_inner(
            &mut state,
            &chunk,
            lane.speaker,
            Some(detected_label),
            &mut lane.dedup,
            has_overlap,
        ) {
            for event in events {
                sink.emit(event);
            }
        }
    }

    Ok(())
}

pub struct WhisperCpp;

impl SttEngine for WhisperCpp {
    fn id(&self) -> &'static str {
        "whisper_cpp"
    }

    fn label(&self) -> &'static str {
        "Whisper (local)"
    }

    fn latency(&self) -> &'static str {
        "~1s after pause (VAD)"
    }

    fn cloud(&self) -> bool {
        false
    }

    fn needs_api_key(&self) -> bool {
        false
    }

    fn intake(&self) -> Intake {
        Intake::Windowed {
            window_ms: WINDOW_MS,
            overlap_ms: OVERLAP_MS,
            vad_gated: true,
        }
    }

    fn preflight(&self, config: &SttConfig) -> Result<(), String> {
        let id = if config.whisper_model.trim().is_empty() {
            DEFAULT_MODEL
        } else {
            config.whisper_model.trim()
        };
        model(id)?;

        #[cfg(not(feature = "whisper"))]
        return Err("This build was compiled without the local Whisper engine. Rebuild with \
`--features whisper`, or pick Deepgram in the Live Call settings."
            .to_string());

        #[cfg(feature = "whisper")]
        Ok(())
    }

    fn start(
        &self,
        app: &tauri::AppHandle,
        config: &SttConfig,
        feed: Feed,
        sink: EventSink,
    ) -> Result<Running, String> {
        self.preflight(config)?;

        let id = if config.whisper_model.trim().is_empty() {
            DEFAULT_MODEL
        } else {
            config.whisper_model.trim()
        };
        let chosen = model(id)?;
        let stop = Arc::new(AtomicBool::new(false));

        #[cfg(feature = "whisper")]
        {
            let app = app.clone();
            let engine_stop = Arc::clone(&stop);
            let use_vad = config.vad_mode.trim() != "fixed";
            let pause_ms = config
                .vad_pause_ms
                .clamp(PAUSE_MIN_MS, PAUSE_MAX_MS) as u32;
            let pause_ms = if config.vad_pause_ms == 0 {
                PAUSE_DEFAULT_MS as u32
            } else {
                pause_ms
            };

            tauri::async_runtime::spawn(async move {
                let path = match ensure_model(&app, chosen, &sink, &engine_stop).await {
                    Ok(path) => path,
                    Err(error) => {
                        sink.note(error);
                        let _ = crate::session::stop(&app);
                        return;
                    }
                };

                let worker = sink.clone();
                let app_stop = app.clone();
                let spawned = std::thread::Builder::new()
                    .name("tableside-ai-whisper".to_string())
                    .spawn(move || {
                        if let Err(error) =
                            transcribe(&path, use_vad, pause_ms, feed, worker.clone(), engine_stop)
                        {
                            worker.note(error);
                            let _ = crate::session::stop(&app_stop);
                        }
                    });

                if let Err(error) = spawned {
                    sink.note(format!("Couldn't start the speech model thread: {error}"));
                    let _ = crate::session::stop(&app);
                }
            });
        }

        #[cfg(not(feature = "whisper"))]
        {
            // preflight() already refused, so this is only here to keep the signature honest.
            let _ = (app, feed, sink, chosen);
        }

        Ok(Running { stop })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(model: &str) -> SttConfig {
        SttConfig {
            engine: "whisper_cpp".into(),
            whisper_model: model.into(),
            deepgram_key: String::new(),
            vad_mode: "vad".into(),
            vad_pause_ms: 550,
        }
    }

    #[test]
    fn the_default_model_is_the_one_from_the_spec() {
        let model = model(DEFAULT_MODEL).unwrap();
        assert_eq!(model.file, "ggml-base.en-q5_1.bin");
    }

    #[test]
    fn download_urls_point_at_the_published_ggml_files() {
        for model in MODELS {
            let url = download_url(model);
            assert!(url.starts_with("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"));
            assert!(url.ends_with(".bin"), "{url}");
            assert!(model.bytes > 1_000_000, "{} has no real size", model.id);
        }
    }

    #[test]
    fn the_model_is_cached_under_a_models_dir() {
        assert_eq!(
            model_path(model("base.en").unwrap()),
            "models/ggml-base.en-q5_1.bin"
        );
    }

    #[test]
    fn the_download_notice_names_the_size_in_megabytes() {
        let notice = download_notice(model("base.en").unwrap());
        assert!(notice.contains("59 MB"), "{notice}");
        assert!(notice.contains("once"), "{notice}");
    }

    #[test]
    fn an_unknown_model_is_a_readable_error() {
        let error = model("large-v3").err().expect("large-v3 is not offered");
        assert!(error.contains("large-v3"), "{error}");
        assert!(error.contains("base.en"), "{error}");
    }

    #[test]
    fn intake_is_six_second_windows_with_half_a_second_of_overlap() {
        assert_eq!(
            WhisperCpp.intake(),
            Intake::Windowed {
                window_ms: 6_000,
                overlap_ms: 500,
                vad_gated: true
            }
        );
    }

    #[test]
    fn the_first_window_is_kept_whole() {
        let mut dedup = Dedup::default();
        assert_eq!(
            dedup.accept("One, the first sentence is about apples."),
            Some("One, the first sentence is about apples.".to_string())
        );
    }

    #[test]
    fn a_repeated_opening_is_dropped_and_the_rest_kept() {
        // What the model really does: window N opens by repeating how window N-1 ended.
        let mut dedup = Dedup::default();
        dedup.accept("One, the first sentence is about apples.");
        assert_eq!(
            dedup.accept("is about apples. Two, the second sentence"),
            Some("Two, the second sentence".to_string())
        );
    }

    #[test]
    fn a_window_that_only_repeats_is_dropped_entirely() {
        let mut dedup = Dedup::default();
        dedup.accept("the third sentence is about candles");
        assert_eq!(dedup.accept("is about candles"), None);
    }

    #[test]
    fn punctuation_and_case_do_not_hide_a_repeat() {
        assert_eq!(
            strip_repeat("about Bridges.", "bridges three"),
            Some("three".to_string())
        );
    }

    #[test]
    fn unrelated_text_is_kept_whole() {
        assert_eq!(
            strip_repeat("about apples", "completely different words"),
            Some("completely different words".to_string())
        );
    }

    #[test]
    fn the_longest_repeat_wins() {
        // "the" alone also matches, but the three-word overlap is the real one.
        assert_eq!(
            strip_repeat("said the second sentence", "the second sentence is about bridges"),
            Some("is about bridges".to_string())
        );
    }

    #[test]
    fn nothing_is_dropped_when_there_is_no_history() {
        assert_eq!(
            strip_repeat("", "first words"),
            Some("first words".to_string())
        );
    }

    #[test]
    fn an_empty_window_is_dropped() {
        assert_eq!(strip_repeat("anything", "   "), None);
    }

    #[test]
    fn a_long_repeat_is_capped_so_an_echo_is_not_mistaken_for_one() {
        // Twelve identical words: only the last ten can match, so two survive. The cap stops a
        // genuinely repetitive speaker from being silenced completely.
        let previous = "a ".repeat(12);
        let text = "a ".repeat(12);
        let kept = strip_repeat(previous.trim(), text.trim()).expect("something survives");
        assert_eq!(kept.split_whitespace().count(), 2);
    }

    #[test]
    fn preflight_rejects_an_unknown_model_before_anything_starts() {
        let error = WhisperCpp.preflight(&config("huge.en")).unwrap_err();
        assert!(error.contains("huge.en"), "{error}");
    }

    #[cfg(feature = "whisper")]
    #[test]
    fn preflight_accepts_a_blank_model_as_the_default() {
        assert!(WhisperCpp.preflight(&config("  ")).is_ok());
    }

    #[cfg(not(feature = "whisper"))]
    #[test]
    fn without_the_feature_preflight_says_how_to_get_it() {
        let error = WhisperCpp.preflight(&config("base.en")).unwrap_err();
        assert!(error.contains("--features whisper"), "{error}");
        assert!(error.contains("Deepgram"), "{error}");
    }

    #[test]
    fn dedup_observe_records_history_without_stripping_next_pause_turn() {
        let mut dedup = Dedup::default();
        dedup.observe("We use Java here.");
        assert_eq!(
            dedup.accept("Java here is great."),
            Some("is great.".to_string())
        );
    }

    #[cfg(feature = "whisper")]
    #[test]
    fn conditioning_pads_silence_and_boosts_quiet_speech_without_clipping() {
        let quiet: Vec<f32> = (0..16_000)
            .map(|i| 0.012 * ((2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin()))
            .collect();
        let out = super::condition_samples_for_whisper(&quiet);
        assert_eq!(out.len(), 16_000 + 4_800);
        assert!(out[..2_400].iter().all(|&s| s == 0.0));
        assert!(out[out.len() - 2_400..].iter().all(|&s| s == 0.0));
        let peak = out.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(peak > 0.05 && peak <= 0.95, "unexpected conditioned peak {peak}");
    }
}

/// Drives the real model over a real recording, with no audio device and no app running.
///
/// Ignored by default: it needs a model file on disk and takes seconds per window, so it runs
/// only when asked for. The model path and the WAV come from the environment because the file
/// is 60 MB and does not belong in the repository.
///
/// ```text
/// TABLESIDE_AI_MODEL=/path/ggml-base.en.bin TABLESIDE_AI_WAV=/path/speech.wav \
///   cargo test --features whisper -- --ignored --nocapture transcribes_a_recording
/// ```
#[cfg(all(test, feature = "whisper"))]
mod offline {
    use tableside_ai_audio::{rms_dbfs, wav, TARGET_RATE};
    use whisper_rs::{WhisperContext, WhisperContextParameters};

    use super::{decode_chunk, silence_whisper_logging, Dedup, OVERLAP_MS, WINDOW_MS};
    use crate::stt::window::{is_speech, Windower};
    use crate::transcript::Speaker;

    #[test]
    #[ignore = "needs a model file and a recording; see the module docs"]
    fn transcribes_a_recording() {
        let model = std::env::var("TABLESIDE_AI_MODEL").expect("set TABLESIDE_AI_MODEL to a ggml model");
        let recording = std::env::var("TABLESIDE_AI_WAV").expect("set TABLESIDE_AI_WAV to a 16 kHz mono WAV");

        let samples = wav::read_16k_mono(std::path::Path::new(&recording)).expect("read the WAV");
        println!(
            "\n{} -> {} samples, {:.1}s, rms {:.1} dBFS",
            recording,
            samples.len(),
            samples.len() as f32 / TARGET_RATE as f32,
            rms_dbfs(&samples)
        );

        silence_whisper_logging();
        let context = WhisperContext::new_with_params(&model, WhisperContextParameters::default())
            .expect("load the model");
        let mut state = context.create_state().expect("create a state");

        // The same windowing the live session uses, fed from a file instead of a device.
        // Overridable so the window size can be measured against a recording rather than
        // argued about: the defaults are what the live session uses.
        let ms = |name: &str, fallback: u32| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(fallback)
        };
        let window_ms = ms("TABLESIDE_AI_WINDOW_MS", WINDOW_MS);
        let overlap_ms = ms("TABLESIDE_AI_OVERLAP_MS", OVERLAP_MS);
        println!("window {window_ms} ms, overlap {overlap_ms} ms");

        let mut windower = Windower::new(TARGET_RATE, window_ms, overlap_ms);
        let mut chunks = windower.push(&samples);
        // The same flush the live session does when it stops, so the ending is not dropped.
        chunks.extend(windower.flush());
        assert!(!chunks.is_empty(), "the recording is shorter than one window");

        let mut said = Vec::new();
        let mut dedup = Dedup::default();
        for (index, chunk) in chunks.iter().enumerate() {
            let level = rms_dbfs(&chunk.samples);
            if !is_speech(level) {
                println!("  window {index} at {} ms: silent ({level:.1} dBFS)", chunk.t_ms);
                continue;
            }

            let events = decode_chunk(&mut state, chunk, Speaker::You, None, &mut dedup)
                .expect("the model ran");
            for event in &events {
                println!("  window {index} at {} ms: {:?}", event.t_ms, event.text);
                said.push(event.text.clone());
            }
            if events.is_empty() {
                println!("  window {index} at {} ms: no segment kept", chunk.t_ms);
            }
        }

        let transcript = said.join(" ");
        println!("\ntranscript: {transcript}\n");

        if let Ok(expected) = std::env::var("TABLESIDE_AI_EXPECT") {
            let normalize = |text: &str| {
                text.to_lowercase()
                    .chars()
                    .filter(|c| c.is_alphanumeric() || c.is_whitespace())
                    .collect::<String>()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let got = normalize(&transcript);
            for word in normalize(&expected).split_whitespace() {
                assert!(got.contains(word), "{word:?} missing from {got:?}");
            }
        } else {
            assert!(!transcript.is_empty(), "nothing was transcribed");
        }
    }
}
