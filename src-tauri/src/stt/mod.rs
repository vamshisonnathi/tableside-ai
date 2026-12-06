//! Speech-to-text engines.
//!
//! Add one by implementing [`SttEngine`] and listing it in [`ENGINES`], the same shape as
//! `providers/`. Local engines are the default: audio never leaves the machine, and the lag is
//! invisible because the user reads the transcript as scrollback rather than waiting on it.

pub mod deepgram;
pub mod diarize;
pub mod vad;
pub mod whisper_cpp;
pub mod window;

#[cfg(feature = "parakeet")]
pub mod parakeet;

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use tableside_ai_audio::{rms_dbfs, Streaming};
use serde::Serialize;
use tokio::sync::broadcast;

use crate::transcript::TranscriptEvent;

pub const DEFAULT_ENGINE: &str = "whisper_cpp";

/// How often audio is pulled out of the capture rings. Short enough that a 2s window is ready
/// almost as soon as it is complete, long enough not to spin.
pub const PUMP_INTERVAL: Duration = Duration::from_millis(250);

/// The two captured streams. Either may be missing: a stream that fails to open must not kill
/// the session, so the engine transcribes whichever one it has and the overlay says so.
pub struct Feed {
    pub mic: Option<Streaming>,
    pub system: Option<Streaming>,
    /// Messages already shown, so a repeating glitch doesn't fill the overlay.
    reported: Vec<String>,
}

impl Feed {
    pub fn new(mic: Option<Streaming>, system: Option<Streaming>) -> Self {
        Self {
            mic,
            system,
            reported: Vec::new(),
        }
    }

    /// Everything captured since the last call, as 16 kHz mono, per stream.
    pub fn drain(&self) -> (Vec<f32>, Vec<f32>) {
        (
            self.mic.as_ref().map(|s| s.drain_16k_mono()).unwrap_or_default(),
            self.system.as_ref().map(|s| s.drain_16k_mono()).unwrap_or_default(),
        )
    }

    pub fn is_empty(&self) -> bool {
        self.mic.is_none() && self.system.is_none()
    }

    /// Anything the audio backend complained about, labelled by stream and said once. An
    /// engine calls this on its pump tick: a dropped buffer is worth saying, not worth repeating.
    pub fn new_errors(&mut self) -> Vec<String> {
        let mut fresh = Vec::new();
        for stream in [self.mic.as_ref(), self.system.as_ref()].into_iter().flatten() {
            let speaker = stream.spec().source.speaker();
            for error in stream.errors() {
                let message = format!("[{speaker}] {error}");
                if !self.reported.contains(&message) {
                    self.reported.push(message.clone());
                    fresh.push(message);
                }
            }
        }
        fresh
    }
}

/// Where an engine puts what it hears. Transcript events go on a broadcast channel so the
/// overlay, the rolling buffer and the precompute loop can all read the same stream.
#[derive(Clone)]
pub struct EventSink {
    pub events: broadcast::Sender<TranscriptEvent>,
    /// Human-readable problems, shown in the overlay without ending the session.
    pub notes: broadcast::Sender<String>,
}

impl EventSink {
    pub fn emit(&self, event: TranscriptEvent) {
        // An error here only means nothing is listening yet.
        let _ = self.events.send(event);
    }

    pub fn note(&self, message: impl Into<String>) {
        let _ = self.notes.send(message.into());
    }
}

/// Decibel level of a drained chunk, for the VAD gate and the settings "Test" meter.
pub fn level(samples: &[f32]) -> f32 {
    rms_dbfs(samples)
}

/// A running engine. Dropping it stops the engine.
pub struct Running {
    pub stop: Arc<AtomicBool>,
}

/// Everything an engine needs from the settings store. Keys are never logged.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SttConfig {
    pub engine: String,
    /// Whisper model size, e.g. `base.en`.
    pub whisper_model: String,
    pub deepgram_key: String,
    /// `"vad"` or `"fixed"`.
    pub vad_mode: String,
    pub vad_pause_ms: u64,
}

/// How an engine wants the 16 kHz mono audio delivered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intake {
    /// Local inference over fixed windows; silence is skipped before it reaches the model.
    Windowed {
        window_ms: u32,
        overlap_ms: u32,
        vad_gated: bool,
    },
    /// Both streams interleaved onto one socket, so the channel index carries the speaker.
    Interleaved { sample_rate: u32, channels: u16 },
}

pub trait SttEngine: Send + Sync {
    /// Stable id stored in the settings file.
    fn id(&self) -> &'static str;
    /// Name shown in the settings tab and in error messages.
    fn label(&self) -> &'static str;
    /// Expected lag, for the settings tab and the README table.
    fn latency(&self) -> &'static str;
    /// True when audio leaves the machine. Drives the warning in the settings tab.
    fn cloud(&self) -> bool;
    /// True when the engine can't run without a key of its own.
    fn needs_api_key(&self) -> bool;
    fn intake(&self) -> Intake;
    /// Checked before a session starts. The string goes straight to the overlay.
    fn preflight(&self, config: &SttConfig) -> Result<(), String>;

    /// Starts transcribing. Returns once the engine is running, not once it is finished:
    /// everything after this arrives on `sink`.
    fn start(
        &self,
        app: &tauri::AppHandle,
        config: &SttConfig,
        feed: Feed,
        sink: EventSink,
    ) -> Result<Running, String>;
}

/// What the Live Call settings tab needs to render the engine picker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub latency: &'static str,
    pub cloud: bool,
    pub needs_api_key: bool,
}

pub fn catalog() -> Vec<EngineInfo> {
    ENGINES
        .iter()
        .map(|engine| EngineInfo {
            id: engine.id(),
            label: engine.label(),
            latency: engine.latency(),
            cloud: engine.cloud(),
            needs_api_key: engine.needs_api_key(),
        })
        .collect()
}

pub const ENGINES: &[&'static (dyn SttEngine + Sync)] = &[
    &whisper_cpp::WhisperCpp,
    &deepgram::Deepgram,
    #[cfg(feature = "parakeet")]
    &parakeet::Parakeet,
];

pub fn get(id: &str) -> Result<&'static (dyn SttEngine + Sync), String> {
    ENGINES
        .iter()
        .copied()
        .find(|engine| engine.id() == id)
        .ok_or_else(|| {
            let known: Vec<&str> = ENGINES.iter().map(|e| e.id()).collect();
            if id == "parakeet" {
                return "This build doesn't include the Parakeet engine. Rebuild with \
`--features parakeet`, or pick Whisper or Deepgram."
                    .to_string();
            }
            format!(
                "\"{id}\" isn't a known speech engine. Pick one of: {}.",
                known.join(", ")
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_engine_is_reachable_by_id() {
        for engine in ENGINES {
            let found = get(engine.id()).unwrap();
            assert_eq!(found.id(), engine.id());
            assert!(!found.label().is_empty());
            assert!(!found.latency().is_empty());
        }
    }

    #[test]
    fn whisper_is_the_default_and_is_local() {
        let engine = get(DEFAULT_ENGINE).expect("the default engine must be bundled");
        assert!(!engine.cloud(), "the default must keep audio on the machine");
        assert!(!engine.needs_api_key());
    }

    #[test]
    fn deepgram_is_the_only_cloud_engine_and_needs_a_key() {
        let engine = get("deepgram").unwrap();
        assert!(engine.cloud());
        assert!(engine.needs_api_key());
        assert_eq!(ENGINES.iter().filter(|e| e.cloud()).count(), 1);
    }

    #[test]
    fn unknown_engine_is_a_readable_error() {
        let error = get("vosk").err().expect("vosk is not bundled");
        assert!(error.contains("vosk"), "{error}");
        assert!(error.contains("whisper_cpp"), "{error}");
    }

    #[cfg(not(feature = "parakeet"))]
    #[test]
    fn parakeet_without_the_feature_says_how_to_get_it() {
        let error = get("parakeet").err().expect("parakeet is feature-gated");
        assert!(error.contains("--features parakeet"), "{error}");
    }

    #[test]
    fn catalog_covers_every_engine() {
        assert_eq!(catalog().len(), ENGINES.len());
    }

    #[test]
    fn ids_are_unique() {
        let mut ids: Vec<&str> = ENGINES.iter().map(|e| e.id()).collect();
        let count = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), count);
    }
}
