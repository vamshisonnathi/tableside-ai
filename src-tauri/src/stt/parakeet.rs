//! Parakeet via ONNX Runtime. Optional, behind the `parakeet` feature, because the runtime and
//! the model together are a few hundred megabytes that most users never need.

use super::window::{OVERLAP_MS, WINDOW_MS};
use super::{EventSink, Feed, Intake, Running, SttConfig, SttEngine};

/// Parakeet's ONNX pipeline (mel frontend plus TDT decoding) is not written yet. The engine is
/// registered so the trait, the settings dropdown and the feature flag are all in place, and it
/// refuses to start rather than opening a session that transcribes nothing.
const NOT_WIRED: &str = "The Parakeet engine isn't implemented yet. Pick Whisper or Deepgram in \
the Live Call settings.";

pub const MODEL_ID: &str = "nvidia/parakeet-tdt-0.6b-v2";

pub struct Parakeet;

impl SttEngine for Parakeet {
    fn id(&self) -> &'static str {
        "parakeet"
    }

    fn label(&self) -> &'static str {
        "Parakeet (local, ONNX)"
    }

    fn latency(&self) -> &'static str {
        "~0.5–1s behind live"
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

    fn preflight(&self, _config: &SttConfig) -> Result<(), String> {
        Err(NOT_WIRED.to_string())
    }

    fn start(
        &self,
        _app: &tauri::AppHandle,
        _config: &SttConfig,
        _feed: Feed,
        _sink: EventSink,
    ) -> Result<Running, String> {
        Err(NOT_WIRED.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parakeet_is_local_and_keyless() {
        assert!(!Parakeet.cloud());
        assert!(!Parakeet.needs_api_key());
    }

    #[test]
    fn parakeet_refuses_to_start_until_its_pipeline_exists() {
        let error = Parakeet
            .preflight(&SttConfig {
                engine: "parakeet".into(),
                ..SttConfig::default()
            })
            .unwrap_err();
        assert!(error.contains("isn't implemented yet"), "{error}");
        assert!(error.contains("Whisper"), "{error}");
    }

    #[test]
    fn parakeet_windows_audio_like_whisper() {
        assert_eq!(
            Parakeet.intake(),
            Intake::Windowed {
                window_ms: 6_000,
                overlap_ms: 500,
                vad_gated: true
            }
        );
    }
}
