//! Two independent capture streams, never mixed: the microphone ("You") and the
//! system output ("Them"). Both are downmixed to mono and resampled to 16 kHz f32,
//! which is what every STT engine in this app wants.

pub mod capture;
pub mod level;
pub mod resample;
pub mod ring;
pub mod wav;

pub use capture::{devices, open, open_with, spawn, Capture, CaptureSpec, Source, Streaming};
pub use level::{peak_dbfs, rms_dbfs};
pub use resample::to_16k_mono;
pub use ring::{Ring, RING_SECONDS};

/// Every STT engine here consumes 16 kHz mono.
pub const TARGET_RATE: u32 = 16_000;

/// Below this, a stream is silence rather than quiet speech.
pub const SILENCE_DBFS: f32 = -60.0;
