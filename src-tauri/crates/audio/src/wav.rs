//! 16 kHz mono WAV files, for the probe and for transcript export.

use std::path::Path;

use crate::TARGET_RATE;

/// Writes 16 kHz mono samples as 16-bit PCM, which plays anywhere.
pub fn write_16k_mono(path: &Path, samples: &[f32]) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Couldn't create {}: {e}", parent.display()))?;
    }

    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| format!("Couldn't create {}: {e}", path.display()))?;

    for sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let encoded = (clamped * i16::MAX as f32).round() as i16;
        writer
            .write_sample(encoded)
            .map_err(|e| format!("Couldn't write {}: {e}", path.display()))?;
    }

    writer
        .finalize()
        .map_err(|e| format!("Couldn't finish {}: {e}", path.display()))
}

/// Reads a 16-bit PCM mono WAV back as f32, used by the tests and the probe's verdict.
pub fn read_16k_mono(path: &Path) -> Result<Vec<f32>, String> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| format!("Couldn't open {}: {e}", path.display()))?;

    let spec = reader.spec();
    if spec.channels != 1 {
        return Err(format!(
            "{} has {} channels; expected mono.",
            path.display(),
            spec.channels
        ));
    }

    reader
        .samples::<i16>()
        .map(|sample| {
            sample
                .map(|value| value as f32 / i16::MAX as f32)
                .map_err(|e| format!("Couldn't read {}: {e}", path.display()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("tableside-ai-audio-test-{name}.wav"))
    }

    #[test]
    fn round_trips_samples() {
        let path = temp_path("roundtrip");
        let samples: Vec<f32> = (0..1_600)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.5)
            .collect();

        write_16k_mono(&path, &samples).unwrap();
        let back = read_16k_mono(&path).unwrap();

        assert_eq!(back.len(), samples.len());
        for (a, b) in samples.iter().zip(&back) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn clamps_out_of_range_samples() {
        let path = temp_path("clamp");
        write_16k_mono(&path, &[2.0, -2.0]).unwrap();
        let back = read_16k_mono(&path).unwrap();
        assert!((back[0] - 1.0).abs() < 1e-3);
        assert!((back[1] + 1.0).abs() < 1e-3);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn writes_a_header_stt_can_read() {
        let path = temp_path("header");
        write_16k_mono(&path, &[0.0; 16]).unwrap();
        let reader = hound::WavReader::open(&path).unwrap();
        assert_eq!(reader.spec().sample_rate, TARGET_RATE);
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().bits_per_sample, 16);
        let _ = std::fs::remove_file(&path);
    }
}
