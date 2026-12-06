//! Signal levels, for the probe's verdict and the settings "Test" meter.

/// Quietest level worth reporting, so silence reads as a number instead of -inf.
pub const FLOOR_DBFS: f32 = -120.0;

pub fn rms_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return FLOOR_DBFS;
    }
    let sum: f64 = samples.iter().map(|s| (*s as f64) * (*s as f64)).sum();
    to_dbfs((sum / samples.len() as f64).sqrt() as f32)
}

pub fn peak_dbfs(samples: &[f32]) -> f32 {
    let peak = samples.iter().fold(0.0_f32, |acc, s| acc.max(s.abs()));
    to_dbfs(peak)
}

fn to_dbfs(amplitude: f32) -> f32 {
    if amplitude <= 0.0 {
        return FLOOR_DBFS;
    }
    (20.0 * amplitude.log10()).max(FLOOR_DBFS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_hits_the_floor() {
        assert_eq!(rms_dbfs(&[]), FLOOR_DBFS);
        assert_eq!(rms_dbfs(&[0.0; 128]), FLOOR_DBFS);
        assert_eq!(peak_dbfs(&[0.0; 128]), FLOOR_DBFS);
    }

    #[test]
    fn full_scale_square_is_zero_dbfs() {
        assert!(rms_dbfs(&[1.0, -1.0, 1.0, -1.0]).abs() < 1e-4);
        assert!(peak_dbfs(&[1.0, -0.5]).abs() < 1e-4);
    }

    #[test]
    fn full_scale_sine_rms_is_minus_three() {
        let sine: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let rms = rms_dbfs(&sine);
        assert!((rms + 3.01).abs() < 0.1, "{rms}");
        assert!(peak_dbfs(&sine).abs() < 0.1);
    }

    #[test]
    fn halving_amplitude_costs_six_db() {
        let loud = [0.5_f32, -0.5, 0.5, -0.5];
        let quiet = [0.25_f32, -0.25, 0.25, -0.25];
        assert!((rms_dbfs(&loud) - rms_dbfs(&quiet) - 6.02).abs() < 0.05);
    }
}
