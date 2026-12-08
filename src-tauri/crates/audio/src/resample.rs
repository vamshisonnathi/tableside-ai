//! Sample-rate conversion to 16 kHz mono.
//!
//! Downsampling averages every input sample inside the output sample's span. That box
//! filter is crude but it does attenuate content above the new Nyquist rate, which plain
//! "take every Nth sample" decimation would fold straight back into the speech band.

use crate::TARGET_RATE;

/// Converts mono samples at `input_rate` to [`TARGET_RATE`].
pub fn to_16k_mono(input: &[f32], input_rate: u32) -> Vec<f32> {
    if input.is_empty() || input_rate == 0 {
        return Vec::new();
    }
    if input_rate == TARGET_RATE {
        return input.to_vec();
    }
    if input_rate > TARGET_RATE {
        downsample(input, input_rate)
    } else {
        upsample(input, input_rate)
    }
}

fn downsample(input: &[f32], input_rate: u32) -> Vec<f32> {
    let ratio = input_rate as f64 / TARGET_RATE as f64;
    let out_len = (input.len() as f64 / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);

    // Tent-windowed weighted averaging centered at each output sample avoids the uneven
    // 2-vs-3 sample span jitter of raw floor/ceil box filtering on 44.1 kHz hardware devices.
    let half_width = ratio;
    for i in 0..out_len {
        let center = (i as f64 + 0.5) * ratio;
        let start = (center - half_width).floor().max(0.0) as usize;
        let end = ((center + half_width).ceil() as usize).min(input.len());
        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for (idx, &sample) in input[start..end].iter().enumerate() {
            let pos = (start + idx) as f64 + 0.5;
            let w = 1.0 - (pos - center).abs() / half_width;
            if w > 0.0 {
                acc += sample as f64 * w;
                w_sum += w;
            }
        }
        out.push(if w_sum > 0.0 {
            (acc / w_sum) as f32
        } else {
            0.0
        });
    }
    out
}

fn upsample(input: &[f32], input_rate: u32) -> Vec<f32> {
    let ratio = TARGET_RATE as f64 / input_rate as f64;
    let out_len = (input.len() as f64 * ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let pos = i as f64 / ratio;
        let left = pos.floor() as usize;
        let frac = (pos - left as f64) as f32;
        let a = input[left.min(input.len() - 1)];
        let b = input[(left + 1).min(input.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::rms_dbfs;

    fn sine(freq: f32, rate: u32, secs: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / rate as f32;
                (2.0 * std::f32::consts::PI * freq * t).sin()
            })
            .collect()
    }

    #[test]
    fn passes_through_at_target_rate() {
        let input = vec![0.1, -0.2, 0.3];
        assert_eq!(to_16k_mono(&input, TARGET_RATE), input);
    }

    #[test]
    fn empty_input_stays_empty() {
        assert!(to_16k_mono(&[], 48_000).is_empty());
        assert!(to_16k_mono(&[0.5], 0).is_empty());
    }

    #[test]
    fn downsamples_48k_by_three() {
        let input = sine(440.0, 48_000, 1.0);
        let out = to_16k_mono(&input, 48_000);
        assert_eq!(out.len(), 16_000);
    }

    #[test]
    fn downsamples_44k1_to_expected_length() {
        let input = sine(440.0, 44_100, 1.0);
        let out = to_16k_mono(&input, 44_100);
        // 44100 / 2.75625 = 16000, give or take the floor.
        assert!((out.len() as i64 - 16_000).abs() <= 1, "{}", out.len());
    }

    #[test]
    fn preserves_dc_level() {
        let input = vec![1.0_f32; 48_000];
        let out = to_16k_mono(&input, 48_000);
        assert!(out.iter().all(|s| (s - 1.0).abs() < 1e-5));
    }

    #[test]
    fn preserves_speech_band_energy() {
        let input = sine(440.0, 48_000, 0.5);
        let out = to_16k_mono(&input, 48_000);
        let before = rms_dbfs(&input);
        let after = rms_dbfs(&out);
        assert!((before - after).abs() < 1.0, "{before} vs {after}");
    }

    #[test]
    fn attenuates_content_above_new_nyquist() {
        // 20 kHz cannot survive a 16 kHz stream; it must not alias back in at full strength.
        let input = sine(20_000.0, 48_000, 0.5);
        let out = to_16k_mono(&input, 48_000);
        let before = rms_dbfs(&input);
        let after = rms_dbfs(&out);
        assert!(after < before - 6.0, "before {before}, after {after}");
    }

    #[test]
    fn upsamples_8k_by_two() {
        let input = sine(300.0, 8_000, 1.0);
        let out = to_16k_mono(&input, 8_000);
        assert_eq!(out.len(), 16_000);
    }
}
