//! Online pure-Rust acoustic speaker diarization for single-mic and single-stream calls.
//!
//! Extracts 12 gain-invariant MFCCs (DCT-II of 20 Log-Mel bands, omitting energy coefficient c0)
//! paired with smoothed low-pass fundamental pitch (F0 via normalized autocorrelation) from voiced
//! speech frames, and clusters utterances incrementally into `"You"`, `"Speaker 2"`, `"Speaker 3"`, …
//! (or `"Them"`, `"Them 2"`, … on call audio).

use std::f32::consts::PI;

use tableside_ai_audio::rms_dbfs;

use crate::transcript::Speaker;

const SAMPLE_RATE: f32 = 16_000.0;
const FRAME_LEN: usize = 400; // 25 ms
const HOP_LEN: usize = 160; // 10 ms
const NUM_MEL_BANDS: usize = 20;
const NUM_MFCC: usize = 8; // c1..c8 smooth vocal-tract shape (resistant to harmonic pitch ripple)
const MAX_SPEAKERS: usize = 6;
const MIN_VOICED_FRAMES: usize = 10; // ~0.2s voiced vowels needed for voice matching
const NEW_SPEAKER_MIN_FRAMES: usize = 14; // ~0.45s+ speech allows creating a new cluster
const VOICED_FLOOR_DBFS: f32 = -46.0;
const MATCH_THRESHOLD: f32 = 0.72;
const CENTROID_UPDATE_THRESHOLD: f32 = 0.82;
const EMA_ALPHA: f32 = 0.16;

#[derive(Debug, Clone)]
struct VoicePrint {
    mfcc: [f32; NUM_MFCC],
    f0_hz: Option<f32>,
    voiced_frames: usize,
}

#[derive(Debug, Clone)]
struct Cluster {
    label: String,
    anchor_mfcc: [f32; NUM_MFCC],
    mfcc: [f32; NUM_MFCC],
    f0_hz: Option<f32>,
}

/// Incremental per-stream speaker tracker (`You` -> `Speaker 2`…, or `Them` -> `Them 2`…).
pub struct SpeakerTracker {
    lane: Speaker,
    clusters: Vec<Cluster>,
    last_label: String,
    extractor: MfccExtractor,
}

impl SpeakerTracker {
    pub fn new(lane: Speaker) -> Self {
        Self {
            lane,
            clusters: Vec::new(),
            last_label: lane.label().to_string(),
            extractor: MfccExtractor::new(),
        }
    }

    /// Assigns a speaker label for a finalized chunk, creating or updating voice clusters.
    pub fn identify(&mut self, samples: &[f32]) -> String {
        let Some(print) = self.extractor.extract(samples) else {
            return self.last_label.clone();
        };

        if self.clusters.is_empty() {
            let label = self.label_for(0);
            self.clusters.push(Cluster {
                label: label.clone(),
                anchor_mfcc: print.mfcc,
                mfcc: print.mfcc,
                f0_hz: print.f0_hz,
            });
            self.last_label = label.clone();
            return label;
        }

        let (best_idx, best_score) = self.best_match(&print);

        if best_score >= MATCH_THRESHOLD
            || self.clusters.len() >= MAX_SPEAKERS
            || print.voiced_frames < NEW_SPEAKER_MIN_FRAMES
        {
            let cluster = &mut self.clusters[best_idx];
            if best_score >= CENTROID_UPDATE_THRESHOLD && print.voiced_frames >= NEW_SPEAKER_MIN_FRAMES {
                update_centroid(cluster, &print);
            }
            self.last_label = cluster.label.clone();
            return self.last_label.clone();
        }

        let label = self.label_for(self.clusters.len());
        self.clusters.push(Cluster {
            label: label.clone(),
            anchor_mfcc: print.mfcc,
            mfcc: print.mfcc,
            f0_hz: print.f0_hz,
        });
        self.last_label = label.clone();
        label
    }

    /// Non-mutating estimate for live `speaking…` previews before the pause ends.
    pub fn peek_label(&self, samples: &[f32]) -> String {
        if self.clusters.is_empty() {
            return self.last_label.clone();
        }
        let Some(print) = self.extractor.extract(samples) else {
            return self.last_label.clone();
        };
        let (best_idx, best_score) = self.best_match(&print);
        if best_score >= MATCH_THRESHOLD
            || self.clusters.len() >= MAX_SPEAKERS
            || print.voiced_frames < NEW_SPEAKER_MIN_FRAMES
        {
            self.clusters[best_idx].label.clone()
        } else {
            self.label_for(self.clusters.len())
        }
    }

    fn best_match(&self, print: &VoicePrint) -> (usize, f32) {
        let mut best_idx = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (idx, cluster) in self.clusters.iter().enumerate() {
            let score = similarity(print, cluster);
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        (best_idx, best_score)
    }

    fn label_for(&self, idx: usize) -> String {
        match (self.lane, idx) {
            (Speaker::You, 0) => "You".to_string(),
            (Speaker::You, n) => format!("Speaker {}", n + 1),
            (Speaker::Them, 0) => "Them".to_string(),
            (Speaker::Them, n) => format!("Them {}", n + 1),
        }
    }
}

fn similarity(print: &VoicePrint, cluster: &Cluster) -> f32 {
    // Compare against both the running centroid and the anchor prototype so no cluster drifts
    // into an "average voice" across turns.
    let running_sim = cosine(&print.mfcc, &cluster.mfcc);
    let anchor_sim = cosine(&print.mfcc, &cluster.anchor_mfcc);
    let timbre = 0.65 * running_sim + 0.35 * anchor_sim;

    let pitch_penalty = match (print.f0_hz, cluster.f0_hz) {
        (Some(a), Some(b)) if a > 0.0 && b > 0.0 => (a / b).ln().abs() * 0.85,
        _ => 0.0,
    };
    timbre - pitch_penalty
}

fn update_centroid(cluster: &mut Cluster, print: &VoicePrint) {
    for i in 0..NUM_MFCC {
        cluster.mfcc[i] = cluster.mfcc[i] * (1.0 - EMA_ALPHA) + print.mfcc[i] * EMA_ALPHA;
    }
    l2_normalize(&mut cluster.mfcc);
    cluster.f0_hz = match (cluster.f0_hz, print.f0_hz) {
        (Some(old), Some(new)) => Some(old * (1.0 - EMA_ALPHA) + new * EMA_ALPHA),
        (None, Some(new)) => Some(new),
        (existing, None) => existing,
    };
}

fn cosine(a: &[f32; NUM_MFCC], b: &[f32; NUM_MFCC]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    dot.clamp(-1.0, 1.0)
}

fn l2_normalize(vec: &mut [f32; NUM_MFCC]) {
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in vec.iter_mut() {
            *v /= norm;
        }
    }
}

struct MfccExtractor {
    hann: Vec<f32>,
    cos_lut: Vec<Vec<f32>>,
    sin_lut: Vec<Vec<f32>>,
    band_weights: Vec<Vec<(usize, f32)>>,
    dct_lut: [[f32; NUM_MEL_BANDS]; NUM_MFCC],
}

impl MfccExtractor {
    fn new() -> Self {
        let hann: Vec<f32> = (0..FRAME_LEN)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / (FRAME_LEN - 1) as f32).cos()))
            .collect();

        // Bins 3..=96 span 120 Hz .. 3840 Hz at 16 kHz / 400 samples (40 Hz/bin).
        let min_bin = 3_usize;
        let max_bin = 96_usize;
        let mut cos_lut = Vec::with_capacity(max_bin - min_bin + 1);
        let mut sin_lut = Vec::with_capacity(max_bin - min_bin + 1);

        for k in min_bin..=max_bin {
            let step = 2.0 * PI * k as f32 / FRAME_LEN as f32;
            let mut c = Vec::with_capacity(FRAME_LEN);
            let mut s = Vec::with_capacity(FRAME_LEN);
            for n in 0..FRAME_LEN {
                let angle = step * n as f32;
                c.push(angle.cos());
                s.push(angle.sin());
            }
            cos_lut.push(c);
            sin_lut.push(s);
        }

        let hz_to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
        let mel_to_hz = |mel: f32| 700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0);
        let low_mel = hz_to_mel(120.0);
        let high_mel = hz_to_mel(3800.0);

        let points: Vec<f32> = (0..=(NUM_MEL_BANDS + 1))
            .map(|i| {
                let mel =
                    low_mel + (high_mel - low_mel) * i as f32 / (NUM_MEL_BANDS + 1) as f32;
                mel_to_hz(mel) * FRAME_LEN as f32 / SAMPLE_RATE
            })
            .collect();

        let mut band_weights = Vec::with_capacity(NUM_MEL_BANDS);
        for band in 0..NUM_MEL_BANDS {
            let left = points[band];
            let center = points[band + 1];
            let right = points[band + 2];
            let mut weights = Vec::new();
            for bin in min_bin..=max_bin {
                let b = bin as f32;
                let w = if b >= left && b <= center {
                    (b - left) / (center - left).max(1e-3)
                } else if b > center && b <= right {
                    (right - b) / (right - center).max(1e-3)
                } else {
                    0.0
                };
                if w > 0.0 {
                    weights.push((bin - min_bin, w));
                }
            }
            band_weights.push(weights);
        }

        // DCT-II rows for m = 1..=NUM_MFCC (skipping c0 energy).
        let mut dct_lut = [[0.0_f32; NUM_MEL_BANDS]; NUM_MFCC];
        for (m_idx, row) in dct_lut.iter_mut().enumerate() {
            let m = (m_idx + 1) as f32;
            let scale = (2.0 / NUM_MEL_BANDS as f32).sqrt();
            for (b, slot) in row.iter_mut().enumerate() {
                *slot = scale * (PI * m * (b as f32 + 0.5) / NUM_MEL_BANDS as f32).cos();
            }
        }

        Self {
            hann,
            cos_lut,
            sin_lut,
            band_weights,
            dct_lut,
        }
    }

    fn extract(&self, samples: &[f32]) -> Option<VoicePrint> {
        if samples.len() < FRAME_LEN {
            return None;
        }

        let mut mfcc_sum = [0.0_f32; NUM_MFCC];
        let mut voiced_frames = 0_usize;
        let mut pitches: Vec<f32> = Vec::new();
        let mut frame_buf = [0.0_f32; FRAME_LEN];
        let mut bin_mag = vec![0.0_f32; self.cos_lut.len()];

        let mut start = 0;
        while start + FRAME_LEN <= samples.len() {
            let raw = &samples[start..start + FRAME_LEN];
            start += HOP_LEN;

            if rms_dbfs(raw) < VOICED_FLOOR_DBFS {
                continue;
            }
            let zcr = zero_crossing_rate(raw);
            if !(0.01..=0.40).contains(&zcr) {
                continue;
            }

            if let Some(f0) = estimate_f0_smoothed(raw) {
                pitches.push(f0);
            }

            // Pre-emphasis + Hann window for vocal-tract spectral envelope.
            frame_buf[0] = raw[0] * self.hann[0];
            for i in 1..FRAME_LEN {
                frame_buf[i] = (raw[i] - 0.97 * raw[i - 1]) * self.hann[i];
            }

            for (idx, (cos_row, sin_row)) in self.cos_lut.iter().zip(self.sin_lut.iter()).enumerate()
            {
                let mut re = 0.0_f32;
                let mut im = 0.0_f32;
                for i in 0..FRAME_LEN {
                    re += frame_buf[i] * cos_row[i];
                    im -= frame_buf[i] * sin_row[i];
                }
                bin_mag[idx] = re * re + im * im;
            }

            let mut log_mel = [0.0_f32; NUM_MEL_BANDS];
            for (b, weights) in self.band_weights.iter().enumerate() {
                let mut energy = 1e-6_f32;
                for &(bin_idx, weight) in weights {
                    if bin_idx < bin_mag.len() {
                        energy += bin_mag[bin_idx] * weight;
                    }
                }
                log_mel[b] = energy.ln();
            }

            for (m, row) in self.dct_lut.iter().enumerate() {
                let mut coeff = 0.0_f32;
                for b in 0..NUM_MEL_BANDS {
                    coeff += log_mel[b] * row[b];
                }
                mfcc_sum[m] += coeff;
            }
            voiced_frames += 1;
        }

        if voiced_frames < MIN_VOICED_FRAMES {
            return None;
        }

        let mut mfcc = [0.0_f32; NUM_MFCC];
        for m in 0..NUM_MFCC {
            mfcc[m] = mfcc_sum[m] / voiced_frames as f32;
        }
        l2_normalize(&mut mfcc);

        let f0_hz = if pitches.len() >= 3 {
            pitches.sort_by(|a, b| a.total_cmp(b));
            Some(pitches[pitches.len() / 2])
        } else {
            None
        };

        Some(VoicePrint {
            mfcc,
            f0_hz,
            voiced_frames,
        })
    }
}

fn estimate_f0_smoothed(frame: &[f32]) -> Option<f32> {
    // 3-tap low-pass attenuates high-frequency consonant hiss so fundamental vocal pitch pops out.
    let mut smooth = [0.0_f32; FRAME_LEN];
    smooth[0] = frame[0];
    for i in 1..(FRAME_LEN - 1) {
        smooth[i] = 0.25 * frame[i - 1] + 0.5 * frame[i] + 0.25 * frame[i + 1];
    }
    smooth[FRAME_LEN - 1] = frame[FRAME_LEN - 1];

    // Lag 46..=210 at 16 kHz spans 76 Hz .. 348 Hz.
    let min_lag = 46_usize;
    let max_lag = 210_usize;
    let window = FRAME_LEN - max_lag;
    let base_energy: f32 = smooth[..window].iter().map(|x| x * x).sum();
    if base_energy < 1e-6 {
        return None;
    }

    let mut corrs = [0.0_f32; 211];
    let mut best_corr = 0.0_f32;
    for lag in min_lag..=max_lag {
        let mut cross = 0.0_f32;
        let mut shifted_energy = 0.0_f32;
        for i in 0..window {
            let a = smooth[i];
            let b = smooth[i + lag];
            cross += a * b;
            shifted_energy += b * b;
        }
        let denom = (base_energy * shifted_energy).sqrt();
        if denom > 1e-6 {
            let corr = cross / denom;
            corrs[lag] = corr;
            if corr > best_corr {
                best_corr = corr;
            }
        }
    }

    if best_corr < 0.48 {
        return None;
    }

    // Pick the first local peak (smallest lag) near `best_corr` to avoid 2x sub-harmonic octave errors.
    let threshold = (best_corr * 0.92).max(0.48);
    for lag in (min_lag + 1)..max_lag {
        let c = corrs[lag];
        if c >= threshold && c >= corrs[lag - 1] && c >= corrs[lag + 1] {
            return Some(SAMPLE_RATE / lag as f32);
        }
    }

    None
}

fn zero_crossing_rate(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let crossings = samples
        .windows(2)
        .filter(|pair| (pair[0] >= 0.0) != (pair[1] >= 0.0))
        .count();
    crossings as f32 / (samples.len() - 1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_voice(f0: f32, ms: usize, amp: f32, formant_hz: f32) -> Vec<f32> {
        let count = (SAMPLE_RATE as usize * ms) / 1000;
        (0..count)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE;
                let mut sum = 0.0_f32;
                for h in 1..=8 {
                    let freq = f0 * h as f32;
                    if freq > 3700.0 {
                        break;
                    }
                    // Resonant formant peak shapes the vocal-tract spectral envelope uniquely per speaker.
                    let dist = (freq - formant_hz) / 450.0;
                    let gain = (-dist * dist).exp() + 0.15;
                    sum += gain * (2.0 * PI * freq * t).sin();
                }
                amp * 0.22 * sum
            })
            .collect()
    }

    #[test]
    fn separates_distinct_voices_on_one_mic_and_recognizes_returning_speaker() {
        let mut tracker = SpeakerTracker::new(Speaker::You);

        let voice_a1 = synthetic_voice(115.0, 900, 0.3, 650.0);
        let voice_b1 = synthetic_voice(195.0, 900, 0.3, 1650.0);
        let voice_c = synthetic_voice(145.0, 600, 0.3, 2550.0);
        let voice_a2 = synthetic_voice(117.0, 900, 0.25, 670.0);
        let voice_b2 = synthetic_voice(192.0, 600, 0.28, 1620.0);

        assert_eq!(tracker.identify(&voice_a1), "You");
        assert_eq!(tracker.identify(&voice_b1), "Speaker 2");
        assert_eq!(tracker.identify(&voice_c), "Speaker 3");
        assert_eq!(tracker.identify(&voice_a2), "You");
        assert_eq!(tracker.identify(&voice_b2), "Speaker 2");
    }

    #[test]
    fn keeps_same_voice_even_when_volume_changes() {
        let mut tracker = SpeakerTracker::new(Speaker::You);
        let loud = synthetic_voice(130.0, 1_000, 0.5, 950.0);
        let quiet = synthetic_voice(132.0, 1_000, 0.12, 960.0);

        assert_eq!(tracker.identify(&loud), "You");
        assert_eq!(tracker.identify(&quiet), "You");
    }

    #[test]
    fn short_bursts_do_not_invent_new_speakers() {
        let mut tracker = SpeakerTracker::new(Speaker::You);
        let voice_a = synthetic_voice(120.0, 1_000, 0.3, 800.0);
        let tiny_other = synthetic_voice(240.0, 150, 0.3, 2200.0);

        assert_eq!(tracker.identify(&voice_a), "You");
        assert_eq!(tracker.identify(&tiny_other), "You");
    }
}
