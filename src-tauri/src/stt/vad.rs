//! Adaptive speech-pause Voice Activity Detection (VAD) for local STT engines.
//!
//! Replaces rigid 6-second fixed windows with utterance-boundary segmentation: audio is buffered
//! while someone is speaking and flushed as soon as they pause (`pause_ms`, default 550 ms).
//! That drops local transcription lag from ~6s to ~0.5-1.5s and skips room noise/silence so
//! the STT model doesn't steal GPU cycles from the local LLM.

use std::collections::VecDeque;

use tableside_ai_audio::rms_dbfs;

use super::window::Chunk;

pub const FRAME_MS: u32 = 30;
pub const PRE_ROLL_MS: u32 = 300;
pub const MIN_UTTERANCE_MS: u32 = 320;
pub const MAX_UTTERANCE_MS: u32 = 3_500;
pub const CONTINUOUS_OVERLAP_MS: u32 = 300;
pub const PAUSE_DEFAULT_MS: u64 = 350;
pub const PAUSE_MIN_MS: u64 = 250;
pub const PAUSE_MAX_MS: u64 = 1_500;

/// Absolute floor below which nothing is ever considered speech, even in a dead-silent room.
const ABSOLUTE_FLOOR_DBFS: f32 = -52.0;
/// Speech must sit at least this many dB above the estimated background noise floor.
const SNR_MARGIN_DB: f32 = 9.0;
/// Minimum consecutive active frames to confirm speech onset (filters single-frame clicks).
const ONSET_FRAMES: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VadConfig {
    pub rate: u32,
    pub pause_ms: u32,
    pub max_utterance_ms: u32,
    pub min_utterance_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            rate: 16_000,
            pause_ms: PAUSE_DEFAULT_MS as u32,
            max_utterance_ms: MAX_UTTERANCE_MS,
            min_utterance_ms: MIN_UTTERANCE_MS,
        }
    }
}

/// Segments continuous 16 kHz mono audio into speech utterances separated by natural pauses.
#[derive(Debug)]
pub struct VadSegmenter {
    rate: u32,
    frame_len: usize,
    pre_roll_frames: usize,
    pause_frames: usize,
    min_utterance_samples: usize,
    max_utterance_samples: usize,
    overlap_samples: usize,

    pending: Vec<f32>,
    pre_roll: VecDeque<Vec<f32>>,
    active: Vec<f32>,
    in_speech: bool,
    onset_streak: usize,
    silence_streak: usize,
    speech_frames: usize,

    noise_dbfs: f32,
    /// Total samples ingested before the current `active` buffer started.
    sample_cursor: u64,
    utterance_start_sample: u64,

    bandpass: BiquadBandpass,
}

impl VadSegmenter {
    pub fn new(config: VadConfig) -> Self {
        let rate = config.rate.max(8_000);
        let frame_len = samples_for(rate, FRAME_MS).max(1);
        let pre_roll_frames = (PRE_ROLL_MS / FRAME_MS).max(1) as usize;
        let pause_frames = (config.pause_ms.max(FRAME_MS) / FRAME_MS).max(1) as usize;

        Self {
            rate,
            frame_len,
            pre_roll_frames,
            pause_frames,
            min_utterance_samples: samples_for(rate, config.min_utterance_ms),
            max_utterance_samples: samples_for(rate, config.max_utterance_ms).max(frame_len * 4),
            overlap_samples: samples_for(rate, CONTINUOUS_OVERLAP_MS),
            pending: Vec::with_capacity(frame_len * 4),
            pre_roll: VecDeque::with_capacity(pre_roll_frames + 1),
            active: Vec::new(),
            in_speech: false,
            onset_streak: 0,
            silence_streak: 0,
            speech_frames: 0,
            noise_dbfs: -60.0,
            sample_cursor: 0,
            utterance_start_sample: 0,
            bandpass: BiquadBandpass::speech_band(rate as f32),
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<Chunk> {
        self.pending.extend_from_slice(samples);
        let mut chunks = Vec::new();

        while self.pending.len() >= self.frame_len {
            let frame: Vec<f32> = self.pending.drain(..self.frame_len).collect();
            if let Some(chunk) = self.process_frame(frame) {
                chunks.push(chunk);
            }
        }
        chunks
    }

    /// Returns the in-progress utterance buffer when enough speech has accumulated for a fast
    /// live preview (~0.9s), without draining or advancing the segmenter.
    pub fn peek_active(&self) -> Option<Chunk> {
        let min_preview = samples_for(self.rate, 900);
        if self.in_speech && self.speech_frames >= ONSET_FRAMES && self.active.len() >= min_preview {
            return Some(Chunk {
                t_ms: self.utterance_start_sample * 1000 / self.rate as u64,
                samples: self.active.clone(),
            });
        }
        None
    }

    /// Emits any buffered speech when the session ends.
    pub fn flush(&mut self) -> Option<Chunk> {
        if !self.pending.is_empty() && self.in_speech {
            self.active.extend_from_slice(&self.pending);
        }
        self.pending.clear();

        if self.in_speech && self.active.len() >= self.min_utterance_samples {
            let samples = std::mem::take(&mut self.active);
            let t_ms = self.utterance_start_sample * 1000 / self.rate as u64;
            self.reset_utterance();
            return Some(Chunk { t_ms, samples });
        }

        self.active.clear();
        self.reset_utterance();
        None
    }

    fn process_frame(&mut self, frame: Vec<f32>) -> Option<Chunk> {
        let frame_start_sample = self.sample_cursor;
        self.sample_cursor += frame.len() as u64;

        let is_active = self.classify_frame(&frame);

        if !self.in_speech {
            self.push_pre_roll(frame.clone());
            if is_active {
                self.onset_streak += 1;
                if self.onset_streak >= ONSET_FRAMES {
                    self.in_speech = true;
                    self.silence_streak = 0;
                    self.speech_frames = self.onset_streak;

                    let pre_samples: usize = self.pre_roll.iter().map(Vec::len).sum();
                    self.utterance_start_sample =
                        (frame_start_sample + self.frame_len as u64).saturating_sub(pre_samples as u64);
                    for buffered in self.pre_roll.drain(..) {
                        self.active.extend_from_slice(&buffered);
                    }
                }
            } else {
                self.onset_streak = 0;
            }
            return None;
        }

        self.active.extend_from_slice(&frame);
        if is_active {
            self.silence_streak = 0;
            self.speech_frames += 1;
        } else {
            self.silence_streak += 1;
        }

        // Pause-end: speaker stopped talking cleanly.
        if self.silence_streak >= self.pause_frames {
            let keep_len = self.active.len();
            if keep_len >= self.min_utterance_samples && self.speech_frames >= ONSET_FRAMES {
                let samples = std::mem::take(&mut self.active);
                let t_ms = self.utterance_start_sample * 1000 / self.rate as u64;
                self.reset_utterance();
                return Some(Chunk { t_ms, samples });
            }
            self.active.clear();
            self.reset_utterance();
            return None;
        }

        // Continuous speech guard: emit without dropping words by keeping a short overlap tail.
        if self.active.len() >= self.max_utterance_samples {
            let overlap = self.overlap_samples.min(self.active.len() / 4);
            let tail_start = self.active.len().saturating_sub(overlap);
            let tail = self.active[tail_start..].to_vec();
            let samples = std::mem::take(&mut self.active);
            let t_ms = self.utterance_start_sample * 1000 / self.rate as u64;

            self.active = tail;
            self.utterance_start_sample = self.sample_cursor.saturating_sub(overlap as u64);
            self.silence_streak = 0;
            return Some(Chunk { t_ms, samples });
        }

        None
    }

    fn classify_frame(&mut self, frame: &[f32]) -> bool {
        let full_db = rms_dbfs(frame);
        let speech_db = self.bandpass.process_rms_dbfs(frame);
        let zcr = zero_crossing_rate(frame);

        // Voice sits primarily in 300-3400 Hz and has moderate zero-crossing rate.
        let speech_like_spectrum = speech_db > full_db - 9.0 && (0.01..=0.45).contains(&zcr);
        let threshold = (self.noise_dbfs + SNR_MARGIN_DB).max(ABSOLUTE_FLOOR_DBFS);
        let active = speech_db > threshold && speech_like_spectrum;

        if !active {
            // Track ambient noise floor smoothly while avoiding sudden spike poisoning.
            let alpha = if speech_db < self.noise_dbfs { 0.15 } else { 0.03 };
            self.noise_dbfs = (self.noise_dbfs * (1.0 - alpha) + speech_db * alpha).clamp(-90.0, -35.0);
        }

        active
    }

    fn push_pre_roll(&mut self, frame: Vec<f32>) {
        if self.pre_roll.len() >= self.pre_roll_frames {
            self.pre_roll.pop_front();
        }
        self.pre_roll.push_back(frame);
    }

    fn reset_utterance(&mut self) {
        self.in_speech = false;
        self.onset_streak = 0;
        self.silence_streak = 0;
        self.speech_frames = 0;
        self.pre_roll.clear();
    }
}

fn samples_for(rate: u32, ms: u32) -> usize {
    (rate as u64 * ms as u64 / 1000) as usize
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

/// Simple biquad bandpass centered in the human voice band (~300-3400 Hz) to suppress AC hum,
/// desk bumps, and ultrasonic hiss before gating.
#[derive(Debug)]
struct BiquadBandpass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BiquadBandpass {
    fn speech_band(sample_rate: f32) -> Self {
        let center_hz = 1_100.0_f32.min(sample_rate * 0.4);
        let q = 0.7_f32;
        let omega = 2.0 * std::f32::consts::PI * center_hz / sample_rate;
        let alpha = omega.sin() / (2.0 * q);
        let cos_w = omega.cos();
        let a0 = 1.0 + alpha;

        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn process_rms_dbfs(&mut self, samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return -120.0;
        }
        let mut sum_sq = 0.0_f64;
        for &x in samples {
            let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
                - self.a1 * self.y1
                - self.a2 * self.y2;
            self.x2 = self.x1;
            self.x1 = x;
            self.y2 = self.y1;
            self.y1 = y;
            sum_sq += (y as f64) * (y as f64);
        }
        let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
        if rms <= 0.0 {
            -120.0
        } else {
            (20.0 * rms.log10()).max(-120.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speech_tone(ms: u32, amp: f32) -> Vec<f32> {
        let count = (16_000_u64 * ms as u64 / 1000) as usize;
        (0..count)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                amp * ((2.0 * std::f32::consts::PI * 950.0 * t).sin())
            })
            .collect()
    }

    fn silence(ms: u32) -> Vec<f32> {
        vec![0.0; (16_000_u64 * ms as u64 / 1000) as usize]
    }

    #[test]
    fn silence_never_emits_chunks() {
        let mut vad = VadSegmenter::new(VadConfig::default());
        assert!(vad.push(&silence(4_000)).is_empty());
        assert!(vad.flush().is_none());
    }

    #[test]
    fn emits_utterance_quickly_after_a_pause() {
        let mut vad = VadSegmenter::new(VadConfig {
            pause_ms: 450,
            ..VadConfig::default()
        });

        // 1.2s of speech followed by 600ms silence -> emits well before a 6s fixed window.
        let mut audio = silence(200);
        audio.extend(speech_tone(1_200, 0.15));
        audio.extend(silence(600));

        let chunks = vad.push(&audio);
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].samples.len() < 40_000, "emitted early on pause, not 6s");
    }

    #[test]
    fn continuous_speech_splits_at_max_utterance_with_overlap() {
        let mut vad = VadSegmenter::new(VadConfig {
            max_utterance_ms: 2_000,
            pause_ms: 500,
            ..VadConfig::default()
        });

        let chunks = vad.push(&speech_tone(3_000, 0.2));
        assert!(!chunks.is_empty());
        assert_eq!(chunks[0].t_ms, 0);
    }

    #[test]
    fn flush_emits_trailing_speech_without_waiting_for_pause() {
        let mut vad = VadSegmenter::new(VadConfig::default());
        let chunks = vad.push(&speech_tone(900, 0.2));
        assert!(chunks.is_empty());

        let tail = vad.flush().expect("buffered speech flushes on stop");
        assert!(tail.samples.len() >= 8_000);
    }

    #[test]
    fn single_short_click_is_rejected() {
        let mut vad = VadSegmenter::new(VadConfig::default());
        let mut audio = silence(150);
        audio.extend(speech_tone(30, 0.3));
        audio.extend(silence(800));
        assert!(vad.push(&audio).is_empty());
    }

    #[test]
    fn peek_active_exposes_live_speech_before_pause() {
        let mut vad = VadSegmenter::new(VadConfig::default());
        assert!(vad.peek_active().is_none());

        assert!(vad.push(&speech_tone(1_100, 0.2)).is_empty());
        let active = vad.peek_active().expect("live preview should be available once >=0.9s spoken");
        assert!(active.samples.len() >= 14_400);
    }
}
