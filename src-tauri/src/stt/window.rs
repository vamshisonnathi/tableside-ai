//! Sliding windows and the silence gate for local engines.
//!
//! Local inference costs CPU per window, so silence is dropped before the model sees it and
//! windows overlap just enough that a word split across a boundary still lands inside one of them.
// The windowing and the silence gate are consumed by the local engines, which sit behind
// the `whisper` and `parakeet` features. Without them this is compiled and tested but unused.
#![cfg_attr(not(feature = "whisper"), allow(dead_code))]

/// Window length handed to the model.
///
/// Six seconds, not two. Measured against a 10-second recording with `base.en`: at 2000 ms the
/// model garbled most content words ("apples" came back as "after"), at 4000 ms it got most of
/// them, and at 6000 ms it was word-perfect. Whisper was trained on 30-second context and has
/// too little to work with in a two-second slice, so the window is an accuracy dial first and a
/// latency dial second. The feature can afford it: the answer is precomputed on a timer, so the
/// transcript running a few seconds behind costs the user nothing.
pub const WINDOW_MS: u32 = 6_000;
/// How much of the previous window is repeated, so boundary words aren't cut in half.
pub const OVERLAP_MS: u32 = 500;
/// Below this a window is room noise, not speech, and never reaches the model.
pub const SILENCE_FLOOR_DBFS: f32 = -60.0;
/// A leftover tail shorter than this is not worth a model run; no word fits in it.
pub const MIN_FLUSH_MS: u32 = 250;

/// One window of 16 kHz mono audio, stamped with where it starts in the session.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub t_ms: u64,
    pub samples: Vec<f32>,
}

/// Cuts a continuous stream into overlapping windows. One per stream, so the two speakers
/// stay on separate clocks and separate buffers.
#[derive(Debug)]
pub struct Windower {
    rate: u32,
    window: usize,
    hop: usize,
    buf: Vec<f32>,
    /// Samples already retired from the front of `buf`, which is where `t_ms` comes from.
    offset: u64,
}

impl Windower {
    pub fn new(rate: u32, window_ms: u32, overlap_ms: u32) -> Self {
        let window = samples_for(rate, window_ms).max(1);
        // An overlap at or past the window length would never advance; clamp to one hop.
        let overlap = samples_for(rate, overlap_ms).min(window.saturating_sub(1));
        Self {
            rate,
            window,
            hop: window - overlap,
            buf: Vec::with_capacity(window * 2),
            offset: 0,
        }
    }

    /// The window and hop the rates worked out to. Only the tests look at them; the engine
    /// just pushes audio and takes whatever comes back.
    #[cfg(test)]
    pub fn window_len(&self) -> usize {
        self.window
    }

    #[cfg(test)]
    pub fn hop_len(&self) -> usize {
        self.hop
    }

    /// Appends audio and returns every window that is now complete.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Chunk> {
        self.buf.extend_from_slice(samples);

        let mut chunks = Vec::new();
        while self.buf.len() >= self.window {
            chunks.push(Chunk {
                t_ms: self.offset * 1000 / self.rate as u64,
                samples: self.buf[..self.window].to_vec(),
            });
            self.buf.drain(..self.hop);
            self.offset += self.hop as u64;
        }
        chunks
    }

    /// The tail that never filled a window, padded with silence so the model will take it.
    ///
    /// Without this the last stretch of a session is dropped: windows only come out once
    /// `window` samples are buffered, so up to a full window of speech sits in `buf` when the
    /// user stops. Returns `None` when the leftover is too short to be a word.
    pub fn flush(&mut self) -> Option<Chunk> {
        if self.buf.len() < samples_for(self.rate, MIN_FLUSH_MS) {
            self.buf.clear();
            return None;
        }

        let mut samples = std::mem::take(&mut self.buf);
        let t_ms = self.offset * 1000 / self.rate as u64;
        self.offset += samples.len() as u64;
        samples.resize(self.window, 0.0);
        Some(Chunk { t_ms, samples })
    }

    /// Drops buffered audio without emitting it. A session gets a fresh `Windower` per lane
    /// when it starts, so nothing in the engine needs this; the tests do.
    #[cfg(test)]
    pub fn reset(&mut self) {
        self.buf.clear();
    }
}

fn samples_for(rate: u32, ms: u32) -> usize {
    (rate as u64 * ms as u64 / 1000) as usize
}

/// The VAD gate. Takes a level rather than the samples so it needs no audio device to test and
/// no second copy of the metering in `tableside-ai-audio`.
pub fn is_speech(rms_dbfs: f32) -> bool {
    rms_dbfs > SILENCE_FLOOR_DBFS
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 16_000;

    #[test]
    fn window_and_hop_follow_the_spec() {
        let windower = Windower::new(RATE, WINDOW_MS, OVERLAP_MS);
        assert_eq!(windower.window_len(), 96_000, "6s at 16 kHz");
        assert_eq!(windower.hop_len(), 88_000, "5.5s hop leaves a 0.5s overlap");
    }

    #[test]
    fn nothing_is_emitted_until_a_window_is_full() {
        let mut windower = Windower::new(RATE, WINDOW_MS, OVERLAP_MS);
        assert!(windower.push(&vec![0.1; 95_999]).is_empty());
        let chunks = windower.push(&[0.1]);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].samples.len(), 96_000);
        assert_eq!(chunks[0].t_ms, 0);
    }

    #[test]
    fn windows_advance_by_the_hop_and_overlap_by_half_a_second() {
        let mut windower = Windower::new(RATE, WINDOW_MS, OVERLAP_MS);
        // Ramp, so every sample is identifiable. Three 6s windows need 96k + 2 hops of 88k.
        let audio: Vec<f32> = (0..280_000).map(|i| i as f32).collect();
        let chunks = windower.push(&audio);

        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].t_ms, 0);
        assert_eq!(chunks[1].t_ms, 5_500);
        assert_eq!(chunks[2].t_ms, 11_000);

        assert_eq!(chunks[0].samples[0], 0.0);
        assert_eq!(chunks[1].samples[0], 88_000.0);
        // The last 0.5s of one window is the first 0.5s of the next.
        assert_eq!(&chunks[0].samples[88_000..], &chunks[1].samples[..8_000]);
    }

    #[test]
    fn a_dribbling_stream_produces_the_same_windows_as_one_big_push() {
        let audio: Vec<f32> = (0..80_000).map(|i| i as f32).collect();

        let mut all_at_once = Windower::new(RATE, WINDOW_MS, OVERLAP_MS);
        let expected = all_at_once.push(&audio);

        let mut dribbled = Windower::new(RATE, WINDOW_MS, OVERLAP_MS);
        let mut got = Vec::new();
        for piece in audio.chunks(512) {
            got.extend(dribbled.push(piece));
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn flush_emits_the_tail_padded_to_a_full_window() {
        let mut windower = Windower::new(16_000, 2_000, 500);
        // 2.6s in: one window comes out, 1.1s stays buffered behind the 1.5s hop.
        let emitted = windower.push(&vec![0.5; 41_600]);
        assert_eq!(emitted.len(), 1);

        let tail = windower.flush().expect("the leftover is a second of audio");
        assert_eq!(tail.samples.len(), 32_000, "padded to the window length");
        assert_eq!(tail.t_ms, 1_500, "stamped where the leftover actually starts");
        assert!(tail.samples[..17_600].iter().all(|s| *s == 0.5), "real audio first");
        assert!(tail.samples[17_600..].iter().all(|s| *s == 0.0), "then silence");
    }

    #[test]
    fn flush_drops_a_tail_too_short_to_hold_a_word() {
        let mut windower = Windower::new(16_000, 2_000, 500);
        windower.push(&vec![0.5; 1_600]); // 100ms, under MIN_FLUSH_MS
        assert!(windower.flush().is_none());
    }

    #[test]
    fn flush_twice_yields_nothing_the_second_time() {
        let mut windower = Windower::new(16_000, 2_000, 500);
        windower.push(&vec![0.5; 16_000]);
        assert!(windower.flush().is_some());
        assert!(windower.flush().is_none(), "the buffer was taken, not copied");
    }

    #[test]
    fn reset_drops_the_partial_window() {
        let mut windower = Windower::new(RATE, WINDOW_MS, OVERLAP_MS);
        windower.push(&vec![0.5; 10_000]);
        windower.reset();
        assert!(windower.push(&vec![0.5; 31_999]).is_empty());
    }

    #[test]
    fn an_overlap_as_long_as_the_window_still_advances() {
        let mut windower = Windower::new(RATE, 1_000, 1_000);
        assert_eq!(windower.hop_len(), 1);
        assert_eq!(windower.push(&vec![0.1; 16_000]).len(), 1);
    }

    #[test]
    fn the_gate_passes_speech_and_stops_silence() {
        assert!(is_speech(-30.0));
        assert!(is_speech(-59.9));
        assert!(!is_speech(SILENCE_FLOOR_DBFS));
        assert!(!is_speech(-90.0));
        assert!(!is_speech(f32::NEG_INFINITY));
    }
}
