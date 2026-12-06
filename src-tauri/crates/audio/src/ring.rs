//! A lock-free single-producer single-consumer sample ring.
//!
//! The audio callback runs on a real-time thread: it must never allocate, never block and never
//! wait on a consumer. Pushing into a `Mutex<Vec<f32>>` does all three (the lock can be held by
//! the drain, and `Vec` reallocates as it grows), which is what produced the overrun warnings in
//! the first probe run. Here the storage is allocated once and both sides only move an index.
//!
//! When the consumer stalls the writer drops the newest samples rather than overwriting what the
//! consumer is reading, and counts them, so a stall is reportable instead of silent corruption.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// How much slack the ring holds. An STT window is 2s, so ten seconds is a wide margin.
pub const RING_SECONDS: usize = 10;

pub struct Ring {
    /// `f32` bit patterns: `AtomicU32` keeps this sound without `unsafe`.
    slots: Vec<AtomicU32>,
    mask: usize,
    /// Monotonic counters, so `write - read` is the fill level without an empty/full ambiguity.
    write: AtomicUsize,
    read: AtomicUsize,
    dropped: AtomicUsize,
}

impl Ring {
    /// Rounds up to a power of two so the index wrap is a mask, not a division.
    pub fn with_capacity(min_slots: usize) -> Self {
        let capacity = min_slots.max(2).next_power_of_two();
        Self {
            slots: (0..capacity).map(|_| AtomicU32::new(0)).collect(),
            mask: capacity - 1,
            write: AtomicUsize::new(0),
            read: AtomicUsize::new(0),
            dropped: AtomicUsize::new(0),
        }
    }

    /// Sized for `seconds` of mono audio at `rate`.
    pub fn for_seconds(rate: u32, seconds: usize) -> Self {
        Self::with_capacity(rate as usize * seconds)
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.write
            .load(Ordering::Acquire)
            .wrapping_sub(self.read.load(Ordering::Acquire))
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Samples the writer had to throw away because the consumer fell behind.
    pub fn dropped(&self) -> usize {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Writer side. Call from the audio callback only. Returns how many samples were dropped.
    pub fn push(&self, samples: &[f32]) -> usize {
        let write = self.write.load(Ordering::Relaxed);
        let read = self.read.load(Ordering::Acquire);
        let free = self.slots.len() - write.wrapping_sub(read);
        let taken = free.min(samples.len());

        for (offset, sample) in samples[..taken].iter().enumerate() {
            self.slots[write.wrapping_add(offset) & self.mask]
                .store(sample.to_bits(), Ordering::Relaxed);
        }
        // Release: the stores above must be visible before the consumer sees the new index.
        self.write
            .store(write.wrapping_add(taken), Ordering::Release);

        let lost = samples.len() - taken;
        if lost > 0 {
            self.dropped.fetch_add(lost, Ordering::Relaxed);
        }
        lost
    }

    /// Writer side helper: push one sample.
    pub fn push_one(&self, sample: f32) -> usize {
        self.push(std::slice::from_ref(&sample))
    }

    /// Consumer side. Appends everything available to `out` and returns how many were taken.
    pub fn drain_into(&self, out: &mut Vec<f32>) -> usize {
        let read = self.read.load(Ordering::Relaxed);
        let write = self.write.load(Ordering::Acquire);
        let available = write.wrapping_sub(read);

        out.reserve(available);
        for offset in 0..available {
            let bits = self.slots[read.wrapping_add(offset) & self.mask].load(Ordering::Relaxed);
            out.push(f32::from_bits(bits));
        }
        self.read
            .store(read.wrapping_add(available), Ordering::Release);
        available
    }

    pub fn drain(&self) -> Vec<f32> {
        let mut out = Vec::new();
        self.drain_into(&mut out);
        out
    }
}

impl std::fmt::Debug for Ring {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ring")
            .field("capacity", &self.capacity())
            .field("len", &self.len())
            .field("dropped", &self.dropped())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_rounds_up_to_a_power_of_two() {
        assert_eq!(Ring::with_capacity(1000).capacity(), 1024);
        assert_eq!(Ring::with_capacity(1024).capacity(), 1024);
        assert_eq!(Ring::with_capacity(0).capacity(), 2);
        assert_eq!(Ring::for_seconds(16_000, 10).capacity(), 262_144);
    }

    #[test]
    fn samples_come_out_in_order() {
        let ring = Ring::with_capacity(16);
        assert!(ring.is_empty());
        assert_eq!(ring.push(&[1.0, 2.0, 3.0]), 0);
        assert_eq!(ring.len(), 3);
        assert_eq!(ring.drain(), vec![1.0, 2.0, 3.0]);
        assert!(ring.is_empty());
        assert_eq!(ring.dropped(), 0);
    }

    #[test]
    fn draining_twice_yields_nothing_the_second_time() {
        let ring = Ring::with_capacity(8);
        ring.push(&[0.5; 4]);
        assert_eq!(ring.drain().len(), 4);
        assert_eq!(ring.drain().len(), 0);
    }

    #[test]
    fn a_full_ring_drops_the_newest_and_counts_them() {
        let ring = Ring::with_capacity(4);
        assert_eq!(ring.push(&[1.0, 2.0, 3.0, 4.0]), 0);
        assert_eq!(ring.push(&[5.0, 6.0]), 2);
        assert_eq!(ring.dropped(), 2);
        // What was already buffered is intact: a stall loses new audio, never old audio.
        assert_eq!(ring.drain(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn indices_wrap_without_losing_samples() {
        let ring = Ring::with_capacity(4);
        let mut expected = Vec::new();
        for round in 0..1000 {
            let batch = [round as f32, round as f32 + 0.25, round as f32 + 0.5];
            assert_eq!(ring.push(&batch), 0, "round {round}");
            expected.extend_from_slice(&batch);
            let taken = ring.drain();
            assert_eq!(taken.len(), 3, "round {round}");
        }
        assert_eq!(ring.dropped(), 0);
        assert_eq!(expected.len(), 3000);
    }

    #[test]
    fn partial_drains_keep_the_remainder() {
        let ring = Ring::with_capacity(8);
        ring.push(&[1.0, 2.0]);
        let mut out = Vec::new();
        assert_eq!(ring.drain_into(&mut out), 2);
        ring.push(&[3.0]);
        assert_eq!(ring.drain_into(&mut out), 1);
        assert_eq!(out, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn single_sample_pushes_work() {
        let ring = Ring::with_capacity(2);
        assert_eq!(ring.push_one(0.1), 0);
        assert_eq!(ring.push_one(0.2), 0);
        assert_eq!(ring.push_one(0.3), 1);
        assert_eq!(ring.drain(), vec![0.1, 0.2]);
    }

    #[test]
    fn a_real_producer_and_consumer_agree_on_every_sample() {
        use std::sync::Arc;

        let ring = Arc::new(Ring::for_seconds(48_000, 1));
        let writer = {
            let ring = Arc::clone(&ring);
            std::thread::spawn(move || {
                for i in 0..200_000u32 {
                    while ring.push_one(i as f32) > 0 {
                        std::thread::yield_now();
                    }
                }
            })
        };

        let mut seen = 0u32;
        while seen < 200_000 {
            for sample in ring.drain() {
                assert_eq!(sample, seen as f32, "sample {seen} came out of order");
                seen += 1;
            }
        }
        writer.join().unwrap();
    }
}
