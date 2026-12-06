//! Opening the two capture streams.
//!
//! `Source::Mic` is the default input device. `Source::System` records the machine's own
//! output by opening an *input* stream on the default *output* device — WASAPI loopback on
//! Windows, a CoreAudio process tap on macOS 14.6+. Neither needs a virtual audio device.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    Device, Error as CpalError, ErrorKind, FromSample, Sample, SampleFormat, StreamConfig,
    SupportedStreamConfig,
};

use crate::resample::to_16k_mono;
use crate::ring::{Ring, RING_SECONDS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The user's microphone.
    Mic,
    /// Everything the machine is playing: the other side of the call.
    System,
}

impl Source {
    /// Label used in the transcript. Exact, because the streams are never mixed.
    pub fn speaker(self) -> &'static str {
        match self {
            Source::Mic => "You",
            Source::System => "Them",
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Source::Mic => "mic",
            Source::System => "system",
        }
    }

    pub const ALL: [Source; 2] = [Source::Mic, Source::System];
}

#[derive(Debug, Clone)]
pub struct CaptureSpec {
    pub source: Source,
    pub device_name: String,
    pub input_rate: u32,
    pub channels: u16,
    pub sample_format: String,
    /// True when this stream is recording a device's own output.
    pub loopback: bool,
}

pub struct Capture {
    spec: CaptureSpec,
    ring: Arc<Ring>,
    errors: Arc<Mutex<Vec<String>>>,
    stream: cpal::Stream,
}

impl Capture {
    pub fn spec(&self) -> &CaptureSpec {
        &self.spec
    }

    /// Anything the audio backend reported since the stream opened.
    pub fn errors(&self) -> Vec<String> {
        self.errors.lock().map(|e| e.clone()).unwrap_or_default()
    }

    /// Takes everything captured so far, resampled to 16 kHz mono.
    pub fn drain_16k_mono(&self) -> Vec<f32> {
        let taken = self.ring.drain();
        to_16k_mono(&taken, self.spec.input_rate)
    }

    /// Samples lost because nothing drained the ring in time. Non-zero means a stalled consumer.
    pub fn dropped(&self) -> usize {
        self.ring.dropped()
    }

    /// The shared ring. Unlike [`Capture`] itself this is `Send + Sync`, so it is how audio
    /// leaves the thread that owns the stream.
    pub fn ring(&self) -> Arc<Ring> {
        Arc::clone(&self.ring)
    }

    fn error_sink(&self) -> Arc<Mutex<Vec<String>>> {
        Arc::clone(&self.errors)
    }

    pub fn stop(self) {
        let _ = self.stream.pause();
    }
}

/// A capture owned by its own thread.
///
/// cpal's `Stream` is not `Send` on macOS — it holds a `Box<dyn Monitor>` with no `Send` bound —
/// so a capture can never be moved into an async task. One thread opens it and does nothing but
/// hold it alive; everything else reads the ring, which is `Send + Sync`.
pub struct Streaming {
    spec: CaptureSpec,
    ring: Arc<Ring>,
    errors: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Streaming {
    pub fn spec(&self) -> &CaptureSpec {
        &self.spec
    }

    /// Takes everything captured so far, resampled to 16 kHz mono.
    pub fn drain_16k_mono(&self) -> Vec<f32> {
        to_16k_mono(&self.ring.drain(), self.spec.input_rate)
    }

    pub fn dropped(&self) -> usize {
        self.ring.dropped()
    }

    pub fn errors(&self) -> Vec<String> {
        self.errors.lock().map(|e| e.clone()).unwrap_or_default()
    }

    /// Stops the stream and waits for its thread, so the device is released before this returns.
    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Streaming {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Opens `source` on its own thread. The error is the one [`open_with`] would give, so a
/// permission prompt or a vanished device still reads as a sentence.
pub fn spawn(source: Source, device_name: Option<String>) -> Result<Streaming, String> {
    let stop = Arc::new(AtomicBool::new(false));
    let owned_stop = Arc::clone(&stop);
    let (tx, rx) = mpsc::channel();

    let thread = std::thread::Builder::new()
        .name(format!("tableside-ai-audio-{}", source.id()))
        .spawn(move || match open_with(source, device_name.as_deref()) {
            Ok(capture) => {
                let handed = (
                    capture.spec().clone(),
                    capture.ring(),
                    capture.error_sink(),
                );
                if tx.send(Ok(handed)).is_err() {
                    return;
                }
                while !owned_stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(100));
                }
                capture.stop();
            }
            Err(error) => {
                let _ = tx.send(Err(error));
            }
        })
        .map_err(|e| format!("Couldn't start a thread for the {} stream: {e}", source.id()))?;

    // The thread reports the outcome of opening the device before it settles into its hold loop.
    let (spec, ring, errors) = rx
        .recv()
        .map_err(|_| {
            format!(
                "The {} stream stopped before it opened. Try starting the session again.",
                source.id()
            )
        })??;

    Ok(Streaming {
        spec,
        ring,
        errors,
        stop,
        thread: Some(thread),
    })
}

/// Every device that can feed `source`, for the device pickers in the settings tab.
/// For `System` these are *output* devices: the loopback tap records what they play.
pub fn devices(source: Source) -> Vec<String> {
    let host = cpal::default_host();
    let found = match source {
        Source::Mic => host.input_devices(),
        Source::System => host.output_devices(),
    };

    let Ok(found) = found else {
        return Vec::new();
    };
    found
        .filter_map(|device| device.description().ok().map(|d| d.name().to_string()))
        .collect()
}

pub fn open(source: Source) -> Result<Capture, String> {
    open_with(source, None)
}

/// `device_name` of `None` uses the system default.
pub fn open_with(source: Source, device_name: Option<&str>) -> Result<Capture, String> {
    let host = cpal::default_host();

    let device = match device_name.map(str::trim).filter(|name| !name.is_empty()) {
        Some(wanted) => find_device(&host, source, wanted)?,
        None => match source {
            Source::Mic => host.default_input_device().ok_or_else(|| {
                "No microphone found. Pick an input device in System Settings \u{2192} Sound."
                    .to_string()
            })?,
            Source::System => host.default_output_device().ok_or_else(|| {
                "No audio output device found, so there is nothing to record the other side from."
                    .to_string()
            })?,
        },
    };

    // No supports_input() check: cpal creates the loopback tap precisely when an output
    // device reports no input configs, so a pre-flight check would reject the valid case.
    let device_name = device
        .description()
        .map(|description| description.name().to_string())
        .unwrap_or_else(|_| "<unnamed device>".to_string());
    let loopback = source == Source::System;

    let supported = pick_config(&device, loopback, &device_name)?;
    let sample_format = supported.sample_format();
    let config: StreamConfig = supported.config();
    let channels = config.channels;
    let input_rate = config.sample_rate;

    let ring = Arc::new(Ring::for_seconds(input_rate, RING_SECONDS));
    let errors = Arc::new(Mutex::new(Vec::<String>::new()));

    let stream = build_stream(
        &device,
        config.clone(),
        sample_format,
        channels as usize,
        ring.clone(),
        errors.clone(),
    )
    .map_err(|e| describe(&device_name, source, &e))?;

    stream
        .play()
        .map_err(|e| describe(&device_name, source, &e))?;

    Ok(Capture {
        spec: CaptureSpec {
            source,
            device_name,
            input_rate,
            channels,
            sample_format: format!("{sample_format:?}"),
            loopback,
        },
        ring,
        errors,
        stream,
    })
}

fn find_device(
    host: &cpal::Host,
    source: Source,
    wanted: &str,
) -> Result<Device, String> {
    let found = match source {
        Source::Mic => host.input_devices(),
        Source::System => host.output_devices(),
    }
    .map_err(|e| format!("Couldn't list audio devices ({e})."))?;

    for device in found {
        if let Ok(description) = device.description() {
            if description.name() == wanted {
                return Ok(device);
            }
        }
    }

    Err(format!(
        "\"{wanted}\" isn't connected any more. Pick another {} device in the Live Call settings.",
        source.id()
    ))
}

/// Turns a cpal error into a sentence the overlay can show, naming the fix where there is one.
fn describe(device_name: &str, source: Source, error: &CpalError) -> String {
    match error.kind() {
        ErrorKind::PermissionDenied => match source {
            Source::Mic => format!(
                "Microphone access was denied for \"{device_name}\". Allow it in System Settings \u{2192} \
Privacy & Security \u{2192} Microphone."
            ),
            Source::System => format!(
                "System audio access was denied for \"{device_name}\". Allow it in System Settings \u{2192} \
Privacy & Security \u{2192} Screen & System Audio Recording."
            ),
        },
        ErrorKind::DeviceBusy => format!(
            "\"{device_name}\" is in use by another app, so the {} stream can't start.",
            source.id()
        ),
        ErrorKind::UnsupportedConfig | ErrorKind::UnsupportedOperation => format!(
            "\"{device_name}\" doesn't support being recorded for the {} stream ({error}).",
            source.id()
        ),
        _ => format!(
            "Couldn't start \"{device_name}\" for the {} stream: {error}",
            source.id()
        ),
    }
}

/// A loopback stream follows the output device's own format; a real input device has its own.
fn pick_config(
    device: &Device,
    loopback: bool,
    device_name: &str,
) -> Result<SupportedStreamConfig, String> {
    let first = if loopback {
        device.default_output_config()
    } else {
        device.default_input_config()
    };
    if let Ok(config) = first {
        return Ok(config);
    }

    let fallback = if loopback {
        device.default_input_config()
    } else {
        device.default_output_config()
    };
    fallback.map_err(|e| {
        format!("\"{device_name}\" reported no usable capture format ({e}).")
    })
}

fn build_stream(
    device: &Device,
    config: StreamConfig,
    format: SampleFormat,
    channels: usize,
    ring: Arc<Ring>,
    errors: Arc<Mutex<Vec<String>>>,
) -> Result<cpal::Stream, CpalError> {
    match format {
        SampleFormat::F32 => build::<f32>(device, config, channels, ring, errors),
        SampleFormat::F64 => build::<f64>(device, config, channels, ring, errors),
        SampleFormat::I8 => build::<i8>(device, config, channels, ring, errors),
        SampleFormat::I16 => build::<i16>(device, config, channels, ring, errors),
        SampleFormat::I32 => build::<i32>(device, config, channels, ring, errors),
        SampleFormat::U8 => build::<u8>(device, config, channels, ring, errors),
        SampleFormat::U16 => build::<u16>(device, config, channels, ring, errors),
        SampleFormat::U32 => build::<u32>(device, config, channels, ring, errors),
        other => Err(CpalError::with_message(
            ErrorKind::UnsupportedConfig,
            format!("sample format {other:?} is not supported"),
        )),
    }
}

fn build<T>(
    device: &Device,
    config: StreamConfig,
    channels: usize,
    ring: Arc<Ring>,
    errors: Arc<Mutex<Vec<String>>>,
) -> Result<cpal::Stream, CpalError>
where
    T: cpal::SizedSample,
    f32: FromSample<T>,
{
    device.build_input_stream::<T, _, _>(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            // Real-time thread: downmix in place and move an index. No lock, no allocation.
            if channels <= 1 {
                for sample in data {
                    ring.push_one(f32::from_sample(*sample));
                }
            } else {
                for frame in data.chunks(channels) {
                    let sum: f32 = frame.iter().map(|s| f32::from_sample(*s)).sum();
                    ring.push_one(sum / frame.len() as f32);
                }
            }
        },
        move |err: CpalError| {
            if let Ok(mut sink) = errors.lock() {
                sink.push(err.to_string());
            }
        },
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speaker_labels_are_fixed_per_stream() {
        assert_eq!(Source::Mic.speaker(), "You");
        assert_eq!(Source::System.speaker(), "Them");
    }

    #[test]
    fn ids_match_the_settings_keys() {
        assert_eq!(Source::Mic.id(), "mic");
        assert_eq!(Source::System.id(), "system");
    }

    #[test]
    fn all_covers_both_streams() {
        assert_eq!(Source::ALL.len(), 2);
        assert!(Source::ALL.contains(&Source::Mic));
        assert!(Source::ALL.contains(&Source::System));
    }
}
