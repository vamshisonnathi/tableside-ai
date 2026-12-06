//! Proves both capture streams work before any UI is built.
//!
//!     cargo run -p tableside-ai-audio --bin audio_probe [output-dir] [seconds]
//!
//! Records the microphone and the system output at the same time, writes one WAV each,
//! and prints the level of both. Exits non-zero if either stream is missing or silent.

use std::path::PathBuf;
use std::time::Duration;

use tableside_ai_audio::{peak_dbfs, rms_dbfs, spawn, wav, Source, Streaming, SILENCE_DBFS};

fn main() {
    let mut args = std::env::args().skip(1);
    let out_dir = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("audio-probe"));
    let seconds: f32 = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(5.0);

    println!("TableSide AI audio probe");
    println!("  writing to: {}", absolute(&out_dir).display());
    println!("  duration:   {seconds} s per stream (both recorded at once)\n");

    // The same thread-owned path the app uses, so the probe proves the production code.
    let mut streams: Vec<(Source, Result<Streaming, String>)> = Vec::new();
    for source in Source::ALL {
        let opened = spawn(source, None);
        match &opened {
            Ok(capture) => {
                let spec = capture.spec();
                println!(
                    "  [{}] {} \u{2014} {} Hz, {} ch, {}{}",
                    spec.source.speaker(),
                    spec.device_name,
                    spec.input_rate,
                    spec.channels,
                    spec.sample_format,
                    if spec.loopback { ", loopback" } else { "" }
                );
            }
            Err(error) => println!("  [{}] FAILED: {error}", source.speaker()),
        }
        streams.push((source, opened));
    }

    if streams.iter().all(|(_, s)| s.is_err()) {
        eprintln!("\nNeither stream opened; nothing to record.");
        std::process::exit(1);
    }

    println!("\n  Speak for the mic, and keep audio playing for the system stream.");
    for remaining in (1..=3).rev() {
        println!("  starting in {remaining}\u{2026}");
        std::thread::sleep(Duration::from_secs(1));
    }

    // Drop whatever was captured during the countdown so the files hold only the test window.
    for (_, stream) in &streams {
        if let Ok(capture) = stream {
            let _ = capture.drain_16k_mono();
        }
    }

    println!("  recording\u{2026}");
    std::thread::sleep(Duration::from_secs_f32(seconds));
    println!("  done\n");

    let mut failures: Vec<String> = Vec::new();

    for (source, stream) in &streams {
        let capture = match stream {
            Ok(capture) => capture,
            Err(error) => {
                failures.push(format!("{} stream never opened: {error}", source.speaker()));
                continue;
            }
        };

        let samples = capture.drain_16k_mono();
        let path = out_dir.join(format!("{}.wav", source.id()));

        if let Err(error) = wav::write_16k_mono(&path, &samples) {
            failures.push(error);
            continue;
        }

        let rms = rms_dbfs(&samples);
        let peak = peak_dbfs(&samples);
        let has_signal = rms > SILENCE_DBFS;

        println!(
            "  [{}] {:>6} samples  {:>6.1} s  rms {:>6.1} dBFS  peak {:>6.1} dBFS  {}",
            source.speaker(),
            samples.len(),
            samples.len() as f32 / tableside_ai_audio::TARGET_RATE as f32,
            rms,
            peak,
            if has_signal { "SIGNAL" } else { "SILENT" }
        );
        println!("        {}", absolute(&path).display());

        let dropped = capture.dropped();
        if dropped > 0 {
            println!("        dropped {dropped} samples: the ring buffer was not drained in time");
        }
        for error in capture.errors() {
            println!("        stream error: {error}");
        }

        if !has_signal {
            failures.push(format!(
                "{} stream is silent (rms {rms:.1} dBFS, below {SILENCE_DBFS} dBFS)",
                source.speaker()
            ));
        }
    }

    if failures.is_empty() {
        println!("\nBoth streams have signal.");
        return;
    }

    eprintln!("\nProblems:");
    for failure in &failures {
        eprintln!("  - {failure}");
    }
    std::process::exit(1);
}

fn absolute(path: &std::path::Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    })
}
