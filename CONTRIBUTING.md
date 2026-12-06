# Contributing

## Setup

Needs Node 18+ and a Rust toolchain (`rustup default stable`), plus Xcode Command Line Tools on macOS or the MSVC build tools on Windows.
On Linux also install the Tauri system deps (`libwebkit2gtk-4.1-dev`, `libayatana-appindicator3-dev`) and `libssl-dev` — HTTP requests go through the platform TLS stack (Security.framework / SChannel / OpenSSL) to keep the bundle small.

```bash
npm install && npm run tauri dev
```

The window is the settings sheet; the hotkey works while the app runs from `dev`.

```bash
cd src-tauri && cargo test   # cleanup, settings, provider bodies, transcript, precompute, stt
cargo test -p tableside-ai-audio  # capture, resampling, the ring; no tauri tree to build
npm run build                # typecheck + frontend bundle
npm run tauri build          # release bundle
```

## Layout

```
src/                        React windows, plain CSS, no UI framework
src/App.tsx                 settings window (Text fix + Live Call tabs)
src/Overlay.tsx             the live-call overlay; one bundle, chosen by window label
src-tauri/src/lib.rs        hotkeys, the copy → fix → paste flow, every command
src-tauri/src/keys.rs       enigo key simulation (Cmd/Ctrl + C / V)
src-tauri/src/cleanup.rs    strips quotes, preambles and code fences from model replies
src-tauri/src/settings.rs   Settings + LiveSettings, store-plugin persistence
src-tauri/src/providers/    one module per chat provider
src-tauri/src/session.rs    a live session: audio, engine, precompute loop, ask, export
src-tauri/src/transcript.rs rolling two-speaker buffer and the flat-size summary
src-tauri/src/precompute.rs the prompts, the skip gate and the ask history
src-tauri/src/stt/          one module per speech engine
src-tauri/crates/audio/     capture, resampling, the sample ring; no tauri dependency
```

`crates/audio` is a separate crate on purpose: it has no `tauri` dependency, so `cargo test -p
tableside-ai-audio` and the `audio_probe` binary build in seconds instead of pulling in the whole
Tauri tree.

## Working on Live Call Assist

Prove the audio first. Nothing else matters if the two streams aren't real:

```bash
cargo run -p tableside-ai-audio --bin audio_probe -- ./audio-probe 5
```

It records five seconds of each stream, writes `mic.wav` and `system.wav`, prints the level of
both and exits non-zero if either is silent. Run it from a real terminal the first time: macOS
permission prompts are invisible to a background process, and the probe will just hang.

Two constraints that are easy to break by accident:

- **cpal's `Stream` is not `Send` on macOS.** A capture can never be moved into an async task.
  `tableside_ai_audio::spawn` opens it on a dedicated thread and hands back the ring, which is
  `Send + Sync`; read audio through that.
- **Don't pre-check `supports_input()` on the system stream.** cpal's CoreAudio backend creates
  the loopback tap precisely *because* an output device reports no input configs, so the check
  rejects the only path that works.

### Building the local Whisper engine

Whisper inference is behind a build feature, so a plain `cargo build` never compiles it:

```bash
cargo check --features whisper --all-targets
```

`whisper-rs` builds whisper.cpp from C++ through CMake, so `cmake` must be on your `PATH`
(`brew install cmake`) or the build script panics with `is cmake not installed?`. The first
build takes a few minutes and the C++ artifacts are a few hundred megabytes; after that it is
cached. On macOS the `metal` feature is on, which is what keeps a six-second window well under
real time.

Prove the inference, not just the types. There is an ignored test that runs the real model over
a recording with no audio device and no app, through the same `decode_chunk` the live session
calls:

```bash
TABLESIDE_AI_MODEL=~/ggml-base.en-q5_1.bin TABLESIDE_AI_WAV=./audio-probe/mic.wav cargo test --features whisper -- --ignored --nocapture transcribes_a_recording
```

`TABLESIDE_AI_EXPECT` asserts that each of its words appears in the transcript, and
`TABLESIDE_AI_WINDOW_MS` / `TABLESIDE_AI_OVERLAP_MS` override the window geometry so a change to it
can be measured instead of argued about. Make a ground-truth recording with the tools already
on the machine:

```bash
say -o /tmp/s.aiff "the quick brown fox" && afconvert -f WAVE -d LEI16@16000 -c 1 /tmp/s.aiff /tmp/s.wav
```

Two things that test found, both worth knowing before touching this code:

- **Whisper's segment timestamps are relative to the window it was given**, not to the session.
  An earlier de-duplication dropped any segment starting inside the overlap, which sounded right
  and silently threw away every window after the first. De-duplication is now text-level
  (`strip_repeat`), because that is the shape the model's output actually has.
- **Window length drives accuracy much harder than it drives latency.** On the same 10-second
  recording, `base.en` at 2000 ms garbled most content words, at 4000 ms got most of them, and
  at 6000 ms was word-perfect. `WINDOW_MS` is 6000 for that reason; measure before changing it.

### Adding a speech engine

Implement `SttEngine` in `src-tauri/src/stt/<name>.rs` and add it to `ENGINES` in `stt/mod.rs`,
the same shape as the chat providers. `intake()` says how you want audio: `Windowed` for local
inference (`window::Windower` cuts the stream and `window::is_speech` is the silence gate), or
`Interleaved` for a socket that takes both channels. Emit `TranscriptEvent` on the `EventSink`.
Unit-test the request or config construction — the socket URL, the model file, the window maths —
and keep every error a sentence the overlay can show.

Parakeet is registered but its ONNX pipeline is not written: `preflight` refuses rather than
opening a session that transcribes nothing. That is the honest shape for an unfinished engine.

## Adding a provider

1. Create `src-tauri/src/providers/<name>.rs` with a unit struct and `impl Provider for <Name>`:

```rust
use serde_json::{json, Value};
use super::{Provider, ProviderRequest};

pub struct Mistral;

impl Provider for Mistral {
    fn id(&self) -> &'static str { "mistral" }
    fn label(&self) -> &'static str { "Mistral" }
    fn default_model(&self) -> &'static str { "mistral-small-latest" }
    fn key_url(&self) -> &'static str { "https://console.mistral.ai/api-keys" }

    fn build_request(&self, model: &str, prompt: &str, text: &str, api_key: &str) -> ProviderRequest {
        ProviderRequest {
            url: "https://api.mistral.ai/v1/chat/completions".to_string(),
            headers: vec![
                ("authorization", format!("Bearer {api_key}")),
                ("content-type", "application/json".to_string()),
            ],
            body: json!({
                "model": model,
                "messages": [
                    { "role": "system", "content": prompt },
                    { "role": "user", "content": text }
                ]
            }),
        }
    }

    fn extract_text(&self, response: &Value) -> Result<String, String> {
        response
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| "Mistral replied without any text.".to_string())
    }
}
```

2. Register it in `src-tauri/src/providers/mod.rs`:

```rust
mod mistral;
pub use mistral::Mistral;

pub const PROVIDERS: &[&'static (dyn Provider + Sync)] = &[&Groq, &Gemini, &Mistral];
```

   The settings window builds its dropdown from the `provider_catalog` command, so the new entry appears with no frontend change.
3. Add unit tests next to the provider: one asserting the exact request body, one asserting `extract_text`, one asserting the API key never lands in the URL.

## House rules

- Every `Err` is a sentence a user can act on — it is shown verbatim in a notification. No debug formatting of raw errors without context.
- The frontend stays React + plain CSS; no component or styling libraries.
- Keep the release profile small (`opt-level = "s"`, LTO, strip). New dependencies need a reason.
- Commit messages: imperative, under 72 characters.
