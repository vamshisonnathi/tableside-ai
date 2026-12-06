# Privacy & Security

**TableSide AI has no telemetry, no analytics, and no hosted backend.**

## 100% Local Mode (Default Audio + Local LLM)

When **Whisper** (default) is used for speech recognition and **100% Local Offline** (`llama-server`, MLX server, or LM Studio) is active (the default for both **Meeting Copilot** and **`Cmd/Ctrl+Shift+G` Text Fix**):

- **Audio never leaves your machine.** Microphone (`You` / `Speaker 2` / `Speaker 3`) and system call audio (`Them`) are processed in memory and transcribed locally. Audio is never written to disk.
- **Multi-speaker separation runs locally** using pure-Rust acoustic MFCC + pitch (`F0`) clustering with zero cloud calls.
- **Transcripts and notes stay in memory** for the duration of the session (4 hours maximum) and are written to disk only if you explicitly click **Export .md**.
- **Meeting Context** (résumé, agenda, notes) is saved locally in your OS app-data `settings.json` and sent only to your configured provider.
- **Downloaded models** (`ggml-*.bin`, `silero-vad.onnx`, `*.gguf`) are fetched once directly from Hugging Face over HTTPS with `x-linked-etag` SHA-256 and byte-length verification, then cached locally.

## Optional Cloud Modes

- **Optional Cloud Polish (`Ctrl+Shift+P` via Google Gemini, ChatGPT, Claude, Groq):** Only sent to the cloud if you explicitly press your Cloud Polish shortcut (`Ctrl+Shift+P`) or switch Meeting Copilot away from Local. Cloud meetings keep `Auto: Off` unless you enable auto-suggestions.
- **Cloud Speech (Deepgram):** Used only if you switch the speech engine from Whisper to Deepgram; streams 16 kHz stereo PCM directly to Deepgram using your Deepgram key.

## Secret Storage, Permissions & Logs

- **Credential isolation:** Saved API keys are stored locally in `settings.json` with `0600` (owner-only read/write) permissions on macOS/Linux and are redacted before crossing IPC into the WebView DOM.
- **Local endpoint safety:** Custom `http://` endpoints are restricted to loopback addresses (`127.0.0.1`, `localhost`, `::1`); remote endpoints require `https://`, and cloud metadata ranges (`169.254.*`) are rejected.
- **Clipboard:** Text Fix places a temporary sentinel marker on the clipboard to capture your highlighted selection, then restores your previous clipboard contents (or clears the clipboard if empty).
- **Diagnostic Logs:** Rotating local logs (`logs/tableside-ai.log`, max 512 KB) record only lifecycle status and readable error summaries — never API keys, clipboard text, or transcript dialogue.
