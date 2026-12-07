# TableSide AI

**Private, 100% local-first AI Meeting Copilot & Text Fix — available as a zero-install Browser Edition (`web/`) and a Native Desktop App (`src-tauri/`):**

| Edition | Who it's for | Requirements | How to start |
| :--- | :--- | :--- | :--- |
| **Option A: Browser Edition** | Everyone — instant try, zero trust/admin prompts | Chrome / Edge (`WebGPU` or Cloud key) | Open [Live Web App](https://vamshisonnathi.github.io/tableside-ai/) or run `npm install && npm start` (Node.js only — **no Visual Studio, CMake, or Rust**) |
| **Option B1: Desktop Installer** | Non-developers wanting OS-wide `Cmd/Ctrl+Shift+G` | None | Download `.exe`/`.msi` (Windows) or `.dmg` (macOS) from [Releases](https://github.com/vamshisonnathi/tableside-ai/releases) |
| **Option B2: Desktop Source** | Contributors modifying Rust / CoreAudio | Rust, CMake, VS Build Tools (Win) / Xcode CLT (Mac) | `./start.sh` (macOS/Linux) or `.\start.ps1` (Windows) |

---

## Option A: Browser Edition (`web/` — Fastest Way)

**Zero Visual Studio, zero CMake, zero Rust, zero `.exe` prompts:**

```bash
git clone https://github.com/vamshisonnathi/tableside-ai.git && cd tableside-ai
npm install && npm start
```

- Opens `TableSide AI — Browser Edition` directly in your browser (or visit [GitHub Pages](https://vamshisonnathi.github.io/tableside-ai/) directly without cloning).
- **Local AI in Browser:** Downloads **Whisper (`onnx-community/whisper-base.en`)** + **Qwen 2.5 WebGPU (`@mlc-ai/web-llm`)** directly from Hugging Face once and caches them in browser storage (`IndexedDB`/Cache Storage).
- **Live Meeting Copilot:** Captures your Mic (`You`) + Google Meet / Teams / Zoom browser tab audio (`Them`, zero drivers) and generates **Suggested Answers**, **Questions to Ask Them**, **Recap & Actions**, and **Ask**.
- **Text Fix & Cloud Polish:** Instant in-browser proofreading (`Ctrl/Cmd+Enter`) plus optional 1-click Cloud AI (**Gemini**, **ChatGPT**, **Claude**, or **Groq**).

---

## Option B: Native Desktop Edition (`src-tauri/` — System-Wide Hotkeys)

Use the Desktop Edition when you want **system-wide `Cmd+Shift+G` / `Ctrl+Shift+G` inside any native desktop app** (Mail, Slack, Word, Notepad) and native macOS CoreAudio call capture:

1. **Prebuilt Installer (no compilers needed):** Download from [GitHub Releases](https://github.com/vamshisonnathi/tableside-ai/releases).
2. **Build from source:**

**macOS / Linux:**
```bash
git clone https://github.com/vamshisonnathi/tableside-ai.git && cd tableside-ai && ./start.sh
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/vamshisonnathi/tableside-ai.git; cd tableside-ai; .\start.ps1
```

`start.sh` (macOS) and `start.ps1` (Windows `winget`) check/install missing native prerequisites (`node`, `cmake`, `rustup`, plus `llama.cpp` on macOS or VS C++ Build Tools on Windows), install dependencies, and launch `TableSide AI`. For a standalone native `.app` / installer bundle instead of dev mode, run `./start.sh --build` (macOS/Linux) or `.\start.ps1 -Build` (Windows). Once open, **Meeting Copilot works 100% offline automatically** (Whisper + local Qwen 2.5 3B).

<details>
<summary>Manual prerequisites & release build</summary>

- **Node.js 18+** and **Rust** (`rustup default stable`, Rust ≥ 1.77.2)
- **CMake** (to compile local `whisper.cpp`):
  - **macOS:** `brew install cmake llama.cpp` + Xcode Command Line Tools (`xcode-select --install`), **macOS 14.6+** for native CoreAudio system-audio loopback (no BlackHole required)
  - **Windows:** MSVC Build Tools + CMake
  - **Linux:** `libwebkit2gtk-4.1-dev`, `libayatana-appindicator3-dev`, `librsvg2-dev`, `libssl-dev`, `libasound2-dev`, `cmake`
- Build a standalone native installer/app bundle with `npm run tauri build` (or run `npm start` anytime after cloning).

</details>

---

## AI Setup (Zero-Friction Split by Task)

`TableSide AI` works **100% offline with zero accounts or API keys by default** for both **Live Meeting Copilot** and **Quick Text Fix**:

### Default: 100% Local Offline (Meetings + `Cmd+Shift+G` / `Ctrl+Shift+G`)
- Runs privately on your machine using **Whisper `base.en` (`q5_1`, ~60 MB)** + **Qwen 2.5 3B Instruct (`Q4_K_M`, ~2.1 GB)** via `llama-server` (`llama.cpp` with Apple Silicon Metal `-ngl 99` and `cache_prompt: true` KV-cache reuse).
- On macOS, if `llama-server` is missing, `TableSide AI` installs `llama.cpp` via Homebrew automatically and downloads + SHA-256 verifies models once into your OS app-data folder.
- Switch between `Auto: Off` (default, answers only when you click), `Auto: Answers`, `Auto: Questions`, or `Both` in Live Copilot.

### Optional Cloud Polish (`Ctrl+Shift+P`)
1. Open **Settings → 1-Click AI Connect** and click **Google Gemini**, **ChatGPT (OpenAI)**, **Claude (Anthropic)**, or **Groq** if you want flagship cloud rewriting on **`Ctrl+Shift+P`**.
2. Your regular default browser opens using your existing login session. Copying the key connects **`Ctrl+Shift+P` Cloud Polish** automatically while keeping **`Cmd+Shift+G` / `Ctrl+Shift+G`** and **Live Meetings** on `100% Local Offline`.
3. Highlight editable text anywhere and press **`Cmd+Shift+G`** or **`Ctrl+Shift+G`** (`CmdOrCtrl+Shift+G`, customizable in **Settings → Advanced**).

---

## Key Features

- **Split-Pane Live Workspace & Floating Overlay:** Full-height live transcript on the left with `↓ Jump to latest` smart auto-scroll; **Suggest Answer**, **Questions to Ask Them**, **Recap & Actions**, and an **Ask** bar on the right — plus a resizable **Float Overlay** (`×` or `Esc` to close).
- **Single-Mic Multi-Speaker Separation:** Pure-Rust MFCC + fundamental pitch (`F0`) acoustic diarizer automatically distinguishes voices (`You`, `Speaker 2`, `Speaker 3`, … on one mic; `Them`, `Them 2`, … on call audio). Click any speaker badge to rename all past and future turns (syncing with `Export .md` and Live Copilot prompts).
- **Fast Live Captions:** Adaptive 350 ms speech-pause VAD (3.5 s max turn) streams `speaking…` interim captions roughly every 0.8 s instead of waiting for full chunks.
- **Meeting Context & Rolling Summary:** Paste your résumé, job description, or agenda in **Settings → Meeting Context**; relevant snippets are pinned locally while long calls fold older speech into a ≤150-word rolling summary (4-hour retention).

| Shortcut | Action |
| --- | --- |
| `Cmd+Shift+G` / `Ctrl+Shift+G` | Fix spelling & grammar locally in place (100% offline; configurable) |
| `Ctrl+Shift+P` | Cloud Polish: rewrite & improve clarity via optional Cloud AI (configurable) |
| `CmdOrCtrl+Shift+L` | Start / Stop Live Meeting Copilot & toggle overlay |
| `CmdOrCtrl+Shift+A` | Focus the Live Copilot Ask input |

---

## Permissions (macOS)

Click the **Audio** / **Hotkey** pills in the footer (or **Settings → Advanced → Permissions & Logs**):
- **Microphone** — captures your side or single-mic room discussion.
- **Screen & System Audio Recording** — captures call output via macOS CoreAudio process taps (`AudioHardwareCreateProcessTap`), with no virtual drivers needed.
- **Accessibility** — needed for the global **Text Fix** `Cmd+C` / `Cmd+V` replacement shortcut.

---

## Security & Privacy Architecture

- **No telemetry, no analytics, no hosted backend.**
- **Local settings file hardening:** API keys and configuration live in `settings.json` with strict `0600` owner-only permissions on Unix/macOS.
- **WebView key redaction:** Stored API keys and Deepgram keys are redacted with a sentinel mask (`STORED_KEY_MASK`) before crossing Tauri IPC into React — plaintext secrets never sit in the WebView DOM once saved, and **Clear Key** removes them in one click.
- **Locked-down Tauri WebView & Endpoint validation:** `withGlobalTauri: false`, strict CSP (`default-src 'self'; script-src 'self'`), HTTPS-only browser deep-links, and endpoint validation blocking non-loopback `http://` and link-local cloud metadata IPs (`169.254.*`).
- **Verified model downloads:** GGUF/GGML/ONNX weights are verified against Hugging Face `x-linked-etag` SHA-256 digests and exact byte length before activation.

See [PRIVACY.md](PRIVACY.md) for full details.

---

## Development & Tests

```bash
npm start                    # launch zero-install Browser Edition (web/)
npm run web:build            # typecheck + production bundle for Browser Edition
npm test                     # runs all Rust workspace tests + Desktop TypeScript & Vite build
npm run check                # desktop typecheck + cargo check across all targets
# Optional: probe mic + loopback audio levels directly from terminal
cargo run --manifest-path src-tauri/Cargo.toml -p tableside-ai-audio --bin audio_probe -- ./audio-probe 5
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for architecture notes.

## License

MIT
