# Security Policy

## Reporting a Vulnerability

Please do not open a public GitHub issue for security vulnerabilities.
Instead, report security findings privately through GitHub Security Advisories
on the `vamshisonnathi/tableside-ai` repository.

## Security Model

- No telemetry, analytics, or hosted backend.
- Stored API keys live locally in `settings.json` (`0600` owner-only permissions
  on macOS/Linux) and are masked before reaching the WebView DOM.
- GGUF/GGML/ONNX model weights are verified with Hugging Face `x-linked-etag`
  SHA-256 checksums and exact byte length before activation.

See [PRIVACY.md](PRIVACY.md) for full details.
