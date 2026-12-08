//! Model Manager & local runtime inspector for 100% offline STT, VAD, and LLM inference.
//!
//! Downloads weights from Hugging Face once into `app_data_dir/models/`, computes SHA-256
//! digests during streaming, emits progress events for the UI, supports cancellation/deletion,
//! and detects or launches a local OpenAI-compatible server (`llama-server`, Ollama, MLX, LM Studio).

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt;
use serde::Serialize;
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, Manager};

pub const EVENT_PROGRESS: &str = "models://progress";
pub const LOCAL_SERVER_PORT: u16 = 8080;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelKind {
    Stt,
    Vad,
    Llm,
}

#[derive(Debug, Clone, Copy)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub kind: ModelKind,
    pub url: &'static str,
    pub rel_path: &'static str,
    pub approx_bytes: u64,
    pub exact_bytes: Option<u64>,
    pub recommended_ram_gb: u16,
    pub note: &'static str,
}

pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: "whisper-tiny-en",
        name: "Whisper tiny.en (q5_1)",
        kind: ModelKind::Stt,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q5_1.bin",
        rel_path: "models/ggml-tiny.en-q5_1.bin",
        approx_bytes: 32_166_155,
        exact_bytes: Some(32_166_155),
        recommended_ram_gb: 8,
        note: "Fastest local speech recognition; light on older laptops.",
    },
    CatalogEntry {
        id: "whisper-base-en",
        name: "Whisper base.en (q5_1)",
        kind: ModelKind::Stt,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en-q5_1.bin",
        rel_path: "models/ggml-base.en-q5_1.bin",
        approx_bytes: 59_721_011,
        exact_bytes: Some(59_721_011),
        recommended_ram_gb: 8,
        note: "Default local speech model: balanced accuracy and speed.",
    },
    CatalogEntry {
        id: "whisper-small-en",
        name: "Whisper small.en (q5_1)",
        kind: ModelKind::Stt,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en-q5_1.bin",
        rel_path: "models/ggml-small.en-q5_1.bin",
        approx_bytes: 190_098_681,
        exact_bytes: Some(190_098_681),
        recommended_ram_gb: 16,
        note: "Higher accuracy on accents and technical terms.",
    },
    CatalogEntry {
        id: "silero-vad",
        name: "Silero VAD v5 (ONNX)",
        kind: ModelKind::Vad,
        url: "https://huggingface.co/onnx-community/silero-vad/resolve/main/onnx/model.onnx",
        rel_path: "models/silero-vad.onnx",
        approx_bytes: 2_300_000,
        exact_bytes: None,
        recommended_ram_gb: 8,
        note: "Compact neural voice-activity model weights for ONNX pipelines.",
    },
    CatalogEntry {
        id: "qwen2.5-3b-instruct",
        name: "Qwen 2.5 3B Instruct (Q4_K_M)",
        kind: ModelKind::Llm,
        url: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        rel_path: "models/llm/qwen2.5-3b-instruct-q4_k_m.gguf",
        approx_bytes: 2_100_000_000,
        exact_bytes: None,
        recommended_ram_gb: 16,
        note: "Best fit for 16 GB laptops: crisp bullets, fast KV-cache reuse.",
    },
    CatalogEntry {
        id: "llama-3.2-3b-instruct",
        name: "Llama 3.2 3B Instruct (Q4_K_M)",
        kind: ModelKind::Llm,
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        rel_path: "models/llm/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        approx_bytes: 2_020_000_000,
        exact_bytes: None,
        recommended_ram_gb: 16,
        note: "Fast 3B local assistant model for llama-server.",
    },
];

#[derive(Default)]
pub struct ModelManager {
    active_downloads: Mutex<HashMap<String, Arc<AtomicBool>>>,
    local_server: Mutex<Option<ManagedServer>>,
}

struct ManagedServer {
    model_id: String,
    endpoint: String,
    child: Child,
}

impl Drop for ModelManager {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.local_server.lock() {
            if let Some(mut server) = guard.take() {
                let _ = server.child.kill();
                let _ = server.child.wait();
            }
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelStatus {
    pub id: &'static str,
    pub name: &'static str,
    pub kind: ModelKind,
    pub url: &'static str,
    pub approx_bytes: u64,
    pub recommended_ram_gb: u16,
    pub note: &'static str,
    pub downloaded: bool,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub local_path: String,
    pub downloading: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub id: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percent: u8,
    pub status: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeStatus {
    pub llama_server_installed: bool,
    pub llama_server_running: bool,
    pub llama_server_model: Option<String>,
    pub ollama_reachable: bool,
    pub lm_studio_reachable: bool,
    pub active_endpoint: Option<String>,
    pub active_backend: Option<String>,
    pub whisperkit_installed: bool,
    pub apple_foundation_models: bool,
}

pub fn entry(id: &str) -> Result<&'static CatalogEntry, String> {
    CATALOG
        .iter()
        .find(|item| item.id == id)
        .ok_or_else(|| format!("\"{id}\" isn't a known model in TableSide AI's catalog."))
}

pub fn list_models(app: &AppHandle) -> Result<Vec<ModelStatus>, String> {
    let dir = app_data_dir(app)?;
    let state = app.state::<ModelManager>();
    let active = state
        .active_downloads
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    Ok(CATALOG
        .iter()
        .map(|item| {
            let path = dir.join(item.rel_path);
            let meta = std::fs::metadata(&path).ok();
            let size_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            let downloaded = match (meta, item.exact_bytes) {
                (Some(m), Some(expected)) => m.len() == expected,
                (Some(m), None) => m.len() > 10_000,
                (None, _) => false,
            };
            let sha256 = read_sha256_sidecar(&path);

            ModelStatus {
                id: item.id,
                name: item.name,
                kind: item.kind,
                url: item.url,
                approx_bytes: item.approx_bytes,
                recommended_ram_gb: item.recommended_ram_gb,
                note: item.note,
                downloaded,
                size_bytes,
                sha256,
                local_path: path.display().to_string(),
                downloading: active.contains_key(item.id),
            }
        })
        .collect())
}

pub async fn download_model(app: AppHandle, id: String) -> Result<ModelStatus, String> {
    let item = entry(&id)?;
    let dir = app_data_dir(&app)?;
    let dest = dir.join(item.rel_path);

    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Couldn't create {}: {e}", parent.display()))?;
    }

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let state = app.state::<ModelManager>();
        let mut active = state
            .active_downloads
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if active.contains_key(item.id) {
            return Err(format!("{} is already downloading.", item.name));
        }
        active.insert(item.id.to_string(), Arc::clone(&cancel));
    }

    let result = stream_verified_download(&app, item, &dest, &cancel).await;

    {
        let state = app.state::<ModelManager>();
        let mut active = state
            .active_downloads
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        active.remove(item.id);
    }

    if let Err(err) = result {
        emit_progress(&app, item.id, 0, item.approx_bytes, 0, "error", Some(err.clone()));
        return Err(err);
    }

    list_models(&app)?
        .into_iter()
        .find(|m| m.id == item.id)
        .ok_or_else(|| "Model downloaded, but couldn't refresh its status.".to_string())
}

pub fn cancel_download(app: &AppHandle, id: &str) -> Result<(), String> {
    let state = app.state::<ModelManager>();
    let active = state
        .active_downloads
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(flag) = active.get(id) {
        flag.store(true, Ordering::Relaxed);
        Ok(())
    } else {
        Err("That model isn't downloading right now.".to_string())
    }
}

pub fn delete_model(app: &AppHandle, id: &str) -> Result<(), String> {
    let item = entry(id)?;
    let path = app_data_dir(app)?.join(item.rel_path);
    let partial = partial_path(&path);
    let sha_path = sha256_path(&path);

    for target in [&path, &partial, &sha_path] {
        if target.exists() {
            std::fs::remove_file(target)
                .map_err(|e| format!("Couldn't delete {}: {e}", target.display()))?;
        }
    }
    Ok(())
}

pub async fn detect_local_runtimes(app: &AppHandle) -> RuntimeStatus {
    let llama_bin = find_binary("llama-server");
    let whisperkit_installed = find_binary("whisperkit-cli").is_some();

    let (managed_running, managed_model, managed_endpoint) = {
        let state = app.state::<ModelManager>();
        let mut guard = state
            .local_server
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(server) = guard.as_mut() {
            match server.child.try_wait() {
                Ok(None) => (true, Some(server.model_id.clone()), Some(server.endpoint.clone())),
                _ => {
                    *guard = None;
                    (false, None, None)
                }
            }
        } else {
            (false, None, None)
        }
    };

    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(600))
        .build()
        .ok();

    let llama_8080 = probe(&client, "http://127.0.0.1:8080/v1/models").await
        || probe(&client, "http://127.0.0.1:8080/health").await;
    let ollama_reachable = probe(&client, "http://127.0.0.1:11434/api/tags").await;
    let lm_studio_reachable = probe(&client, "http://127.0.0.1:1234/v1/models").await;

    let (active_endpoint, active_backend) = if llama_8080 {
        (
            managed_endpoint.or_else(|| Some("http://127.0.0.1:8080/v1/chat/completions".to_string())),
            Some(if managed_running {
                "Managed llama-server".to_string()
            } else {
                "Local server (:8080)".to_string()
            }),
        )
    } else if llama_bin.is_none() && lm_studio_reachable {
        (
            Some("http://127.0.0.1:1234/v1/chat/completions".to_string()),
            Some("LM Studio (:1234)".to_string()),
        )
    } else {
        (None, None)
    };

    RuntimeStatus {
        llama_server_installed: llama_bin.is_some(),
        llama_server_running: managed_running || llama_8080,
        llama_server_model: managed_model,
        ollama_reachable,
        lm_studio_reachable,
        active_endpoint,
        active_backend,
        whisperkit_installed,
        apple_foundation_models: supports_apple_foundation_models(),
    }
}

pub async fn start_local_server(app: AppHandle, model_id: String) -> Result<String, String> {
    let item = entry(&model_id)?;
    if item.kind != ModelKind::Llm {
        return Err("Pick a downloaded LLM (.gguf) model to start the local server.".to_string());
    }

    let model_path = app_data_dir(&app)?.join(item.rel_path);
    if !model_path.exists() {
        return Err(format!(
            "Download {} in the Models tab first.",
            item.name
        ));
    }

    let bin = find_binary("llama-server").ok_or_else(|| {
        "llama-server wasn't found on this machine. Install llama.cpp (e.g. `brew install llama.cpp`) \
         or point the Local endpoint at Ollama or LM Studio."
            .to_string()
    })?;

    stop_local_server(&app)?;

    let child = Command::new(&bin)
        .arg("-m")
        .arg(&model_path)
        .arg("--alias")
        .arg(item.id)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(LOCAL_SERVER_PORT.to_string())
        .arg("-c")
        .arg("4096")
        .arg("-ngl")
        .arg("99")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Couldn't start llama-server: {e}"))?;

    let endpoint = format!("http://127.0.0.1:{LOCAL_SERVER_PORT}/v1/chat/completions");
    {
        let state = app.state::<ModelManager>();
        let mut guard = state
            .local_server
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *guard = Some(ManagedServer {
            model_id: item.id.to_string(),
            endpoint: endpoint.clone(),
            child,
        });
    }

    // Give llama-server a brief moment to load Metal weights and bind the port.
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(500))
        .build()
        .ok();
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(250)).await;
        if probe(&client, "http://127.0.0.1:8080/health").await
            || probe(&client, "http://127.0.0.1:8080/v1/models").await
        {
            return Ok(endpoint);
        }
    }

    Ok(endpoint)
}

/// Installs `llama-server` automatically when missing (Homebrew on macOS, WinGet on Windows).
pub async fn ensure_llama_server_installed() -> Result<(), String> {
    if find_binary("llama-server").is_some() {
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    {
        let Some(brew) = find_binary("brew") else {
            return Err(
                "llama-server isn't installed and Homebrew wasn't found. Install llama.cpp \
                 (https://github.com/ggml-org/llama.cpp) or start LM Studio / Ollama."
                    .to_string(),
            );
        };

        let output = tauri::async_runtime::spawn_blocking(move || {
            Command::new(brew)
                .env("HOMEBREW_NO_INTERACTIVE", "1")
                .env("HOMEBREW_NO_AUTO_UPDATE", "1")
                .args(["install", "llama.cpp"])
                .output()
        })
        .await
        .map_err(|e| format!("Failed to wait for llama.cpp install: {e}"))?
        .map_err(|e| format!("Couldn't run Homebrew to install llama.cpp: {e}"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "Couldn't install llama.cpp via Homebrew ({}).",
                stderr.trim().chars().take(160).collect::<String>()
            ));
        }

        if find_binary("llama-server").is_some() {
            return Ok(());
        }
        return Err("Homebrew finished, but llama-server still wasn't found on PATH.".to_string());
    }

    #[cfg(target_os = "windows")]
    {
        let Some(winget) = find_binary("winget") else {
            return Err(
                "llama-server isn't installed and winget wasn't found. Install llama.cpp \
                 (https://github.com/ggml-org/llama.cpp) or start LM Studio / Ollama."
                    .to_string(),
            );
        };

        let output = tauri::async_runtime::spawn_blocking(move || {
            Command::new(winget)
                .args([
                    "install",
                    "-e",
                    "--id",
                    "ggml.llamacpp",
                    "--accept-package-agreements",
                    "--accept-source-agreements",
                ])
                .output()
        })
        .await
        .map_err(|e| format!("Failed to wait for llama.cpp install: {e}"))?
        .map_err(|e| format!("Couldn't run winget to install llama.cpp: {e}"))?;

        if !output.status.success() && find_binary("llama-server").is_none() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "Couldn't install llama.cpp via winget ({}).",
                stderr.trim().chars().take(160).collect::<String>()
            ));
        }

        if find_binary("llama-server").is_some() {
            return Ok(());
        }
        return Err("WinGet finished, but llama-server.exe wasn't found yet. Restart TableSide AI or check PATH.".to_string());
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        Err("Install llama.cpp (`llama-server`) or start LM Studio / Ollama locally.".to_string())
    }
}

pub fn stop_local_server(app: &AppHandle) -> Result<(), String> {
    let state = app.state::<ModelManager>();
    let mut guard = state
        .local_server
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(mut server) = guard.take() {
        let _ = server.child.kill();
        let _ = server.child.wait();
    }
    Ok(())
}

async fn stream_verified_download(
    app: &AppHandle,
    item: &'static CatalogEntry,
    dest: &Path,
    cancel: &AtomicBool,
) -> Result<(), String> {
    emit_progress(app, item.id, 0, item.approx_bytes, 0, "starting", None);

    let client = crate::stream_http_client()?;
    let response = client
        .get(item.url)
        .send()
        .await
        .map_err(|e| format!("Couldn't start downloading {}: {e}", item.name))?;

    if !response.status().is_success() {
        return Err(format!(
            "Download of {} failed (HTTP {}).",
            item.name,
            response.status().as_u16()
        ));
    }

    let expected_sha = fetch_linked_sha256(item.url)
        .await
        .or_else(|| header_sha256(response.headers()));
    let expected_len = response.content_length();
    let total_bytes = expected_len.unwrap_or(item.approx_bytes).max(1);

    let partial = partial_path(dest);
    let mut file = std::fs::File::create(&partial)
        .map_err(|e| format!("Couldn't create {}: {e}", partial.display()))?;

    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;
    let mut last_percent: u8 = 0;
    let mut stream = response.bytes_stream();

    while let Some(chunk) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            drop(file);
            let _ = std::fs::remove_file(&partial);
            return Err("Download cancelled.".to_string());
        }

        let chunk = chunk.map_err(|e| format!("Download of {} broke off: {e}", item.name))?;
        file.write_all(&chunk)
            .map_err(|e| format!("Couldn't write {}: {e}", partial.display()))?;
        hasher.update(&chunk);
        downloaded += chunk.len() as u64;

        let percent = ((downloaded.saturating_mul(100)) / total_bytes).min(99) as u8;
        if percent > last_percent {
            last_percent = percent;
            emit_progress(app, item.id, downloaded, total_bytes, percent, "downloading", None);
        }
    }

    file.flush()
        .map_err(|e| format!("Couldn't finish writing {}: {e}", partial.display()))?;
    drop(file);

    if let Some(len) = expected_len {
        if downloaded != len {
            let _ = std::fs::remove_file(&partial);
            return Err(format!(
                "Download of {} ended early ({downloaded} of {len} bytes received).",
                item.name
            ));
        }
    }

    let actual_sha: String = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();

    if let Some(expected) = expected_sha {
        if !actual_sha.eq_ignore_ascii_case(&expected) {
            let _ = std::fs::remove_file(&partial);
            return Err(format!(
                "Checksum mismatch for {}: expected {expected}, got {actual_sha}.",
                item.name
            ));
        }
    }

    std::fs::rename(&partial, dest)
        .map_err(|e| format!("Couldn't finalize {}: {e}", dest.display()))?;
    let _ = std::fs::write(sha256_path(dest), format!("{actual_sha}\n"));

    emit_progress(app, item.id, downloaded, downloaded, 100, "done", None);
    Ok(())
}

async fn fetch_linked_sha256(url: &str) -> Option<String> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(5))
        .build()
        .ok()?;
    let resp = client.head(url).send().await.ok()?;
    header_sha256(resp.headers())
}

fn header_sha256(headers: &reqwest::header::HeaderMap) -> Option<String> {
    // Only trust `x-linked-etag` (Git/LFS file SHA-256). Bare `etag` on XetHub/CDN redirects
    // carries `x-xet-hash` (a Merkle tree hash) rather than the file's SHA-256 digest.
    let value = headers.get("x-linked-etag").and_then(|v| v.to_str().ok())?;
    let cleaned = value.trim().trim_matches('"').trim_start_matches("W/").trim_matches('"');
    if cleaned.len() == 64 && cleaned.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Some(cleaned.to_lowercase());
    }
    None
}

pub(crate) fn emit_progress(
    app: &AppHandle,
    id: &str,
    downloaded_bytes: u64,
    total_bytes: u64,
    percent: u8,
    status: &str,
    error: Option<String>,
) {
    let _ = app.emit(
        EVENT_PROGRESS,
        DownloadProgress {
            id: id.to_string(),
            downloaded_bytes,
            total_bytes,
            percent,
            status: status.to_string(),
            error,
        },
    );
}

fn app_data_dir(app: &AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_data_dir()
        .map_err(|e| format!("Couldn't locate the app data directory: {e}"))
}

fn partial_path(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.part", path.display()))
}

fn sha256_path(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.sha256", path.display()))
}

fn read_sha256_sidecar(path: &Path) -> Option<String> {
    std::fs::read_to_string(sha256_path(path))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

async fn probe(client: &Option<reqwest::Client>, url: &str) -> bool {
    let Some(client) = client else { return false };
    client
        .get(url)
        .send()
        .await
        .is_ok_and(|resp| resp.status().is_success())
}

fn find_binary(name: &str) -> Option<PathBuf> {
    let names: Vec<String> = if cfg!(target_os = "windows") && !name.ends_with(".exe") {
        vec![format!("{name}.exe"), name.to_string()]
    } else {
        vec![name.to_string()]
    };

    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(path_var) = std::env::var("PATH") {
        dirs.extend(std::env::split_paths(&path_var));
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
        dirs.push(PathBuf::from("/usr/local/bin"));
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            dirs.push(PathBuf::from(&local_app).join("Microsoft/WinGet/Links"));
        }
        if let Ok(prog_files) = std::env::var("ProgramFiles") {
            dirs.push(PathBuf::from(&prog_files).join("llama.cpp"));
        }
    }

    for dir in dirs {
        for bin in &names {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn supports_apple_foundation_models() -> bool {
    #[cfg(target_os = "macos")]
    {
        Path::new("/System/Library/Frameworks/FoundationModels.framework").exists()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_ids_are_unique_and_https() {
        let mut ids: Vec<&str> = CATALOG.iter().map(|m| m.id).collect();
        let total = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), total);

        for item in CATALOG {
            assert!(item.url.starts_with("https://"), "{}", item.url);
            assert!(item.approx_bytes > 100_000);
        }
    }

    #[test]
    fn parses_lfs_sha256_headers_and_ignores_weak_etags() {
        use reqwest::header::{HeaderMap, HeaderValue};

        let mut headers = HeaderMap::new();
        let digest = "a".repeat(64);
        headers.insert("x-linked-etag", HeaderValue::from_str(&format!("\"{digest}\"")).unwrap());
        assert_eq!(header_sha256(&headers), Some(digest));

        let mut weak = HeaderMap::new();
        weak.insert("etag", HeaderValue::from_static("W/\"12345\""));
        assert_eq!(header_sha256(&weak), None);

        let mut xet = HeaderMap::new();
        let xet_hash = "b".repeat(64);
        xet.insert("etag", HeaderValue::from_str(&format!("\"{xet_hash}\"")).unwrap());
        assert_eq!(header_sha256(&xet), None);
    }
}
