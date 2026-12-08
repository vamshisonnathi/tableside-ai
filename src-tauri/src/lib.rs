mod cleanup;
mod diagnostics;
mod keys;
mod models;
mod precompute;
mod providers;
mod session;
mod settings;
mod stt;
mod transcript;

use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use serde_json::Value;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, WindowEvent};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt as AutostartExt};
use tauri_plugin_clipboard_manager::ClipboardExt;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};
use tauri_plugin_notification::NotificationExt;
use tokio::sync::Notify;

use cleanup::clean;
use settings::{LiveSettings, Settings};

/// Placed in the clipboard before Cmd+C so we can tell "nothing was selected" from a real copy.
const SENTINEL: &str = "\u{200b}tableside-ai:waiting\u{200b}";
/// How long we wait for the focused app to answer Cmd+C.
const COPY_POLLS: u32 = 16;
const COPY_POLL_INTERVAL: Duration = Duration::from_millis(50);
/// Guard against pasting a whole document into a request.
const MAX_CHARS: usize = 8000;
const HTTP_TIMEOUT: Duration = Duration::from_secs(30);
/// How long the settings "Test" meter listens before reporting a level.
const METER_WINDOW: Duration = Duration::from_millis(600);
/// Prevents overlapping hotkey presses from racing on the global clipboard.
static FIX_IN_FLIGHT: AtomicBool = AtomicBool::new(false);
/// Ensures only the most recent browser-login clipboard watcher stays active.
static CONNECT_GENERATION: AtomicU64 = AtomicU64::new(0);
/// Prevents concurrent local-LLM installation/download/server startup races.
static LOCAL_SETUP_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub(crate) fn http_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(client) = CLIENT.get() {
        return Ok(client);
    }
    let built = reqwest::Client::builder()
        .timeout(HTTP_TIMEOUT)
        .build()
        .map_err(|e| format!("Couldn't start the HTTP client: {e}"))?;
    let _ = CLIENT.set(built);
    Ok(CLIENT.get().expect("client initialized"))
}

pub(crate) fn stream_http_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(client) = CLIENT.get() {
        return Ok(client);
    }
    // No overall timeout: that would cut a long answer off mid-sentence.
    let built = reqwest::Client::builder()
        .connect_timeout(HTTP_TIMEOUT)
        .build()
        .map_err(|e| format!("Couldn't start the HTTP client: {e}"))?;
    let _ = CLIENT.set(built);
    Ok(CLIENT.get().expect("client initialized"))
}

pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_store::Builder::new().build())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            None,
        ))
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_dialog::init())
        .manage(session::Live::default())
        .manage(models::ModelManager::default())
        .invoke_handler(tauri::generate_handler![
            get_settings,
            save_settings,
            provider_catalog,
            test_provider,
            hide_window,
            get_live_settings,
            save_live_settings,
            stt_catalog,
            whisper_models,
            audio_devices,
            audio_meter,
            live_start,
            live_stop,
            live_snapshot,
            live_ask,
            live_trigger_action,
            live_set_mode,
            live_clear,
            live_rename_speaker,
            live_import,
            live_export,
            show_overlay,
            hide_overlay,
            model_catalog,
            model_download,
            model_cancel_download,
            model_delete,
            local_runtime_status,
            start_local_server,
            stop_local_server,
            system_diagnostics,
            copy_diagnostics,
            open_system_settings,
            enable_local_mode,
            complete_onboarding,
            connect_provider,
            connect_from_clipboard,
            one_click_offline_setup,
            set_meeting_provider
        ])
        .on_window_event(|window, event| match event {
            // Closing either window leaves the hotkeys running.
            WindowEvent::CloseRequested { api, .. } => {
                api.prevent_close();
                let _ = window.hide();
            }
            // The overlay remembers where the user put it.
            WindowEvent::Moved(position) if window.label() == session::OVERLAY_LABEL => {
                settings::save_overlay_position(window.app_handle(), position.x, position.y);
            }
            _ => {}
        })
        .setup(|app| {
            let handle = app.handle().clone();
            diagnostics::log_line(
                &handle,
                &format!("starting TableSide AI v{}", env!("CARGO_PKG_VERSION")),
            );
            let current = settings::load(&handle)?.normalized();

            if let Err(error) = setup_tray(&handle) {
                diagnostics::log_line(&handle, &format!("tray setup skipped: {error}"));
            }

            if let Err(error) =
                register_hotkeys(&handle, &current.hotkey, &current.polish_hotkey)
            {
                diagnostics::log_line(&handle, &format!("hotkey registration failed: {error}"));
                toast(&handle, &error);
                show_window(&handle);
            }

            let needs_key = current.api_key.is_empty()
                && providers::get(&current.provider)
                    .map(|p| p.needs_api_key())
                    .unwrap_or(true);

            if !current.onboarding_done || needs_key {
                // First run or missing setup: open the window.
                show_window(&handle);
            }

            let warm_local = current.provider == "local"
                || settings::load_live(&handle)
                    .map(|live| live.normalized().provider == "local")
                    .unwrap_or(true);
            if warm_local {
                let warm_handle = handle.clone();
                tauri::async_runtime::spawn(async move {
                    if let Err(err) = ensure_local_llm_ready(&warm_handle).await {
                        diagnostics::log_line(
                            &warm_handle,
                            &format!("background local AI warmup skipped: {err}"),
                        );
                    }
                });
            }

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("failed to start TableSide AI")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                let _ = models::stop_local_server(app);
            }
            // Clicking the dock icon again brings the settings back.
            #[cfg(target_os = "macos")]
            if let tauri::RunEvent::Reopen { .. } = event {
                show_window(app);
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (app, event);
            }
        });
}

#[tauri::command]
fn get_settings(app: AppHandle) -> Result<Settings, String> {
    Ok(settings::load(&app)?.redacted())
}

#[tauri::command]
fn save_settings(app: AppHandle, settings: Settings) -> Result<(), String> {
    let mut next = settings.normalized();
    let existing = settings::load(&app).unwrap_or_default().normalized();
    next.api_key = settings::resolve_stored_key(&next.api_key, &existing.api_key);
    providers::get(&next.provider)?;
    providers::get(&next.cloud_provider)?;
    settings::validate_local_endpoint(&next.local_endpoint)?;
    let previous_hotkey = existing.hotkey;
    let previous_polish = existing.polish_hotkey;

    if let Err(err) = register_hotkeys(&app, &next.hotkey, &next.polish_hotkey) {
        if previous_hotkey != next.hotkey || previous_polish != next.polish_hotkey {
            let _ = register_hotkeys(&app, &previous_hotkey, &previous_polish);
        }
        return Err(err);
    }
    settings::save(&app, &next)?;

    let autolaunch = app.autolaunch();
    let result = if next.autostart {
        autolaunch.enable()
    } else {
        autolaunch.disable()
    };
    result.map_err(|e| format!("Settings saved, but the start-at-login switch failed: {e}"))
}

#[tauri::command]
fn provider_catalog() -> Vec<providers::ProviderInfo> {
    providers::catalog()
}

#[tauri::command]
async fn test_provider(app: AppHandle, settings: Settings) -> Result<String, String> {
    let mut settings = settings.normalized();
    let stored = settings::load(&app).unwrap_or_default().normalized();
    settings.api_key = settings::resolve_stored_key(&settings.api_key, &stored.api_key);
    settings::validate_local_endpoint(&settings.local_endpoint)?;
    let provider = providers::get(&settings.provider)?;
    if provider.needs_api_key() && settings.api_key.is_empty() {
        return Err("Paste an API key first.".to_string());
    }
    let reply = complete(&settings, "i has went to the stoer yesterday").await?;
    Ok(clean(&reply))
}

#[tauri::command]
fn hide_window(app: AppHandle) -> Result<(), String> {
    let window = app
        .get_webview_window("main")
        .ok_or_else(|| "The settings window is gone.".to_string())?;
    window.hide().map_err(|e| format!("Couldn't hide the window: {e}"))
}

/// Registers the text-fixing hotkey and the two Live Call ones in one pass, since claiming a
/// shortcut means dropping every previous claim first.
#[tauri::command]
fn get_live_settings(app: AppHandle) -> Result<LiveSettings, String> {
    Ok(settings::load_live(&app)?.redacted())
}

#[tauri::command]
fn save_live_settings(app: AppHandle, settings: LiveSettings) -> Result<(), String> {
    let mut next = settings.normalized();
    let existing = settings::load_live(&app).unwrap_or_default().normalized();
    next.deepgram_key = settings::resolve_stored_key(&next.deepgram_key, &existing.deepgram_key);
    stt::get(&next.engine)?;
    if !next.provider.is_empty() {
        providers::get(&next.provider)?;
    }
    settings::validate_local_endpoint(&next.local_endpoint)?;
    settings::save_live(&app, &next)
}

#[tauri::command]
fn stt_catalog() -> Vec<stt::EngineInfo> {
    stt::catalog()
}

#[tauri::command]
fn whisper_models() -> Vec<stt::whisper_cpp::Model> {
    stt::whisper_cpp::MODELS.to_vec()
}

#[tauri::command]
fn audio_devices() -> AudioDevices {
    AudioDevices {
        mic: tableside_ai_audio::devices(tableside_ai_audio::Source::Mic),
        system: tableside_ai_audio::devices(tableside_ai_audio::Source::System),
    }
}

/// Opens both streams for a moment and reports their level, for the "Test" meter.
#[tauri::command]
async fn audio_meter(settings: LiveSettings) -> AudioMeter {
    let settings = settings.normalized();
    let mic = measure(tableside_ai_audio::Source::Mic, &settings.mic_device).await;
    let system = measure(tableside_ai_audio::Source::System, &settings.system_device).await;
    AudioMeter { mic, system }
}

async fn measure(source: tableside_ai_audio::Source, device: &str) -> Result<f32, String> {
    let device = if device.trim().is_empty() {
        None
    } else {
        Some(device.trim().to_string())
    };

    let stream = tableside_ai_audio::spawn(source, device)?;
    tokio::time::sleep(METER_WINDOW).await;
    let level = stt::level(&stream.drain_16k_mono());
    stream.stop();
    Ok(level)
}

#[tauri::command]
fn live_start(app: AppHandle) -> Result<(), String> {
    session::start(&app)
}

#[tauri::command]
fn live_stop(app: AppHandle) -> Result<(), String> {
    session::stop(&app)
}

#[tauri::command]
fn live_snapshot(app: AppHandle) -> session::Snapshot {
    session::snapshot(&app)
}

#[tauri::command]
async fn live_ask(app: AppHandle, question: String) -> Result<(), String> {
    session::ask(app, question).await
}

#[tauri::command]
async fn live_trigger_action(app: AppHandle, action: String) -> Result<(), String> {
    session::trigger_action(app, action).await
}

#[tauri::command]
fn live_set_mode(app: AppHandle, mode: String) -> Result<String, String> {
    session::set_mode(&app, &mode)
}

#[tauri::command]
fn live_clear(app: AppHandle) {
    session::clear(&app)
}

#[tauri::command]
fn live_rename_speaker(app: AppHandle, from: String, to: String) -> Result<(), String> {
    session::rename_speaker(&app, &from, &to)
}

#[tauri::command]
fn live_import(app: AppHandle, markdown: String) -> Result<usize, String> {
    session::import_markdown(&app, &markdown)
}

/// Hands the markdown to a save dialog. Returns once the dialog is open, not once it is answered.
#[tauri::command]
fn live_export(app: AppHandle) -> Result<(), String> {
    use tauri_plugin_dialog::DialogExt;

    let markdown = session::export_markdown(&app);
    if markdown.trim().is_empty() {
        return Err("There is nothing to export yet.".to_string());
    }

    let notify = app.clone();
    app.dialog()
        .file()
        .set_file_name("call-notes.md")
        .add_filter("Markdown", &["md"])
        .save_file(move |chosen| {
            let Some(chosen) = chosen else { return };
            match chosen.into_path() {
                Ok(path) => match std::fs::write(&path, markdown) {
                    Ok(()) => toast(&notify, &format!("Saved to {}", path.display())),
                    Err(error) => toast(&notify, &format!("Couldn't write that file: {error}")),
                },
                Err(error) => toast(&notify, &format!("That isn't a path TableSide AI can write: {error}")),
            }
        });

    Ok(())
}

#[tauri::command]
fn show_overlay(app: AppHandle) {
    show_overlay_window(&app)
}

#[tauri::command]
fn hide_overlay(app: AppHandle) {
    if let Some(window) = app.get_webview_window(session::OVERLAY_LABEL) {
        let _ = window.hide();
    }
}

#[tauri::command]
fn model_catalog(app: AppHandle) -> Result<Vec<models::ModelStatus>, String> {
    models::list_models(&app)
}

#[tauri::command]
async fn model_download(app: AppHandle, id: String) -> Result<models::ModelStatus, String> {
    models::download_model(app, id).await
}

#[tauri::command]
fn model_cancel_download(app: AppHandle, id: String) -> Result<(), String> {
    models::cancel_download(&app, &id)
}

#[tauri::command]
fn model_delete(app: AppHandle, id: String) -> Result<(), String> {
    models::delete_model(&app, &id)
}

#[tauri::command]
async fn local_runtime_status(app: AppHandle) -> models::RuntimeStatus {
    models::detect_local_runtimes(&app).await
}

#[tauri::command]
async fn start_local_server(app: AppHandle, model_id: String) -> Result<String, String> {
    models::start_local_server(app, model_id).await
}

#[tauri::command]
fn stop_local_server(app: AppHandle) -> Result<(), String> {
    models::stop_local_server(&app)
}

#[tauri::command]
fn system_diagnostics(app: AppHandle) -> diagnostics::SystemDiagnostics {
    diagnostics::collect(&app)
}

#[tauri::command]
fn copy_diagnostics(app: AppHandle) -> Result<(), String> {
    let report = diagnostics::format_report(&diagnostics::collect(&app));
    app.clipboard()
        .write_text(report)
        .map_err(|e| format!("Couldn't copy diagnostics to clipboard: {e}"))
}

#[tauri::command]
fn open_system_settings(pane: String) -> Result<(), String> {
    diagnostics::open_system_settings(&pane)
}

#[tauri::command]
fn enable_local_mode(app: AppHandle) -> Result<(), String> {
    let mut global = settings::load(&app)?.normalized();
    global.provider = "local".to_string();
    global.model = providers::local::DEFAULT_MODEL.to_string();
    global.onboarding_done = true;
    settings::save(&app, &global)?;

    let mut live = settings::load_live(&app)?.normalized();
    live.engine = stt::DEFAULT_ENGINE.to_string();
    live.vad_mode = "vad".to_string();
    live.provider = "local".to_string();
    live.model = providers::local::DEFAULT_MODEL.to_string();
    settings::save_live(&app, &live)?;

    diagnostics::log_line(&app, "switched to 100% local offline mode");
    Ok(())
}

#[tauri::command]
fn complete_onboarding(app: AppHandle) -> Result<(), String> {
    let mut global = settings::load(&app)?.normalized();
    global.onboarding_done = true;
    settings::save(&app, &global)
}

#[derive(Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct ConnectResult {
    provider: String,
    label: String,
    ok: bool,
    message: String,
}

/// Opens the provider's sign-in / key page in the user's regular default browser (preserving
/// existing Google/OpenAI/Claude sessions and passkeys) and automatically captures & verifies
/// the key as soon as the user copies it.
#[tauri::command]
async fn connect_provider(app: AppHandle, provider_id: String) -> Result<String, String> {
    let provider = providers::get(&provider_id)?;
    if !provider.needs_api_key() {
        return one_click_offline_setup(app).await;
    }

    open_external_url(provider.key_url())?;

    let generation = CONNECT_GENERATION.fetch_add(1, Ordering::AcqRel) + 1;
    let initial_clip = app.clipboard().read_text().ok().unwrap_or_default();
    let watch_app = app.clone();
    let pid = provider.id().to_string();

    tauri::async_runtime::spawn(async move {
        let mut last_seen = initial_clip;
        // Watch clipboard for up to 5 minutes while the user signs in on their default browser.
        for _ in 0..600 {
            tokio::time::sleep(Duration::from_millis(500)).await;
            if CONNECT_GENERATION.load(Ordering::Acquire) != generation {
                break;
            }
            let Ok(text) = watch_app.clipboard().read_text() else {
                continue;
            };
            let trimmed = text.trim().to_string();
            if trimmed.is_empty() || trimmed == last_seen || !provider.matches_api_key(&trimmed) {
                continue;
            }
            last_seen = trimmed.clone();

            match apply_and_verify_key(&watch_app, &pid, &trimmed).await {
                Ok(msg) => {
                    show_window(&watch_app);
                    toast(&watch_app, &msg);
                    let _ = watch_app.emit(
                        "app://provider-connected",
                        ConnectResult {
                            provider: pid.clone(),
                            label: provider.label().to_string(),
                            ok: true,
                            message: msg,
                        },
                    );
                    break;
                }
                Err(err) => {
                    let _ = watch_app.emit(
                        "app://provider-connected",
                        ConnectResult {
                            provider: pid.clone(),
                            label: provider.label().to_string(),
                            ok: false,
                            message: err,
                        },
                    );
                }
            }
        }
    });

    Ok(format!(
        "Opened {} in your browser — sign in there and click Copy on your key; TableSide AI will connect automatically.",
        provider.label()
    ))
}

fn open_external_url(url: &str) -> Result<(), String> {
    if !url.starts_with("https://") {
        return Err("Only HTTPS URLs can be opened automatically.".to_string());
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(url)
            .spawn()
            .map_err(|e| format!("Couldn't open your browser: {e}"))?;
        return Ok(());
    }
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn()
            .map_err(|e| format!("Couldn't open your browser: {e}"))?;
        return Ok(());
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        std::process::Command::new("xdg-open")
            .arg(url)
            .spawn()
            .map_err(|e| format!("Couldn't open your browser: {e}"))?;
        Ok(())
    }
}

/// Fallback: reads a key already on the user's clipboard and connects the requested provider.
#[tauri::command]
async fn connect_from_clipboard(app: AppHandle, provider_id: String) -> Result<String, String> {
    let text = app
        .clipboard()
        .read_text()
        .map_err(|_| "Copy an API key to your clipboard first.".to_string())?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("Your clipboard is empty — copy your key first.".to_string());
    }
    apply_and_verify_key(&app, &provider_id, trimmed).await
}

async fn apply_and_verify_key(
    app: &AppHandle,
    provider_id: &str,
    api_key: &str,
) -> Result<String, String> {
    let provider = providers::get(provider_id)?;
    let mut next = settings::load(app)?.normalized();
    next.cloud_provider = provider.id().to_string();
    next.api_key = api_key.trim().to_string();
    next.onboarding_done = true;

    // Verify before saving so a bad key doesn't overwrite a working setup.
    let verify_target = next.for_polish();
    let _ = complete(&verify_target, "i has went to the stoer yesterday").await?;
    settings::save(app, &next)?;

    diagnostics::log_line(app, &format!("connected cloud polish provider {}", provider.id()));
    Ok(format!(
        "Connected {} for Cloud Polish (Ctrl+Shift+P)! Meetings & Cmd/Ctrl+Shift+G stay 100% Local.",
        provider.label()
    ))
}

/// Ensures a local LLM server (`llama-server`, LM Studio, etc.) is installed, has Qwen 2.5 3B
/// downloaded if needed, and is actively serving locally for 100% offline Meeting Copilot.
pub(crate) async fn ensure_local_llm_ready(app: &AppHandle) -> Result<(String, String), String> {
    let _guard = LOCAL_SETUP_LOCK.lock().await;

    let mut runtime = models::detect_local_runtimes(app).await;
    if runtime.active_endpoint.is_none() && !runtime.llama_server_installed {
        models::emit_progress(app, "llama-cpp", 0, 100, 15, "installing", None);
        models::ensure_llama_server_installed().await?;
        runtime = models::detect_local_runtimes(app).await;
    }

    let (endpoint, message) = if let (Some(active_url), Some(backend)) =
        (runtime.active_endpoint, runtime.active_backend)
    {
        (
            active_url,
            format!("100% Local Meeting Copilot ready! (Whisper + {backend})"),
        )
    } else if runtime.llama_server_installed {
        let catalog = models::list_models(app)?;
        let llm_ready = catalog
            .iter()
            .find(|m| m.id == "qwen2.5-3b-instruct")
            .is_some_and(|m| m.downloaded);
        if !llm_ready {
            models::download_model(app.clone(), "qwen2.5-3b-instruct".to_string()).await?;
        }
        let url =
            models::start_local_server(app.clone(), "qwen2.5-3b-instruct".to_string()).await?;
        (
            url,
            "100% Local Meeting Copilot ready! (Whisper + local Qwen 2.5 3B running)".to_string(),
        )
    } else {
        return Err(
            "Whisper speech is ready, but no local LLM server (llama-server) was found."
                .to_string(),
        );
    };

    if let Ok(mut live) = settings::load_live(app) {
        live = live.normalized();
        if live.provider == "local" && live.local_endpoint != endpoint {
            live.local_endpoint = endpoint.clone();
            let _ = settings::save_live(app, &live);
        }
    }

    models::emit_progress(app, "llama-cpp", 100, 100, 100, "done", None);
    Ok((endpoint, message))
}

#[tauri::command]
async fn set_meeting_provider(app: AppHandle, provider_id: String) -> Result<String, String> {
    if provider_id.trim() == "local" {
        return one_click_offline_setup(app).await;
    }

    let mut live = settings::load_live(&app)?.normalized();
    if provider_id.trim().is_empty() {
        live.provider = String::new();
        live.model = String::new();
    } else {
        providers::get(provider_id.trim())?;
        live.provider = provider_id.trim().to_string();
        live.model = String::new();
    }
    settings::save_live(&app, &live)?;
    Ok("Updated Meeting Copilot AI.".to_string())
}

/// Zero-research offline setup: enables local Whisper + VAD, downloads the default speech model,
/// ensures `llama-server` is available (via Homebrew if needed), downloads Qwen 2.5 3B if no
/// local server is running yet, starts it, and sets Meeting Copilot to 100% Local without
/// breaking an existing Text Fix provider key.
#[tauri::command]
async fn one_click_offline_setup(app: AppHandle) -> Result<String, String> {
    let catalog = models::list_models(&app)?;
    let whisper_ready = catalog
        .iter()
        .find(|m| m.id == "whisper-base-en")
        .is_some_and(|m| m.downloaded);

    if !whisper_ready {
        models::download_model(app.clone(), "whisper-base-en".to_string()).await?;
    }

    let (endpoint, message) = ensure_local_llm_ready(&app).await?;

    let mut global = settings::load(&app)?.normalized();
    if global.api_key.is_empty() {
        global.provider = "local".to_string();
        global.model = providers::local::DEFAULT_MODEL.to_string();
        global.local_endpoint = endpoint.clone();
    }
    global.onboarding_done = true;
    settings::save(&app, &global)?;

    let mut live = settings::load_live(&app)?.normalized();
    live.engine = stt::DEFAULT_ENGINE.to_string();
    live.vad_mode = "vad".to_string();
    live.provider = "local".to_string();
    live.model = providers::local::DEFAULT_MODEL.to_string();
    live.local_endpoint = endpoint;
    settings::save_live(&app, &live)?;

    diagnostics::log_line(&app, "one-click offline setup completed");
    Ok(message)
}

fn setup_tray(app: &AppHandle) -> Result<(), String> {
    let toggle_live =
        MenuItem::with_id(app, "toggle_live", "Start / Stop Live Call", true, None::<&str>)
            .map_err(|e| e.to_string())?;
    let open_overlay =
        MenuItem::with_id(app, "open_overlay", "Open Live Overlay", true, None::<&str>)
            .map_err(|e| e.to_string())?;
    let open_settings =
        MenuItem::with_id(app, "open_settings", "Settings & Models…", true, None::<&str>)
            .map_err(|e| e.to_string())?;
    let open_setup =
        MenuItem::with_id(app, "open_setup", "Setup & Permissions…", true, None::<&str>)
            .map_err(|e| e.to_string())?;
    let separator = PredefinedMenuItem::separator(app).map_err(|e| e.to_string())?;
    let quit = MenuItem::with_id(app, "quit", "Quit TableSide AI", true, None::<&str>)
        .map_err(|e| e.to_string())?;

    let menu = Menu::with_items(
        app,
        &[
            &toggle_live,
            &open_overlay,
            &open_settings,
            &open_setup,
            &separator,
            &quit,
        ],
    )
    .map_err(|e| e.to_string())?;

    let mut builder = TrayIconBuilder::new()
        .menu(&menu)
        .tooltip("TableSide AI")
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| match event.id.as_ref() {
            "toggle_live" => {
                show_overlay_window(app);
                let result = if session::is_running(app) {
                    session::stop(app)
                } else {
                    session::start(app)
                };
                if let Err(error) = result {
                    let _ = app.emit(session::EVENT_NOTE, error.clone());
                    toast(app, &error);
                }
            }
            "open_overlay" => show_overlay_window(app),
            "open_settings" => {
                show_window(app);
                let _ = app.emit("app://open-tab", "models");
            }
            "open_setup" => {
                show_window(app);
                let _ = app.emit("app://open-tab", "setup");
            }
            "quit" => {
                let _ = session::stop(app);
                let _ = models::stop_local_server(app);
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app = tray.app_handle();
                if session::is_running(app) {
                    show_overlay_window(app);
                } else {
                    show_window(app);
                }
            }
        });

    if let Some(icon) = app.default_window_icon() {
        builder = builder.icon(icon.clone());
    }

    builder.build(app).map_err(|e| e.to_string())?;
    Ok(())
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct AudioDevices {
    mic: Vec<String>,
    system: Vec<String>,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct AudioMeter {
    mic: Result<f32, String>,
    system: Result<f32, String>,
}

fn register_hotkeys(
    app: &AppHandle,
    fix_accelerator: &str,
    polish_accelerator: &str,
) -> Result<(), String> {
    Shortcut::from_str(fix_accelerator).map_err(|e| {
        format!("\"{fix_accelerator}\" isn't a valid hotkey ({e}). Try something like CmdOrCtrl+Shift+G.")
    })?;
    Shortcut::from_str(polish_accelerator).map_err(|e| {
        format!("\"{polish_accelerator}\" isn't a valid Cloud Polish hotkey ({e}). Try something like Control+Shift+P.")
    })?;

    let shortcuts = app.global_shortcut();
    let _ = shortcuts.unregister_all();

    shortcuts
        .on_shortcut(fix_accelerator, |app, _shortcut, event| {
            if event.state() != ShortcutState::Pressed {
                return;
            }
            let app = app.clone();
            tauri::async_runtime::spawn(async move {
                if let Err(error) = fix_selection(&app, false).await {
                    diagnostics::log_line(&app, &format!("local text fix failed: {error}"));
                    toast(&app, &error);
                    show_window(&app);
                }
            });
        })
        .map_err(|e| {
            format!("Couldn't claim {fix_accelerator} ({e}). Another app may already use it.")
        })?;

    #[cfg(target_os = "macos")]
    if fix_accelerator.eq_ignore_ascii_case(settings::DEFAULT_HOTKEY) {
        let _ = shortcuts.on_shortcut("Control+Shift+G", |app, _shortcut, event| {
            if event.state() != ShortcutState::Pressed {
                return;
            }
            let app = app.clone();
            tauri::async_runtime::spawn(async move {
                if let Err(error) = fix_selection(&app, false).await {
                    diagnostics::log_line(&app, &format!("local text fix failed: {error}"));
                    toast(&app, &error);
                    show_window(&app);
                }
            });
        });
    }

    shortcuts
        .on_shortcut(polish_accelerator, |app, _shortcut, event| {
            if event.state() != ShortcutState::Pressed {
                return;
            }
            let app = app.clone();
            tauri::async_runtime::spawn(async move {
                if let Err(error) = fix_selection(&app, true).await {
                    diagnostics::log_line(&app, &format!("cloud polish failed: {error}"));
                    toast(&app, &error);
                    show_window(&app);
                }
            });
        })
        .map_err(|e| {
            format!("Couldn't claim {polish_accelerator} ({e}). Another app may already use it.")
        })?;

    shortcuts
        .on_shortcut(session::HOTKEY_TOGGLE, |app, _shortcut, event| {
            if event.state() != ShortcutState::Pressed {
                return;
            }
            show_overlay_window(app);
            let result = if session::is_running(app) {
                session::stop(app)
            } else {
                session::start(app)
            };
            if let Err(error) = result {
                let _ = app.emit(session::EVENT_NOTE, error.clone());
                toast(app, &error);
            }
        })
        .map_err(|e| {
            format!(
                "Couldn't claim {} for Live Call ({e}). Another app may already use it.",
                session::HOTKEY_TOGGLE
            )
        })?;

    shortcuts
        .on_shortcut(session::HOTKEY_ASK, |app, _shortcut, event| {
            if event.state() != ShortcutState::Pressed {
                return;
            }
            show_overlay_window(app);
            let _ = app.emit(session::EVENT_FOCUS_ASK, ());
        })
        .map_err(|e| {
            format!(
                "Couldn't claim {} for the ask box ({e}). Another app may already use it.",
                session::HOTKEY_ASK
            )
        })
}

fn show_overlay_window(app: &AppHandle) {
    let Some(window) = app.get_webview_window(session::OVERLAY_LABEL) else {
        return;
    };

    if let Some((x, y)) = settings::overlay_position(app) {
        let _ = window.set_position(tauri::PhysicalPosition { x, y });
    }
    let _ = window.show();
    let _ = window.set_focus();
}

fn show_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.set_focus();
    }
}

pub(crate) fn toast(app: &AppHandle, message: &str) {
    let _ = app.emit("app://toast", message.to_string());
    let shown = app
        .notification()
        .builder()
        .title("TableSide AI")
        .body(message)
        .show();

    if shown.is_err() {
        // Notifications can be switched off at the OS level; the window is the fallback.
        show_window(app);
    }
}

/// Copy the selection, fix it, paste it back, then put the old clipboard back.
async fn fix_selection(app: &AppHandle, polish: bool) -> Result<(), String> {
    if FIX_IN_FLIGHT.swap(true, Ordering::AcqRel) {
        return Ok(());
    }
    struct ResetInFlight;
    impl Drop for ResetInFlight {
        fn drop(&mut self) {
            FIX_IN_FLIGHT.store(false, Ordering::Release);
        }
    }
    let _guard = ResetInFlight;

    let action_label = if polish { "Cloud Polish" } else { "Local Text Fix" };
    diagnostics::log_line(app, &format!("hotkey pressed: {action_label}"));
    let _ = app.emit(
        "app://toast",
        if polish {
            "Polishing selected text via Cloud AI…".to_string()
        } else {
            "Fixing selected text locally…".to_string()
        },
    );

    let loaded = settings::load(app)?.normalized();
    let mut target = if polish { loaded.for_polish() } else { loaded };
    let provider = providers::get(&target.provider)?;
    if provider.needs_api_key() && target.api_key.is_empty() {
        show_window(app);
        let _ = app.emit("app://open-tab", "ai");
        return Err(
            "Connect Google Gemini, ChatGPT, Claude, or Groq in Settings to use Cloud Polish (Ctrl+Shift+P) — or press Cmd+Shift+G / Ctrl+Shift+G for 100% Local fix."
                .to_string(),
        );
    }

    let clipboard = app.clipboard();
    let previous = clipboard.read_text().ok();

    // Give the user a beat to release hotkeys before synthesizing Cmd+C.
    tokio::time::sleep(Duration::from_millis(90)).await;
    clipboard
        .write_text(SENTINEL)
        .map_err(|e| format!("Couldn't write to the clipboard: {e}"))?;
    if let Err(err) = keys::copy(app).await {
        restore_clipboard(app, previous);
        let _ = app.emit("app://open-tab", "setup");
        return Err(err);
    }

    let mut selected = None;
    for _ in 0..COPY_POLLS {
        tokio::time::sleep(COPY_POLL_INTERVAL).await;
        if let Ok(text) = clipboard.read_text() {
            if text != SENTINEL {
                selected = Some(text);
                break;
            }
        }
    }

    let finish = |error: String| -> Result<(), String> {
        restore_clipboard(app, previous.clone());
        Err(error)
    };

    let Some(selected) = selected else {
        let _ = app.emit("app://open-tab", "setup");
        return finish(
            "Nothing got copied. Highlight editable text first (or check macOS Accessibility access)."
                .to_string(),
        );
    };

    if selected.trim().is_empty() {
        return finish("The selection was empty.".to_string());
    }

    let length = selected.chars().count();
    if length > MAX_CHARS {
        return finish(format!(
            "That selection is {length} characters; TableSide AI fixes up to {MAX_CHARS} at a time."
        ));
    }

    if target.provider == "local" {
        let runtime = models::detect_local_runtimes(app).await;
        if let Some(url) = runtime.active_endpoint {
            target.local_endpoint = url;
        } else {
            let _ = app.emit("app://toast", "Starting local Qwen AI for Text Fix…".to_string());
            match ensure_local_llm_ready(app).await {
                Ok((url, _)) => target.local_endpoint = url,
                Err(err) => return finish(err),
            }
        }
    }

    let _ = app.emit(
        "app://toast",
        format!(
            "{} {length} chars via {}…",
            if polish { "Polishing" } else { "Fixing" },
            provider.label()
        ),
    );

    let reply = match complete(&target, &selected).await {
        Ok(reply) => reply,
        Err(error) => return finish(error),
    };

    let fixed = clean(&reply);
    if fixed.is_empty() {
        return finish("The model replied with nothing.".to_string());
    }

    if let Err(e) = clipboard.write_text(fixed) {
        return finish(format!("Couldn't write the fixed text to the clipboard: {e}"));
    }

    if let Err(error) = keys::paste(app).await {
        return finish(error);
    }

    // Let the focused app read the clipboard before we hand it back.
    tokio::time::sleep(Duration::from_millis(250)).await;
    restore_clipboard(app, previous);
    diagnostics::log_line(app, &format!("{action_label} fixed {length} chars via {}", provider.id()));
    let _ = app.emit(
        "app://toast",
        if polish {
            format!("Cloud Polish ✓ ({})", provider.label())
        } else {
            "Local Text Fix ✓ (Offline)".to_string()
        },
    );
    Ok(())
}

fn restore_clipboard(app: &AppHandle, previous: Option<String>) {
    match previous {
        Some(text) => {
            let _ = app.clipboard().write_text(text);
        }
        None => {
            // Never leave SENTINEL in the clipboard when nothing text-based was copied before.
            let _ = app.clipboard().clear();
        }
    }
}

fn build_provider_request(
    settings: &Settings,
    provider: &'static (dyn providers::Provider + Sync),
    system: &str,
    text: &str,
    stream: bool,
) -> providers::ProviderRequest {
    let model = if settings.model.is_empty() {
        provider.default_model().to_string()
    } else {
        settings.model.clone()
    };

    if provider.id() == "local" {
        providers::local::Local::build_endpoint_request(
            &settings.local_endpoint,
            &model,
            system,
            text,
            &settings.api_key,
            stream,
        )
    } else if stream {
        provider.build_stream_request(&model, system, text, &settings.api_key)
    } else {
        provider.build_request(&model, system, text, &settings.api_key)
    }
}

async fn complete(settings: &Settings, text: &str) -> Result<String, String> {
    complete_with(settings, &settings.prompt, text).await
}

/// One request with an explicit system prompt. Live Call Assist has its own prompts, so it can't
/// use the text-fixing instruction in the settings.
pub(crate) async fn complete_with(
    settings: &Settings,
    system: &str,
    text: &str,
) -> Result<String, String> {
    let provider = providers::get(&settings.provider)?;
    let request = build_provider_request(settings, provider, system, text, false);
    let client = http_client()?;

    let mut builder = client.post(&request.url);
    for (name, value) in &request.headers {
        builder = builder.header(*name, value);
    }

    let response = builder
        .json(&request.body)
        .send()
        .await
        .map_err(|e| transport_error(provider.label(), &e))?;

    let status = response.status().as_u16();
    let body = response
        .text()
        .await
        .map_err(|e| format!("Couldn't read {}'s reply: {e}", provider.label()))?;

    if !(200..300).contains(&status) {
        return Err(http_error(provider.label(), status, &body));
    }

    let value: Value = serde_json::from_str(&body)
        .map_err(|e| format!("{} sent a reply TableSide AI couldn't read: {e}", provider.label()))?;

    provider.extract_text(&value)
}

/// The same request as [`complete_with`], streamed. `on_delta` is called with each token as it
/// arrives, which is what puts text on screen in ~150ms instead of after the whole answer.
pub(crate) async fn stream_completion(
    settings: &Settings,
    system: &str,
    text: &str,
    on_delta: impl Fn(&str),
) -> Result<String, String> {
    match stream_completion_cancelable(settings, system, text, None, on_delta).await? {
        Some(answer) => Ok(answer),
        None => Err("Request was cancelled.".to_string()),
    }
}

pub(crate) async fn stream_completion_cancelable(
    settings: &Settings,
    system: &str,
    text: &str,
    cancel: Option<Arc<Notify>>,
    on_delta: impl Fn(&str),
) -> Result<Option<String>, String> {
    use futures_util::StreamExt;

    let provider = providers::get(&settings.provider)?;
    let request = build_provider_request(settings, provider, system, text, true);
    let client = stream_http_client()?;

    let mut builder = client.post(&request.url);
    for (name, value) in &request.headers {
        builder = builder.header(*name, value);
    }

    let response = if let Some(cancel) = cancel.as_ref() {
        tokio::select! {
            _ = cancel.notified() => return Ok(None),
            resp = builder.json(&request.body).send() => resp.map_err(|e| transport_error(provider.label(), &e))?,
        }
    } else {
        builder
            .json(&request.body)
            .send()
            .await
            .map_err(|e| transport_error(provider.label(), &e))?
    };

    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        let body = response.text().await.unwrap_or_default();
        return Err(http_error(provider.label(), status, &body));
    }

    let mut stream = response.bytes_stream();
    // Bytes, not a String: a chunk boundary can land in the middle of a UTF-8 character.
    let mut pending: Vec<u8> = Vec::new();
    let mut answer = String::new();

    loop {
        let next_chunk = if let Some(cancel) = cancel.as_ref() {
            tokio::select! {
                _ = cancel.notified() => return Ok(None),
                chunk = stream.next() => chunk,
            }
        } else {
            stream.next().await
        };

        let Some(chunk) = next_chunk else {
            break;
        };
        let chunk = chunk
            .map_err(|e| format!("{}'s reply broke off: {e}", provider.label()))?;
        pending.extend_from_slice(&chunk);

        while let Some(newline) = pending.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = pending.drain(..=newline).collect();
            let line = String::from_utf8_lossy(&line);

            match providers::sse_payload(line.trim_end()) {
                Some(Some(payload)) => {
                    let Ok(value) = serde_json::from_str::<Value>(payload) else {
                        continue;
                    };
                    if let Some(delta) = provider.extract_delta(&value) {
                        on_delta(&delta);
                        answer.push_str(&delta);
                    }
                }
                // The provider said it is done.
                Some(None) => return finish_stream(provider.label(), answer).map(Some),
                None => {}
            }
        }
    }

    finish_stream(provider.label(), answer).map(Some)
}

fn finish_stream(label: &str, answer: String) -> Result<String, String> {
    let answer = answer.trim().to_string();
    if answer.is_empty() {
        return Err(format!("{label} streamed an empty answer."));
    }
    Ok(answer)
}

fn transport_error(label: &str, error: &reqwest::Error) -> String {
    if error.is_timeout() {
        format!("{label} took too long to answer. Try again.")
    } else {
        format!("Couldn't reach {label}: {error}. Check your internet connection.")
    }
}

/// Turns an HTTP failure into one sentence a toast can show.
fn http_error(label: &str, status: u16, body: &str) -> String {
    let detail = provider_message(body);
    let head = match status {
        401 | 403 => format!("{label} rejected the API key ({status})"),
        404 => format!("{label} doesn't know that model ({status})"),
        413 => format!("{label} says the selection is too large ({status})"),
        429 => format!("{label} is rate limiting you ({status})"),
        500..=599 => format!("{label} is having trouble ({status})"),
        _ => format!("{label} refused the request ({status})"),
    };

    match detail {
        Some(detail) => format!("{head}: {detail}"),
        None => format!("{head}."),
    }
}

/// Pulls `error.message` out of an error body, falling back to a short raw excerpt.
fn provider_message(body: &str) -> Option<String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }

    let message = serde_json::from_str::<Value>(trimmed)
        .ok()
        .and_then(|value| {
            value
                .pointer("/error/message")
                .or_else(|| value.pointer("/error/0/message"))
                .or_else(|| value.pointer("/message"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| trimmed.to_string());

    let message = message.trim();
    if message.is_empty() {
        return None;
    }

    Some(if message.chars().count() > 200 {
        let short: String = message.chars().take(200).collect();
        format!("{short}\u{2026}")
    } else {
        message.to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::{http_error, provider_message};

    #[test]
    fn bad_key_names_the_provider_and_status() {
        let body = r#"{"error":{"message":"Invalid API Key","code":"invalid_api_key"}}"#;
        let message = http_error("Groq", 401, body);
        assert!(message.contains("Groq"), "{message}");
        assert!(message.contains("401"), "{message}");
        assert!(message.contains("Invalid API Key"), "{message}");
    }

    #[test]
    fn unknown_model_is_explained() {
        let message = http_error("Gemini", 404, "");
        assert!(message.contains("model"), "{message}");
    }

    #[test]
    fn long_bodies_are_truncated() {
        let body = "x".repeat(900);
        let message = http_error("Groq", 500, &body);
        assert!(message.chars().count() < 300, "{}", message.len());
    }

    #[test]
    fn plain_text_bodies_pass_through() {
        assert_eq!(
            provider_message("upstream unavailable"),
            Some("upstream unavailable".to_string())
        );
        assert_eq!(provider_message("   "), None);
    }

    #[test]
    fn local_provider_uses_configured_endpoint_and_kv_cache() {
        let settings = super::Settings {
            provider: "local".into(),
            local_endpoint: "http://127.0.0.1:11434".into(),
            model: "qwen2.5:3b".into(),
            ..super::Settings::default()
        };
        let provider = super::providers::get("local").unwrap();
        let req = super::build_provider_request(&settings, provider, "sys", "hi", true);
        assert_eq!(req.url, "http://127.0.0.1:11434/v1/chat/completions");
        assert_eq!(req.body["model"], "qwen2.5:3b");
        assert_eq!(req.body["cache_prompt"], true);
        assert_eq!(req.body["stream"], true);
    }
}
