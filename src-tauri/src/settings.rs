use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, Runtime};
use tauri_plugin_store::StoreExt;

pub const DEFAULT_HOTKEY: &str = "CmdOrCtrl+Shift+G";
pub const DEFAULT_POLISH_HOTKEY: &str = "Control+Shift+P";
pub const DEFAULT_PROVIDER: &str = "local";
pub const DEFAULT_CLOUD_PROVIDER: &str = "gemini";
/// Sentinel returned over IPC to the WebView so plaintext API keys never enter the DOM.
pub const STORED_KEY_MASK: &str = "__tableside_ai_stored_key__";
pub const DEFAULT_PROMPT: &str = "Fix the spelling, grammar and punctuation of the text the user sends. \
Keep the original meaning, language, tone, line breaks and formatting. \
Reply with the corrected text only: no quotes, no preamble, no explanation, no code fences. \
If the text is already correct, repeat it unchanged.";
pub const DEFAULT_POLISH_PROMPT: &str = "Improve clarity, flow, grammar, and word choice so the text reads \
naturally, crisply, and professionally while preserving the original meaning, language, line breaks, \
and formatting. Reply with the improved text only: no quotes, no preamble, no explanation, no code fences.";

const STORE_FILE: &str = "settings.json";
const STORE_KEY: &str = "settings";
const LIVE_KEY: &str = "live";
const OVERLAY_KEY: &str = "overlayPosition";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    pub provider: String,
    pub cloud_provider: String,
    pub api_key: String,
    pub model: String,
    pub hotkey: String,
    pub polish_hotkey: String,
    pub prompt: String,
    pub polish_prompt: String,
    pub autostart: bool,
    pub local_endpoint: String,
    pub onboarding_done: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            provider: DEFAULT_PROVIDER.to_string(),
            cloud_provider: DEFAULT_CLOUD_PROVIDER.to_string(),
            api_key: String::new(),
            model: String::new(),
            hotkey: DEFAULT_HOTKEY.to_string(),
            polish_hotkey: DEFAULT_POLISH_HOTKEY.to_string(),
            prompt: DEFAULT_PROMPT.to_string(),
            polish_prompt: DEFAULT_POLISH_PROMPT.to_string(),
            autostart: false,
            local_endpoint: crate::providers::local::DEFAULT_ENDPOINT.to_string(),
            onboarding_done: false,
        }
    }
}

impl Settings {
    /// Trims user input and falls back to defaults for anything left blank.
    pub fn normalized(&self) -> Settings {
        let pick = |value: &str, fallback: &str| {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                fallback.to_string()
            } else {
                trimmed.to_string()
            }
        };

        Settings {
            provider: pick(&self.provider, DEFAULT_PROVIDER),
            cloud_provider: pick(&self.cloud_provider, DEFAULT_CLOUD_PROVIDER),
            api_key: self.api_key.trim().to_string(),
            model: self.model.trim().to_string(),
            hotkey: pick(&self.hotkey, DEFAULT_HOTKEY),
            polish_hotkey: pick(&self.polish_hotkey, DEFAULT_POLISH_HOTKEY),
            prompt: pick(&self.prompt, DEFAULT_PROMPT),
            polish_prompt: pick(&self.polish_prompt, DEFAULT_POLISH_PROMPT),
            autostart: self.autostart,
            local_endpoint: pick(
                &self.local_endpoint,
                crate::providers::local::DEFAULT_ENDPOINT,
            ),
            onboarding_done: self.onboarding_done,
        }
    }

    /// Resolves settings for the optional Cloud Polish shortcut (`Ctrl+Shift+P`).
    pub fn for_polish(&self) -> Settings {
        let mut polish = self.normalized();
        let target_provider = if polish.cloud_provider.trim().is_empty()
            || polish.cloud_provider == "local"
        {
            DEFAULT_CLOUD_PROVIDER.to_string()
        } else {
            polish.cloud_provider.clone()
        };
        if polish.provider != target_provider {
            polish.model.clear();
        }
        polish.provider = target_provider;
        polish.prompt = polish.polish_prompt.clone();
        polish
    }

    pub fn redacted(&self) -> Settings {
        let mut copy = self.clone();
        if !copy.api_key.trim().is_empty() {
            copy.api_key = STORED_KEY_MASK.to_string();
        }
        copy
    }
}

/// Settings for Live Call Assist. Kept apart from [`Settings`] so the text-fixing hotkey is
/// unaffected by anything on the Live Call tab, and so the Deepgram key is never read by the
/// code path that talks to the chat providers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct LiveSettings {
    /// Id of an [`crate::stt::SttEngine`].
    pub engine: String,
    /// Whisper model size, e.g. `base.en`.
    pub whisper_model: String,
    pub deepgram_key: String,
    /// `"vad"` (adaptive speech-pause segmentation) or `"fixed"` (6s overlapping window).
    pub vad_mode: String,
    /// Silence duration (ms) after speech before flushing an utterance in VAD mode.
    pub vad_pause_ms: u64,
    /// Device names; empty means the system default.
    pub mic_device: String,
    pub system_device: String,
    pub precompute_secs: u64,
    pub context_secs: u64,
    /// Provider override for this feature. Defaults to `"local"` so meetings stay private and
    /// rate-limit free; empty reuses the global provider when constructed manually.
    pub provider: String,
    pub model: String,
    /// Local OpenAI-compatible server endpoint (`llama-server`, MLX, LM Studio, Ollama).
    pub local_endpoint: String,
    /// Pre-call notes, résumé, job description, or product context kept locally.
    pub meeting_context: String,
    /// `"answer"` (talking points), `"questions"` (follow-ups to ask), or `"both"`.
    pub assistant_mode: String,
}

impl Default for LiveSettings {
    fn default() -> Self {
        Self {
            engine: crate::stt::DEFAULT_ENGINE.to_string(),
            whisper_model: crate::stt::whisper_cpp::DEFAULT_MODEL.to_string(),
            deepgram_key: String::new(),
            vad_mode: "vad".to_string(),
            vad_pause_ms: crate::stt::vad::PAUSE_DEFAULT_MS,
            mic_device: String::new(),
            system_device: String::new(),
            precompute_secs: crate::precompute::PRECOMPUTE_INTERVAL_DEFAULT_SECS,
            context_secs: crate::precompute::CONTEXT_WINDOW_DEFAULT_SECS,
            provider: "local".to_string(),
            model: String::new(),
            local_endpoint: String::new(),
            meeting_context: String::new(),
            assistant_mode: crate::precompute::DEFAULT_MODE.to_string(),
        }
    }
}

impl LiveSettings {
    /// Trims text, restores defaults for blanks and clamps the sliders to their real range, so a
    /// hand-edited settings file can't ask for a 1-second precompute loop.
    pub fn normalized(&self) -> LiveSettings {
        use crate::precompute::{
            CONTEXT_WINDOW_MAX_SECS, CONTEXT_WINDOW_MIN_SECS, PRECOMPUTE_INTERVAL_MAX_SECS,
            PRECOMPUTE_INTERVAL_MIN_SECS,
        };
        use crate::stt::vad::{PAUSE_MAX_MS, PAUSE_MIN_MS};

        let defaults = LiveSettings::default();
        let pick = |value: &str, fallback: &str| {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                fallback.to_string()
            } else {
                trimmed.to_string()
            }
        };

        let vad_mode = match self.vad_mode.trim() {
            "fixed" => "fixed".to_string(),
            _ => "vad".to_string(),
        };

        let assistant_mode = crate::precompute::parse_mode(&self.assistant_mode)
            .as_str()
            .to_string();

        LiveSettings {
            engine: pick(&self.engine, &defaults.engine),
            whisper_model: pick(&self.whisper_model, &defaults.whisper_model),
            deepgram_key: self.deepgram_key.trim().to_string(),
            vad_mode,
            vad_pause_ms: self.vad_pause_ms.clamp(PAUSE_MIN_MS, PAUSE_MAX_MS),
            mic_device: self.mic_device.trim().to_string(),
            system_device: self.system_device.trim().to_string(),
            precompute_secs: self
                .precompute_secs
                .clamp(PRECOMPUTE_INTERVAL_MIN_SECS, PRECOMPUTE_INTERVAL_MAX_SECS),
            context_secs: self
                .context_secs
                .clamp(CONTEXT_WINDOW_MIN_SECS, CONTEXT_WINDOW_MAX_SECS),
            provider: self.provider.trim().to_string(),
            model: self.model.trim().to_string(),
            local_endpoint: self.local_endpoint.trim().to_string(),
            meeting_context: self.meeting_context.trim().to_string(),
            assistant_mode,
        }
    }

    /// The chat settings this feature should use: the global ones unless overridden here.
    pub fn resolve_provider(&self, global: &Settings) -> Settings {
        let mut resolved = global.clone();
        if !self.provider.is_empty() {
            resolved.provider = self.provider.clone();
            // A model from the old provider would be meaningless, so only carry over a model
            // the user set on this tab.
            resolved.model = self.model.clone();
        } else if !self.model.is_empty() {
            resolved.model = self.model.clone();
        }
        if !self.local_endpoint.is_empty() {
            resolved.local_endpoint = self.local_endpoint.clone();
        }
        resolved
    }

    pub fn redacted(&self) -> LiveSettings {
        let mut copy = self.clone();
        if !copy.deepgram_key.trim().is_empty() {
            copy.deepgram_key = STORED_KEY_MASK.to_string();
        }
        copy
    }
}

/// Resolves an API key submitted by the frontend: keeps the stored secret when untouched.
pub fn resolve_stored_key(submitted: &str, stored: &str) -> String {
    let trimmed = submitted.trim();
    if trimmed == STORED_KEY_MASK {
        stored.trim().to_string()
    } else {
        trimmed.to_string()
    }
}

/// Prevents plaintext HTTP exfiltration to remote hosts and SSRF toward metadata services.
pub fn validate_local_endpoint(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("http://") {
        ("http", r)
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        ("https", r)
    } else {
        return Err("Local server endpoint must start with http:// or https://.".to_string());
    };

    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err("Invalid local server endpoint URL.".to_string());
    }

    let host = if authority.starts_with('[') {
        authority
            .split(']')
            .next()
            .unwrap_or("")
            .trim_start_matches('[')
    } else {
        authority.split(':').next().unwrap_or("")
    }
    .to_ascii_lowercase();

    if host.starts_with("169.254.") {
        return Err("Link-local metadata addresses are not allowed as an endpoint.".to_string());
    }

    let is_loopback = host == "127.0.0.1" || host == "localhost" || host == "::1";
    if scheme == "http" && !is_loopback {
        return Err(
            "Plaintext http:// endpoints are restricted to localhost/127.0.0.1; use https:// for remote servers."
                .to_string(),
        );
    }
    Ok(())
}

#[cfg(unix)]
fn store_file_path<R: Runtime>(app: &AppHandle<R>) -> Option<PathBuf> {
    app.path().app_data_dir().ok().map(|dir| dir.join(STORE_FILE))
}

fn restrict_store_permissions<R: Runtime>(app: &AppHandle<R>) {
    #[cfg(unix)]
    if let Some(path) = store_file_path(app) {
        if path.exists() {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
    }
    #[cfg(not(unix))]
    let _ = app;
}

pub fn load<R: Runtime>(app: &AppHandle<R>) -> Result<Settings, String> {
    let store = app
        .store(STORE_FILE)
        .map_err(|e| format!("Couldn't open the settings file: {e}"))?;

    match store.get(STORE_KEY) {
        Some(value) => {
            restrict_store_permissions(app);
            let had_cloud_field = value.get("cloudProvider").is_some();
            let mut loaded: Settings = serde_json::from_value(value).map_err(|e| {
                format!("The settings file is damaged ({e}). Save your settings again.")
            })?;
            // Legacy migration: default Text Fix (`Cmd/Ctrl+Shift+G`) to 100% Local while
            // moving any previously connected cloud provider/key cleanly to Cloud Polish (`Ctrl+Shift+P`).
            if !had_cloud_field && loaded.provider.trim() != "local" {
                if !loaded.api_key.trim().is_empty() {
                    loaded.cloud_provider = loaded.provider.clone();
                }
                loaded.provider = DEFAULT_PROVIDER.to_string();
                let _ = save(app, &loaded);
            }
            Ok(loaded)
        }
        None => Ok(Settings::default()),
    }
}

pub fn save<R: Runtime>(app: &AppHandle<R>, settings: &Settings) -> Result<(), String> {
    let store = app
        .store(STORE_FILE)
        .map_err(|e| format!("Couldn't open the settings file: {e}"))?;
    let value = serde_json::to_value(settings)
        .map_err(|e| format!("Couldn't encode the settings: {e}"))?;

    store.set(STORE_KEY, value);
    store
        .save()
        .map_err(|e| format!("Couldn't write the settings file: {e}"))?;
    restrict_store_permissions(app);
    Ok(())
}

pub fn load_live<R: Runtime>(app: &AppHandle<R>) -> Result<LiveSettings, String> {
    let store = app
        .store(STORE_FILE)
        .map_err(|e| format!("Couldn't open the settings file: {e}"))?;

    match store.get(LIVE_KEY) {
        Some(value) => {
            let mut loaded: LiveSettings = serde_json::from_value(value).map_err(|e| {
                format!("The Live Call settings are damaged ({e}). Save them again.")
            })?;
            // Migrate legacy configs that left `provider` blank or pointed at Ollama by default so
            // Live Meetings always run locally on llama-server without hitting cloud quotas or
            // returning Ollama 404 model errors.
            let mut changed = false;
            if loaded.provider.trim().is_empty() {
                loaded.provider = "local".to_string();
                changed = true;
            }
            if loaded.provider == "local" && loaded.local_endpoint.contains(":11434") {
                loaded.local_endpoint = crate::providers::local::DEFAULT_ENDPOINT.to_string();
                changed = true;
            }
            if changed {
                let _ = save_live(app, &loaded);
            }
            Ok(loaded)
        }
        None => Ok(LiveSettings::default()),
    }
}

pub fn save_live<R: Runtime>(app: &AppHandle<R>, settings: &LiveSettings) -> Result<(), String> {
    let store = app
        .store(STORE_FILE)
        .map_err(|e| format!("Couldn't open the settings file: {e}"))?;
    let value = serde_json::to_value(settings)
        .map_err(|e| format!("Couldn't encode the Live Call settings: {e}"))?;

    store.set(LIVE_KEY, value);
    store
        .save()
        .map_err(|e| format!("Couldn't write the settings file: {e}"))?;
    restrict_store_permissions(app);
    Ok(())
}

/// The overlay remembers where the user dragged it. Failures here are silent on purpose: a
/// window that opens in the wrong place is not worth a toast mid-call.
pub fn save_overlay_position<R: Runtime>(app: &AppHandle<R>, x: i32, y: i32) {
    if let Ok(store) = app.store(STORE_FILE) {
        store.set(OVERLAY_KEY, serde_json::json!([x, y]));
        let _ = store.save();
    }
}

pub fn overlay_position<R: Runtime>(app: &AppHandle<R>) -> Option<(i32, i32)> {
    let store = app.store(STORE_FILE).ok()?;
    let value = store.get(OVERLAY_KEY)?;
    let pair = value.as_array()?;
    let x = pair.first()?.as_i64()? as i32;
    let y = pair.get(1)?.as_i64()? as i32;
    Some((x, y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn serializes_with_camel_case_keys() {
        let settings = Settings {
            provider: "local".into(),
            cloud_provider: "gemini".into(),
            api_key: "key-123".into(),
            model: "gemini-2.5-flash".into(),
            hotkey: "CmdOrCtrl+Shift+J".into(),
            polish_hotkey: "Control+Shift+P".into(),
            prompt: "fix it".into(),
            polish_prompt: "polish it".into(),
            autostart: true,
            local_endpoint: "http://127.0.0.1:8080/v1/chat/completions".into(),
            onboarding_done: true,
        };

        let value = serde_json::to_value(&settings).unwrap();
        assert_eq!(
            value,
            json!({
                "provider": "local",
                "cloudProvider": "gemini",
                "apiKey": "key-123",
                "model": "gemini-2.5-flash",
                "hotkey": "CmdOrCtrl+Shift+J",
                "polishHotkey": "Control+Shift+P",
                "prompt": "fix it",
                "polishPrompt": "polish it",
                "autostart": true,
                "localEndpoint": "http://127.0.0.1:8080/v1/chat/completions",
                "onboardingDone": true
            })
        );
    }

    #[test]
    fn round_trips_through_json() {
        let settings = Settings::default();
        let text = serde_json::to_string(&settings).unwrap();
        let back: Settings = serde_json::from_str(&text).unwrap();
        assert_eq!(settings, back);
    }

    #[test]
    fn missing_fields_fall_back_to_defaults() {
        let partial: Settings = serde_json::from_value(json!({ "apiKey": "abc" })).unwrap();
        assert_eq!(partial.api_key, "abc");
        assert_eq!(partial.provider, DEFAULT_PROVIDER);
        assert_eq!(partial.hotkey, DEFAULT_HOTKEY);
        assert_eq!(partial.prompt, DEFAULT_PROMPT);
        assert!(!partial.autostart);
        assert_eq!(partial.model, "");
    }

    #[test]
    fn unknown_fields_are_ignored() {
        let value = json!({ "provider": "groq", "legacyField": 7 });
        let parsed: Settings = serde_json::from_value(value).unwrap();
        assert_eq!(parsed.provider, "groq");
    }

    #[test]
    fn live_settings_serialize_with_camel_case_keys() {
        let value = serde_json::to_value(LiveSettings::default()).unwrap();
        assert!(value.get("whisperModel").is_some(), "{value}");
        assert!(value.get("deepgramKey").is_some(), "{value}");
        assert!(value.get("precomputeSecs").is_some(), "{value}");
        assert!(value.get("contextSecs").is_some(), "{value}");
        assert!(value.get("micDevice").is_some(), "{value}");
    }

    #[test]
    fn live_settings_default_to_the_local_engine_and_the_spec_sliders() {
        let live = LiveSettings::default();
        assert_eq!(live.engine, "whisper_cpp");
        assert_eq!(live.whisper_model, "base.en");
        assert_eq!(live.precompute_secs, 10);
        assert_eq!(live.context_secs, 90);
        assert!(live.deepgram_key.is_empty());
        assert_eq!(live.provider, "local", "meetings default to local offline mode");
    }

    #[test]
    fn live_settings_round_trip_and_ignore_unknown_fields() {
        let live = LiveSettings::default();
        let text = serde_json::to_string(&live).unwrap();
        let back: LiveSettings = serde_json::from_str(&text).unwrap();
        assert_eq!(live, back);

        let partial: LiveSettings =
            serde_json::from_value(json!({ "engine": "deepgram", "legacy": 3 })).unwrap();
        assert_eq!(partial.engine, "deepgram");
        assert_eq!(partial.context_secs, 90);
    }

    #[test]
    fn live_sliders_are_clamped_to_their_range() {
        let raw = LiveSettings {
            precompute_secs: 1,
            context_secs: 9_000,
            ..LiveSettings::default()
        };
        let clean = raw.normalized();
        assert_eq!(clean.precompute_secs, 5);
        assert_eq!(clean.context_secs, 180);

        let other = LiveSettings {
            precompute_secs: 600,
            context_secs: 2,
            ..LiveSettings::default()
        };
        let clean = other.normalized();
        assert_eq!(clean.precompute_secs, 30);
        assert_eq!(clean.context_secs, 30);
    }

    #[test]
    fn live_normalization_restores_blanks_and_trims_keys() {
        let raw = LiveSettings {
            engine: "  ".into(),
            whisper_model: String::new(),
            deepgram_key: "  dg-key  ".into(),
            mic_device: "  Built-in  ".into(),
            ..LiveSettings::default()
        };
        let clean = raw.normalized();
        assert_eq!(clean.engine, "whisper_cpp");
        assert_eq!(clean.whisper_model, "base.en");
        assert_eq!(clean.deepgram_key, "dg-key");
        assert_eq!(clean.mic_device, "Built-in");
    }

    #[test]
    fn the_global_provider_is_reused_unless_overridden() {
        let global = Settings {
            provider: "groq".into(),
            api_key: "gk".into(),
            model: "llama-3.3-70b-versatile".into(),
            ..Settings::default()
        };

        let reuse = LiveSettings {
            provider: String::new(),
            ..LiveSettings::default()
        }
        .resolve_provider(&global);
        assert_eq!(reuse.provider, "groq");
        assert_eq!(reuse.model, "llama-3.3-70b-versatile");
        assert_eq!(reuse.api_key, "gk");

        let override_provider = LiveSettings {
            provider: "gemini".into(),
            model: "gemini-2.5-flash".into(),
            ..LiveSettings::default()
        };
        let resolved = override_provider.resolve_provider(&global);
        assert_eq!(resolved.provider, "gemini");
        assert_eq!(resolved.model, "gemini-2.5-flash");

        // Overriding the provider without naming a model must not keep the old provider's.
        let no_model = LiveSettings {
            provider: "gemini".into(),
            ..LiveSettings::default()
        };
        assert_eq!(no_model.resolve_provider(&global).model, "");
    }

    #[test]
    fn normalized_trims_and_restores_defaults() {
        let raw = Settings {
            provider: "  ".into(),
            cloud_provider: "  ".into(),
            api_key: "  key  ".into(),
            model: "  llama  ".into(),
            hotkey: "".into(),
            polish_hotkey: " ".into(),
            prompt: "   ".into(),
            polish_prompt: "  ".into(),
            autostart: true,
            local_endpoint: "  ".into(),
            onboarding_done: false,
        };

        let clean = raw.normalized();
        assert_eq!(clean.provider, DEFAULT_PROVIDER);
        assert_eq!(clean.cloud_provider, DEFAULT_CLOUD_PROVIDER);
        assert_eq!(clean.api_key, "key");
        assert_eq!(clean.model, "llama");
        assert_eq!(clean.hotkey, DEFAULT_HOTKEY);
        assert_eq!(clean.polish_hotkey, DEFAULT_POLISH_HOTKEY);
        assert_eq!(clean.prompt, DEFAULT_PROMPT);
        assert_eq!(clean.polish_prompt, DEFAULT_POLISH_PROMPT);
        assert!(clean.autostart);
        assert_eq!(
            clean.local_endpoint,
            crate::providers::local::DEFAULT_ENDPOINT
        );
    }

    #[test]
    fn for_polish_uses_cloud_provider_and_polish_prompt() {
        let s = Settings {
            provider: "local".into(),
            cloud_provider: "gemini".into(),
            api_key: "AIza123".into(),
            model: "qwen2.5-3b-instruct".into(),
            ..Settings::default()
        };
        let p = s.for_polish();
        assert_eq!(p.provider, "gemini");
        assert_eq!(p.api_key, "AIza123");
        assert_eq!(p.model, "");
        assert_eq!(p.prompt, DEFAULT_POLISH_PROMPT);
    }

    #[test]
    fn redaction_hides_keys_and_resolves_sentinel_cleanly() {
        let raw = Settings {
            api_key: "sk-real-secret-key".into(),
            ..Settings::default()
        };
        let masked = raw.redacted();
        assert_eq!(masked.api_key, STORED_KEY_MASK);
        assert_eq!(resolve_stored_key(&masked.api_key, &raw.api_key), "sk-real-secret-key");
        assert_eq!(resolve_stored_key("sk-replacement", &raw.api_key), "sk-replacement");
        assert_eq!(resolve_stored_key("", &raw.api_key), "");
    }

    #[test]
    fn local_endpoint_validation_blocks_remote_http_and_metadata_ssrf() {
        assert!(validate_local_endpoint("").is_ok());
        assert!(validate_local_endpoint("http://127.0.0.1:8080/v1/chat/completions").is_ok());
        assert!(validate_local_endpoint("http://localhost:1234/v1").is_ok());
        assert!(validate_local_endpoint("https://private-gpu.example.com/v1").is_ok());

        assert!(validate_local_endpoint("http://remote.example.com/v1").is_err());
        assert!(validate_local_endpoint("http://169.254.169.254/latest/meta-data").is_err());
        assert!(validate_local_endpoint("file:///etc/passwd").is_err());
        assert!(validate_local_endpoint("http://user:pass@127.0.0.1:8080").is_err());
    }
}
