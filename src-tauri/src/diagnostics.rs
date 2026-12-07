//! Local rotating diagnostic logs, OS/permission checks, System Settings deep-links, and
//! GitHub Releases update checks. Never uploads data anywhere; diagnostics are only copied
//! when the user clicks "Copy debug info".

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tauri::{AppHandle, Manager};

const LOG_DIR: &str = "logs";
const LOG_FILE: &str = "tableside-ai.log";
const LOG_BACKUP: &str = "tableside-ai.log.1";
const MAX_LOG_BYTES: u64 = 512 * 1024;

static LOG_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemDiagnostics {
    pub app_version: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
    pub os_version: String,
    pub macos_loopback_supported: bool,
    pub whisper_compiled: bool,
    pub accessibility_granted: Option<bool>,
    pub mic_device_count: usize,
    pub system_device_count: usize,
    pub log_path: String,
    pub recent_logs: Vec<String>,
}

pub fn log_line(app: &AppHandle, message: &str) {
    let Ok(dir) = app.path().app_data_dir() else {
        return;
    };
    let path = dir.join(LOG_DIR).join(LOG_FILE);
    let _guard = LOG_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    if fs::metadata(&path).is_ok_and(|meta| meta.len() >= MAX_LOG_BYTES) {
        let backup = dir.join(LOG_DIR).join(LOG_BACKUP);
        let _ = fs::rename(&path, backup);
    }

    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let clean = message.replace(['\r', '\n'], " ");
        let _ = writeln!(file, "[{secs}] {clean}");
    }
}

pub fn collect(app: &AppHandle) -> SystemDiagnostics {
    let os_version = read_os_version();
    let macos_loopback_supported = is_loopback_supported(&os_version);
    let accessibility_granted = check_accessibility();
    let mic_device_count = tableside_ai_audio::devices(tableside_ai_audio::Source::Mic).len();
    let system_device_count = tableside_ai_audio::devices(tableside_ai_audio::Source::System).len();

    let log_path = app
        .path()
        .app_data_dir()
        .map(|d| d.join(LOG_DIR).join(LOG_FILE))
        .unwrap_or_else(|_| PathBuf::from(LOG_FILE));

    let recent_logs = read_tail_lines(&log_path, 60);

    SystemDiagnostics {
        app_version: env!("CARGO_PKG_VERSION"),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        os_version,
        macos_loopback_supported,
        whisper_compiled: cfg!(feature = "whisper"),
        accessibility_granted,
        mic_device_count,
        system_device_count,
        log_path: log_path.display().to_string(),
        recent_logs,
    }
}

pub fn format_report(diag: &SystemDiagnostics) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "TableSide AI v{} ({} / {}, OS version: {})\n",
        diag.app_version, diag.os, diag.arch, diag.os_version
    ));
    out.push_str(&format!(
        "whisper compiled: {}, loopback supported: {}, accessibility: {:?}\n",
        diag.whisper_compiled, diag.macos_loopback_supported, diag.accessibility_granted
    ));
    out.push_str(&format!(
        "audio devices -> mic: {}, system: {}\n",
        diag.mic_device_count, diag.system_device_count
    ));
    out.push_str(&format!("log file: {}\n", diag.log_path));
    if !diag.recent_logs.is_empty() {
        out.push_str("\n--- recent log lines ---\n");
        for line in &diag.recent_logs {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub fn open_system_settings(pane: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let target = match pane {
            "accessibility" => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
            }
            "microphone" => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
            }
            "screen_audio" => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
            }
            _ => "x-apple.systempreferences:com.apple.preference.security",
        };
        Command::new("open")
            .arg(target)
            .spawn()
            .map_err(|e| format!("Couldn't open System Settings: {e}"))?;
        return Ok(());
    }

    #[cfg(target_os = "windows")]
    {
        let target = match pane {
            "microphone" => "ms-settings:privacy-microphone",
            _ => "ms-settings:privacy",
        };
        Command::new("cmd")
            .args(["/C", "start", "", target])
            .spawn()
            .map_err(|e| format!("Couldn't open Windows Settings: {e}"))?;
        return Ok(());
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = pane;
        Err("Open your desktop environment's sound/privacy settings manually.".to_string())
    }
}

pub fn is_loopback_supported(os_version: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        let mut parts = os_version
            .trim()
            .split('.')
            .filter_map(|p| p.parse::<u64>().ok());
        let major = parts.next().unwrap_or(0);
        let minor = parts.next().unwrap_or(0);
        major > 14 || (major == 14 && minor >= 6)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = os_version;
        true
    }
}

fn check_accessibility() -> Option<bool> {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn AXIsProcessTrusted() -> bool;
        }
        // SAFETY: AXIsProcessTrusted takes no arguments and returns a C boolean.
        Some(unsafe { AXIsProcessTrusted() })
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

fn read_os_version() -> String {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sw_vers").arg("-productVersion").output() {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !text.is_empty() {
                    return text;
                }
            }
        }
    }
    std::env::consts::OS.to_string()
}

fn read_tail_lines(path: &PathBuf, max_lines: usize) -> Vec<String> {
    let Ok(contents) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut lines: Vec<String> = contents.lines().map(str::to_string).collect();
    if lines.len() > max_lines {
        lines.drain(..lines.len() - max_lines);
    }
    lines
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "macos")]
    use super::*;

    #[test]
    fn loopback_requires_macos_14_6_or_newer_on_macos() {
        #[cfg(target_os = "macos")]
        {
            assert!(!is_loopback_supported("14.5"));
            assert!(is_loopback_supported("14.6"));
            assert!(is_loopback_supported("15.2.1"));
            assert!(is_loopback_supported("27.2.1"));
        }
    }
}
