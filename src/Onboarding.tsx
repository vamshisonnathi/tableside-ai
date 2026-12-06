import { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";

type SystemDiagnostics = {
  appVersion: string;
  os: string;
  arch: string;
  osVersion: string;
  macosLoopbackSupported: boolean;
  whisperCompiled: boolean;
  accessibilityGranted: boolean | null;
  micDeviceCount: number;
  systemDeviceCount: number;
  logPath: string;
  recentLogs: string[];
};

type Meter = { mic: number | { Err: string }; system: number | { Err: string } };

function levelText(value: unknown): string {
  if (typeof value === "number") {
    return value <= -60 ? `${value.toFixed(1)} dB (silent — ok if nothing is playing)` : `${value.toFixed(1)} dB (active)`;
  }
  if (value && typeof value === "object" && "Err" in value) {
    return String((value as { Err: string }).Err);
  }
  return "—";
}

export function Onboarding({
  onChooseLocal,
  onChooseCloud,
}: {
  onChooseLocal: () => void;
  onChooseCloud: () => void;
}) {
  const [diag, setDiag] = useState<SystemDiagnostics | null>(null);
  const [meter, setMeter] = useState<Meter | null>(null);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setDiag(await invoke<SystemDiagnostics>("system_diagnostics"));
    } catch (e) {
      setStatus(String(e));
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  async function testAudio() {
    setBusy(true);
    setStatus("Testing microphone and system audio…");
    setMeter(null);
    try {
      const live = await invoke("get_live_settings");
      const res = await invoke<Meter>("audio_meter", { settings: live });
      setMeter(res);
      setStatus("");
      await refresh();
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function openSettings(pane: string) {
    try {
      await invoke("open_system_settings", { pane });
    } catch (e) {
      setStatus(String(e));
    }
  }

  async function enableLocal() {
    setBusy(true);
    try {
      await invoke("enable_local_mode");
      onChooseLocal();
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function finishCloud() {
    setBusy(true);
    try {
      await invoke("complete_onboarding");
      onChooseCloud();
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function copyDebug() {
    try {
      await invoke("copy_diagnostics");
      setStatus("Sanitized diagnostic report copied to clipboard.");
    } catch (e) {
      setStatus(String(e));
    }
  }

  return (
    <>
      <p className="sub">
        Quick first-time checklist so hotkeys, dual-stream audio, and local AI work cleanly on
        your machine.
      </p>

      <div className="runtime-box">
        <div className="runtime-head">
          <strong>1. System &amp; Audio Readiness</strong>
          <button type="button" onClick={refresh} className="ghost small">
            Re-check
          </button>
        </div>
        {diag ? (
          <div className="runtime-grid">
            <span>
              Platform:{" "}
              <strong>
                {diag.os} {diag.osVersion} ({diag.arch})
              </strong>
            </span>
            <span>
              Local Whisper:{" "}
              <strong>{diag.whisperCompiled ? "Built-in" : "Not compiled"}</strong>
            </span>
            <span>
              Loopback audio:{" "}
              <strong>
                {diag.macosLoopbackSupported ? "Supported" : "Needs macOS 14.6+"}
              </strong>
            </span>
            <span>
              Audio devices:{" "}
              <strong>
                {diag.micDeviceCount} mic / {diag.systemDeviceCount} output
              </strong>
            </span>
          </div>
        ) : (
          <p className="hint">Inspecting system…</p>
        )}
      </div>

      <div className="model-card">
        <div className="model-top">
          <div>
            <strong>2. OS Permissions</strong>
            {diag?.accessibilityGranted === true && <span className="badge ok">Accessibility OK</span>}
            {diag?.accessibilityGranted === false && <span className="badge">Accessibility Needed</span>}
          </div>
        </div>
        <p className="hint">
          • <strong>Microphone &amp; System Audio:</strong> required for Live Call (<code>You</code>{" "}
          + <code>Them</code>).<br />
          • <strong>Accessibility:</strong> required on macOS for the Text Fix hotkey (
          <code>Cmd+C</code> / <code>Cmd+V</code>).
        </p>
        <div className="chip-row">
          <button type="button" onClick={testAudio} disabled={busy} className="small">
            Test Audio &amp; Trigger Prompts
          </button>
          <button
            type="button"
            onClick={() => openSettings("microphone")}
            className="ghost small"
          >
            Microphone Settings
          </button>
          <button
            type="button"
            onClick={() => openSettings("screen_audio")}
            className="ghost small"
          >
            System Audio Settings
          </button>
          <button
            type="button"
            onClick={() => openSettings("accessibility")}
            className="ghost small"
          >
            Accessibility Settings
          </button>
        </div>
        {meter && (
          <p className="hint">
            Mic: {levelText(meter.mic)}
            <br />
            System output: {levelText(meter.system)}
          </p>
        )}
      </div>

      <div className="model-card">
        <strong>3. Pick Your AI Mode</strong>
        <p className="hint">
          <strong>100% Local Offline</strong> (Whisper + Qwen 2.5 3B) is enabled by default for
          Meetings and <code>Cmd/Ctrl+Shift+G</code>. You can optionally connect a Cloud AI key
          for heavier <code>Ctrl+Shift+P</code> Cloud Polish.
        </p>
        <div className="actions">
          <button type="button" onClick={enableLocal} disabled={busy}>
            Manage Local Models → Models
          </button>
          <button type="button" onClick={finishCloud} disabled={busy} className="ghost">
            Optional: Connect Cloud AI → 1-Click Connect
          </button>
        </div>
      </div>

      <div className="model-card">
        <div className="model-top">
          <strong>4. Local Diagnostics</strong>
          {diag && <span className="badge">v{diag.appVersion}</span>}
        </div>
        <p className="hint">
          Logs stay strictly on this computer. No audio, transcripts, or keys are ever included in
          diagnostic reports.
        </p>
        <div className="actions">
          <button type="button" onClick={copyDebug} className="ghost small">
            Copy debug report
          </button>
        </div>
      </div>

      {status && <p className="status">{status}</p>}
    </>
  );
}
