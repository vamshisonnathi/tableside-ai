import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { LiveCallSettings } from "./LiveCallSettings";
import { ModelManager } from "./ModelManager";
import { Onboarding } from "./Onboarding";

type Settings = {
  provider: string;
  cloudProvider: string;
  apiKey: string;
  model: string;
  hotkey: string;
  polishHotkey: string;
  prompt: string;
  polishPrompt: string;
  autostart: boolean;
  localEndpoint: string;
  onboardingDone: boolean;
};

type LiveSettings = {
  engine: string;
  whisperModel: string;
  deepgramKey: string;
  vadMode: string;
  vadPauseMs: number;
  micDevice: string;
  systemDevice: string;
  precomputeSecs: number;
  contextSecs: number;
  provider: string;
  model: string;
  localEndpoint: string;
  meetingContext: string;
  assistantMode: string;
};

export type ProviderInfo = {
  id: string;
  label: string;
  defaultModel: string;
  keyUrl: string;
  needsApiKey: boolean;
};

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

type ModelStatus = {
  id: string;
  downloaded: boolean;
};

type DownloadProgress = {
  id: string;
  percent: number;
  status: string;
};

type ConnectEvent = {
  provider: string;
  label: string;
  ok: boolean;
  message: string;
};

type Line = { tMs: number; speaker: string; lane?: "You" | "Them"; text: string };
type QaPair = { tMs: number; question: string; answer: string };
type TranscriptPayload = Line & { isFinal: boolean };
type AssistantMode = "off" | "answer" | "questions" | "both";

type Snapshot = {
  running: boolean;
  engine: string;
  mode: AssistantMode;
  lines: Line[];
  interimYou: string;
  interimThem: string;
  answer: string | null;
  answerAgeMs: number | null;
  asks: QaPair[];
};

const EMPTY_SNAP: Snapshot = {
  running: false,
  engine: "",
  mode: "off",
  lines: [],
  interimYou: "",
  interimThem: "",
  answer: null,
  answerAgeMs: null,
  asks: [],
};

const PROVIDER_CARDS: { id: string; title: string; subtitle: string }[] = [
  { id: "local", title: "100% Offline (No Login)", subtitle: "Default for Meetings + Cmd/Ctrl+Shift+G — zero API keys" },
  { id: "gemini", title: "Google Gemini", subtitle: "Optional Cloud Polish (Ctrl+Shift+P) — opens default browser" },
  { id: "openai", title: "ChatGPT (OpenAI)", subtitle: "Optional Cloud Polish (Ctrl+Shift+P) — opens default browser" },
  { id: "claude", title: "Claude (Anthropic)", subtitle: "Optional Cloud Polish (Ctrl+Shift+P) — opens default browser" },
  { id: "groq", title: "Groq", subtitle: "Optional Cloud Polish (Ctrl+Shift+P) — ultra-fast free tier" },
];

type SettingsSection = "ai" | "context" | "advanced";
type AdvancedPane = "text" | "live" | "models" | "diagnostics";

function stamp(tMs: number): string {
  const total = Math.floor(tMs / 1000);
  const mins = String(Math.floor(total / 60)).padStart(2, "0");
  const secs = String(total % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function age(ms: number): string {
  const seconds = Math.max(0, Math.round(ms / 1000));
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  return `${Math.floor(minutes / 60)}h ago`;
}

function speakerSlot(speaker: string, lines: Line[]): number {
  if (speaker === "You") return 0;
  if (speaker === "Them") return 1;
  const extras: string[] = [];
  for (const item of lines) {
    if (item.speaker !== "You" && item.speaker !== "Them" && !extras.includes(item.speaker)) {
      extras.push(item.speaker);
    }
  }
  const idx = extras.indexOf(speaker);
  return 2 + ((idx >= 0 ? idx : extras.length) % 4);
}

export function App() {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [live, setLive] = useState<LiveSettings | null>(null);
  const [catalog, setCatalog] = useState<ProviderInfo[]>([]);
  const [diag, setDiag] = useState<SystemDiagnostics | null>(null);
  const [whisperReady, setWhisperReady] = useState(false);

  const [snapshot, setSnapshot] = useState<Snapshot>(EMPTY_SNAP);
  const [answeredAt, setAnsweredAt] = useState<number | null>(null);
  const [now, setNow] = useState(Date.now());
  const [streaming, setStreaming] = useState<string | null>(null);
  const [precomputeStream, setPrecomputeStream] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [pinnedToBottom, setPinnedToBottom] = useState(true);
  const [interimYouSpeaker, setInterimYouSpeaker] = useState("You");
  const [interimThemSpeaker, setInterimThemSpeaker] = useState("Them");
  const [renamingKey, setRenamingKey] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");

  const [dlProgress, setDlProgress] = useState<DownloadProgress | null>(null);
  const [pendingConnect, setPendingConnect] = useState<string | null>(null);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [section, setSection] = useState<SettingsSection>("ai");
  const [advanced, setAdvanced] = useState<AdvancedPane>("text");

  const scroller = useRef<HTMLDivElement | null>(null);
  const askBox = useRef<HTMLInputElement | null>(null);

  const refreshSnapshot = useCallback(async () => {
    try {
      const next = await invoke<Snapshot>("live_snapshot");
      setSnapshot(next);
      if (next.answer !== null && next.answerAgeMs !== null) {
        setAnsweredAt(Date.now() - next.answerAgeMs);
      } else {
        setAnsweredAt(null);
      }
    } catch (e) {
      setStatus(String(e));
    }
  }, []);

  const loadAll = useCallback(async (openAiIfMissing: boolean) => {
    try {
      const [s, l, c, d, models] = await Promise.all([
        invoke<Settings>("get_settings"),
        invoke<LiveSettings>("get_live_settings"),
        invoke<ProviderInfo[]>("provider_catalog"),
        invoke<SystemDiagnostics>("system_diagnostics"),
        invoke<ModelStatus[]>("model_catalog"),
      ]);
      setSettings(s);
      setLive(l);
      setCatalog(c);
      setDiag(d);
      setWhisperReady(models.some((m) => m.id === "whisper-base-en" && m.downloaded));

      const prov = c.find((p) => p.id === s.provider);
      const missingKey = (prov?.needsApiKey ?? true) && !s.apiKey;
      if (openAiIfMissing && missingKey) {
        setShowSettings(true);
        setSection("ai");
      }
    } catch (e) {
      setStatus(String(e));
    }
  }, []);

  useEffect(() => {
    loadAll(true);
    refreshSnapshot();
    const ticker = setInterval(() => setNow(Date.now()), 1000);

    const unlistenPromise = Promise.all([
      listen<TranscriptPayload>("live://transcript", (event) => {
        const item = event.payload;
        const isYouLane = (item.lane ?? (item.speaker === "Them" ? "Them" : "You")) === "You";
        if (!item.isFinal) {
          if (isYouLane) {
            setInterimYouSpeaker(item.speaker || "You");
          } else {
            setInterimThemSpeaker(item.speaker || "Them");
          }
        }
        setSnapshot((s) => {
          if (!item.isFinal) {
            return isYouLane
              ? { ...s, interimYou: item.text }
              : { ...s, interimThem: item.text };
          }
          const trimmed = item.text.trim();
          const base = isYouLane ? { ...s, interimYou: "" } : { ...s, interimThem: "" };
          if (!trimmed) return base;
          return {
            ...base,
            lines: [
              ...base.lines,
              { tMs: item.tMs, speaker: item.speaker, lane: item.lane, text: trimmed },
            ],
          };
        });
      }),
      listen<string>("live://answer-delta", (event) =>
        setPrecomputeStream((current) => (current ?? "") + event.payload)
      ),
      listen("live://answer-done", () => setPrecomputeStream(null)),
      listen<{ text: string }>("live://answer", (event) => {
        setPrecomputeStream(null);
        setSnapshot((s) => ({ ...s, answer: event.payload.text }));
        setAnsweredAt(Date.now());
      }),
      listen<string>("live://delta", (event) =>
        setStreaming((current) => (current ?? "") + event.payload)
      ),
      listen<string>("live://note", (event) => setStatus(event.payload)),
      listen<string>("app://toast", (event) => setStatus(event.payload)),
      listen<{ running: boolean; mode?: AssistantMode }>("live://state", (event) => {
        setSnapshot((s) => ({
          ...s,
          running: event.payload.running,
          mode: event.payload.mode ?? s.mode,
        }));
        refreshSnapshot();
      }),
      listen<ConnectEvent>("app://provider-connected", (event) => {
        setPendingConnect(null);
        setStatus(event.payload.message);
        if (event.payload.ok) {
          loadAll(false);
          setShowSettings(false);
        }
      }),
      listen<DownloadProgress>("models://progress", (event) => {
        const done = event.payload.status === "done" || event.payload.status === "error";
        setDlProgress(done ? null : event.payload);
        if (event.payload.status === "done") loadAll(false);
      }),
      listen<string>("app://open-tab", (event) => {
        const target = event.payload;
        setShowSettings(true);
        if (target === "ai" || target === "context") {
          setSection(target);
          return;
        }
        setSection("advanced");
        if (target === "models" || target === "live" || target === "text") {
          setAdvanced(target);
        } else {
          setAdvanced("diagnostics");
        }
      }),
    ]);

    return () => {
      clearInterval(ticker);
      unlistenPromise.then((all) => all.forEach((off) => off()));
    };
  }, [loadAll, refreshSnapshot]);

  useEffect(() => {
    const node = scroller.current;
    if (node && pinnedToBottom) {
      node.scrollTop = node.scrollHeight;
    }
  }, [snapshot.lines.length, snapshot.interimYou, snapshot.interimThem, pinnedToBottom]);

  function onTranscriptScroll() {
    const node = scroller.current;
    if (!node) return;
    const nearBottom = node.scrollHeight - node.scrollTop - node.clientHeight < 48;
    setPinnedToBottom(nearBottom);
  }

  function jumpToLatest() {
    const node = scroller.current;
    if (!node) return;
    node.scrollTop = node.scrollHeight;
    setPinnedToBottom(true);
  }

  async function saveSpeakerRename(from: string) {
    const next = renameDraft.trim();
    setRenamingKey(null);
    if (!next || next === from) return;
    try {
      await invoke("live_rename_speaker", { from, to: next });
      await refreshSnapshot();
    } catch (e) {
      setStatus(String(e));
    }
  }

  function patch(next: Partial<Settings>) {
    setSettings((s) => (s ? { ...s, ...next } : s));
    setStatus("");
  }

  function patchLive(next: Partial<LiveSettings>) {
    setLive((l) => (l ? { ...l, ...next } : l));
    setStatus("");
  }

  async function toggleCall() {
    setBusy(true);
    setStatus("");
    try {
      await invoke(snapshot.running ? "live_stop" : "live_start");
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
      refreshSnapshot();
    }
  }

  async function triggerAction(action: "answer" | "questions" | "recap") {
    setStatus("");
    setStreaming("");
    try {
      await invoke("live_trigger_action", { action });
    } catch (e) {
      setStatus(String(e));
    } finally {
      setStreaming(null);
      refreshSnapshot();
    }
  }

  async function switchMode(mode: AssistantMode) {
    try {
      const active = await invoke<AssistantMode>("live_set_mode", { mode });
      setSnapshot((s) => ({ ...s, mode: active }));
    } catch (e) {
      setStatus(String(e));
    }
  }

  async function submitAsk(event: React.FormEvent) {
    event.preventDefault();
    const asked = question.trim();
    setStatus("");
    setStreaming(asked ? "" : null);
    setQuestion("");
    try {
      await invoke("live_ask", { question: asked });
    } catch (e) {
      setStatus(String(e));
    } finally {
      setStreaming(null);
      refreshSnapshot();
    }
  }

  async function chooseProvider(id: string) {
    setBusy(true);
    setStatus("");
    try {
      if (id === "local") {
        setStatus("Setting up 100% Local Offline AI (installing llama.cpp & models if needed)…");
        const msg = await invoke<string>("one_click_offline_setup");
        setStatus(msg);
        await loadAll(false);
      } else {
        setPendingConnect(id);
        const msg = await invoke<string>("connect_provider", { providerId: id });
        setStatus(msg);
      }
    } catch (e) {
      setPendingConnect(null);
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function setMeetingProvider(providerId: string) {
    setBusy(true);
    setStatus(
      providerId === "local"
        ? "Switching Live Meeting Copilot to 100% Local Offline (installing llama.cpp if needed)…"
        : "Updating Meeting Copilot AI…",
    );
    try {
      const msg = await invoke<string>("set_meeting_provider", { providerId });
      setStatus(msg);
      await loadAll(false);
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function pasteClipboardKey(id: string) {
    setBusy(true);
    setStatus("Checking key…");
    try {
      const msg = await invoke<string>("connect_from_clipboard", { providerId: id });
      setPendingConnect(null);
      setStatus(msg);
      await loadAll(false);
      setShowSettings(false);
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function saveTextSettings() {
    if (!settings) return;
    setBusy(true);
    try {
      const next = { ...settings, onboardingDone: true };
      await invoke("save_settings", { settings: next });
      setSettings(next);
      setStatus("Saved.");
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function saveMeetingNotes() {
    if (!live) return;
    setBusy(true);
    try {
      await invoke("save_live_settings", { settings: live });
      setStatus("Meeting context saved.");
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function testAudioQuick() {
    if (!live) return;
    setBusy(true);
    setStatus("Checking microphone & system audio…");
    try {
      const m = await invoke<{ mic: number | { Err: string }; system: number | { Err: string } }>(
        "audio_meter",
        { settings: live }
      );
      const okMic = typeof m.mic === "number" ? "Mic ✓" : `Mic: ${m.mic.Err}`;
      const okSys = typeof m.system === "number" ? "Call Audio ✓" : `Call Audio: ${m.system.Err}`;
      setStatus(`${okMic} · ${okSys}`);
      await loadAll(false);
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function copyAnswer(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setStatus("Copied to clipboard.");
    } catch {
      // Clipboard write may require focus; ignore silently.
    }
  }

  if (!settings || !live) {
    return (
      <div className="workspace">
        <p className="status">{status || "Loading…"}</p>
      </div>
    );
  }

  const activeProvider = catalog.find((entry) => entry.id === settings.provider);
  const cloudProvider = catalog.find((entry) => entry.id === settings.cloudProvider);
  const cloudConnected =
    Boolean(settings.apiKey) && Boolean(cloudProvider) && cloudProvider?.id !== "local";
  const meetingProviderId = live.provider || "local";
  const meetingProvider = catalog.find((entry) => entry.id === meetingProviderId);
  const meetingConnected =
    meetingProviderId === "local" || (Boolean(settings.apiKey) && Boolean(meetingProvider));
  const needsKey = activeProvider?.needsApiKey ?? true;
  const answerAge = answeredAt === null ? null : age(now - answeredAt);
  const currentCopilotText =
    streaming !== null
      ? streaming || "Thinking…"
      : precomputeStream !== null
      ? precomputeStream || "…"
      : snapshot.answer;
  const lastAsk = snapshot.asks[snapshot.asks.length - 1];

  return (
    <div className="workspace">
      <header className="ws-header">
        <div className="ws-brand">
          <span className="dot" data-on={snapshot.running} />
          <h1>TableSide AI</h1>
          <span className="ws-state">{snapshot.running ? "Listening live" : "Ready"}</span>
        </div>

        <div className="ws-actions">
          <button
            type="button"
            className={snapshot.running ? "danger" : ""}
            disabled={busy}
            onClick={toggleCall}
          >
            {snapshot.running ? "Stop Listening" : "Start Listening"}
          </button>

          <button
            type="button"
            className="ghost"
            onClick={() => invoke("show_overlay")}
            title="Open compact floating always-on-top window"
          >
            Float Overlay
          </button>

          <button
            type="button"
            className={meetingConnected ? "status-pill ok" : "status-pill warn"}
            onClick={() => {
              setSection("ai");
              setShowSettings(true);
            }}
            title="Choose AI for Live Meetings vs Text Fix"
          >
            {meetingConnected
              ? `Meeting: ${meetingProviderId === "local" ? "Offline" : meetingProvider?.label ?? "AI"} ✓`
              : "Connect AI"}
          </button>

          <button
            type="button"
            className="ghost"
            onClick={() => {
              setShowSettings((v) => !v);
            }}
          >
            {showSettings ? "Close Settings" : "Settings"}
          </button>
        </div>
      </header>

      {(status || dlProgress) && (
        <div className="ws-banner">
          {status && <span>{status}</span>}
          {status && meetingProviderId !== "local" && (
            <button
              type="button"
              className="ghost small"
              disabled={busy}
              onClick={() => setMeetingProvider("local")}
            >
              Use 100% Local for Meetings
            </button>
          )}
          {dlProgress && (
            <span className="ws-dl">Downloading model… {dlProgress.percent}%</span>
          )}
        </div>
      )}

      {showSettings ? (
        <section className="settings-panel">
          <div className="settings-nav">
            <button
              type="button"
              className={section === "ai" ? "tab on" : "tab"}
              onClick={() => setSection("ai")}
            >
              1-Click AI Connect
            </button>
            <button
              type="button"
              className={section === "context" ? "tab on" : "tab"}
              onClick={() => setSection("context")}
            >
              Meeting Context
            </button>
            <button
              type="button"
              className={section === "advanced" ? "tab on" : "tab"}
              onClick={() => setSection("advanced")}
            >
              Advanced &amp; Permissions
            </button>
            <span className="spacer" />
            <button type="button" className="ghost small" onClick={() => setShowSettings(false)}>
              Back to Workspace
            </button>
          </div>

          <div className="settings-scroll">
            {section === "ai" && (
              <>
                <p className="sub">
                  <strong>100% Offline</strong> handles Live Meetings and quick{" "}
                  <strong>Text Fix</strong> (<code>Cmd+Shift+G</code> /{" "}
                  <code>Ctrl+Shift+G</code>) with zero keys. Optionally connect a Cloud AI below in
                  your default browser for heavier rewrites via <strong>Ctrl+Shift+P</strong>.
                </p>
                <div className="provider-grid two-col">
                  {PROVIDER_CARDS.map((card) => {
                    const isSelected =
                      card.id === "local"
                        ? settings.provider === "local" && meetingProviderId === "local"
                        : settings.cloudProvider === card.id && Boolean(settings.apiKey);
                    const isConnecting = pendingConnect === card.id;
                    return (
                      <button
                        key={card.id}
                        type="button"
                        disabled={busy}
                        onClick={() => chooseProvider(card.id)}
                        className={isSelected ? "provider-card on" : "provider-card"}
                      >
                        <div className="provider-card-top">
                          <strong>{card.title}</strong>
                          {isSelected ? (
                            <span className="badge ok">
                              {card.id === "local" ? "Default Offline ✓" : "Ctrl+Shift+P ✓"}
                            </span>
                          ) : isConnecting ? (
                            <span className="badge">Waiting for login…</span>
                          ) : (
                            <span className="badge">Connect</span>
                          )}
                        </div>
                        <span className="hint">{card.subtitle}</span>
                      </button>
                    );
                  })}
                </div>
                <div className="actions">
                  <button
                    type="button"
                    className={meetingProviderId === "local" ? "" : "ghost"}
                    disabled={busy}
                    onClick={() => setMeetingProvider("local")}
                  >
                    Meeting Copilot: 100% Local Offline {meetingProviderId === "local" ? "✓" : ""}
                  </button>
                  <button
                    type="button"
                    className={meetingProviderId !== "local" ? "" : "ghost"}
                    disabled={busy || !cloudConnected}
                    onClick={() => setMeetingProvider(settings.cloudProvider)}
                  >
                    Meeting Copilot: Cloud ({cloudProvider?.label ?? "Connect first"}){" "}
                    {meetingProviderId !== "local" ? "✓" : ""}
                  </button>
                </div>
                {pendingConnect && (
                  <div className="actions">
                    <button
                      type="button"
                      className="ghost small"
                      disabled={busy}
                      onClick={() => pasteClipboardKey(pendingConnect)}
                    >
                      Already copied key? Connect from clipboard
                    </button>
                  </div>
                )}
              </>
            )}

            {section === "context" && (
              <>
                <div className="pane-bar">
                  <p className="sub">
                    Add your call goal, their expectations, résumé, specs, or agenda. Everything
                    stays locally on your computer.
                  </p>
                  <label
                    className="ghost small"
                    style={{
                      cursor: "pointer",
                      padding: "3px 9px",
                      border: "1px solid var(--line)",
                      borderRadius: "6px",
                      flexDirection: "row",
                      width: "auto",
                    }}
                  >
                    Upload .txt / .md
                    <input
                      type="file"
                      accept=".txt,.md,.markdown,.csv,.json,.log"
                      style={{ display: "none" }}
                      onChange={async (e) => {
                        const file = e.target.files?.[0];
                        e.target.value = "";
                        if (!file || !live) return;
                        try {
                          const content = (await file.text()).trim().slice(0, 20000);
                          if (!content) return;
                          const sectionBlock = `--- ${file.name} ---\n${content}`;
                          patchLive({
                            meetingContext: live.meetingContext.trim()
                              ? `${live.meetingContext.trim()}\n\n${sectionBlock}`
                              : sectionBlock,
                          });
                          setStatus(`Added ${file.name} (${content.length} chars) — click Save Meeting Context.`);
                        } catch (err) {
                          setStatus(String(err));
                        }
                      }}
                    />
                  </label>
                </div>
                <textarea
                  rows={8}
                  value={live.meetingContext}
                  placeholder="Call goal, who they are & their expectations, product pricing, key talking points, or pasted docs…"
                  onChange={(e) => patchLive({ meetingContext: e.target.value })}
                />
                <div className="actions">
                  <button type="button" onClick={saveMeetingNotes} disabled={busy}>
                    Save Meeting Context
                  </button>
                </div>
              </>
            )}

            {section === "advanced" && (
              <div className="advanced-body">
                <div className="chip-row">
                  <button
                    type="button"
                    className={advanced === "text" ? "small" : "ghost small"}
                    onClick={() => setAdvanced("text")}
                  >
                    Text Fix ({settings.hotkey})
                  </button>
                  <button
                    type="button"
                    className={advanced === "live" ? "small" : "ghost small"}
                    onClick={() => setAdvanced("live")}
                  >
                    Audio &amp; Timing
                  </button>
                  <button
                    type="button"
                    className={advanced === "models" ? "small" : "ghost small"}
                    onClick={() => setAdvanced("models")}
                  >
                    Local Models
                  </button>
                  <button
                    type="button"
                    className={advanced === "diagnostics" ? "small" : "ghost small"}
                    onClick={() => setAdvanced("diagnostics")}
                  >
                    Permissions &amp; Logs
                  </button>
                </div>

                {advanced === "text" && (
                  <>
                    <label>
                      Quick Fix provider (Cmd/Ctrl+Shift+G)
                      <select
                        value={settings.provider}
                        onChange={(e) => patch({ provider: e.target.value, model: "" })}
                      >
                        {catalog.map((entry) => (
                          <option key={entry.id} value={entry.id}>
                            {entry.label}
                          </option>
                        ))}
                      </select>
                    </label>
                    {!needsKey && (
                      <label>
                        Local server endpoint
                        <input
                          value={settings.localEndpoint}
                          placeholder="http://127.0.0.1:8080/v1/chat/completions"
                          spellCheck={false}
                          onChange={(e) => patch({ localEndpoint: e.target.value })}
                        />
                      </label>
                    )}
                    <label>
                      Quick Fix model override
                      <input
                        value={settings.model}
                        placeholder={activeProvider?.defaultModel ?? ""}
                        spellCheck={false}
                        onChange={(e) => patch({ model: e.target.value })}
                      />
                    </label>
                    <label>
                      Quick Fix hotkey
                      <input
                        value={settings.hotkey}
                        spellCheck={false}
                        onChange={(e) => patch({ hotkey: e.target.value })}
                      />
                    </label>
                    <label>
                      Quick Fix instruction (proofread)
                      <textarea
                        rows={3}
                        value={settings.prompt}
                        onChange={(e) => patch({ prompt: e.target.value })}
                      />
                    </label>
                    <label>
                      Cloud Polish provider (Ctrl+Shift+P)
                      <select
                        value={settings.cloudProvider}
                        onChange={(e) => patch({ cloudProvider: e.target.value, apiKey: "" })}
                      >
                        {catalog
                          .filter((entry) => entry.needsApiKey)
                          .map((entry) => (
                            <option key={entry.id} value={entry.id}>
                              {entry.label}
                            </option>
                          ))}
                      </select>
                    </label>
                    <label>
                      Cloud API key
                      <input
                        type="password"
                        value={settings.apiKey}
                        placeholder="optional — only needed for Ctrl+Shift+P Cloud Polish"
                        spellCheck={false}
                        onChange={(e) => patch({ apiKey: e.target.value })}
                      />
                    </label>
                    <label>
                      Cloud Polish hotkey
                      <input
                        value={settings.polishHotkey}
                        spellCheck={false}
                        onChange={(e) => patch({ polishHotkey: e.target.value })}
                      />
                    </label>
                    <label>
                      Cloud Polish instruction (rewrite &amp; clarity)
                      <textarea
                        rows={3}
                        value={settings.polishPrompt}
                        onChange={(e) => patch({ polishPrompt: e.target.value })}
                      />
                    </label>
                    <label className="row">
                      <input
                        type="checkbox"
                        checked={settings.autostart}
                        onChange={(e) => patch({ autostart: e.target.checked })}
                      />
                      Start at login
                    </label>
                    <div className="actions">
                      <button type="button" onClick={saveTextSettings} disabled={busy}>
                        Save
                      </button>
                      {settings.apiKey && (
                        <button
                          type="button"
                          className="ghost"
                          disabled={busy}
                          onClick={async () => {
                            if (!settings) return;
                            const next = { ...settings, apiKey: "" };
                            setSettings(next);
                            await invoke("save_settings", { settings: next });
                            setStatus("Stored API key cleared.");
                          }}
                        >
                          Clear Key
                        </button>
                      )}
                    </div>
                  </>
                )}

                {advanced === "live" && (
                  <LiveCallSettings catalog={catalog} onOpenModels={() => setAdvanced("models")} />
                )}

                {advanced === "models" && <ModelManager />}

                {advanced === "diagnostics" && (
                  <Onboarding
                    onChooseLocal={() => {
                      loadAll(false);
                      setAdvanced("models");
                    }}
                    onChooseCloud={() => {
                      loadAll(false);
                      setSection("ai");
                    }}
                  />
                )}
              </div>
            )}
          </div>
        </section>
      ) : (
        <main className="split-main">
          <section className="split-left">
            <div className="pane-bar">
              <div>
                <strong>Conversation</strong>
                <span className="hint inline-hint">
                  Auto-separates voices · click a name to rename
                </span>
              </div>
              <div className="chip-row">
                <label
                  className="ghost small"
                  style={{
                    cursor: "pointer",
                    padding: "3px 9px",
                    border: "1px solid var(--line)",
                    borderRadius: "6px",
                    flexDirection: "row",
                    width: "auto",
                  }}
                >
                  Import .md
                  <input
                    type="file"
                    accept=".md,.markdown,.txt,.log"
                    style={{ display: "none" }}
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      e.target.value = "";
                      if (!file) return;
                      try {
                        const markdown = await file.text();
                        const count = await invoke<number>("live_import", { markdown });
                        await refreshSnapshot();
                        setStatus(`Imported ${count} lines from ${file.name}.`);
                      } catch (err) {
                        setStatus(String(err));
                      }
                    }}
                  />
                </label>
                <button
                  type="button"
                  className="ghost small"
                  onClick={() =>
                    invoke("live_export").catch((e) => setStatus(String(e)))
                  }
                >
                  Export .md
                </button>
                <button
                  type="button"
                  className="ghost small"
                  onClick={() => {
                    invoke("live_clear");
                    refreshSnapshot();
                  }}
                >
                  Clear
                </button>
              </div>
            </div>

            <div className="transcript-wrap big-transcript">
              <div className="transcript big-feed" ref={scroller} onScroll={onTranscriptScroll}>
                {snapshot.lines.length === 0 &&
                  !snapshot.interimYou &&
                  !snapshot.interimThem && (
                    <div className="empty-state">
                      <strong>No conversation yet</strong>
                      <p className="hint">
                        Click <strong>Start Listening</strong> above (or press{" "}
                        <code>Cmd/Ctrl+Shift+L</code>) when your call starts. Both your voice (
                        <code>You</code>) and everyone else on the call (<code>Them</code>) will
                        appear here cleanly with timestamps.
                        {!whisperReady &&
                          " First run automatically downloads the 60 MB offline Whisper speech model."}
                      </p>
                    </div>
                  )}

                {snapshot.lines.map((line, index) => {
                  const slot = speakerSlot(line.speaker, snapshot.lines);
                  const rowKey = `${line.tMs}-${index}`;
                  const side = line.lane === "Them" ? "them" : "you";
                  return (
                    <div key={rowKey} className={`turn ${side} sp-${slot}`}>
                      <div className="turn-meta">
                        {renamingKey === rowKey ? (
                          <input
                            className="rename-input"
                            autoFocus
                            value={renameDraft}
                            onChange={(e) => setRenameDraft(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                e.preventDefault();
                                saveSpeakerRename(line.speaker);
                              } else if (e.key === "Escape") {
                                setRenamingKey(null);
                              }
                            }}
                            onBlur={() => saveSpeakerRename(line.speaker)}
                          />
                        ) : (
                          <button
                            type="button"
                            className={`speaker-tag sp-${slot}`}
                            title="Click to rename this speaker"
                            onClick={() => {
                              setRenamingKey(rowKey);
                              setRenameDraft(line.speaker);
                            }}
                          >
                            {line.speaker}
                          </button>
                        )}
                        <span className="turn-time">{stamp(line.tMs)}</span>
                      </div>
                      <p className="turn-text">{line.text}</p>
                    </div>
                  );
                })}

                {snapshot.interimThem && (
                  <div
                    className={`turn them interim sp-${speakerSlot(interimThemSpeaker, snapshot.lines)}`}
                  >
                    <div className="turn-meta">
                      <span
                        className={`speaker-tag sp-${speakerSlot(interimThemSpeaker, snapshot.lines)}`}
                      >
                        {interimThemSpeaker}
                      </span>
                      <span className="turn-time">speaking…</span>
                    </div>
                    <p className="turn-text">{snapshot.interimThem}</p>
                  </div>
                )}

                {snapshot.interimYou && (
                  <div
                    className={`turn you interim sp-${speakerSlot(interimYouSpeaker, snapshot.lines)}`}
                  >
                    <div className="turn-meta">
                      <span
                        className={`speaker-tag sp-${speakerSlot(interimYouSpeaker, snapshot.lines)}`}
                      >
                        {interimYouSpeaker}
                      </span>
                      <span className="turn-time">speaking…</span>
                    </div>
                    <p className="turn-text">{snapshot.interimYou}</p>
                  </div>
                )}
              </div>

              {!pinnedToBottom && (
                <button type="button" className="jump-latest" onClick={jumpToLatest}>
                  ↓ Jump to latest
                </button>
              )}
            </div>
          </section>

          <section className="split-right">
            <div className="pane-bar">
              <strong>Live Copilot</strong>
              <div className="chip-row">
                <button
                  type="button"
                  className={snapshot.mode === "off" ? "mode-pill on" : "mode-pill"}
                  onClick={() => switchMode("off")}
                  title="Only generate suggestions when you click a button"
                >
                  Auto: Off
                </button>
                <button
                  type="button"
                  className={snapshot.mode === "answer" ? "mode-pill on" : "mode-pill"}
                  onClick={() => switchMode("answer")}
                >
                  Auto: Answers
                </button>
                <button
                  type="button"
                  className={snapshot.mode === "questions" ? "mode-pill on" : "mode-pill"}
                  onClick={() => switchMode("questions")}
                >
                  Auto: Questions
                </button>
                <button
                  type="button"
                  className={snapshot.mode === "both" ? "mode-pill on" : "mode-pill"}
                  onClick={() => switchMode("both")}
                >
                  Both
                </button>
              </div>
            </div>

            <div className="copilot-buttons">
              <button
                type="button"
                className="action-btn"
                onClick={() => triggerAction("answer")}
              >
                Suggest Answer
              </button>
              <button
                type="button"
                className="action-btn"
                onClick={() => triggerAction("questions")}
              >
                Questions to Ask Them
              </button>
              <button
                type="button"
                className="ghost action-btn"
                onClick={() => triggerAction("recap")}
              >
                Recap &amp; Actions
              </button>
            </div>

            <div className="copilot-card">
              <div className="pane-head">
                <span>{lastAsk ? lastAsk.question : "Ready suggestion"}</span>
                <div className="chip-row">
                  {answerAge && <span className="age">{answerAge}</span>}
                  {currentCopilotText && (
                    <button
                      type="button"
                      className="ghost small"
                      onClick={() => copyAnswer(currentCopilotText)}
                    >
                      Copy
                    </button>
                  )}
                </div>
              </div>
              {currentCopilotText ? (
                <p className="answer-text">{currentCopilotText}</p>
              ) : (
                <p className="hint">
                  While a conversation is running, click <strong>Suggest Answer</strong>,{" "}
                  <strong>Questions to Ask Them</strong>, or <strong>Recap</strong> above—or type
                  any question below.
                </p>
              )}
            </div>

            {snapshot.asks.length > 1 && (
              <div className="qa-history">
                {snapshot.asks
                  .slice(0, -1)
                  .slice(-5)
                  .reverse()
                  .map((pair, idx) => (
                    <div key={`${pair.tMs}-${idx}`} className="qa-item">
                      <div className="qa-q">{pair.question}</div>
                      <div className="qa-a">{pair.answer}</div>
                    </div>
                  ))}
              </div>
            )}

            <form className="ws-ask" onSubmit={submitAsk}>
              <input
                ref={askBox}
                value={question}
                placeholder="Ask anything about what they just said…"
                spellCheck={false}
                onChange={(e) => setQuestion(e.target.value)}
              />
              <button type="submit">Ask</button>
            </form>
          </section>
        </main>
      )}

      <footer className="ws-footer">
        <span className="hint">
          Local Fix ({settings.provider === "local" ? "Offline" : activeProvider?.label ?? "Local"}
          ):{" "}
          <code>
            {settings.hotkey === "CmdOrCtrl+Shift+G"
              ? "Cmd+Shift+G / Ctrl+Shift+G"
              : settings.hotkey}
          </code>{" "}
          · Cloud Polish ({cloudConnected ? cloudProvider?.label : "optional"}):{" "}
          <code>
            {settings.polishHotkey === "Control+Shift+P" ? "Ctrl+Shift+P" : settings.polishHotkey}
          </code>
        </span>
        <div className="pill-row">
          <button type="button" className="status-pill" onClick={testAudioQuick}>
            {diag && diag.micDeviceCount > 0 && diag.systemDeviceCount > 0
              ? "Audio ✓"
              : "Check Audio"}
          </button>
          {diag?.accessibilityGranted !== null && (
            <button
              type="button"
              className={diag?.accessibilityGranted ? "status-pill ok" : "status-pill warn"}
              onClick={() => invoke("open_system_settings", { pane: "accessibility" })}
            >
              {diag?.accessibilityGranted ? "Hotkey ✓" : "Enable Hotkey"}
            </button>
          )}
        </div>
      </footer>
    </div>
  );
}
