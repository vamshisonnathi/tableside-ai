import { useEffect, useRef, useState } from "react";
import {
  completeChat,
  detectWebGpu,
  LOCAL_WASM_MODELS,
  LOCAL_WEB_MODELS,
  preloadLocalModel,
  PROVIDERS,
  type ProviderId,
} from "./ai";
import {
  ACTION_ANSWER_SYSTEM,
  ACTION_QUESTIONS_SYSTEM,
  ASK_SYSTEM,
  buildSystemPrompt,
  cleanReply,
  composeMeetingContext,
  DEFAULT_FIX_PROMPT,
  DEFAULT_POLISH_PROMPT,
  exportMarkdown,
  formatTranscript,
  parseImportedTranscript,
  PRECOMPUTE_ANSWER_SYSTEM,
  PRECOMPUTE_BOTH_SYSTEM,
  PRECOMPUTE_QUESTIONS_SYSTEM,
  RECAP_SYSTEM,
  retrieveContext,
  type QaPair,
  type TranscriptLine,
} from "./prompts";
import { BrowserSpeechSession, type WhisperModelId } from "./stt";

type WorkspaceTab = "live" | "prep" | "fix" | "settings";
type AutoMode = "off" | "answer" | "questions" | "both";

interface WebSettings {
  meetingProvider: ProviderId;
  fixProvider: ProviderId;
  cloudProvider: Exclude<ProviderId, "local" | "local_server">;
  localModel: string;
  cpuModel: string;
  localEndpoint: string;
  localServerModel: string;
  whisperModel: WhisperModelId;
  apiKey: string;
  callGoal: string;
  theirExpectations: string;
  referenceDocs: string;
  meetingContext: string;
  fixPrompt: string;
  polishPrompt: string;
}

const STORAGE_KEY = "tableside-ai-web-settings-v1";
const RELEASE_URL = "https://github.com/vamshisonnathi/tableside-ai/releases";
const REPO_URL = "https://github.com/vamshisonnathi/tableside-ai";

const DEFAULT_SETTINGS: WebSettings = {
  meetingProvider: "local",
  fixProvider: "local",
  cloudProvider: "gemini",
  localModel: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC",
  cpuModel: "onnx-community/SmolLM2-360M-Instruct-ONNX",
  localEndpoint: "http://127.0.0.1:8080/v1/chat/completions",
  localServerModel: "qwen2.5:3b",
  whisperModel: "onnx-community/whisper-base.en",
  apiKey: "",
  callGoal: "",
  theirExpectations: "",
  referenceDocs: "",
  meetingContext: "",
  fixPrompt: DEFAULT_FIX_PROMPT,
  polishPrompt: DEFAULT_POLISH_PROMPT,
};

function loadSettings(): WebSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_SETTINGS;
    const parsed = { ...DEFAULT_SETTINGS, ...JSON.parse(raw) } as WebSettings;
    if (!parsed.referenceDocs && parsed.meetingContext) {
      parsed.referenceDocs = parsed.meetingContext;
    }
    return parsed;
  } catch {
    return DEFAULT_SETTINGS;
  }
}

function stamp(tMs: number): string {
  const secs = Math.floor(tMs / 1000);
  const m = String(Math.floor(secs / 60)).padStart(2, "0");
  const s = String(secs % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function speakerSlot(speaker: string, lines: TranscriptLine[]): number {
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
  const [settings, setSettings] = useState<WebSettings>(loadSettings);
  const [tab, setTab] = useState<WorkspaceTab>("live");
  const [webGpuOk, setWebGpuOk] = useState<boolean | null>(null);

  const [running, setRunning] = useState(false);
  const [mode, setMode] = useState<AutoMode>("off");
  const [lines, setLines] = useState<TranscriptLine[]>([]);
  const [interimYou, setInterimYou] = useState("");
  const [interimThem, setInterimThem] = useState("");
  const [interimYouSpeaker, setInterimYouSpeaker] = useState("You");
  const [interimThemSpeaker, setInterimThemSpeaker] = useState("Them");
  const [renamingKey, setRenamingKey] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [answer, setAnswer] = useState<string | null>(null);
  const [asks, setAsks] = useState<QaPair[]>([]);
  const [question, setQuestion] = useState("");
  const [pinnedToBottom, setPinnedToBottom] = useState(true);

  const [inputText, setInputText] = useState("");
  const [outputText, setOutputText] = useState("");

  const [status, setStatus] = useState("");
  const [dlPercent, setDlPercent] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);

  const sessionRef = useRef<BrowserSpeechSession | null>(null);
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const settingsRef = useRef(settings);
  const linesRef = useRef(lines);
  const modeRef = useRef(mode);
  const speakerRenamesRef = useRef<Record<string, string>>({});

  settingsRef.current = settings;
  linesRef.current = lines;
  modeRef.current = mode;

  useEffect(() => {
    detectWebGpu().then(setWebGpuOk);
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
    } catch {
      // Ignore storage quota errors in private browsing.
    }
  }, [settings]);

  useEffect(() => {
    const node = scrollerRef.current;
    if (node && pinnedToBottom) {
      node.scrollTop = node.scrollHeight;
    }
  }, [lines.length, interimYou, interimThem, pinnedToBottom]);

  useEffect(() => {
    return () => {
      sessionRef.current?.stop();
    };
  }, []);

  function patchSettings(next: Partial<WebSettings>) {
    setSettings((prev) => ({ ...prev, ...next }));
  }

  const webGpuRef = useRef<boolean | null>(webGpuOk);
  webGpuRef.current = webGpuOk;

  function resolveProviderConfig(providerId: ProviderId) {
    return {
      provider: providerId,
      model:
        providerId === "local"
          ? settingsRef.current.localModel
          : providerId === "local_server"
            ? settingsRef.current.localServerModel
            : undefined,
      cpuModel: settingsRef.current.cpuModel,
      localEndpoint: settingsRef.current.localEndpoint,
      apiKey: settingsRef.current.apiKey,
    };
  }

  async function runAutoCopilot(currentLines: TranscriptLine[], activeMode: AutoMode) {
    if (activeMode === "off" || currentLines.length === 0) return;
    const basePrompt =
      activeMode === "questions"
        ? PRECOMPUTE_QUESTIONS_SYSTEM
        : activeMode === "both"
          ? PRECOMPUTE_BOTH_SYSTEM
          : PRECOMPUTE_ANSWER_SYSTEM;

    const mergedContext = composeMeetingContext(
      settingsRef.current,
      settingsRef.current.meetingContext,
    );
    const recentFocus = currentLines
      .slice(-3)
      .map((l) => l.text)
      .join(" ");
    const isCpu = settingsRef.current.meetingProvider === "local" && webGpuRef.current === false;
    const pinnedContext = retrieveContext(mergedContext, recentFocus, isCpu ? 350 : 1500);
    const system = buildSystemPrompt(basePrompt, pinnedContext);
    const transcriptText = formatTranscript(currentLines, isCpu ? 8 : 30, isCpu ? 700 : 6000);
    const cfg = resolveProviderConfig(settingsRef.current.meetingProvider);

    try {
      const reply = await completeChat({
        ...cfg,
        system,
        user: `Transcript:\n${transcriptText}`,
        maxTokens: isCpu ? 75 : 256,
        onLoadStatus: (text, pct) => {
          setStatus(text);
          if (typeof pct === "number") setDlPercent(pct < 100 ? pct : null);
        },
        onToken: (_d, full) => {
          if (!full.includes("NOTHING_PENDING")) setAnswer(full);
        },
      });
      setDlPercent(null);
      if (reply && reply.trim() !== "NOTHING_PENDING" && !reply.includes("NOTHING_PENDING")) {
        setAnswer(reply);
      }
    } catch (err) {
      setDlPercent(null);
      setStatus(err instanceof Error ? err.message : String(err));
    }
  }

  function displaySpeaker(raw: string): string {
    return speakerRenamesRef.current[raw] ?? raw;
  }

  function saveSpeakerRename(currentName: string) {
    const next = renameDraft.trim();
    setRenamingKey(null);
    if (!next || next === currentName) return;

    const map = speakerRenamesRef.current;
    for (const key of Object.keys(map)) {
      if (map[key] === currentName) {
        map[key] = next;
      }
    }
    map[currentName] = next;

    setLines((prev) =>
      prev.map((line) => (line.speaker === currentName ? { ...line, speaker: next } : line)),
    );
    if (interimYouSpeaker === currentName) setInterimYouSpeaker(next);
    if (interimThemSpeaker === currentName) setInterimThemSpeaker(next);
  }

  async function warmLocalAi() {
    setBusy(true);
    try {
      const backend = await preloadLocalModel(settings.localModel, settings.cpuModel, (msg, pct) => {
        setStatus(msg);
        if (typeof pct === "number") setDlPercent(pct < 100 ? pct : null);
      });
      setDlPercent(null);
      setStatus(
        backend === "webgpu"
          ? `Offline ${settings.localModel} loaded and ready in WebGPU.`
          : "Offline CPU WASM model loaded and ready (WebGPU not needed).",
      );
    } catch (err) {
      setDlPercent(null);
      setStatus(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function importPrepDocument(file: File | undefined) {
    if (!file) return;
    try {
      const text = (await file.text()).trim();
      if (!text) {
        setStatus(`${file.name} was empty.`);
        return;
      }
      const clipped = text.slice(0, 20_000);
      const section = `--- ${file.name} ---\n${clipped}`;
      patchSettings({
        referenceDocs: settings.referenceDocs.trim()
          ? `${settings.referenceDocs.trim()}\n\n${section}`
          : section,
      });
      setStatus(`Added ${file.name} (${clipped.length} chars) to Call Prep.`);
    } catch (err) {
      setStatus(`Couldn't read ${file.name}: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  async function startCapture(includeCallTab: boolean) {
    if (running) return;
    setStatus("Starting local browser speech recognition…");
    const speech = new BrowserSpeechSession(settings.whisperModel, {
      onStatus: (msg) => setStatus(msg),
      onProgress: (pct) => setDlPercent(pct),
      onInterim: (lane, rawSpeaker, txt) => {
        const shown = displaySpeaker(rawSpeaker);
        if (lane === "You") {
          setInterimYouSpeaker(shown);
          setInterimYou(txt);
        } else {
          setInterimThemSpeaker(shown);
          setInterimThem(txt);
        }
      },
      onTranscript: (lane, rawSpeaker, text, tMs) => {
        const entry: TranscriptLine = { tMs, speaker: displaySpeaker(rawSpeaker), lane, text };
        setLines((prev) => {
          const updated = [...prev, entry];
          if (lane === "Them" && modeRef.current !== "off") {
            void runAutoCopilot(updated, modeRef.current);
          }
          return updated;
        });
      },
      onError: (msg) => setStatus(msg),
    });

    sessionRef.current = speech;
    try {
      const res = await speech.start(includeCallTab);
      setRunning(true);
      setStatus(
        res.tabOk
          ? "Listening live: Mic (You) + Shared Call Tab (Them)"
          : "Listening live: Mic only (click '+ Tab Audio' anytime on Meet/Teams/Zoom)",
      );
    } catch (err) {
      speech.stop();
      sessionRef.current = null;
      setRunning(false);
      setStatus(err instanceof Error ? err.message : String(err));
    }
  }

  function stopCapture() {
    sessionRef.current?.stop();
    sessionRef.current = null;
    setRunning(false);
    setInterimYou("");
    setInterimThem("");
    setStatus("Stopped listening.");
  }

  async function triggerCopilot(action: "answer" | "questions" | "recap") {
    if (lines.length === 0) {
      setStatus("Start listening (or wait for speech) before generating suggestions.");
      return;
    }
    setBusy(true);
    setAnswer("Thinking…");
    const base =
      action === "questions"
        ? ACTION_QUESTIONS_SYSTEM
        : action === "recap"
          ? RECAP_SYSTEM
          : ACTION_ANSWER_SYSTEM;
    const mergedContext = composeMeetingContext(settings, settings.meetingContext);
    const recentFocus = lines
      .slice(-4)
      .map((l) => l.text)
      .join(" ");
    const isCpu = settings.meetingProvider === "local" && webGpuOk === false;
    const focusedContext =
      action === "recap"
        ? retrieveContext(mergedContext, recentFocus, isCpu ? 400 : 1800)
        : retrieveContext(mergedContext, recentFocus, isCpu ? 350 : 1500);
    const system = buildSystemPrompt(base, focusedContext);
    const transcriptText = formatTranscript(
      lines,
      isCpu ? 8 : action === "recap" ? 60 : 30,
      isCpu ? 700 : 6000,
    );
    const label =
      action === "questions"
        ? "Questions to ask them"
        : action === "recap"
          ? "Recap & Actions"
          : "Suggested Answer";

    try {
      const reply = await completeChat({
        ...resolveProviderConfig(settings.meetingProvider),
        system,
        user: `Transcript:\n${transcriptText}`,
        maxTokens: isCpu ? 75 : 512,
        onLoadStatus: (text, pct) => {
          setStatus(text);
          if (typeof pct === "number") setDlPercent(pct < 100 ? pct : null);
        },
        onToken: (_d, full) => setAnswer(full),
      });
      setDlPercent(null);
      setStatus("");
      setAnswer(reply);
      setAsks((prev) => [...prev, { tMs: Date.now(), question: label, answer: reply }]);
    } catch (err) {
      setDlPercent(null);
      setAnswer(null);
      setStatus(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function submitAsk(e: React.FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!q) return;
    setQuestion("");
    setBusy(true);
    setAnswer("Thinking…");

    const isCpu = settings.meetingProvider === "local" && webGpuOk === false;
    const mergedContext = composeMeetingContext(settings, settings.meetingContext);
    const contextSnippet = retrieveContext(mergedContext, q, isCpu ? 350 : 1200);
    const system = buildSystemPrompt(ASK_SYSTEM, contextSnippet);
    const transcriptText = formatTranscript(lines, isCpu ? 8 : 30, isCpu ? 700 : 6000);

    try {
      const reply = await completeChat({
        ...resolveProviderConfig(settings.meetingProvider),
        system,
        user: `Transcript:\n${transcriptText}\n\nQuestion: ${q}`,
        maxTokens: isCpu ? 75 : 512,
        onLoadStatus: (text, pct) => {
          setStatus(text);
          if (typeof pct === "number") setDlPercent(pct < 100 ? pct : null);
        },
        onToken: (_d, full) => setAnswer(full),
      });
      setDlPercent(null);
      setStatus("");
      setAnswer(reply);
      setAsks((prev) => [...prev, { tMs: Date.now(), question: q, answer: reply }]);
    } catch (err) {
      setDlPercent(null);
      setAnswer(null);
      setStatus(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function runTextFix(useCloudPolish: boolean) {
    const text = inputText.trim();
    if (!text) {
      setStatus("Paste or type some text to fix first.");
      return;
    }
    setBusy(true);
    setOutputText("Processing…");
    const providerId = useCloudPolish ? settings.cloudProvider : settings.fixProvider;
    const system = useCloudPolish ? settings.polishPrompt : settings.fixPrompt;

    try {
      const raw = await completeChat({
        ...resolveProviderConfig(providerId),
        system,
        user: text,
        onLoadStatus: (msg, pct) => {
          setStatus(msg);
          if (typeof pct === "number") setDlPercent(pct < 100 ? pct : null);
        },
        onToken: (_d, full) => setOutputText(full),
      });
      setDlPercent(null);
      const cleaned = cleanReply(raw);
      setOutputText(cleaned);
      setStatus(useCloudPolish ? "Cloud Polish ready." : "Local fix ready.");
    } catch (err) {
      setDlPercent(null);
      setOutputText("");
      setStatus(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function downloadMarkdown() {
    const md = exportMarkdown(lines, asks);
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `tableside-ai-notes-${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function importTranscriptFile(file: File | undefined) {
    if (!file) return;
    try {
      const raw = await file.text();
      const imported = parseImportedTranscript(raw);
      if (imported.length === 0) {
        setStatus(`Couldn't find transcript turns inside ${file.name}.`);
        return;
      }
      speakerRenamesRef.current = {};
      setLines(imported);
      setAsks([]);
      setAnswer(null);
      setStatus(`Imported ${imported.length} lines from ${file.name}. Click Suggest Answer, Questions, or Ask below.`);
    } catch (err) {
      setStatus(`Couldn't import ${file.name}: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  async function copyText(val: string) {
    try {
      await navigator.clipboard.writeText(val);
      setStatus("Copied to clipboard.");
    } catch {
      setStatus("Clipboard copy blocked by browser — select text and copy manually.");
    }
  }

  const activeMeetingMeta = PROVIDERS.find((p) => p.id === settings.meetingProvider);
  const cloudMeta = PROVIDERS.find((p) => p.id === settings.cloudProvider);
  const cloudConnected = Boolean(settings.apiKey.trim());
  const hasCallPrep = Boolean(
    settings.callGoal.trim() || settings.theirExpectations.trim() || settings.referenceDocs.trim(),
  );
  const localBackendLabel =
    settings.meetingProvider === "local_server"
      ? "Local Server ✓"
      : webGpuOk === null
        ? "Offline Local"
        : webGpuOk
          ? "Offline WebGPU ✓"
          : "Offline CPU (WASM) ✓";

  return (
    <div className="workspace">
      <header className="ws-header">
        <div className="ws-brand">
          <span className="dot" data-on={running} />
          <h1>TableSide AI</h1>
          <span className="badge ok">Browser Edition</span>
        </div>

        <div className="ws-actions">
          <button
            type="button"
            className={tab === "live" ? "tab on" : "tab"}
            onClick={() => setTab("live")}
          >
            Live Copilot
          </button>
          <button
            type="button"
            className={tab === "prep" ? "tab on" : "tab"}
            onClick={() => setTab("prep")}
          >
            Call Prep{hasCallPrep ? " ✓" : ""}
          </button>
          <button
            type="button"
            className={tab === "fix" ? "tab on" : "tab"}
            onClick={() => setTab("fix")}
          >
            Text Fix
          </button>
          <button
            type="button"
            className={tab === "settings" ? "tab on" : "tab"}
            onClick={() => setTab("settings")}
          >
            Settings
          </button>

          {running ? (
            <button type="button" className="danger" onClick={stopCapture}>
              Stop Listening
            </button>
          ) : (
            <>
              <button type="button" disabled={busy} onClick={() => void startCapture(false)}>
                Start Mic
              </button>
              <button
                type="button"
                className="ghost"
                disabled={busy}
                onClick={() => void startCapture(true)}
                title="Capture your mic + Google Meet / Teams / Zoom browser tab audio"
              >
                + Call Tab Audio
              </button>
            </>
          )}

          <button
            type="button"
            className={
              settings.meetingProvider === "local" ||
              settings.meetingProvider === "local_server" ||
              cloudConnected
                ? "status-pill ok"
                : "status-pill"
            }
            onClick={() => setTab("settings")}
          >
            {settings.meetingProvider === "local" || settings.meetingProvider === "local_server"
              ? localBackendLabel
              : `${activeMeetingMeta?.label ?? "Cloud"} ✓`}
          </button>
        </div>
      </header>

      {(status || dlPercent !== null) && (
        <div className="ws-banner">
          <span>{status}</span>
          {dlPercent !== null && <span>Model cache: {dlPercent}%</span>}
        </div>
      )}

      {tab === "live" && (
        <main className="split-main">
          <section className="split-left">
            <div className="pane-bar">
              <div>
                <strong>Conversation</strong>{" "}
                <span className="hint">Auto-separates voices · click any name to rename</span>
              </div>
              <div className="chip-row">
                <label className="ghost small" style={{ cursor: "pointer", padding: "3px 9px", border: "1px solid var(--line)", borderRadius: "6px" }}>
                  Import .md
                  <input
                    type="file"
                    accept=".md,.markdown,.txt,.log"
                    style={{ display: "none" }}
                    onChange={(e) => {
                      void importTranscriptFile(e.target.files?.[0]);
                      e.target.value = "";
                    }}
                  />
                </label>
                <button type="button" className="ghost small" onClick={downloadMarkdown}>
                  Export .md
                </button>
                <button
                  type="button"
                  className="ghost small"
                  onClick={() => {
                    speakerRenamesRef.current = {};
                    setLines([]);
                    setAsks([]);
                    setAnswer(null);
                  }}
                >
                  Clear
                </button>
              </div>
            </div>

            <div className="transcript-wrap">
              <div
                className="big-feed"
                ref={scrollerRef}
                onScroll={() => {
                  const node = scrollerRef.current;
                  if (!node) return;
                  setPinnedToBottom(node.scrollHeight - node.scrollTop - node.clientHeight < 48);
                }}
              >
                {lines.length === 0 && !interimYou && !interimThem && (
                  <div className="empty-state">
                    <strong>Zero-install browser live copilot</strong>
                    <p className="hint">
                      Click <strong>Start Mic</strong> (or <strong>+ Call Tab Audio</strong> for
                      Meet/Teams/Zoom tabs). First run downloads Whisper ONNX (~60 MB) directly from
                      Hugging Face and caches it locally in your browser.
                    </p>
                  </div>
                )}

                {lines.map((line, i) => {
                  const slot = speakerSlot(line.speaker, lines);
                  const rowKey = `${line.tMs}-${i}`;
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

                {interimThem && (
                  <div className={`turn them interim sp-${speakerSlot(interimThemSpeaker, lines)}`}>
                    <div className="turn-meta">
                      <span className={`speaker-tag sp-${speakerSlot(interimThemSpeaker, lines)}`}>
                        {interimThemSpeaker}
                      </span>
                      <span className="turn-time">speaking…</span>
                    </div>
                    <p className="turn-text">{interimThem}</p>
                  </div>
                )}

                {interimYou && (
                  <div className={`turn you interim sp-${speakerSlot(interimYouSpeaker, lines)}`}>
                    <div className="turn-meta">
                      <span className={`speaker-tag sp-${speakerSlot(interimYouSpeaker, lines)}`}>
                        {interimYouSpeaker}
                      </span>
                      <span className="turn-time">speaking…</span>
                    </div>
                    <p className="turn-text">{interimYou}</p>
                  </div>
                )}
              </div>

              {!pinnedToBottom && (
                <button
                  type="button"
                  className="jump-latest"
                  onClick={() => {
                    if (scrollerRef.current) {
                      scrollerRef.current.scrollTop = scrollerRef.current.scrollHeight;
                    }
                    setPinnedToBottom(true);
                  }}
                >
                  ↓ Jump to latest
                </button>
              )}
            </div>
          </section>

          <section className="split-right">
            <div className="pane-bar">
              <strong>Live Copilot</strong>
              <div className="chip-row">
                {(["off", "answer", "questions", "both"] as AutoMode[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={mode === m ? "mode-pill on" : "mode-pill"}
                    onClick={() => setMode(m)}
                  >
                    {m === "off"
                      ? "Auto: Off"
                      : m === "answer"
                        ? "Auto: Answers"
                        : m === "questions"
                          ? "Auto: Questions"
                          : "Both"}
                  </button>
                ))}
              </div>
            </div>

            <div className="copilot-buttons">
              <button type="button" disabled={busy} onClick={() => void triggerCopilot("answer")}>
                Suggest Answer
              </button>
              <button type="button" disabled={busy} onClick={() => void triggerCopilot("questions")}>
                Questions to Ask Them
              </button>
              <button
                type="button"
                className="ghost"
                disabled={busy}
                onClick={() => void triggerCopilot("recap")}
              >
                Recap &amp; Actions
              </button>
            </div>

            <div className="copilot-card">
              <div className="pane-head">
                <strong>{asks[asks.length - 1]?.question ?? "Ready suggestion"}</strong>
                {answer && (
                  <button type="button" className="ghost small" onClick={() => void copyText(answer)}>
                    Copy
                  </button>
                )}
              </div>
              {answer ? (
                <p className="answer-text">{answer}</p>
              ) : (
                <p className="hint">
                  Click <strong>Suggest Answer</strong>, <strong>Questions to Ask Them</strong>, or{" "}
                  <strong>Recap</strong> above — or ask anything below.
                </p>
              )}
              {settings.meetingProvider === "local" && webGpuOk === false && (
                <p className="hint">
                  Running on browser CPU (~1–2 words/sec). For instant &lt;0.5s replies,{" "}
                  <button
                    type="button"
                    className="ghost small"
                    onClick={() => setTab("settings")}
                  >
                    Connect Free Gemini / Groq or Local Server →
                  </button>
                </p>
              )}
            </div>

            {asks.length > 1 && (
              <div className="qa-history">
                {asks
                  .slice(0, -1)
                  .slice(-4)
                  .reverse()
                  .map((pair, idx) => (
                    <div key={`${pair.tMs}-${idx}`} className="qa-item">
                      <div className="qa-q">{pair.question}</div>
                      <div className="qa-a">{pair.answer}</div>
                    </div>
                  ))}
              </div>
            )}

            <form className="ws-ask" onSubmit={(e) => void submitAsk(e)}>
              <input
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask anything about what they just said…"
              />
              <button type="submit" disabled={busy}>
                Ask
              </button>
            </form>
          </section>
        </main>
      )}

      {tab === "prep" && (
        <div className="page-scroll">
          <div className="page-container">
            <div className="card-box">
              <div className="pane-bar">
                <div>
                  <strong>Pre-Call Briefing (Shapes Live Questions &amp; Answers)</strong>
                  <p className="hint">
                    Fill this before your call starts. Every question, answer, and recap during the
                    call will reference your goal, their expectations, and your documents.
                  </p>
                </div>
                {hasCallPrep && (
                  <button
                    type="button"
                    className="ghost small"
                    onClick={() =>
                      patchSettings({
                        callGoal: "",
                        theirExpectations: "",
                        referenceDocs: "",
                        meetingContext: "",
                      })
                    }
                  >
                    Clear Prep
                  </button>
                )}
              </div>

              <label>
                1. Call Topic &amp; Your Goal
                <textarea
                  rows={3}
                  value={settings.callGoal}
                  onChange={(e) => patchSettings({ callGoal: e.target.value })}
                  placeholder="Example: Senior Systems Engineer architecture interview, or Client demo to close Q2 rollout…"
                />
              </label>

              <label>
                2. Who They Are &amp; Their Expectations
                <textarea
                  rows={4}
                  value={settings.theirExpectations}
                  onChange={(e) => patchSettings({ theirExpectations: e.target.value })}
                  placeholder="Example: VP Engineering & Principal Architect; looking for low-latency audio proof, security guarantees, and cost trade-offs…"
                />
              </label>

              <label>
                <div className="pane-bar">
                  <span>3. Background Notes &amp; Discussion Documents</span>
                  <label className="ghost small" style={{ cursor: "pointer", padding: "3px 9px", border: "1px solid var(--line)", borderRadius: "6px" }}>
                    Upload .txt / .md / .csv / .json
                    <input
                      type="file"
                      accept=".txt,.md,.markdown,.csv,.json,.log"
                      style={{ display: "none" }}
                      onChange={(e) => {
                        void importPrepDocument(e.target.files?.[0]);
                        e.target.value = "";
                      }}
                    />
                  </label>
                </div>
                <textarea
                  rows={8}
                  value={settings.referenceDocs}
                  onChange={(e) => patchSettings({ referenceDocs: e.target.value })}
                  placeholder="Paste your résumé, design doc, PRD, pricing sheet, or meeting agenda — or upload a text/markdown file above…"
                />
              </label>

              <div className="actions">
                <button type="button" onClick={() => setTab("live")}>
                  Save &amp; Go to Live Copilot →
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {tab === "fix" && (
        <div className="page-scroll">
          <div className="page-container">
            <div className="pane-bar">
              <div>
                <strong>Text Fix &amp; Cloud Polish</strong>
                <p className="hint">
                  Fixes grammar locally in your browser (WebGPU Qwen) or polishes via optional Cloud
                  AI. Press <code>Ctrl/Cmd+Enter</code> to fix immediately.
                </p>
              </div>
              <div className="chip-row">
                <button type="button" disabled={busy} onClick={() => void runTextFix(false)}>
                  Fix Locally (Offline)
                </button>
                <button
                  type="button"
                  className="ghost"
                  disabled={busy}
                  onClick={() => void runTextFix(true)}
                >
                  Cloud Polish ({cloudMeta?.label ?? "Cloud"})
                </button>
              </div>
            </div>

            <div className="text-fix-grid">
              <label>
                Original text
                <textarea
                  rows={12}
                  value={inputText}
                  onChange={(e) => setInputText(e.target.value)}
                  onKeyDown={(e) => {
                    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                      e.preventDefault();
                      void runTextFix(e.shiftKey);
                    }
                  }}
                  placeholder="Paste rough email, Slack message, or notes here…"
                />
              </label>

              <label>
                Fixed output
                <textarea
                  rows={12}
                  readOnly
                  value={outputText}
                  placeholder="Corrected text appears here…"
                />
              </label>
            </div>

            <div className="actions">
              <button
                type="button"
                className="ghost"
                disabled={!outputText}
                onClick={() => void copyText(outputText)}
              >
                Copy Output
              </button>
              <button
                type="button"
                className="ghost"
                disabled={!outputText}
                onClick={() => {
                  setInputText(outputText);
                  setOutputText("");
                }}
              >
                Use Output as Input
              </button>
            </div>
          </div>
        </div>
      )}

      {tab === "settings" && (
        <div className="page-scroll">
          <div className="page-container">
            <div className="card-box">
              <strong>1. AI Engine (100% Offline by Default)</strong>
              <p className="hint">
                Browser engine:{" "}
                <strong>
                  {webGpuOk === null
                    ? "Checking WebGPU…"
                    : webGpuOk
                      ? "WebGPU supported (fast local GPU inference)"
                      : "WebGPU unavailable here — automatically uses Offline CPU (WASM), or connect Cloud AI below for faster replies"}
                </strong>
              </p>

              <div className="provider-grid">
                {PROVIDERS.map((p) => {
                  const isOn =
                    p.id === "local"
                      ? settings.meetingProvider === "local"
                      : p.id === "local_server"
                        ? settings.meetingProvider === "local_server"
                        : settings.cloudProvider === p.id && cloudConnected;
                  const activeText =
                    p.id === "local"
                      ? webGpuOk === false
                        ? "Active ✓ (CPU WASM)"
                        : "Active ✓ (WebGPU)"
                      : "Active ✓";
                  return (
                    <button
                      key={p.id}
                      type="button"
                      className={isOn ? "provider-card on" : "provider-card"}
                      onClick={() => {
                        if (p.id === "local" || p.id === "local_server") {
                          patchSettings({ meetingProvider: p.id, fixProvider: p.id });
                          setStatus(
                            p.id === "local_server"
                              ? `Switched to Local Server (${settings.localEndpoint}).`
                              : webGpuOk === false
                                ? "Switched to 100% Offline CPU (WASM) mode."
                                : "Switched to 100% Offline Browser WebGPU mode.",
                          );
                        } else {
                          patchSettings({ cloudProvider: p.id });
                          if (!settings.apiKey.trim()) {
                            window.open(p.keyUrl, "_blank", "noopener,noreferrer");
                            setStatus(`Opened ${p.label} key page — paste your key below.`);
                          } else {
                            setStatus(`Cloud Polish set to ${p.label}.`);
                          }
                        }
                      }}
                    >
                      <div className="provider-card-top">
                        <strong>{p.label}</strong>
                        <span className={isOn ? "badge ok" : "badge"}>
                          {isOn ? activeText : p.needsKey ? "Connect" : "Select"}
                        </span>
                      </div>
                      <span className="hint">{p.subtitle}</span>
                    </button>
                  );
                })}
              </div>

              <div className="text-fix-grid">
                {webGpuOk === false ? (
                  <label>
                    Local CPU Model (WASM)
                    <select
                      value={settings.cpuModel}
                      onChange={(e) => patchSettings({ cpuModel: e.target.value })}
                    >
                      {LOCAL_WASM_MODELS.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : (
                  <label>
                    Local WebGPU Model
                    <select
                      value={settings.localModel}
                      onChange={(e) => patchSettings({ localModel: e.target.value })}
                    >
                      {LOCAL_WEB_MODELS.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </label>
                )}

                <label>
                  Browser Speech Model (ASR)
                  <select
                    value={settings.whisperModel}
                    onChange={(e) => patchSettings({ whisperModel: e.target.value as WhisperModelId })}
                  >
                    <option value="onnx-community/whisper-base.en">
                      Whisper base.en (fp32 encoder, balanced accuracy)
                    </option>
                    <option value="onnx-community/moonshine-base-ONNX">
                      Moonshine Base (fast turn-by-turn English)
                    </option>
                    <option value="onnx-community/whisper-tiny.en">
                      Whisper tiny.en (smallest / lowest RAM)
                    </option>
                  </select>
                </label>
              </div>

              {settings.meetingProvider === "local_server" && (
                <div className="text-fix-grid">
                  <label>
                    Local Server Endpoint (localhost)
                    <input
                      value={settings.localEndpoint}
                      onChange={(e) => patchSettings({ localEndpoint: e.target.value })}
                      placeholder="http://127.0.0.1:8080/v1/chat/completions"
                    />
                  </label>
                  <label>
                    Local Server Model Name
                    <input
                      value={settings.localServerModel}
                      onChange={(e) => patchSettings({ localServerModel: e.target.value })}
                      placeholder="qwen2.5:3b"
                    />
                  </label>
                </div>
              )}

              {settings.meetingProvider === "local" && (
                <div className="actions">
                  <button type="button" className="ghost" disabled={busy} onClick={() => void warmLocalAi()}>
                    {webGpuOk === false
                      ? "Preload Offline CPU Model Now"
                      : "Preload Offline WebGPU Model Now"}
                  </button>
                </div>
              )}

              <label>
                Optional Cloud API Key (saved only in your browser localStorage)
                <div className="ws-ask">
                  <input
                    type="password"
                    value={settings.apiKey}
                    onChange={(e) => patchSettings({ apiKey: e.target.value })}
                    placeholder={`Paste ${cloudMeta?.label ?? "Cloud"} API key (optional)`}
                  />
                  {settings.apiKey && (
                    <button
                      type="button"
                      className="ghost"
                      onClick={() => patchSettings({ apiKey: "", meetingProvider: "local" })}
                    >
                      Clear Key
                    </button>
                  )}
                </div>
              </label>

              {cloudConnected && (
                <div className="actions">
                  <button
                    type="button"
                    className={settings.meetingProvider === "local" ? "" : "ghost"}
                    onClick={() => patchSettings({ meetingProvider: "local" })}
                  >
                    Meeting Copilot: {localBackendLabel}
                  </button>
                  <button
                    type="button"
                    className={settings.meetingProvider !== "local" ? "" : "ghost"}
                    onClick={() => patchSettings({ meetingProvider: settings.cloudProvider })}
                  >
                    Meeting Copilot: Use {cloudMeta?.label}
                  </button>
                </div>
              )}
            </div>

            <div className="card-box">
              <strong>2. Pre-Call Briefing</strong>
              <p className="hint">
                Configure your call goal, their expectations, and reference docs directly in the{" "}
                <strong>Call Prep</strong> tab.
              </p>
              <div className="actions">
                <button type="button" className="ghost" onClick={() => setTab("prep")}>
                  Open Call Prep →
                </button>
              </div>
            </div>

            <div className="card-box">
              <strong>3. Want System-Wide Cmd/Ctrl+Shift+G Inside Every Desktop App?</strong>
              <p className="hint">
                Browser tabs are sandboxed from global OS keyboard hooks. Install the optional
                Native Desktop Edition (no compiler needed via GitHub Releases) for OS-wide{" "}
                <code>Cmd/Ctrl+Shift+G</code> text fixing and native macOS CoreAudio loopback.
              </p>
              <div className="actions">
                <a href={RELEASE_URL} target="_blank" rel="noreferrer">
                  <button type="button">Download Desktop App (.exe / .dmg)</button>
                </a>
                <a href={REPO_URL} target="_blank" rel="noreferrer">
                  <button type="button" className="ghost">
                    Inspect Source on GitHub
                  </button>
                </a>
              </div>
            </div>
          </div>
        </div>
      )}

      <footer className="ws-footer">
        <span className="hint">
          100% client-side in your browser · Whisper + Qwen cached from Hugging Face · No backend
        </span>
        <span className="hint">
          Want OS-wide <code>Cmd/Ctrl+Shift+G</code>?{" "}
          <a href={RELEASE_URL} target="_blank" rel="noreferrer">
            Desktop Releases
          </a>
        </span>
      </footer>
    </div>
  );
}
