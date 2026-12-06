import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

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

const EMPTY: Snapshot = {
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

function age(ms: number): string {
  const seconds = Math.max(0, Math.round(ms / 1000));
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  return `${Math.floor(minutes / 60)}h ago`;
}

function stamp(tMs: number): string {
  const total = Math.floor(tMs / 1000);
  const mins = String(Math.floor(total / 60)).padStart(2, "0");
  const secs = String(total % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

export function Overlay() {
  const [snapshot, setSnapshot] = useState<Snapshot>(EMPTY);
  const [answeredAt, setAnsweredAt] = useState<number | null>(null);
  const [now, setNow] = useState(Date.now());
  const [note, setNote] = useState("");
  const [question, setQuestion] = useState("");
  const [streaming, setStreaming] = useState<string | null>(null);
  const [precomputeStream, setPrecomputeStream] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [pinnedToBottom, setPinnedToBottom] = useState(true);

  const scroller = useRef<HTMLDivElement | null>(null);
  const askBox = useRef<HTMLInputElement | null>(null);

  const refresh = useCallback(async () => {
    try {
      const next = await invoke<Snapshot>("live_snapshot");
      setSnapshot(next);
      if (next.answer !== null && next.answerAgeMs !== null) {
        setAnsweredAt(Date.now() - next.answerAgeMs);
      } else {
        setAnsweredAt(null);
      }
    } catch (e) {
      setNote(String(e));
    }
  }, []);

  useEffect(() => {
    refresh();
    const ticker = setInterval(() => setNow(Date.now()), 1000);

    const unlisten = Promise.all([
      listen<TranscriptPayload>("live://transcript", (event) => {
        const item = event.payload;
        const isYouLane = (item.lane ?? (item.speaker === "Them" ? "Them" : "You")) === "You";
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
      listen<string>("live://note", (event) => setNote(event.payload)),
      listen<{ running: boolean; mode?: AssistantMode }>("live://state", (event) => {
        setSnapshot((s) => ({
          ...s,
          running: event.payload.running,
          mode: event.payload.mode ?? s.mode,
        }));
        refresh();
      }),
      listen<string>("live://delta", (event) =>
        setStreaming((current) => (current ?? "") + event.payload)
      ),
      listen("live://focus-ask", () => askBox.current?.focus()),
    ]);

    return () => {
      clearInterval(ticker);
      unlisten.then((all) => all.forEach((off) => off()));
    };
  }, [refresh]);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        invoke("hide_overlay");
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    const node = scroller.current;
    if (node && pinnedToBottom) {
      node.scrollTop = node.scrollHeight;
    }
  }, [snapshot.lines.length, snapshot.interimYou, snapshot.interimThem, pinnedToBottom]);

  function onTranscriptScroll() {
    const node = scroller.current;
    if (!node) return;
    const nearBottom = node.scrollHeight - node.scrollTop - node.clientHeight < 44;
    setPinnedToBottom(nearBottom);
  }

  function jumpToLatest() {
    const node = scroller.current;
    if (!node) return;
    node.scrollTop = node.scrollHeight;
    setPinnedToBottom(true);
  }

  async function toggle() {
    setBusy(true);
    setNote("");
    try {
      await invoke(snapshot.running ? "live_stop" : "live_start");
    } catch (e) {
      setNote(String(e));
    } finally {
      setBusy(false);
      refresh();
    }
  }

  async function run(command: string) {
    try {
      await invoke(command);
      refresh();
    } catch (e) {
      setNote(String(e));
    }
  }

  async function triggerAction(action: "answer" | "questions" | "recap") {
    setNote("");
    setStreaming("");
    try {
      await invoke("live_trigger_action", { action });
    } catch (e) {
      setNote(String(e));
    } finally {
      setStreaming(null);
      refresh();
    }
  }

  async function switchMode(mode: AssistantMode) {
    try {
      const active = await invoke<AssistantMode>("live_set_mode", { mode });
      setSnapshot((s) => ({ ...s, mode: active }));
    } catch (e) {
      setNote(String(e));
    }
  }

  async function ask(event: React.FormEvent) {
    event.preventDefault();
    const asked = question.trim();
    setNote("");
    setStreaming(asked ? "" : null);
    setQuestion("");
    try {
      await invoke("live_ask", { question: asked });
    } catch (e) {
      setNote(String(e));
    } finally {
      setStreaming(null);
      refresh();
    }
  }

  const answerAge = answeredAt === null ? null : age(now - answeredAt);
  const lastAsk = snapshot.asks[snapshot.asks.length - 1];

  return (
    <div className="overlay">
      <header className="overlay-head" data-tauri-drag-region>
        <span className="dot" data-on={snapshot.running} />
        <strong>{snapshot.running ? "Listening" : "Stopped"}</strong>
        <span className="spacer" />
        <button onClick={toggle} disabled={busy}>
          {snapshot.running ? "Stop" : "Start"}
        </button>
        <button onClick={() => run("live_export")} className="ghost">
          Export
        </button>
        <button onClick={() => run("live_clear")} className="ghost">
          Clear
        </button>
        <button
          type="button"
          onClick={() => invoke("hide_overlay")}
          className="ghost close-btn"
          title="Close overlay (Esc)"
          aria-label="Close overlay"
        >
          ×
        </button>
      </header>

      <div className="mode-bar">
        <button
          type="button"
          className={snapshot.mode === "off" ? "mode-pill on" : "mode-pill"}
          onClick={() => switchMode("off")}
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

      {note && <p className="note">{note}</p>}

      <div className="transcript-wrap">
        <div className="pane transcript" ref={scroller} onScroll={onTranscriptScroll}>
          {snapshot.lines.length === 0 && !snapshot.running && (
            <p className="hint">
              Press Start, or <code>Cmd/Ctrl+Shift+L</code> from anywhere.
            </p>
          )}
          {snapshot.lines.map((line, index) => (
            <div
              key={`${line.tMs}-${index}`}
              className={`turn ${line.lane === "Them" ? "them" : "you"}`}
            >
              <div className="turn-meta">
                <span className={`speaker-tag ${line.lane === "Them" ? "them" : "you"}`}>
                  {line.speaker}
                </span>
                <span className="turn-time">{stamp(line.tMs)}</span>
              </div>
              <p className="turn-text">{line.text}</p>
            </div>
          ))}
          {snapshot.interimThem && (
            <div className="turn them interim">
              <div className="turn-meta">
                <span className="speaker-tag them">Them</span>
                <span className="turn-time">speaking…</span>
              </div>
              <p className="turn-text">{snapshot.interimThem}</p>
            </div>
          )}
          {snapshot.interimYou && (
            <div className="turn you interim">
              <div className="turn-meta">
                <span className="speaker-tag you">You</span>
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

      <div className="action-bar">
        <button type="button" className="small" onClick={() => triggerAction("answer")}>
          Suggest Answer
        </button>
        <button type="button" className="small" onClick={() => triggerAction("questions")}>
          Questions to Ask Them
        </button>
        <button type="button" className="ghost small" onClick={() => triggerAction("recap")}>
          Recap
        </button>
      </div>

      <div className="pane answer">
        <div className="pane-head">
          <span>{lastAsk ? lastAsk.question : "Copilot"}</span>
          {answerAge && <span className="age">{answerAge}</span>}
        </div>
        {streaming !== null ? (
          <p className="answer-text">{streaming || "Thinking…"}</p>
        ) : precomputeStream !== null ? (
          <p className="answer-text">{precomputeStream || "…"}</p>
        ) : snapshot.answer ? (
          <p className="answer-text">{snapshot.answer}</p>
        ) : (
          <p className="hint">Click a button above or ask below anytime.</p>
        )}
      </div>

      <form className="pane ask" onSubmit={ask}>
        <input
          ref={askBox}
          value={question}
          placeholder="Ask anything about the call…"
          spellCheck={false}
          onChange={(e) => setQuestion(e.target.value)}
        />
        <button type="submit">Ask</button>
      </form>
    </div>
  );
}
