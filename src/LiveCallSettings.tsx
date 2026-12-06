import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type { ProviderInfo } from "./App";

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

type EngineInfo = {
  id: string;
  label: string;
  latency: string;
  cloud: boolean;
  needsApiKey: boolean;
};

type WhisperModel = { id: string; file: string; bytes: number; note: string };
type Devices = { mic: string[]; system: string[] };
type Meter = { mic: number | { Err: string }; system: number | { Err: string } };

function levelText(value: unknown): string {
  if (typeof value === "number") {
    return value <= -60 ? `${value.toFixed(1)} dB (silent)` : `${value.toFixed(1)} dB`;
  }
  if (value && typeof value === "object" && "Err" in value) {
    return String((value as { Err: string }).Err);
  }
  return "—";
}

export function LiveCallSettings({
  catalog,
  onOpenModels,
}: {
  catalog: ProviderInfo[];
  onOpenModels: () => void;
}) {
  const [live, setLive] = useState<LiveSettings | null>(null);
  const [engines, setEngines] = useState<EngineInfo[]>([]);
  const [models, setModels] = useState<WhisperModel[]>([]);
  const [devices, setDevices] = useState<Devices>({ mic: [], system: [] });
  const [meter, setMeter] = useState<Meter | null>(null);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    invoke<LiveSettings>("get_live_settings").then(setLive).catch((e) => setStatus(String(e)));
    invoke<EngineInfo[]>("stt_catalog").then(setEngines).catch((e) => setStatus(String(e)));
    invoke<WhisperModel[]>("whisper_models").then(setModels).catch(() => {});
    invoke<Devices>("audio_devices").then(setDevices).catch(() => {});
  }, []);

  function patch(next: Partial<LiveSettings>) {
    setLive((s) => (s ? { ...s, ...next } : s));
    setStatus("");
  }

  async function save() {
    if (!live) return;
    setBusy(true);
    try {
      await invoke("save_live_settings", { settings: live });
      setStatus("Saved. Press Cmd/Ctrl+Shift+L to start a session.");
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function test() {
    if (!live) return;
    setBusy(true);
    setStatus("Listening for half a second…");
    setMeter(null);
    try {
      setMeter(await invoke<Meter>("audio_meter", { settings: live }));
      setStatus("");
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusy(false);
    }
  }

  if (!live) {
    return <p className="status">{status || "Loading…"}</p>;
  }

  const engine = engines.find((e) => e.id === live.engine);
  const selectedProvider = catalog.find((p) => p.id === live.provider);

  return (
    <>
      <p className="sub">
        A live two-speaker transcript with precomputed answers or follow-up questions. With Whisper
        and the Local LLM provider, both audio and reasoning stay 100% on your machine.
      </p>

      <label>
        Speech engine
        <select value={live.engine} onChange={(e) => patch({ engine: e.target.value })}>
          {engines.map((entry) => (
            <option key={entry.id} value={entry.id}>
              {entry.label} — {entry.latency}
            </option>
          ))}
        </select>
      </label>
      {engine?.cloud && (
        <p className="hint">
          This engine sends your call audio to a third party. The local engines do not.
        </p>
      )}

      {live.engine === "whisper_cpp" && (
        <>
          <label>
            Whisper model
            <select
              value={live.whisperModel}
              onChange={(e) => patch({ whisperModel: e.target.value })}
            >
              {models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.id} ({Math.round(model.bytes / 1_000_000)} MB) — {model.note}
                </option>
              ))}
            </select>
          </label>

          <label>
            Speech segmentation
            <select value={live.vadMode} onChange={(e) => patch({ vadMode: e.target.value })}>
              <option value="vad">Adaptive VAD — flushes on speech pauses (~0.5-1.5s)</option>
              <option value="fixed">Fixed 6s overlapping window</option>
            </select>
          </label>

          {live.vadMode === "vad" && (
            <label>
              Flush after pause of {live.vadPauseMs} ms
              <input
                type="range"
                min={250}
                max={1500}
                step={50}
                value={live.vadPauseMs}
                onChange={(e) => patch({ vadPauseMs: Number(e.target.value) })}
              />
            </label>
          )}
        </>
      )}

      {engine?.needsApiKey && (
        <label>
          Deepgram key
          <input
            type="password"
            value={live.deepgramKey}
            placeholder="paste your Deepgram key"
            spellCheck={false}
            onChange={(e) => patch({ deepgramKey: e.target.value })}
          />
        </label>
      )}

      <label>
        Your microphone
        <select value={live.micDevice} onChange={(e) => patch({ micDevice: e.target.value })}>
          <option value="">System default</option>
          {devices.mic.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
      </label>

      <label>
        Their audio (recorded from this output)
        <select
          value={live.systemDevice}
          onChange={(e) => patch({ systemDevice: e.target.value })}
        >
          <option value="">System default</option>
          {devices.system.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
      </label>

      <div className="actions">
        <button onClick={test} disabled={busy} className="ghost">
          Test both streams
        </button>
        <button onClick={onOpenModels} type="button" className="ghost">
          Manage local models
        </button>
      </div>
      {meter && (
        <p className="hint">
          You: {levelText(meter.mic)} · Them: {levelText(meter.system)}
        </p>
      )}

      <label>
        Assistant mode
        <select
          value={live.assistantMode}
          onChange={(e) => patch({ assistantMode: e.target.value })}
        >
          <option value="answer">Talking points / Answers (when asked)</option>
          <option value="questions">Questions to Ask (proactive follow-ups)</option>
          <option value="both">Both (talking points + follow-up question)</option>
        </select>
      </label>

      <label>
        Meeting context (notes, résumé, JD, agenda — stays local)
        <textarea
          rows={4}
          value={live.meetingContext}
          placeholder="Paste key facts, your résumé highlights, product specs, or interview goals…"
          onChange={(e) => patch({ meetingContext: e.target.value })}
        />
      </label>

      <label>
        New answer every {live.precomputeSecs}s
        <input
          type="range"
          min={5}
          max={30}
          value={live.precomputeSecs}
          onChange={(e) => patch({ precomputeSecs: Number(e.target.value) })}
        />
      </label>

      <label>
        Answer uses the last {live.contextSecs}s
        <input
          type="range"
          min={30}
          max={180}
          step={10}
          value={live.contextSecs}
          onChange={(e) => patch({ contextSecs: Number(e.target.value) })}
        />
      </label>

      <label>
        Model for answers
        <select
          value={live.provider}
          onChange={(e) => patch({ provider: e.target.value, model: "" })}
        >
          <option value="">Same as Text fix</option>
          {catalog.map((entry) => (
            <option key={entry.id} value={entry.id}>
              {entry.label}
            </option>
          ))}
        </select>
      </label>

      {live.provider === "local" && (
        <label>
          Local server endpoint
          <input
            value={live.localEndpoint}
            placeholder="http://127.0.0.1:8080/v1/chat/completions"
            spellCheck={false}
            onChange={(e) => patch({ localEndpoint: e.target.value })}
          />
        </label>
      )}

      <label>
        Model name
        <input
          value={live.model}
          placeholder={
            live.provider === ""
              ? "same as Text fix"
              : selectedProvider?.defaultModel ?? "qwen2.5-3b-instruct"
          }
          spellCheck={false}
          onChange={(e) => patch({ model: e.target.value })}
        />
      </label>
      <p className="hint">
        For 16 GB Macs offline, pick <strong>Local</strong> with a 3B–4B Q4 model (e.g.{" "}
        <code>qwen2.5-3b-instruct</code>). For cloud speed, Groq{" "}
        <code>llama-3.3-70b-versatile</code> is fastest.
      </p>

      <div className="actions">
        <button onClick={save} disabled={busy}>
          Save
        </button>
        <button onClick={() => invoke("show_overlay")} className="ghost">
          Open overlay
        </button>
      </div>

      {status && <p className="status">{status}</p>}
    </>
  );
}
