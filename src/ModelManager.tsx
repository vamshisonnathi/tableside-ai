import { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

type ModelStatus = {
  id: string;
  name: string;
  kind: "stt" | "vad" | "llm";
  url: string;
  approxBytes: number;
  recommendedRamGb: number;
  note: string;
  downloaded: boolean;
  sizeBytes: number;
  sha256: string | null;
  localPath: string;
  downloading: boolean;
};

type DownloadProgress = {
  id: string;
  downloadedBytes: number;
  totalBytes: number;
  percent: number;
  status: string;
  error: string | null;
};

type RuntimeStatus = {
  llamaServerInstalled: boolean;
  llamaServerRunning: boolean;
  llamaServerModel: string | null;
  ollamaReachable: boolean;
  lmStudioReachable: boolean;
  activeEndpoint: string | null;
  activeBackend: string | null;
  whisperkitInstalled: boolean;
  appleFoundationModels: boolean;
};

function formatBytes(bytes: number): string {
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(2)} GB`;
  if (bytes >= 1_000_000) return `${Math.round(bytes / 1_000_000)} MB`;
  return `${Math.round(bytes / 1_000)} KB`;
}

export function ModelManager() {
  const [models, setModels] = useState<ModelStatus[]>([]);
  const [runtime, setRuntime] = useState<RuntimeStatus | null>(null);
  const [progress, setProgress] = useState<Record<string, DownloadProgress>>({});
  const [status, setStatus] = useState("");
  const [busyId, setBusyId] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [catalog, rt] = await Promise.all([
        invoke<ModelStatus[]>("model_catalog"),
        invoke<RuntimeStatus>("local_runtime_status"),
      ]);
      setModels(catalog);
      setRuntime(rt);
    } catch (e) {
      setStatus(String(e));
    }
  }, []);

  useEffect(() => {
    refresh();
    const unlisten = listen<DownloadProgress>("models://progress", (event) => {
      const payload = event.payload;
      setProgress((prev) => ({ ...prev, [payload.id]: payload }));
      if (payload.status === "done" || payload.status === "error") {
        if (payload.error) setStatus(payload.error);
        refresh();
      }
    });
    return () => {
      unlisten.then((off) => off());
    };
  }, [refresh]);

  async function download(id: string) {
    setStatus("");
    setBusyId(id);
    try {
      await invoke("model_download", { id });
      await refresh();
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusyId(null);
    }
  }

  async function cancel(id: string) {
    try {
      await invoke("model_cancel_download", { id });
    } catch (e) {
      setStatus(String(e));
    }
  }

  async function remove(id: string) {
    setStatus("");
    try {
      await invoke("model_delete", { id });
      setProgress((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      await refresh();
    } catch (e) {
      setStatus(String(e));
    }
  }

  async function startServer(modelId: string) {
    setStatus("Starting local llama-server…");
    setBusyId(`srv-${modelId}`);
    try {
      const endpoint = await invoke<string>("start_local_server", { modelId });
      setStatus(`Local server ready at ${endpoint}`);
      await refresh();
    } catch (e) {
      setStatus(String(e));
    } finally {
      setBusyId(null);
    }
  }

  async function stopServer() {
    try {
      await invoke("stop_local_server");
      setStatus("Local server stopped.");
      await refresh();
    } catch (e) {
      setStatus(String(e));
    }
  }

  const sttAndVad = models.filter((m) => m.kind === "stt" || m.kind === "vad");
  const llms = models.filter((m) => m.kind === "llm");

  return (
    <>
      <p className="sub">
        Download models once from Hugging Face for 100% offline speech recognition and local
        answers. Verified with SHA-256 during download.
      </p>

      <div className="runtime-box">
        <div className="runtime-head">
          <strong>Local Runtimes</strong>
          <button onClick={refresh} className="ghost small">
            Refresh
          </button>
        </div>
        {runtime ? (
          <div className="runtime-grid">
            <span>
              LLM server:{" "}
              <strong>{runtime.activeBackend ?? "None running"}</strong>
            </span>
            <span>
              llama-server CLI:{" "}
              <strong>{runtime.llamaServerInstalled ? "Installed" : "Not found"}</strong>
            </span>
            <span>
              Ollama / LM Studio:{" "}
              <strong>
                {runtime.ollamaReachable
                  ? "Ollama ready"
                  : runtime.lmStudioReachable
                  ? "LM Studio ready"
                  : "Offline"}
              </strong>
            </span>
            <span>
              Apple FoundationModels:{" "}
              <strong>{runtime.appleFoundationModels ? "Supported by macOS" : "No"}</strong>
            </span>
          </div>
        ) : (
          <p className="hint">Checking local runtimes…</p>
        )}
        {runtime?.llamaServerRunning && (
          <div className="actions">
            <button onClick={stopServer} className="ghost small">
              Stop managed llama-server
            </button>
          </div>
        )}
      </div>

      <h2 className="section-title">Speech &amp; Voice Activity Models</h2>
      {sttAndVad.map((m) => {
        const p = progress[m.id];
        const isDownloading = m.downloading || busyId === m.id;
        return (
          <div key={m.id} className="model-card">
            <div className="model-top">
              <div>
                <strong>{m.name}</strong>
                <span className="badge">{formatBytes(m.approxBytes)}</span>
                <span className="badge">{m.recommendedRamGb} GB+ RAM</span>
                {m.downloaded && <span className="badge ok">Ready</span>}
              </div>
              <div className="model-btns">
                {isDownloading ? (
                  <button onClick={() => cancel(m.id)} className="ghost small">
                    Cancel
                  </button>
                ) : m.downloaded ? (
                  <button onClick={() => remove(m.id)} className="ghost small">
                    Delete
                  </button>
                ) : (
                  <button onClick={() => download(m.id)} className="small">
                    Download
                  </button>
                )}
              </div>
            </div>
            <p className="hint">{m.note}</p>
            {isDownloading && p && (
              <div className="progress-wrap">
                <div className="progress-bar">
                  <div className="progress-fill" style={{ width: `${p.percent}%` }} />
                </div>
                <span className="hint">
                  {p.percent}% ({formatBytes(p.downloadedBytes)} / {formatBytes(p.totalBytes)})
                </span>
              </div>
            )}
            {m.sha256 && (
              <p className="hint mono-trunc">SHA-256: {m.sha256.slice(0, 16)}…</p>
            )}
          </div>
        );
      })}

      <h2 className="section-title">Local LLM Models (GGUF for 16 GB Laptops)</h2>
      {llms.map((m) => {
        const p = progress[m.id];
        const isDownloading = m.downloading || busyId === m.id;
        const isServing = runtime?.llamaServerModel === m.id;
        return (
          <div key={m.id} className="model-card">
            <div className="model-top">
              <div>
                <strong>{m.name}</strong>
                <span className="badge">{formatBytes(m.approxBytes)}</span>
                <span className="badge">{m.recommendedRamGb} GB+ RAM</span>
                {m.downloaded && <span className="badge ok">Downloaded</span>}
              </div>
              <div className="model-btns">
                {m.downloaded && runtime?.llamaServerInstalled && !isServing && (
                  <button
                    onClick={() => startServer(m.id)}
                    disabled={busyId === `srv-${m.id}`}
                    className="small"
                  >
                    Start server
                  </button>
                )}
                {isDownloading ? (
                  <button onClick={() => cancel(m.id)} className="ghost small">
                    Cancel
                  </button>
                ) : m.downloaded ? (
                  <button onClick={() => remove(m.id)} className="ghost small">
                    Delete
                  </button>
                ) : (
                  <button onClick={() => download(m.id)} className="small">
                    Download
                  </button>
                )}
              </div>
            </div>
            <p className="hint">{m.note}</p>
            {isDownloading && p && (
              <div className="progress-wrap">
                <div className="progress-bar">
                  <div className="progress-fill" style={{ width: `${p.percent}%` }} />
                </div>
                <span className="hint">
                  {p.percent}% ({formatBytes(p.downloadedBytes)} / {formatBytes(p.totalBytes)})
                </span>
              </div>
            )}
            {m.sha256 && (
              <p className="hint mono-trunc">SHA-256: {m.sha256.slice(0, 16)}…</p>
            )}
          </div>
        );
      })}

      {status && <p className="status">{status}</p>}
    </>
  );
}
