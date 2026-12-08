import type { MLCEngineInterface } from "@mlc-ai/web-llm";

export type ProviderId = "local" | "local_server" | "gemini" | "openai" | "claude" | "groq";

export interface ProviderMeta {
  id: ProviderId;
  label: string;
  defaultModel: string;
  needsKey: boolean;
  keyUrl: string;
  subtitle: string;
}

export const PROVIDERS: ProviderMeta[] = [
  {
    id: "local",
    label: "100% Offline (Browser AI)",
    defaultModel: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC",
    needsKey: false,
    keyUrl: "",
    subtitle: "WebGPU when enabled, or CPU WASM fallback — zero servers, zero keys",
  },
  {
    id: "local_server",
    label: "Local Server (Ollama / llama.cpp)",
    defaultModel: "qwen2.5:3b",
    needsKey: false,
    keyUrl: "",
    subtitle: "Connects to localhost:11434 or :8080 — native speed, 100% private",
  },
  {
    id: "gemini",
    label: "Google Gemini",
    defaultModel: "gemini-2.5-flash",
    needsKey: true,
    keyUrl: "https://aistudio.google.com/app/apikey",
    subtitle: "Free fast cloud tier via Google AI Studio",
  },
  {
    id: "openai",
    label: "ChatGPT (OpenAI)",
    defaultModel: "gpt-4o-mini",
    needsKey: true,
    keyUrl: "https://platform.openai.com/api-keys",
    subtitle: "Flagship cloud writing & call copilot",
  },
  {
    id: "claude",
    label: "Claude (Anthropic)",
    defaultModel: "claude-sonnet-4-5",
    needsKey: true,
    keyUrl: "https://console.anthropic.com/settings/keys",
    subtitle: "Polished clarity & reasoning",
  },
  {
    id: "groq",
    label: "Groq",
    defaultModel: "llama-3.3-70b-versatile",
    needsKey: true,
    keyUrl: "https://console.groq.com/keys",
    subtitle: "Ultra-fast inference free tier",
  },
];

export const LOCAL_WASM_MODELS = [
  {
    id: "onnx-community/SmolLM2-360M-Instruct-ONNX",
    label: "SmolLM2 360M (Fastest CPU WASM, ~230 MB)",
  },
  {
    id: "onnx-community/Qwen2.5-0.5B-Instruct",
    label: "Qwen 2.5 0.5B (CPU WASM, ~350 MB)",
  },
];

export const LOCAL_WEB_MODELS = [
  {
    id: "Llama-3.2-1B-Instruct-q4f16_1-MLC",
    label: "Llama 3.2 1B (Lightest WebGPU, 879 MB VRAM)",
  },
  {
    id: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC",
    label: "Qwen 2.5 1.5B (Balanced WebGPU, 1.6 GB VRAM)",
  },
  {
    id: "Qwen2.5-3B-Instruct-q4f16_1-MLC",
    label: "Qwen 2.5 3B (Sharper WebGPU, 2.5 GB VRAM)",
  },
  {
    id: "Qwen2.5-0.5B-Instruct-q4f16_1-MLC",
    label: "Qwen 2.5 0.5B (Ultra-light WebGPU, 945 MB VRAM)",
  },
];

export async function detectWebGpu(): Promise<boolean> {
  try {
    const nav = navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } };
    if (!nav.gpu) return false;
    return Boolean(await nav.gpu.requestAdapter());
  } catch {
    return false;
  }
}

async function resolveSupportedLocalModel(requested: string): Promise<string> {
  try {
    const nav = navigator as Navigator & {
      gpu?: { requestAdapter(): Promise<{ features?: { has(name: string): boolean } } | null> };
    };
    const adapter = await nav.gpu?.requestAdapter();
    if (adapter && !adapter.features?.has("shader-f16") && requested.includes("-q4f16_1-")) {
      return requested.replace("-q4f16_1-", "-q4f32_1-");
    }
  } catch {
    // Fall back to requested model ID.
  }
  return requested;
}

let cachedEngine: MLCEngineInterface | null = null;
let cachedModelId = "";
let loadingPromise: Promise<{ engine: MLCEngineInterface; modelId: string }> | null = null;

let wasmWorker: Worker | null = null;
let wasmAnnounced = false;
let nextWasmJobId = 1;
let wasmQueue: Promise<unknown> = Promise.resolve();

function getWasmWorker(): Worker {
  if (!wasmWorker) {
    wasmWorker = new Worker(new URL("./llmWorker.ts", import.meta.url), { type: "module" });
  }
  return wasmWorker;
}

function runWasmInit(
  cpuModelId: string,
  onStatus?: (text: string, percent?: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const worker = getWasmWorker();
    const handler = (ev: MessageEvent) => {
      const msg = ev.data as { type: string; message?: string; percent?: number };
      if (msg.type === "status" && msg.message) {
        onStatus?.(msg.message);
      } else if (msg.type === "progress" && typeof msg.percent === "number") {
        onStatus?.(`Downloading offline CPU model… ${msg.percent}%`, msg.percent);
      } else if (msg.type === "ready") {
        worker.removeEventListener("message", handler);
        onStatus?.("Offline CPU model ready.", 100);
        resolve();
      } else if (msg.type === "error") {
        worker.removeEventListener("message", handler);
        reject(new Error(msg.message ?? "Failed to initialize offline CPU model."));
      }
    };
    worker.addEventListener("message", handler);
    worker.postMessage({ type: "init", modelId: cpuModelId });
  });
}

function runWasmGenerate(opts: CompleteOptions): Promise<string> {
  const exec = () =>
    new Promise<string>((resolve, reject) => {
      const worker = getWasmWorker();
      const jobId = nextWasmJobId++;
      const handler = (ev: MessageEvent) => {
        const msg = ev.data as {
          type: string;
          id?: number;
          message?: string;
          percent?: number;
          delta?: string;
          full?: string;
          text?: string;
        };
        if (msg.type === "status" && msg.message) {
          opts.onLoadStatus?.(msg.message);
          return;
        }
        if (msg.type === "progress" && typeof msg.percent === "number") {
          opts.onLoadStatus?.(`Downloading offline CPU model… ${msg.percent}%`, msg.percent);
          return;
        }
        if (msg.id !== jobId) return;

        if (msg.type === "delta" && msg.delta !== undefined && msg.full !== undefined) {
          opts.onToken?.(msg.delta, msg.full);
        } else if (msg.type === "result") {
          worker.removeEventListener("message", handler);
          resolve((msg.text ?? "").trim());
        } else if (msg.type === "error") {
          worker.removeEventListener("message", handler);
          reject(new Error(msg.message ?? "Offline CPU generation failed."));
        }
      };
      worker.addEventListener("message", handler);
      worker.postMessage({
        type: "generate",
        id: jobId,
        modelId: opts.cpuModel,
        system: opts.system,
        user: opts.user,
        maxTokens: opts.maxTokens,
      });
    });

  const next = wasmQueue.then(exec, exec);
  wasmQueue = next.catch(() => {});
  return next;
}

function isEngineLoaded(engine: MLCEngineInterface, modelId: string): boolean {
  const internal = engine as unknown as {
    loadedModelIdToPipeline?: Map<string, unknown>;
  };
  if (internal.loadedModelIdToPipeline instanceof Map) {
    return internal.loadedModelIdToPipeline.has(modelId);
  }
  return true;
}

export async function preloadLocalModel(
  requestedModelId: string,
  cpuModelId: string,
  onStatus?: (text: string, percent?: number) => void,
): Promise<"webgpu" | "wasm"> {
  if (!(await detectWebGpu())) {
    await runWasmInit(cpuModelId, onStatus);
    return "wasm";
  }
  await ensureLocalEngine(requestedModelId, onStatus);
  return "webgpu";
}

async function ensureLocalEngine(
  requestedModelId: string,
  onStatus?: (text: string, percent?: number) => void,
): Promise<{ engine: MLCEngineInterface; modelId: string }> {
  const targetModel = await resolveSupportedLocalModel(requestedModelId);

  if (cachedEngine && cachedModelId === targetModel && isEngineLoaded(cachedEngine, targetModel)) {
    return { engine: cachedEngine, modelId: targetModel };
  }

  if (loadingPromise) {
    const res = await loadingPromise;
    if (res.modelId === targetModel && isEngineLoaded(res.engine, targetModel)) {
      return res;
    }
  }

  loadingPromise = (async () => {
    onStatus?.(`Loading ${targetModel} into WebGPU…`, 0);
    const webllm = await import("@mlc-ai/web-llm");
    const engine = new webllm.MLCEngine({
      initProgressCallback: (report) => {
        onStatus?.(report.text, Math.round((report.progress ?? 0) * 100));
      },
    });
    await engine.reload(targetModel);
    if (!isEngineLoaded(engine, targetModel)) {
      throw new Error("WebGPU failed to finish loading the model.");
    }
    cachedEngine = engine;
    cachedModelId = targetModel;
    return { engine, modelId: targetModel };
  })();

  try {
    return await loadingPromise;
  } catch (err) {
    cachedEngine = null;
    cachedModelId = "";
    throw err;
  } finally {
    loadingPromise = null;
  }
}

export interface CompleteOptions {
  provider: ProviderId;
  model?: string;
  cpuModel?: string;
  apiKey?: string;
  localEndpoint?: string;
  system: string;
  user: string;
  maxTokens?: number;
  onToken?: (delta: string, full: string) => void;
  onLoadStatus?: (text: string, percent?: number) => void;
}

function normalizeLocalEndpoint(raw?: string): string {
  const trimmed = (raw ?? "").trim() || "http://127.0.0.1:8080/v1/chat/completions";
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error("Local server URL must be valid (e.g. http://127.0.0.1:11434/v1/chat/completions).");
  }
  const isLoopback =
    parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost" || parsed.hostname === "::1";
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Local server endpoint must use http:// or https://.");
  }
  if (parsed.protocol === "http:" && !isLoopback) {
    throw new Error("Plaintext http:// endpoints are restricted to localhost / 127.0.0.1.");
  }
  if (parsed.pathname === "/" || parsed.pathname === "") {
    parsed.pathname = "/v1/chat/completions";
  }
  return parsed.toString();
}

async function runLocalCompletion(
  opts: CompleteOptions,
  requestedModel: string,
  retryOnUnloaded: boolean,
): Promise<string> {
  if (!(await detectWebGpu())) {
    if (!wasmAnnounced) {
      wasmAnnounced = true;
      opts.onLoadStatus?.("Running offline CPU WASM mode (connect Gemini/Groq for instant speed)...");
    }
    return runWasmGenerate(opts);
  }

  try {
    const { engine, modelId } = await ensureLocalEngine(requestedModel, opts.onLoadStatus);
    if (opts.onToken) {
      const stream = await engine.chat.completions.create({
        model: modelId,
        messages: [
          { role: "system", content: opts.system },
          { role: "user", content: opts.user },
        ],
        temperature: 0.25,
        max_tokens: opts.maxTokens ?? 512,
        stream: true,
      });
      let full = "";
      for await (const chunk of stream) {
        const delta = chunk.choices[0]?.delta?.content ?? "";
        if (delta) {
          full += delta;
          opts.onToken(delta, full);
        }
      }
      return full.trim();
    }

    const res = await engine.chat.completions.create({
      model: modelId,
      messages: [
        { role: "system", content: opts.system },
        { role: "user", content: opts.user },
      ],
      temperature: 0.25,
      max_tokens: opts.maxTokens ?? 512,
    });
    return (res.choices[0]?.message?.content ?? "").trim();
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const shouldReload =
      retryOnUnloaded &&
      (msg.includes("Model not loaded") ||
        msg.includes("reload") ||
        msg.includes("Device was lost"));
    if (shouldReload) {
      cachedEngine = null;
      cachedModelId = "";
      opts.onLoadStatus?.("Reloading WebGPU model…", 0);
      return runLocalCompletion(opts, requestedModel, false);
    }

    // Fall back to CPU WASM whenever WebGPU fails to initialize or lacks shader support.
    if (
      msg.includes("WebGPU") ||
      msg.includes("ShaderF16") ||
      msg.includes("Adapter") ||
      msg.includes("Device was lost")
    ) {
      opts.onLoadStatus?.("WebGPU unavailable — falling back to offline CPU WASM model…");
      return runWasmGenerate(opts);
    }
    throw err;
  }
}

export async function completeChat(opts: CompleteOptions): Promise<string> {
  const meta = PROVIDERS.find((p) => p.id === opts.provider) ?? PROVIDERS[0];
  const model = opts.model?.trim() || meta.defaultModel;

  if (opts.provider === "local") {
    return runLocalCompletion(opts, model, true);
  }

  if (opts.provider === "local_server") {
    const endpoint = normalizeLocalEndpoint(opts.localEndpoint);
    let res: Response;
    try {
      res = await fetch(endpoint, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model,
          temperature: 0.2,
          max_tokens: opts.maxTokens ?? 512,
          cache_prompt: true,
          messages: [
            { role: "system", content: opts.system },
            { role: "user", content: opts.user },
          ],
        }),
      });
    } catch {
      throw new Error(
        `Couldn't reach local server at ${endpoint}. Start Ollama (with OLLAMA_ORIGINS=*), llama-server, or LM Studio on localhost.`,
      );
    }
    const json = await res.json();
    if (!res.ok) {
      throw new Error(json?.error?.message ?? `Local server returned HTTP ${res.status}`);
    }
    const text = (json?.choices?.[0]?.message?.content ?? "").trim();
    if (!text) throw new Error("Local server replied without any text.");
    opts.onToken?.(text, text);
    return text;
  }

  const key = opts.apiKey?.trim() ?? "";
  if (!key) {
    throw new Error(`Add your ${meta.label} API key in Settings first (stays only in your browser).`);
  }

  if (opts.provider === "gemini") {
    const res = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`,
      {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-goog-api-key": key,
        },
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: opts.system }] },
          contents: [{ role: "user", parts: [{ text: opts.user }] }],
          generationConfig: {
            temperature: 0.2,
            maxOutputTokens: opts.maxTokens ?? 1024,
            thinkingConfig: { thinkingBudget: 0 },
          },
        }),
      },
    );
    const json = await res.json();
    if (!res.ok) {
      throw new Error(json?.error?.message ?? `Gemini returned HTTP ${res.status}`);
    }
    const text = (json?.candidates?.[0]?.content?.parts ?? [])
      .map((p: { text?: string }) => p.text ?? "")
      .join("")
      .trim();
    if (!text) throw new Error("Gemini replied without any text.");
    opts.onToken?.(text, text);
    return text;
  }

  if (opts.provider === "claude") {
    const res = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "anthropic-dangerous-direct-browser-access": "true",
      },
      body: JSON.stringify({
        model,
        max_tokens: opts.maxTokens ?? 1024,
        system: opts.system,
        messages: [{ role: "user", content: opts.user }],
      }),
    });
    const json = await res.json();
    if (!res.ok) {
      throw new Error(json?.error?.message ?? `Claude returned HTTP ${res.status}`);
    }
    const text = (json?.content ?? [])
      .map((c: { text?: string }) => c.text ?? "")
      .join("")
      .trim();
    if (!text) throw new Error("Claude replied without any text.");
    opts.onToken?.(text, text);
    return text;
  }

  const endpoint =
    opts.provider === "groq"
      ? "https://api.groq.com/openai/v1/chat/completions"
      : "https://api.openai.com/v1/chat/completions";

  const res = await fetch(endpoint, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: `Bearer ${key}`,
    },
    body: JSON.stringify({
      model,
      temperature: 0.2,
      max_tokens: opts.maxTokens ?? 1024,
      messages: [
        { role: "system", content: opts.system },
        { role: "user", content: opts.user },
      ],
    }),
  });
  const json = await res.json();
  if (!res.ok) {
    throw new Error(json?.error?.message ?? `${meta.label} returned HTTP ${res.status}`);
  }
  const text = (json?.choices?.[0]?.message?.content ?? "").trim();
  if (!text) throw new Error(`${meta.label} replied without any text.`);
  opts.onToken?.(text, text);
  return text;
}
