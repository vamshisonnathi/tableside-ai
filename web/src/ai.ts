import type { MLCEngineInterface } from "@mlc-ai/web-llm";

export type ProviderId = "local" | "gemini" | "openai" | "claude" | "groq";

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
    label: "100% Offline (Browser WebGPU)",
    defaultModel: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC",
    needsKey: false,
    keyUrl: "",
    subtitle: "Downloads once from Hugging Face — zero servers, zero logins",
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

export const LOCAL_WEB_MODELS = [
  { id: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC", label: "Qwen 2.5 1.5B (Fast, ~1.2 GB VRAM)" },
  { id: "Qwen2.5-3B-Instruct-q4f16_1-MLC", label: "Qwen 2.5 3B (Sharper, ~2.1 GB VRAM)" },
  { id: "Qwen2.5-0.5B-Instruct-q4f16_1-MLC", label: "Qwen 2.5 0.5B (Ultra-light, ~945 MB)" },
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

let cachedEngine: MLCEngineInterface | null = null;
let cachedModelId = "";

async function getLocalEngine(
  modelId: string,
  onStatus?: (text: string, percent?: number) => void,
): Promise<MLCEngineInterface> {
  if (cachedEngine && cachedModelId === modelId) return cachedEngine;
  if (!(await detectWebGpu())) {
    throw new Error(
      "WebGPU isn't enabled in this browser. Use Chrome/Edge 113+ with hardware acceleration, or pick Gemini / Groq in Settings.",
    );
  }
  onStatus?.(`Loading ${modelId} into browser WebGPU cache…`, 0);
  const webllm = await import("@mlc-ai/web-llm");
  const engine = await webllm.CreateMLCEngine(modelId, {
    initProgressCallback: (report) => {
      onStatus?.(report.text, Math.round((report.progress ?? 0) * 100));
    },
  });
  cachedEngine = engine;
  cachedModelId = modelId;
  return engine;
}

export interface CompleteOptions {
  provider: ProviderId;
  model?: string;
  apiKey?: string;
  system: string;
  user: string;
  maxTokens?: number;
  onToken?: (delta: string, full: string) => void;
  onLoadStatus?: (text: string, percent?: number) => void;
}

export async function completeChat(opts: CompleteOptions): Promise<string> {
  const meta = PROVIDERS.find((p) => p.id === opts.provider) ?? PROVIDERS[0];
  const model = opts.model?.trim() || meta.defaultModel;

  if (opts.provider === "local") {
    const engine = await getLocalEngine(model, opts.onLoadStatus);
    if (opts.onToken) {
      const stream = await engine.chat.completions.create({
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
      messages: [
        { role: "system", content: opts.system },
        { role: "user", content: opts.user },
      ],
      temperature: 0.25,
      max_tokens: opts.maxTokens ?? 512,
    });
    return (res.choices[0]?.message?.content ?? "").trim();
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
