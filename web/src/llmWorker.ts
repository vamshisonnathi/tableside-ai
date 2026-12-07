import { env, pipeline, TextStreamer, type TextGenerationPipeline } from "@huggingface/transformers";

env.allowLocalModels = false;
if (env.backends?.onnx?.wasm) {
  const isolated = typeof self !== "undefined" && Boolean((self as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  const cores = typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
  env.backends.onnx.wasm.numThreads = isolated ? Math.min(4, Math.max(2, cores - 1)) : 1;
}

const WASM_MODEL_ID = "onnx-community/Qwen2.5-0.5B-Instruct";

let generator: TextGenerationPipeline | null = null;
let loadingPromise: Promise<TextGenerationPipeline> | null = null;

const ctx = self as unknown as {
  postMessage: (msg: unknown) => void;
  onmessage: ((ev: MessageEvent) => void) | null;
};

async function ensureGenerator(): Promise<TextGenerationPipeline> {
  if (generator) return generator;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    ctx.postMessage({
      type: "status",
      message: `Loading offline CPU model (${WASM_MODEL_ID}, ~350 MB once)…`,
    });

    const pipe = (await pipeline("text-generation", WASM_MODEL_ID, {
      device: "wasm",
      dtype: "q4",
      progress_callback: (info: { status?: string; file?: string; progress?: number }) => {
        if (info.status === "progress" && typeof info.progress === "number") {
          ctx.postMessage({
            type: "progress",
            file: info.file ?? WASM_MODEL_ID,
            percent: Math.round(info.progress),
          });
        }
      },
    })) as unknown as TextGenerationPipeline;

    generator = pipe;
    ctx.postMessage({ type: "ready", modelId: WASM_MODEL_ID });
    return pipe;
  })();

  try {
    return await loadingPromise;
  } catch (err) {
    loadingPromise = null;
    throw err;
  }
}

ctx.onmessage = async (event: MessageEvent) => {
  const data = event.data as
    | { type: "init" }
    | { type: "generate"; id: number; system: string; user: string; maxTokens?: number };

  if (data.type === "init") {
    try {
      await ensureGenerator();
    } catch (err) {
      ctx.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (data.type === "generate") {
    try {
      const pipe = await ensureGenerator();
      let full = "";
      const streamer = new TextStreamer(pipe.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (token: string) => {
          if (token) {
            full += token;
            ctx.postMessage({ type: "delta", id: data.id, delta: token, full });
          }
        },
      });

      const messages = [
        { role: "system" as const, content: data.system },
        { role: "user" as const, content: data.user },
      ];

      const output = await pipe(messages, {
        max_new_tokens: Math.min(data.maxTokens ?? 75, 85),
        do_sample: false,
        streamer,
      });

      const chat = output?.[0]?.generated_text;
      const lastMsg =
        Array.isArray(chat) && chat.length > 0 ? chat[chat.length - 1]?.content ?? full : full;
      ctx.postMessage({ type: "result", id: data.id, text: String(lastMsg).trim() });
    } catch (err) {
      ctx.postMessage({
        type: "error",
        id: data.id,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
