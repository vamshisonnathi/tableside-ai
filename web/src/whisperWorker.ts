import { env, pipeline } from "@huggingface/transformers";

env.allowLocalModels = false;
if (env.backends?.onnx?.wasm) {
  const isolated = typeof self !== "undefined" && Boolean((self as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  const cores = typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
  env.backends.onnx.wasm.numThreads = isolated ? Math.min(4, Math.max(2, Math.floor(cores / 2))) : 1;
}

type AsrPipeline = (
  audio: Float32Array,
  options?: Record<string, unknown>,
) => Promise<{ text?: string } | { text?: string }[]>;

let extractor: AsrPipeline | null = null;
let loadedModelId = "";
let loadingPromise: Promise<AsrPipeline> | null = null;

const ctx = self as unknown as {
  postMessage: (msg: unknown) => void;
  onmessage: ((ev: MessageEvent) => void) | null;
};

async function ensurePipeline(modelId: string): Promise<AsrPipeline> {
  if (extractor && loadedModelId === modelId) return extractor;
  if (loadingPromise && loadedModelId === modelId) return loadingPromise;

  loadedModelId = modelId;
  loadingPromise = (async () => {
    // Run ASR on WASM in a dedicated worker so 100% of WebGPU VRAM stays free for
    // WebLLM (Qwen 2.5), preventing WebGPU device-lost / ModelNotLoaded errors during calls.
    // Keep the acoustic encoder at fp32 while quantizing the merged decoder to q8: q8 encoder
    // quantization noticeably degrades mel-feature fidelity and causes wrong-word transcriptions.
    ctx.postMessage({
      type: "status",
      message: `Loading offline speech model (${modelId})…`,
    });

    const loaded = (await pipeline("automatic-speech-recognition", modelId, {
      device: "wasm",
      dtype: {
        encoder_model: "fp32",
        decoder_model_merged: "q8",
      } as unknown as "q8",
      progress_callback: (info: { status?: string; file?: string; progress?: number }) => {
        if (info.status === "progress" && typeof info.progress === "number") {
          ctx.postMessage({
            type: "progress",
            file: info.file ?? modelId,
            percent: Math.round(info.progress),
          });
        }
      },
    })) as unknown as AsrPipeline;

    extractor = loaded;
    ctx.postMessage({ type: "ready", modelId, backend: "Browser WASM" });
    return loaded;
  })();

  try {
    return await loadingPromise;
  } catch (err) {
    loadedModelId = "";
    loadingPromise = null;
    throw err;
  }
}

ctx.onmessage = async (event: MessageEvent) => {
  const data = event.data as
    | { type: "init"; modelId?: string }
    | { type: "transcribe"; id: number; modelId: string; audio: Float32Array; lane: "You" | "Them" };

  if (data.type === "init") {
    try {
      await ensurePipeline(data.modelId ?? "onnx-community/whisper-base.en");
    } catch (err) {
      ctx.postMessage({ type: "error", message: err instanceof Error ? err.message : String(err) });
    }
    return;
  }

  if (data.type === "transcribe") {
    try {
      const asr = await ensurePipeline(data.modelId);
      const isMoonshine = data.modelId.toLowerCase().includes("moonshine");
      const options: Record<string, unknown> = isMoonshine
        ? { no_repeat_ngram_size: 3 }
        : {
            language: "english",
            task: "transcribe",
            return_timestamps: false,
            no_repeat_ngram_size: 3,
          };
      const output = await asr(data.audio, options);
      const text = Array.isArray(output) ? output.map((o) => o.text ?? "").join(" ") : (output.text ?? "");
      ctx.postMessage({ type: "result", id: data.id, text: text.trim(), lane: data.lane });
    } catch (err) {
      ctx.postMessage({
        type: "error",
        id: data.id,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
