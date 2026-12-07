import { env, pipeline } from "@huggingface/transformers";

env.allowLocalModels = false;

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

async function supportsWebGpu(): Promise<boolean> {
  try {
    const nav = navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } };
    if (!nav.gpu) return false;
    const adapter = await nav.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function ensurePipeline(modelId: string): Promise<AsrPipeline> {
  if (extractor && loadedModelId === modelId) return extractor;
  if (loadingPromise && loadedModelId === modelId) return loadingPromise;

  loadedModelId = modelId;
  loadingPromise = (async () => {
    const useGpu = await supportsWebGpu();
    ctx.postMessage({
      type: "status",
      message: `Loading Whisper (${modelId}) via ${useGpu ? "WebGPU" : "WASM"}…`,
    });

    const loaded = (await pipeline("automatic-speech-recognition", modelId, {
      device: useGpu ? "webgpu" : "wasm",
      dtype: useGpu
        ? { encoder_model: "fp32", decoder_model_merged: "q4" }
        : "q8",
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
    ctx.postMessage({ type: "ready", modelId, backend: useGpu ? "WebGPU" : "WASM" });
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
      const output = await asr(data.audio, {
        return_timestamps: false,
      });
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
