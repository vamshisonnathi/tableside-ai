export type WhisperModelId = "onnx-community/whisper-tiny.en" | "onnx-community/whisper-base.en";

export interface CaptureCallbacks {
  onStatus: (message: string) => void;
  onProgress: (percent: number | null, label?: string) => void;
  onInterim: (lane: "You" | "Them", text: string) => void;
  onTranscript: (lane: "You" | "Them", text: string, tMs: number) => void;
  onError: (message: string) => void;
}

const TARGET_RATE = 16_000;
const MIN_SAMPLES = 8_000; // 0.5s
const MAX_SAMPLES = 56_000; // 3.5s
const SILENCE_MS = 500;
const RMS_THRESHOLD = 0.012;

function downsample(input: Float32Array, fromRate: number): Float32Array {
  if (fromRate === TARGET_RATE) return input;
  const ratio = fromRate / TARGET_RATE;
  const length = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += input[j];
    out[i] = sum / Math.max(1, end - start);
  }
  return out;
}

function calcRms(buf: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
  return Math.sqrt(sum / Math.max(1, buf.length));
}

function isHallucination(text: string): boolean {
  const cleaned = text.trim();
  if (!cleaned) return true;
  const lower = cleaned.toLowerCase();
  if (
    lower === "[blank_audio]" ||
    lower === "(blank audio)" ||
    lower === "you" ||
    /^(\[[^\]]+\]|\([^)]+\)|♪+)$/.test(lower)
  ) {
    return true;
  }
  return false;
}

interface LaneBuffer {
  chunks: Float32Array[];
  samples: number;
  lastVoiceAt: number;
  speaking: boolean;
}

export class BrowserSpeechSession {
  private worker: Worker;
  private audioCtx: AudioContext | null = null;
  private streams: MediaStream[] = [];
  private processors: ScriptProcessorNode[] = [];
  private startedAt = 0;
  private nextJobId = 1;
  private queue: Promise<void> = Promise.resolve();
  private stopped = false;

  constructor(private modelId: WhisperModelId, private cb: CaptureCallbacks) {
    this.worker = new Worker(new URL("./whisperWorker.ts", import.meta.url), {
      type: "module",
    });
    this.worker.onmessage = (ev: MessageEvent) => {
      const msg = ev.data as {
        type: string;
        percent?: number;
        file?: string;
        message?: string;
        backend?: string;
      };
      if (msg.type === "status" && msg.message) {
        this.cb.onStatus(msg.message);
      } else if (msg.type === "progress" && typeof msg.percent === "number") {
        this.cb.onProgress(msg.percent, msg.file);
      } else if (msg.type === "ready") {
        this.cb.onProgress(null);
        this.cb.onStatus(`Listening live (${msg.backend ?? "Browser"} Whisper ready)`);
      } else if (msg.type === "error" && msg.message) {
        this.cb.onError(msg.message);
      }
    };
  }

  preload(): void {
    this.worker.postMessage({ type: "init", modelId: this.modelId });
  }

  async start(includeCallTabAudio: boolean): Promise<{ micOk: boolean; tabOk: boolean }> {
    this.stopped = false;
    this.startedAt = Date.now();
    this.preload();

    const micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
    });
    this.streams.push(micStream);

    let tabStream: MediaStream | null = null;
    if (includeCallTabAudio) {
      try {
        const display = await navigator.mediaDevices.getDisplayMedia({
          video: true,
          audio: { echoCancellation: false, noiseSuppression: false } as MediaTrackConstraints,
        });
        // Never keep screen video — immediately stop video tracks and keep only audio.
        for (const vTrack of display.getVideoTracks()) vTrack.stop();
        if (display.getAudioTracks().length > 0) {
          tabStream = new MediaStream(display.getAudioTracks());
          this.streams.push(tabStream);
        } else {
          this.cb.onStatus(
            "No audio track shared — check 'Share tab audio' in browser picker. Continuing with Mic.",
          );
        }
      } catch (err) {
        this.cb.onStatus(
          `Tab audio skipped (${err instanceof Error ? err.message : "cancelled"}). Continuing with Mic.`,
        );
      }
    }

    const ctx = new AudioContext();
    this.audioCtx = ctx;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    this.attachStream(ctx, micStream, "You");
    if (tabStream) {
      this.attachStream(ctx, tabStream, "Them");
    }

    return { micOk: true, tabOk: Boolean(tabStream) };
  }

  private attachStream(ctx: AudioContext, stream: MediaStream, lane: "You" | "Them") {
    const source = ctx.createMediaStreamSource(stream);
    const processor = ctx.createScriptProcessor(4096, 1, 1);
    const silentGain = ctx.createGain();
    silentGain.gain.value = 0;

    const state: LaneBuffer = {
      chunks: [],
      samples: 0,
      lastVoiceAt: 0,
      speaking: false,
    };

    const flush = () => {
      if (state.samples < MIN_SAMPLES) {
        state.chunks = [];
        state.samples = 0;
        if (state.speaking) {
          state.speaking = false;
          this.cb.onInterim(lane, "");
        }
        return;
      }
      const merged = new Float32Array(state.samples);
      let offset = 0;
      for (const c of state.chunks) {
        merged.set(c, offset);
        offset += c.length;
      }
      state.chunks = [];
      state.samples = 0;
      state.speaking = false;
      this.enqueueTranscription(merged, lane, Date.now() - this.startedAt);
    };

    processor.onaudioprocess = (event: AudioProcessingEvent) => {
      if (this.stopped) return;
      const input = event.inputBuffer.getChannelData(0);
      const down = downsample(input, ctx.sampleRate);
      const rms = calcRms(down);
      const now = Date.now();

      if (rms >= RMS_THRESHOLD) {
        state.lastVoiceAt = now;
        if (!state.speaking) {
          state.speaking = true;
          this.cb.onInterim(lane, "speaking…");
        }
        state.chunks.push(down);
        state.samples += down.length;
        if (state.samples >= MAX_SAMPLES) flush();
      } else if (state.speaking) {
        state.chunks.push(down);
        state.samples += down.length;
        if (now - state.lastVoiceAt >= SILENCE_MS) {
          flush();
        }
      }
    };

    source.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(ctx.destination);
    this.processors.push(processor);
  }

  private enqueueTranscription(audio: Float32Array, lane: "You" | "Them", tMs: number) {
    this.queue = this.queue.then(
      () =>
        new Promise<void>((resolve) => {
          if (this.stopped) {
            resolve();
            return;
          }
          const jobId = this.nextJobId++;
          const handler = (ev: MessageEvent) => {
            const msg = ev.data as { type: string; id?: number; text?: string; message?: string };
            if (msg.id !== jobId) return;
            this.worker.removeEventListener("message", handler);
            if (msg.type === "result" && msg.text && !isHallucination(msg.text)) {
              this.cb.onInterim(lane, "");
              this.cb.onTranscript(lane, msg.text, tMs);
            } else if (msg.type === "error" && msg.message) {
              this.cb.onInterim(lane, "");
              this.cb.onError(msg.message);
            } else {
              this.cb.onInterim(lane, "");
            }
            resolve();
          };
          this.worker.addEventListener("message", handler);
          this.worker.postMessage(
            { type: "transcribe", id: jobId, modelId: this.modelId, audio, lane },
            [audio.buffer],
          );
        }),
    );
  }

  stop(): void {
    this.stopped = true;
    for (const p of this.processors) {
      p.disconnect();
    }
    this.processors = [];
    for (const stream of this.streams) {
      for (const track of stream.getTracks()) track.stop();
    }
    this.streams = [];
    if (this.audioCtx) {
      this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    this.worker.terminate();
  }
}
