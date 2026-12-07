import { SpeakerTracker } from "./diarize";

export type WhisperModelId = "onnx-community/whisper-tiny.en" | "onnx-community/whisper-base.en";

export interface CaptureCallbacks {
  onStatus: (message: string) => void;
  onProgress: (percent: number | null, label?: string) => void;
  onInterim: (lane: "You" | "Them", speaker: string, text: string) => void;
  onTranscript: (lane: "You" | "Them", speaker: string, text: string, tMs: number) => void;
  onError: (message: string) => void;
}

const TARGET_RATE = 16_000;
const MIN_SAMPLES = 7_200; // ~0.45s
const MAX_SAMPLES = 64_000; // 4.0s max turn before flush
const OVERLAP_SAMPLES = 6_400; // 0.4s tail carry-over so boundary words aren't dropped
const SILENCE_MS = 520;
const RMS_THRESHOLD = 0.0055; // catches both close mic and laptop speaker audio
const PREROLL_FRAMES = 3; // ~300ms pre-roll before VAD triggers

function downsample(input: Float32Array, fromRate: number): Float32Array {
  if (fromRate === TARGET_RATE) return new Float32Array(input);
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

function mergeChunks(chunks: Float32Array[], totalSamples: number): Float32Array {
  const merged = new Float32Array(totalSamples);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }
  return merged;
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
  preroll: Float32Array[];
  chunks: Float32Array[];
  samples: number;
  lastVoiceAt: number;
  speaking: boolean;
  peeked: boolean;
  tracker: SpeakerTracker;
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
        this.cb.onStatus("Listening live (offline browser Whisper + speaker separation ready)");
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

    // Disable browser echo cancellation / noise suppression in Mic-only mode so voices coming
    // from laptop speakers aren't filtered out and single-mic diarization can separate speakers.
    const micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: includeCallTabAudio,
        noiseSuppression: includeCallTabAudio,
        autoGainControl: true,
        channelCount: 1,
      },
    });
    this.streams.push(micStream);

    let tabStream: MediaStream | null = null;
    if (includeCallTabAudio) {
      try {
        const display = await navigator.mediaDevices.getDisplayMedia({
          video: true,
          audio: { echoCancellation: false, noiseSuppression: false } as MediaTrackConstraints,
        });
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
      preroll: [],
      chunks: [],
      samples: 0,
      lastVoiceAt: 0,
      speaking: false,
      peeked: false,
      tracker: new SpeakerTracker(lane),
    };

    const flush = (keepOverlap: boolean) => {
      if (state.samples < MIN_SAMPLES) {
        state.chunks = [];
        state.samples = 0;
        state.peeked = false;
        if (state.speaking) {
          state.speaking = false;
          this.cb.onInterim(lane, lane, "");
        }
        return;
      }
      const merged = mergeChunks(state.chunks, state.samples);
      if (keepOverlap && merged.length > OVERLAP_SAMPLES) {
        const tail = merged.slice(merged.length - OVERLAP_SAMPLES);
        state.chunks = [tail];
        state.samples = tail.length;
        state.speaking = true;
        state.peeked = false;
      } else {
        state.chunks = [];
        state.samples = 0;
        state.speaking = false;
        state.peeked = false;
      }

      const speaker = state.tracker.identify(merged);
      this.enqueueTranscription(merged, lane, speaker, Date.now() - this.startedAt);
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
          for (const pre of state.preroll) {
            state.chunks.push(pre);
            state.samples += pre.length;
          }
          state.preroll = [];
          this.cb.onInterim(lane, lane, "speaking…");
        }
        state.chunks.push(down);
        state.samples += down.length;

        if (!state.peeked && state.samples >= 16_000) {
          state.peeked = true;
          const preview = mergeChunks(state.chunks, state.samples);
          const guess = state.tracker.peekLabel(preview);
          this.cb.onInterim(lane, guess, "speaking…");
        }
        if (state.samples >= MAX_SAMPLES) {
          flush(true);
        }
      } else if (state.speaking) {
        state.chunks.push(down);
        state.samples += down.length;
        if (now - state.lastVoiceAt >= SILENCE_MS) {
          flush(false);
        }
      } else {
        state.preroll.push(down);
        if (state.preroll.length > PREROLL_FRAMES) state.preroll.shift();
      }
    };

    source.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(ctx.destination);
    this.processors.push(processor);
  }

  private enqueueTranscription(
    audio: Float32Array,
    lane: "You" | "Them",
    speaker: string,
    tMs: number,
  ) {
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
              this.cb.onInterim(lane, speaker, "");
              this.cb.onTranscript(lane, speaker, msg.text, tMs);
            } else if (msg.type === "error" && msg.message) {
              this.cb.onInterim(lane, speaker, "");
              this.cb.onError(msg.message);
            } else {
              this.cb.onInterim(lane, speaker, "");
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
