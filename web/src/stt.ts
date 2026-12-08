import { SpeakerTracker } from "./diarize";

export type WhisperModelId =
  | "onnx-community/whisper-tiny.en"
  | "onnx-community/whisper-base.en"
  | "onnx-community/moonshine-base-ONNX";

export interface CaptureCallbacks {
  onStatus: (message: string) => void;
  onProgress: (percent: number | null, label?: string) => void;
  onInterim: (lane: "You" | "Them", speaker: string, text: string) => void;
  onTranscript: (lane: "You" | "Them", speaker: string, text: string, tMs: number) => void;
  onError: (message: string) => void;
}

const TARGET_RATE = 16_000;
const MIN_SAMPLES = 11_200; // ~0.70s minimum speech clip
const MAX_SAMPLES = 112_000; // 7.0s max turn before flush (gives Whisper solid context)
const OVERLAP_SAMPLES = 9_600; // 0.6s tail carry-over when splitting continuous speech
const EDGE_PAD_SAMPLES = 2_400; // 150ms silence padding before & after utterance
const SILENCE_MS = 700;
const MIN_RMS = 0.0065;
const ONSET_FRAMES = 2;
const PREROLL_FRAMES = 4; // ~350-500ms pre-roll before VAD triggers
const MAX_REPEAT_WORDS = 10;

function resampleTo16k(input: Float32Array, fromRate: number): Float32Array {
  if (fromRate === TARGET_RATE) return new Float32Array(input);
  const ratio = fromRate / TARGET_RATE;
  const length = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(length);
  if (ratio < 1) {
    // Linear upsample
    for (let i = 0; i < length; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = input[Math.min(idx, input.length - 1)];
      const b = input[Math.min(idx + 1, input.length - 1)];
      out[i] = a + (b - a) * frac;
    }
    return out;
  }

  // Tent-windowed low-pass downsample to prevent aliasing/jitter on 44.1 kHz & 48 kHz devices.
  const halfWidth = ratio;
  for (let i = 0; i < length; i++) {
    const center = (i + 0.5) * ratio;
    const start = Math.max(0, Math.floor(center - halfWidth));
    const end = Math.min(input.length - 1, Math.ceil(center + halfWidth));
    let acc = 0;
    let wSum = 0;
    for (let j = start; j <= end; j++) {
      const w = 1 - Math.abs(j + 0.5 - center) / halfWidth;
      if (w > 0) {
        acc += input[j] * w;
        wSum += w;
      }
    }
    out[i] = wSum > 0 ? acc / wSum : 0;
  }
  return out;
}

function highPassFrame(
  samples: Float32Array,
  state: { prevIn: number; prevOut: number },
): Float32Array {
  // ~80 Hz DC/rumble removal at 16 kHz (R = 0.968)
  const out = new Float32Array(samples.length);
  let xPrev = state.prevIn;
  let yPrev = state.prevOut;
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i];
    const y = 0.968 * (yPrev + x - xPrev);
    out[i] = y;
    xPrev = x;
    yPrev = y;
  }
  state.prevIn = xPrev;
  state.prevOut = yPrev;
  return out;
}

function calcRms(buf: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
  return Math.sqrt(sum / Math.max(1, buf.length));
}

function calcZcr(buf: Float32Array): number {
  if (buf.length < 2) return 0;
  let crossings = 0;
  for (let i = 1; i < buf.length; i++) {
    if (buf[i - 1] >= 0 !== buf[i] >= 0) crossings++;
  }
  return crossings / (buf.length - 1);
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

function conditionAudioForAsr(samples: Float32Array): Float32Array {
  const rms = calcRms(samples);
  let maxAbs = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > maxAbs) maxAbs = a;
  }

  // Boost quiet mic / speaker audio cleanly without clipping peaks so Whisper's log-mel
  // max-normalization doesn't wash out soft consonants.
  let gain = 1;
  if (rms > 0.005 && rms < 0.09 && maxAbs > 1e-4) {
    gain = Math.min(8, 0.1 / rms, 0.92 / maxAbs);
    if (gain < 1) gain = 1;
  }

  const out = new Float32Array(samples.length + EDGE_PAD_SAMPLES * 2);
  const fade = Math.min(80, Math.floor(samples.length / 4));
  for (let i = 0; i < samples.length; i++) {
    let val = samples[i] * gain;
    if (i < fade) val *= i / fade;
    else if (i >= samples.length - fade) val *= (samples.length - 1 - i) / fade;
    if (val > 0.95) val = 0.95;
    else if (val < -0.95) val = -0.95;
    out[EDGE_PAD_SAMPLES + i] = val;
  }
  return out;
}

function normWords(text: string): string[] {
  return text
    .split(/\s+/)
    .map((w) => w.toLowerCase().replace(/[^a-z0-9]/g, ""))
    .filter(Boolean);
}

function stripOverlapRepeat(previous: string, text: string): string | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  if (!previous) return trimmed;

  const rawWords = trimmed.split(/\s+/);
  const prevNorm = normWords(previous);
  const newNorm = normWords(trimmed);
  const reach = Math.min(MAX_REPEAT_WORDS, prevNorm.length, newNorm.length);

  let repeated = 0;
  for (let len = reach; len >= 1; len--) {
    let match = true;
    for (let k = 0; k < len; k++) {
      if (prevNorm[prevNorm.length - len + k] !== newNorm[k]) {
        match = false;
        break;
      }
    }
    if (match) {
      repeated = len;
      break;
    }
  }

  if (repeated === 0) return trimmed;

  let skipped = 0;
  const rest: string[] = [];
  for (const w of rawWords) {
    if (skipped < repeated && normWords(w).length > 0) {
      skipped++;
      continue;
    }
    if (skipped >= repeated) rest.push(w);
  }
  const joined = rest.join(" ").trim();
  return joined || null;
}

function isHallucination(text: string, rms: number, durationMs: number): boolean {
  const cleaned = text.trim();
  if (!cleaned) return true;
  const lower = cleaned.toLowerCase();
  if (
    lower === "[blank_audio]" ||
    lower === "(blank audio)" ||
    lower === "you" ||
    /^(\[[^\]]+\]|\([^)]+\)|♪+|[.\s,!?-]+)$/.test(lower)
  ) {
    return true;
  }
  if (
    durationMs < 1300 &&
    rms < 0.022 &&
    (lower === "thank you." ||
      lower === "thank you" ||
      lower === "thanks for watching." ||
      lower === "bye.")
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
  onsetStreak: number;
  noiseRms: number;
  peeked: boolean;
  hp: { prevIn: number; prevOut: number };
  tracker: SpeakerTracker;
  lastOverlapRaw: string;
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
        this.cb.onStatus("Listening live (offline browser ASR + speaker separation ready)");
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

    let ctx: AudioContext;
    try {
      ctx = new AudioContext({ sampleRate: TARGET_RATE });
    } catch {
      ctx = new AudioContext();
    }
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
    const frameSize = ctx.sampleRate <= 24_000 ? 2048 : 4096;
    const processor = ctx.createScriptProcessor(frameSize, 1, 1);
    const silentGain = ctx.createGain();
    silentGain.gain.value = 0;

    const state: LaneBuffer = {
      preroll: [],
      chunks: [],
      samples: 0,
      lastVoiceAt: 0,
      speaking: false,
      onsetStreak: 0,
      noiseRms: 0.004,
      peeked: false,
      hp: { prevIn: 0, prevOut: 0 },
      tracker: new SpeakerTracker(lane),
      lastOverlapRaw: "",
    };

    const flush = (keepOverlap: boolean) => {
      if (state.samples < MIN_SAMPLES) {
        state.chunks = [];
        state.samples = 0;
        state.peeked = false;
        state.onsetStreak = 0;
        if (!keepOverlap) state.lastOverlapRaw = "";
        if (state.speaking) {
          state.speaking = false;
          this.cb.onInterim(lane, lane, "");
        }
        return;
      }
      const merged = mergeChunks(state.chunks, state.samples);
      const rawRms = calcRms(merged);
      const durationMs = Math.round((merged.length / TARGET_RATE) * 1000);
      const speaker = state.tracker.identify(merged);
      const conditioned = conditionAudioForAsr(merged);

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
        state.onsetStreak = 0;
        state.peeked = false;
      }

      this.enqueueTranscription(
        conditioned,
        lane,
        speaker,
        Date.now() - this.startedAt,
        rawRms,
        durationMs,
        state,
        keepOverlap,
      );
    };

    processor.onaudioprocess = (event: AudioProcessingEvent) => {
      if (this.stopped) return;
      const input = event.inputBuffer.getChannelData(0);
      const down = highPassFrame(resampleTo16k(input, ctx.sampleRate), state.hp);
      const rms = calcRms(down);
      const zcr = calcZcr(down);
      const now = Date.now();
      const speechBandOk = zcr >= 0.008 && zcr <= 0.45;
      const threshold = Math.max(MIN_RMS, state.noiseRms * 2.4);
      const isVoice = rms >= threshold && speechBandOk;

      if (!state.speaking) {
        state.preroll.push(down);
        if (state.preroll.length > PREROLL_FRAMES) state.preroll.shift();

        if (isVoice) {
          state.onsetStreak++;
          if (state.onsetStreak >= ONSET_FRAMES) {
            state.speaking = true;
            state.lastVoiceAt = now;
            for (const pre of state.preroll) {
              state.chunks.push(pre);
              state.samples += pre.length;
            }
            state.preroll = [];
            this.cb.onInterim(lane, lane, "speaking…");
          }
        } else {
          state.onsetStreak = 0;
          const alpha = rms < state.noiseRms ? 0.14 : 0.03;
          state.noiseRms = Math.min(0.025, Math.max(0.002, state.noiseRms * (1 - alpha) + rms * alpha));
        }
        return;
      }

      state.chunks.push(down);
      state.samples += down.length;

      if (isVoice) {
        state.lastVoiceAt = now;
        if (!state.peeked && state.samples >= 16_000) {
          state.peeked = true;
          const preview = mergeChunks(state.chunks, state.samples);
          const guess = state.tracker.peekLabel(preview);
          this.cb.onInterim(lane, guess, "speaking…");
        }
        if (state.samples >= MAX_SAMPLES) {
          flush(true);
        }
      } else if (now - state.lastVoiceAt >= SILENCE_MS) {
        flush(false);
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
    rawRms: number,
    durationMs: number,
    state: LaneBuffer,
    continuedIntoNext: boolean,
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
            if (msg.type === "result" && msg.text && !isHallucination(msg.text, rawRms, durationMs)) {
              const deduped = state.lastOverlapRaw
                ? stripOverlapRepeat(state.lastOverlapRaw, msg.text)
                : msg.text.trim();
              state.lastOverlapRaw = continuedIntoNext ? msg.text.trim() : "";
              this.cb.onInterim(lane, speaker, "");
              if (deduped) {
                this.cb.onTranscript(lane, speaker, deduped, tMs);
              }
            } else if (msg.type === "error" && msg.message) {
              state.lastOverlapRaw = continuedIntoNext ? state.lastOverlapRaw : "";
              this.cb.onInterim(lane, speaker, "");
              this.cb.onError(msg.message);
            } else {
              if (!continuedIntoNext) state.lastOverlapRaw = "";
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
