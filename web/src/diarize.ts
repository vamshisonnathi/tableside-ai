const SAMPLE_RATE = 16_000;
const FRAME_LEN = 400; // 25 ms
const HOP_LEN = 160; // 10 ms
const NUM_MEL_BANDS = 20;
const NUM_MFCC = 8; // c1..c8 vocal-tract timbre
const MAX_SPEAKERS = 6;
const MIN_VOICED_FRAMES = 10;
const NEW_SPEAKER_MIN_FRAMES = 14;
const VOICED_FLOOR_DBFS = -48.0;
const MATCH_THRESHOLD = 0.72;
const CENTROID_UPDATE_THRESHOLD = 0.82;
const EMA_ALPHA = 0.16;

interface VoicePrint {
  mfcc: Float32Array;
  f0Hz: number | null;
  voicedFrames: number;
}

interface Cluster {
  label: string;
  anchorMfcc: Float32Array;
  mfcc: Float32Array;
  f0Hz: number | null;
}

function rmsDbfs(samples: Float32Array, start: number, len: number): number {
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const s = samples[start + i];
    sum += s * s;
  }
  const rms = Math.sqrt(sum / Math.max(1, len));
  return rms <= 1e-6 ? -120 : 20 * Math.log10(rms);
}

function zeroCrossingRate(samples: Float32Array, start: number, len: number): number {
  if (len < 2) return 0;
  let crossings = 0;
  for (let i = 1; i < len; i++) {
    if (samples[start + i - 1] >= 0 !== samples[start + i] >= 0) {
      crossings++;
    }
  }
  return crossings / (len - 1);
}

function estimateF0Smoothed(samples: Float32Array, start: number): number | null {
  const smooth = new Float32Array(FRAME_LEN);
  smooth[0] = samples[start];
  for (let i = 1; i < FRAME_LEN - 1; i++) {
    smooth[i] =
      0.25 * samples[start + i - 1] + 0.5 * samples[start + i] + 0.25 * samples[start + i + 1];
  }
  smooth[FRAME_LEN - 1] = samples[start + FRAME_LEN - 1];

  const minLag = 46; // ~348 Hz
  const maxLag = 210; // ~76 Hz
  const win = FRAME_LEN - maxLag;

  let baseEnergy = 0;
  for (let i = 0; i < win; i++) baseEnergy += smooth[i] * smooth[i];
  if (baseEnergy < 1e-6) return null;

  const corrs = new Float32Array(maxLag + 1);
  let bestCorr = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let cross = 0;
    let shiftedEnergy = 0;
    for (let i = 0; i < win; i++) {
      const a = smooth[i];
      const b = smooth[i + lag];
      cross += a * b;
      shiftedEnergy += b * b;
    }
    const denom = Math.sqrt(baseEnergy * shiftedEnergy);
    if (denom > 1e-6) {
      const corr = cross / denom;
      corrs[lag] = corr;
      if (corr > bestCorr) bestCorr = corr;
    }
  }

  if (bestCorr < 0.48) return null;
  const threshold = Math.max(bestCorr * 0.92, 0.48);
  for (let lag = minLag + 1; lag < maxLag; lag++) {
    const c = corrs[lag];
    if (c >= threshold && c >= corrs[lag - 1] && c >= corrs[lag + 1]) {
      return SAMPLE_RATE / lag;
    }
  }
  return null;
}

function l2Normalize(vec: Float32Array): void {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) normSq += vec[i] * vec[i];
  const norm = Math.sqrt(normSq);
  if (norm > 1e-6) {
    for (let i = 0; i < vec.length; i++) vec[i] /= norm;
  }
}

function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return Math.max(-1, Math.min(1, dot));
}

class MfccExtractor {
  private hann = new Float32Array(FRAME_LEN);
  private cosLut: Float32Array[] = [];
  private sinLut: Float32Array[] = [];
  private bandWeights: [number, number][][] = [];
  private dctLut: Float32Array[] = [];

  constructor() {
    for (let n = 0; n < FRAME_LEN; n++) {
      this.hann[n] = 0.5 * (1 - Math.cos((2 * Math.PI * n) / (FRAME_LEN - 1)));
    }
    const minBin = 3;
    const maxBin = 96;
    for (let k = minBin; k <= maxBin; k++) {
      const step = (2 * Math.PI * k) / FRAME_LEN;
      const c = new Float32Array(FRAME_LEN);
      const s = new Float32Array(FRAME_LEN);
      for (let n = 0; n < FRAME_LEN; n++) {
        c[n] = Math.cos(step * n);
        s[n] = Math.sin(step * n);
      }
      this.cosLut.push(c);
      this.sinLut.push(s);
    }

    const hzToMel = (hz: number) => 2595 * Math.log10(1 + hz / 700);
    const melToHz = (mel: number) => 700 * (Math.pow(10, mel / 2595) - 1);
    const lowMel = hzToMel(120);
    const highMel = hzToMel(3800);
    const points: number[] = [];
    for (let i = 0; i <= NUM_MEL_BANDS + 1; i++) {
      const mel = lowMel + ((highMel - lowMel) * i) / (NUM_MEL_BANDS + 1);
      points.push((melToHz(mel) * FRAME_LEN) / SAMPLE_RATE);
    }

    for (let band = 0; band < NUM_MEL_BANDS; band++) {
      const left = points[band];
      const center = points[band + 1];
      const right = points[band + 2];
      const weights: [number, number][] = [];
      for (let bin = minBin; bin <= maxBin; bin++) {
        let w = 0;
        if (bin >= left && bin <= center) {
          w = (bin - left) / Math.max(center - left, 1e-3);
        } else if (bin > center && bin <= right) {
          w = (right - bin) / Math.max(right - center, 1e-3);
        }
        if (w > 0) weights.push([bin - minBin, w]);
      }
      this.bandWeights.push(weights);
    }

    const scale = Math.sqrt(2 / NUM_MEL_BANDS);
    for (let m = 1; m <= NUM_MFCC; m++) {
      const row = new Float32Array(NUM_MEL_BANDS);
      for (let b = 0; b < NUM_MEL_BANDS; b++) {
        row[b] = scale * Math.cos((Math.PI * m * (b + 0.5)) / NUM_MEL_BANDS);
      }
      this.dctLut.push(row);
    }
  }

  extract(samples: Float32Array): VoicePrint | null {
    if (samples.length < FRAME_LEN) return null;

    const mfccSum = new Float32Array(NUM_MFCC);
    const frameBuf = new Float32Array(FRAME_LEN);
    const binMag = new Float32Array(this.cosLut.length);
    const logMel = new Float32Array(NUM_MEL_BANDS);
    const pitches: number[] = [];
    let voicedFrames = 0;

    for (let start = 0; start + FRAME_LEN <= samples.length; start += HOP_LEN) {
      if (rmsDbfs(samples, start, FRAME_LEN) < VOICED_FLOOR_DBFS) continue;
      const zcr = zeroCrossingRate(samples, start, FRAME_LEN);
      if (zcr < 0.01 || zcr > 0.4) continue;

      const f0 = estimateF0Smoothed(samples, start);
      if (f0 !== null) pitches.push(f0);

      frameBuf[0] = samples[start] * this.hann[0];
      for (let i = 1; i < FRAME_LEN; i++) {
        frameBuf[i] = (samples[start + i] - 0.97 * samples[start + i - 1]) * this.hann[i];
      }

      for (let idx = 0; idx < this.cosLut.length; idx++) {
        const cosRow = this.cosLut[idx];
        const sinRow = this.sinLut[idx];
        let re = 0;
        let im = 0;
        for (let i = 0; i < FRAME_LEN; i++) {
          re += frameBuf[i] * cosRow[i];
          im -= frameBuf[i] * sinRow[i];
        }
        binMag[idx] = re * re + im * im;
      }

      for (let b = 0; b < NUM_MEL_BANDS; b++) {
        let energy = 1e-6;
        for (const [binIdx, weight] of this.bandWeights[b]) {
          energy += binMag[binIdx] * weight;
        }
        logMel[b] = Math.log(energy);
      }

      for (let m = 0; m < NUM_MFCC; m++) {
        const row = this.dctLut[m];
        let coeff = 0;
        for (let b = 0; b < NUM_MEL_BANDS; b++) coeff += logMel[b] * row[b];
        mfccSum[m] += coeff;
      }
      voicedFrames++;
    }

    if (voicedFrames < MIN_VOICED_FRAMES) return null;
    const mfcc = new Float32Array(NUM_MFCC);
    for (let m = 0; m < NUM_MFCC; m++) mfcc[m] = mfccSum[m] / voicedFrames;
    l2Normalize(mfcc);

    let f0Hz: number | null = null;
    if (pitches.length >= 3) {
      pitches.sort((a, b) => a - b);
      f0Hz = pitches[Math.floor(pitches.length / 2)];
    }
    return { mfcc, f0Hz, voicedFrames };
  }
}

export class SpeakerTracker {
  private clusters: Cluster[] = [];
  private lastLabel: string;
  private extractor = new MfccExtractor();

  constructor(private lane: "You" | "Them") {
    this.lastLabel = lane;
  }

  private labelFor(idx: number): string {
    if (this.lane === "You") return idx === 0 ? "You" : `Speaker ${idx + 1}`;
    return idx === 0 ? "Them" : `Them ${idx + 1}`;
  }

  private similarity(print: VoicePrint, cluster: Cluster): number {
    const runningSim = cosine(print.mfcc, cluster.mfcc);
    const anchorSim = cosine(print.mfcc, cluster.anchorMfcc);
    const timbre = 0.65 * runningSim + 0.35 * anchorSim;
    let pitchPenalty = 0;
    if (print.f0Hz && cluster.f0Hz && print.f0Hz > 0 && cluster.f0Hz > 0) {
      pitchPenalty = Math.abs(Math.log(print.f0Hz / cluster.f0Hz)) * 0.85;
    }
    return timbre - pitchPenalty;
  }

  private bestMatch(print: VoicePrint): { idx: number; score: number } {
    let bestIdx = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < this.clusters.length; i++) {
      const score = this.similarity(print, this.clusters[i]);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    return { idx: bestIdx, score: bestScore };
  }

  identify(samples: Float32Array): string {
    const print = this.extractor.extract(samples);
    if (!print) return this.lastLabel;

    if (this.clusters.length === 0) {
      const label = this.labelFor(0);
      this.clusters.push({
        label,
        anchorMfcc: new Float32Array(print.mfcc),
        mfcc: new Float32Array(print.mfcc),
        f0Hz: print.f0Hz,
      });
      this.lastLabel = label;
      return label;
    }

    const { idx, score } = this.bestMatch(print);
    if (
      score >= MATCH_THRESHOLD ||
      this.clusters.length >= MAX_SPEAKERS ||
      print.voicedFrames < NEW_SPEAKER_MIN_FRAMES
    ) {
      const cluster = this.clusters[idx];
      if (score >= CENTROID_UPDATE_THRESHOLD && print.voicedFrames >= NEW_SPEAKER_MIN_FRAMES) {
        for (let i = 0; i < NUM_MFCC; i++) {
          cluster.mfcc[i] = cluster.mfcc[i] * (1 - EMA_ALPHA) + print.mfcc[i] * EMA_ALPHA;
        }
        l2Normalize(cluster.mfcc);
        if (print.f0Hz !== null) {
          cluster.f0Hz =
            cluster.f0Hz === null
              ? print.f0Hz
              : cluster.f0Hz * (1 - EMA_ALPHA) + print.f0Hz * EMA_ALPHA;
        }
      }
      this.lastLabel = cluster.label;
      return this.lastLabel;
    }

    const label = this.labelFor(this.clusters.length);
    this.clusters.push({
      label,
      anchorMfcc: new Float32Array(print.mfcc),
      mfcc: new Float32Array(print.mfcc),
      f0Hz: print.f0Hz,
    });
    this.lastLabel = label;
    return label;
  }

  peekLabel(samples: Float32Array): string {
    if (this.clusters.length === 0) return this.lastLabel;
    const print = this.extractor.extract(samples);
    if (!print) return this.lastLabel;
    const { idx, score } = this.bestMatch(print);
    if (
      score >= MATCH_THRESHOLD ||
      this.clusters.length >= MAX_SPEAKERS ||
      print.voicedFrames < NEW_SPEAKER_MIN_FRAMES
    ) {
      return this.clusters[idx].label;
    }
    return this.labelFor(this.clusters.length);
  }
}
