/**
 * Whisper transcription using only ONNX Runtime (no @huggingface/transformers).
 *
 * Loads encoder_model.onnx and decoder_model_merged.onnx directly,
 * computes mel spectrograms, and runs autoregressive greedy decoding.
 */

import * as ort from "npm:onnxruntime-node";
import { MPEGDecoder } from "npm:mpg123-decoder";
import { decode as decodeWav } from "npm:wav-decoder";
import yargs from "npm:yargs";

// ─── CLI ───────────────────────────────────────────────────────────────────────

const args = await yargs(Deno.args)
  .option("audio", {
    alias: "a",
    type: "string",
    default: "samples/transcribing_1.mp3",
    describe: "Path to audio file (.mp3, .wav)",
  })
  .option("model-dir", {
    alias: "m",
    type: "string",
    default: "./models/whisper-base",
    describe: "Path to ONNX model dir",
  })
  .option("language", {
    alias: "l",
    type: "string",
    describe: "Language code e.g. 'en', 'fr' (auto-detect if omitted)",
  })
  .option("task", {
    alias: "t",
    type: "string",
    choices: ["transcribe", "translate"] as const,
    default: "transcribe" as const,
    describe: "transcribe | translate",
  })
  .option("stride", {
    alias: "s",
    type: "number",
    default: 5,
    describe: "Overlap in seconds between consecutive 30s chunks",
  })
  .strict()
  .parse();

const audioPath = args.audio as string;
const modelDir = args.modelDir as string;
const language = args.language as string | undefined;
const task = args.task as "transcribe" | "translate";
const strideS = args.stride as number;

// ─── Model file paths ──────────────────────────────────────────────────────────

const MODEL_VOCAB_PATH = `${modelDir}/vocab.json`;
const MODEL_ADDED_TOKENS_PATH = `${modelDir}/added_tokens.json`;
const MODEL_CONFIG_PATH = `${modelDir}/config.json`;
const MODEL_ENCODER_PATH = `${modelDir}/encoder_model.onnx`;
const MODEL_DECODER_PATH = `${modelDir}/decoder_model.onnx`;

// ─── Audio loading ─────────────────────────────────────────────────────────────

const SAMPLE_RATE = 16_000;

function toMono(channels: Float32Array[]): Float32Array {
  if (channels.length === 1) return channels[0];
  const len = channels[0].length;
  const mono = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    let s = 0;
    for (const ch of channels) s += ch[i] ?? 0;
    mono[i] = s / channels.length;
  }
  return mono;
}

function resampleLinear(input: Float32Array, inRate: number, outRate: number): Float32Array {
  if (inRate === outRate) return input;
  const ratio = outRate / inRate;
  const outLen = Math.max(1, Math.round(input.length * ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i / ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, input.length - 1);
    const t = pos - lo;
    out[i] = input[lo] * (1 - t) + input[hi] * t;
  }
  return out;
}

async function loadAudio(path: string): Promise<Float32Array> {
  const ext = path.toLowerCase().split(".").pop();
  const bytes = await Deno.readFile(path);
  if (ext === "mp3") {
    const decoder = new MPEGDecoder();
    await decoder.ready;
    const decoded = decoder.decode(bytes);
    decoder.free();
    return resampleLinear(toMono(decoded.channelData), decoded.sampleRate, SAMPLE_RATE);
  }
  if (ext === "wav") {
    const decoded = await decodeWav(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
    return resampleLinear(toMono(decoded.channelData), decoded.sampleRate, SAMPLE_RATE);
  }
  throw new Error("Unsupported audio format. Supported: .mp3, .wav");
}

// ─── Mel spectrogram (matches Whisper / HuggingFace WhisperFeatureExtractor) ──

const N_FFT = 400;
const HOP_LENGTH = 160;
const N_MELS = 80;
const CHUNK_LENGTH_S = 30;
const N_SAMPLES = CHUNK_LENGTH_S * SAMPLE_RATE; // 480000
const N_FRAMES = N_SAMPLES / HOP_LENGTH;        // 3000

function hannWindow(length: number): Float64Array {
  const w = new Float64Array(length);
  for (let i = 0; i < length; i++) {
    w[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / length));
  }
  return w;
}

/** Reflect-pad a signal on both sides (like np.pad mode='reflect'). */
function reflectPad(signal: Float32Array, padLeft: number, padRight: number): Float32Array {
  const n = signal.length;
  const out = new Float32Array(n + padLeft + padRight);
  out.set(signal, padLeft);
  for (let i = 0; i < padLeft; i++) out[padLeft - 1 - i] = signal[i + 1];
  for (let i = 0; i < padRight; i++) out[padLeft + n + i] = signal[n - 2 - i];
  return out;
}

/**
 * Compute real-valued STFT magnitude^2 using a simple DFT.
 * Uses center padding to match librosa / HuggingFace behavior.
 * Returns power spectrum frames of size (N_FFT/2 + 1).
 */
function stftPower(signal: Float32Array, nFft: number, hopLength: number): Float64Array[] {
  // Center-pad with reflect, matching Whisper's STFT
  const padSize = Math.floor(nFft / 2);
  const padded = reflectPad(signal, padSize, padSize);

  const win = hannWindow(nFft);
  const numFrames = Math.floor((padded.length - nFft) / hopLength) + 1;
  const freqBins = Math.floor(nFft / 2) + 1;
  const frames: Float64Array[] = [];

  for (let f = 0; f < numFrames; f++) {
    const offset = f * hopLength;
    const power = new Float64Array(freqBins);
    for (let k = 0; k < freqBins; k++) {
      let re = 0, im = 0;
      for (let n = 0; n < nFft; n++) {
        const x = (padded[offset + n] ?? 0) * win[n];
        const angle = (2 * Math.PI * k * n) / nFft;
        re += x * Math.cos(angle);
        im -= x * Math.sin(angle);
      }
      power[k] = re * re + im * im;
    }
    frames.push(power);
  }
  // Whisper discards the last STFT frame
  if (frames.length > 0) frames.pop();
  return frames;
}

// ─── Slaney mel scale (matches HuggingFace transformers mel_filter_bank) ───────

function hzToSlaneyMel(hz: number): number {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  if (hz < minLogHz) return hz / fSp;
  return minLogMel + Math.log(hz / minLogHz) / logStep;
}

function slaneyMelToHz(mel: number): number {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  if (mel < minLogMel) return mel * fSp;
  return minLogHz * Math.exp((mel - minLogMel) * logStep);
}

/** Create Slaney-normalized mel filterbank (nMels x freqBins). */
function melFilterbank(sr: number, nFft: number, nMels: number): Float64Array[] {
  const freqBins = Math.floor(nFft / 2) + 1;
  const fMax = sr / 2; // 8000 for 16 kHz
  const melMin = hzToSlaneyMel(0);
  const melMax = hzToSlaneyMel(fMax);

  // nMels + 2 equally spaced points in mel space
  const nPts = nMels + 2;
  const melPoints = new Float64Array(nPts);
  for (let i = 0; i < nPts; i++) melPoints[i] = melMin + ((melMax - melMin) * i) / (nPts - 1);
  const hzPoints = Float64Array.from(melPoints, (m) => slaneyMelToHz(m));

  // Linear FFT frequencies
  const fftFreqs = new Float64Array(freqBins);
  for (let i = 0; i < freqBins; i++) fftFreqs[i] = (sr / 2.0) * i / (freqBins - 1);

  const filters: Float64Array[] = [];
  for (let m = 0; m < nMels; m++) {
    const filt = new Float64Array(freqBins);
    const lo = hzPoints[m], mid = hzPoints[m + 1], hi = hzPoints[m + 2];
    for (let k = 0; k < freqBins; k++) {
      const f = fftFreqs[k];
      if (f >= lo && f <= mid && mid > lo) {
        filt[k] = (f - lo) / (mid - lo);
      } else if (f > mid && f <= hi && hi > mid) {
        filt[k] = (hi - f) / (hi - mid);
      }
    }
    // Slaney normalization: 2 / (hi - lo)
    const enorm = 2.0 / (hzPoints[m + 2] - hzPoints[m]);
    for (let k = 0; k < freqBins; k++) filt[k] *= enorm;
    filters.push(filt);
  }
  return filters;
}

function logMelSpectrogram(audio: Float32Array): Float32Array {
  // Pad or trim to exactly N_SAMPLES
  const trimmed = new Float32Array(N_SAMPLES);
  trimmed.set(audio.subarray(0, Math.min(audio.length, N_SAMPLES)));

  const powerFrames = stftPower(trimmed, N_FFT, HOP_LENGTH);
  const filters = melFilterbank(SAMPLE_RATE, N_FFT, N_MELS);
  const numFrames = powerFrames.length;

  // Apply mel filterbank → log10
  const melSpec = new Float64Array(N_MELS * numFrames);
  for (let m = 0; m < N_MELS; m++) {
    const filt = filters[m];
    for (let t = 0; t < numFrames; t++) {
      const frame = powerFrames[t];
      let val = 0;
      for (let k = 0; k < filt.length; k++) val += filt[k] * frame[k];
      melSpec[m * numFrames + t] = val;
    }
  }

  // log10 with floor
  let maxVal = -Infinity;
  for (let i = 0; i < melSpec.length; i++) {
    melSpec[i] = Math.log10(Math.max(melSpec[i], 1e-10));
    if (melSpec[i] > maxVal) maxVal = melSpec[i];
  }

  // Whisper normalization: clamp to max-8, then (x + 4) / 4
  const minAllowed = maxVal - 8.0;
  const result = new Float32Array(N_MELS * N_FRAMES);
  const nValid = Math.min(numFrames, N_FRAMES);
  for (let m = 0; m < N_MELS; m++) {
    for (let t = 0; t < nValid; t++) {
      const v = Math.max(melSpec[m * numFrames + t], minAllowed);
      result[m * N_FRAMES + t] = (v + 4.0) / 4.0;
    }
    // Pad remaining frames with the floor value
    const padVal = (minAllowed + 4.0) / 4.0;
    for (let t = nValid; t < N_FRAMES; t++) {
      result[m * N_FRAMES + t] = padVal;
    }
  }
  return result;
}

// ─── Tokenizer ─────────────────────────────────────────────────────────────────

interface TokenizerVocab {
  idToToken: Map<number, string>;
  tokenToId: Map<string, number>;
}

async function loadVocab(modelDir: string): Promise<TokenizerVocab> {
  const vocabJson = JSON.parse(await Deno.readTextFile(MODEL_VOCAB_PATH));
  const addedJson = JSON.parse(await Deno.readTextFile(MODEL_ADDED_TOKENS_PATH));
  const idToToken = new Map<number, string>();
  const tokenToId = new Map<string, number>();
  for (const [token, id] of Object.entries(vocabJson)) {
    idToToken.set(id as number, token);
    tokenToId.set(token, id as number);
  }
  for (const [token, id] of Object.entries(addedJson)) {
    idToToken.set(id as number, token);
    tokenToId.set(token, id as number);
  }
  return { idToToken, tokenToId };
}

function decodeTokens(ids: number[], vocab: TokenizerVocab): string {
  const parts: string[] = [];
  for (const id of ids) {
    const tok = vocab.idToToken.get(id) ?? "";
    // Skip special tokens (angle bracket tokens)
    if (tok.startsWith("<|") && tok.endsWith("|>")) continue;
    parts.push(tok);
  }
  // Whisper uses byte-level BPE; decode the unicode escapes
  return decodeBPE(parts.join(""));
}

/** Decode byte-level BPE text back to UTF-8 string. */
function decodeBPE(text: string): string {
  // Build the byte→unicode mapping used by GPT-2 / Whisper tokenizers
  const byteToUnicode = buildByteToUnicode();
  const unicodeToByte = new Map<number, number>();
  for (const [b, u] of byteToUnicode.entries()) {
    unicodeToByte.set(u, b);
  }
  const bytes: number[] = [];
  for (const ch of text) {
    const b = unicodeToByte.get(ch.codePointAt(0)!);
    if (b !== undefined) {
      bytes.push(b);
    }
  }
  return new TextDecoder().decode(new Uint8Array(bytes));
}

function buildByteToUnicode(): Map<number, number> {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);   // '!' .. '~'
  for (let i = 161; i <= 172; i++) bs.push(i);   // '¡' .. '¬'
  for (let i = 174; i <= 255; i++) bs.push(i);   // '®' .. 'ÿ'
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map<number, number>();
  for (let i = 0; i < bs.length; i++) {
    map.set(bs[i], cs[i]);
  }
  return map;
}

// ─── Forced decoder IDs (language + task tokens) ──────────────────────────────

/** Return all language token IDs and their codes (e.g. "en", "fr"). */
function getLanguageTokenIds(vocab: TokenizerVocab): { id: number; code: string }[] {
  const langs: { id: number; code: string }[] = [];
  for (const [token, id] of vocab.tokenToId.entries()) {
    const m = token.match(/^<\|([a-z]{2,3})\|>$/);
    if (m && id >= 50259 && id <= 50357) {
      langs.push({ id, code: m[1] });
    }
  }
  return langs;
}

function buildInitialTokens(
  vocab: TokenizerVocab,
  langTokenId: number,
  task: "transcribe" | "translate",
): number[] {
  const startOfTranscript = vocab.tokenToId.get("<|startoftranscript|>")!;
  const tokens = [startOfTranscript, langTokenId];

  const taskToken = vocab.tokenToId.get(`<|${task}|>`);
  if (taskToken !== undefined) {
    tokens.push(taskToken);
  }

  // <|notimestamps|>
  const noTs = vocab.tokenToId.get("<|notimestamps|>");
  if (noTs !== undefined) {
    tokens.push(noTs);
  }

  return tokens;
}

// ─── ONNX Runtime inference ────────────────────────────────────────────────────

/** Decode a single 30s chunk given its encoder hidden states. Streams text via callback. */
async function decodeChunk(
  encoderHidden: ort.Tensor,
  decoderSession: ort.InferenceSession,
  initialTokens: number[],
  eosTokenId: number,
  vocabSize: number,
  maxSteps: number,
  numDecoderLayers: number,
  numHeads: number,
  headDim: number,
  onToken?: (tokenId: number) => void,
): Promise<number[]> {
  // Step 0: use_cache_branch=false — computes encoder cross-attention KV
  const feeds0: Record<string, ort.Tensor> = {
    input_ids: new ort.Tensor("int64", BigInt64Array.from(initialTokens.map(BigInt)), [1, initialTokens.length]),
    encoder_hidden_states: encoderHidden,
    use_cache_branch: new ort.Tensor("bool", [false], [1]),
  };
  for (let i = 0; i < numDecoderLayers; i++) {
    feeds0[`past_key_values.${i}.decoder.key`] = new ort.Tensor("float32", new Float32Array(0), [1, numHeads, 0, headDim]);
    feeds0[`past_key_values.${i}.decoder.value`] = new ort.Tensor("float32", new Float32Array(0), [1, numHeads, 0, headDim]);
    feeds0[`past_key_values.${i}.encoder.key`] = new ort.Tensor("float32", new Float32Array(0), [1, numHeads, 0, headDim]);
    feeds0[`past_key_values.${i}.encoder.value`] = new ort.Tensor("float32", new Float32Array(0), [1, numHeads, 0, headDim]);
  }
  const out0 = await decoderSession.run(feeds0);

  const generatedIds: number[] = [];
  const logits0 = out0["logits"].data as Float32Array;
  {
    const offset = (initialTokens.length - 1) * vocabSize;
    let best = 0, bestV = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      if (logits0[offset + v] > bestV) { bestV = logits0[offset + v]; best = v; }
    }
    generatedIds.push(best);
    if (onToken) onToken(best);
  }

  // Store encoder KV from step 0 — constant throughout decoding
  const encoderKVCache: Record<string, ort.Tensor> = {};
  let decoderKVCache: Record<string, ort.Tensor> = {};
  for (let i = 0; i < numDecoderLayers; i++) {
    decoderKVCache[`past_key_values.${i}.decoder.key`] = out0[`present.${i}.decoder.key`];
    decoderKVCache[`past_key_values.${i}.decoder.value`] = out0[`present.${i}.decoder.value`];
    encoderKVCache[`past_key_values.${i}.encoder.key`] = out0[`present.${i}.encoder.key`];
    encoderKVCache[`past_key_values.${i}.encoder.value`] = out0[`present.${i}.encoder.value`];
  }

  for (let step = 1; step < maxSteps; step++) {
    const lastToken = generatedIds[generatedIds.length - 1];
    if (lastToken === eosTokenId) break;

    const feeds: Record<string, ort.Tensor> = {
      input_ids: new ort.Tensor("int64", BigInt64Array.from([BigInt(lastToken)]), [1, 1]),
      encoder_hidden_states: encoderHidden,
      use_cache_branch: new ort.Tensor("bool", [true], [1]),
    };
    for (let i = 0; i < numDecoderLayers; i++) {
      feeds[`past_key_values.${i}.decoder.key`] = decoderKVCache[`past_key_values.${i}.decoder.key`];
      feeds[`past_key_values.${i}.decoder.value`] = decoderKVCache[`past_key_values.${i}.decoder.value`];
      feeds[`past_key_values.${i}.encoder.key`] = encoderKVCache[`past_key_values.${i}.encoder.key`];
      feeds[`past_key_values.${i}.encoder.value`] = encoderKVCache[`past_key_values.${i}.encoder.value`];
    }

    const decoderOut = await decoderSession.run(feeds);
    const logitsData = decoderOut["logits"].data as Float32Array;

    let nextId = 0, nextVal = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      if (logitsData[v] > nextVal) { nextVal = logitsData[v]; nextId = v; }
    }
    generatedIds.push(nextId);
    if (onToken) onToken(nextId);

    decoderKVCache = {};
    for (let i = 0; i < numDecoderLayers; i++) {
      decoderKVCache[`past_key_values.${i}.decoder.key`] = decoderOut[`present.${i}.decoder.key`];
      decoderKVCache[`past_key_values.${i}.decoder.value`] = decoderOut[`present.${i}.decoder.value`];
    }
  }

  // Strip trailing EOS if present
  if (generatedIds.length > 0 && generatedIds[generatedIds.length - 1] === eosTokenId) {
    generatedIds.pop();
  }
  return generatedIds;
}

/** Detect language from the first chunk's encoder output. */
async function detectLanguage(
  encoderHidden: ort.Tensor,
  decoderSession: ort.InferenceSession,
  vocab: TokenizerVocab,
  numDecoderLayers: number,
  numHeads: number,
  headDim: number,
): Promise<string> {
  const sotId = vocab.tokenToId.get("<|startoftranscript|>")!;
  const feeds: Record<string, ort.Tensor> = {
    input_ids: new ort.Tensor("int64", BigInt64Array.from([BigInt(sotId)]), [1, 1]),
    encoder_hidden_states: encoderHidden,
    use_cache_branch: new ort.Tensor("bool", [false], [1]),
  };
  for (let i = 0; i < numDecoderLayers; i++) {
    feeds[`past_key_values.${i}.decoder.key`] = new ort.Tensor("float32", new Float32Array(0), [1, numHeads, 0, headDim]);
    feeds[`past_key_values.${i}.decoder.value`] = new ort.Tensor("float32", new Float32Array(0), [1, numHeads, 0, headDim]);
    feeds[`past_key_values.${i}.encoder.key`] = new ort.Tensor("float32", new Float32Array(0), [1, numHeads, 0, headDim]);
    feeds[`past_key_values.${i}.encoder.value`] = new ort.Tensor("float32", new Float32Array(0), [1, numHeads, 0, headDim]);
  }
  const out = await decoderSession.run(feeds);
  const logits = out["logits"].data as Float32Array;
  const langs = getLanguageTokenIds(vocab);
  let bestLang = langs[0], bestVal = -Infinity;
  for (const lang of langs) {
    if (logits[lang.id] > bestVal) { bestVal = logits[lang.id]; bestLang = lang; }
  }
  return bestLang.code;
}

async function run() {
  const vocab = await loadVocab(modelDir);
  const config = JSON.parse(await Deno.readTextFile(MODEL_CONFIG_PATH));

  const eosTokenId = vocab.tokenToId.get("<|endoftext|>")!;
  const numDecoderLayers: number = config.decoder_layers;
  const numHeads: number = config.decoder_attention_heads;
  const headDim: number = config.d_model / numHeads;
  const maxTargetPositions: number = config.max_target_positions ?? 448;
  const vocabSize: number = config.vocab_size;

  const enc = new TextEncoder();

  // Load ONNX sessions
  console.log(`Loading ONNX models from ${modelDir} ...`);
  const encoderSession = await ort.InferenceSession.create(
    MODEL_ENCODER_PATH,
    { executionProviders: ["cpu"] },
  );
  const decoderSession = await ort.InferenceSession.create(
    MODEL_DECODER_PATH,
    { executionProviders: ["cpu"], graphOptimizationLevel: "disabled" },
  );

  // Load audio
  console.log(`Loading audio from ${audioPath} ...`);
  const audio = await loadAudio(audioPath);
  const totalSamples = audio.length;

  // Sliding window parameters
  const stepSamples = Math.round((CHUNK_LENGTH_S - strideS) * SAMPLE_RATE);
  const numChunks = totalSamples <= N_SAMPLES ? 1 : Math.ceil((totalSamples - N_SAMPLES) / stepSamples) + 1;

  const t0 = performance.now();
  let detectedLang = language;
  let totalChars = 0;

  for (let c = 0; c < numChunks; c++) {
    const offset = c * stepSamples;
    const chunkAudio = audio.subarray(offset, Math.min(offset + N_SAMPLES, totalSamples));

    // Mel spectrogram → encoder
    const melFeatures = logMelSpectrogram(chunkAudio);
    const inputFeatures = new ort.Tensor("float32", melFeatures, [1, N_MELS, N_FRAMES]);
    const encoderOut = await encoderSession.run({ input_features: inputFeatures });
    const encoderHidden = encoderOut["last_hidden_state"];

    // Language detection on first chunk
    if (!detectedLang) {
      detectedLang = await detectLanguage(encoderHidden, decoderSession, vocab, numDecoderLayers, numHeads, headDim);
    }

    const langTokenId = vocab.tokenToId.get(`<|${detectedLang}|>`)!;
    const initialTokens = buildInitialTokens(vocab, langTokenId, task);
    const maxSteps = maxTargetPositions - initialTokens.length;

    // Stream tokens to stdout as they are decoded
    const onToken = (tokenId: number) => {
      if (tokenId === eosTokenId) return;
      const text = decodeTokens([tokenId], vocab);
      totalChars += text.length;
      Deno.stdout.writeSync(enc.encode(text));
    };

    await decodeChunk(
      encoderHidden, decoderSession, initialTokens,
      eosTokenId, vocabSize, maxSteps,
      numDecoderLayers, numHeads, headDim,
      onToken,
    );
  }

  const elapsed = (performance.now() - t0) / 1000;
  console.log(`\n[${totalChars} chars, ${elapsed.toFixed(2)}s on Deno + ONNX Runtime]`);
}

await run();
