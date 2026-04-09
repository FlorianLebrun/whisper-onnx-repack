import { env, pipeline } from "npm:@huggingface/transformers";
import { MPEGDecoder } from "npm:mpg123-decoder";
import { decode as decodeWav } from "npm:wav-decoder";

type CliArgs = {
  audio?: string;
  modelDir: string;
  language?: string;
  task: "transcribe" | "translate";
  chunkLengthS: number;
  strideLengthS: number;
  maxNewTokens: number;
  help: boolean;
};

function parseCliArgs(argv: string[]): CliArgs {
  const parsed: CliArgs = {
    modelDir: "./whisper-onnx",
    task: "transcribe",
    chunkLengthS: 30,
    strideLengthS: 5,
    maxNewTokens: 512,
    help: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const current = argv[i];

    if (current === "--help" || current === "-h") {
      parsed.help = true;
      continue;
    }

    if (current === "--model-dir" || current === "-m") {
      parsed.modelDir = argv[++i] ?? parsed.modelDir;
      continue;
    }

    if (current === "--language" || current === "-l") {
      parsed.language = argv[++i];
      continue;
    }

    if (current === "--task" || current === "-t") {
      const value = argv[++i];
      if (value === "transcribe" || value === "translate") {
        parsed.task = value;
      }
      continue;
    }

    if (current === "--chunk-length-s") {
      const value = Number(argv[++i]);
      if (!Number.isNaN(value) && value > 0) {
        parsed.chunkLengthS = value;
      }
      continue;
    }

    if (current === "--stride-length-s") {
      const value = Number(argv[++i]);
      if (!Number.isNaN(value) && value >= 0) {
        parsed.strideLengthS = value;
      }
      continue;
    }

    if (current === "--max-new-tokens") {
      const value = Number(argv[++i]);
      if (!Number.isNaN(value) && value > 0) {
        parsed.maxNewTokens = value;
      }
      continue;
    }

    if (current.startsWith("-")) {
      continue;
    }

    if (!parsed.audio) {
      parsed.audio = current;
    }
  }

  return parsed;
}

const args = parseCliArgs(Deno.args);

if (args.help || !args.audio) {
  console.log(`Usage:
  deno task whisper-transcribe-deno -- <audio_file> [--model-dir <path>] [--language <code>] [--task transcribe|translate] [--chunk-length-s <sec>] [--stride-length-s <sec>] [--max-new-tokens <n>]

Examples:
  deno task whisper-transcribe-deno -- samples/transcribing_1.mp3
  deno task whisper-transcribe-deno -- samples/transcribing_1.mp3 --model-dir ./whisper-small-onnx
  deno task whisper-transcribe-deno -- samples/transcribing_1.mp3 --language en --task transcribe
  deno task whisper-transcribe-deno -- samples/transcribing_1.mp3 --chunk-length-s 20 --stride-length-s 3 --max-new-tokens 768
`);
  Deno.exit(0);
}

const audioPath = args.audio;
const modelDir = args.modelDir;
const task = args.task;
const language = args.language;
const chunkLengthS = args.chunkLengthS;
const strideLengthS = args.strideLengthS;
const maxNewTokens = args.maxNewTokens;

async function ensureOnnxLayout(baseDir: string): Promise<void> {
  const onnxDir = `${baseDir}/onnx`;
  const mergedDecoder = `${onnxDir}/decoder_model_merged.onnx`;

  await Deno.mkdir(onnxDir, { recursive: true });
  for (const file of [
    "encoder_model.onnx",
    "decoder_model.onnx",
    "decoder_with_past_model.onnx",
    "decoder_model_merged.onnx",
  ]) {
    const src = `${baseDir}/${file}`;
    const dst = `${onnxDir}/${file}`;
    try {
      await Deno.stat(src);
      await Deno.copyFile(src, dst);
    } catch {
      // Optional files are skipped.
    }
  }

  try {
    await Deno.stat(mergedDecoder);
  } catch {
    throw new Error(
      "Missing decoder_model_merged.onnx in model-dir. Re-export with `whisper-export-onnx` to generate a merged ONNX model for Deno.",
    );
  }
}

function toMono(channels: Float32Array[]): Float32Array {
  if (channels.length === 1) {
    return channels[0];
  }

  const length = channels[0].length;
  const mono = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    let sum = 0;
    for (const channel of channels) {
      sum += channel[i] ?? 0;
    }
    mono[i] = sum / channels.length;
  }
  return mono;
}

function resampleLinear(input: Float32Array, inputRate: number, outputRate: number): Float32Array {
  if (inputRate === outputRate) {
    return input;
  }

  const ratio = outputRate / inputRate;
  const outputLength = Math.max(1, Math.round(input.length * ratio));
  const output = new Float32Array(outputLength);

  for (let i = 0; i < outputLength; i++) {
    const srcPos = i / ratio;
    const left = Math.floor(srcPos);
    const right = Math.min(left + 1, input.length - 1);
    const t = srcPos - left;
    output[i] = input[left] * (1 - t) + input[right] * t;
  }

  return output;
}

async function decodeAudioTo16kMono(audioFilePath: string): Promise<Float32Array> {
  const ext = audioFilePath.toLowerCase().split(".").pop();
  const bytes = await Deno.readFile(audioFilePath);

  if (ext === "mp3") {
    const decoder = new MPEGDecoder();
    await decoder.ready;
    const decoded = decoder.decode(bytes);
    decoder.free();

    const mono = toMono(decoded.channelData);
    return resampleLinear(mono, decoded.sampleRate, 16_000);
  }

  if (ext === "wav") {
    const decoded = await decodeWav(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
    const mono = toMono(decoded.channelData);
    return resampleLinear(mono, decoded.sampleRate, 16_000);
  }

  throw new Error("Unsupported audio format for Deno command. Supported: .mp3, .wav");
}

env.allowLocalModels = true;
env.allowRemoteModels = false;

await ensureOnnxLayout(modelDir);

console.log(`Loading ONNX model from ${modelDir} ...`);
const asr = await pipeline("automatic-speech-recognition", modelDir, {
  local_files_only: true,
  device: "cpu",
  dtype: "fp32",
});

console.log(`Loading audio from ${audioPath} ...`);
const audio = await decodeAudioTo16kMono(audioPath);
const t0 = performance.now();
const result = await asr(audio, {
  task,
  language,
  sampling_rate: 16_000,
  chunk_length_s: chunkLengthS,
  stride_length_s: strideLengthS,
  max_new_tokens: maxNewTokens,
  return_timestamps: false,
});
const elapsed = (performance.now() - t0) / 1000;

const text = (typeof result === "string" ? result : (result as { text?: string }).text ?? "")
  .replace(/\s+/g, " ")
  .trim();
console.log(`\n${text ?? ""}`);
console.log(`\n[${elapsed.toFixed(2)}s on Deno + ONNX]`);
