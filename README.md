# whisper-onnx-repack

Run [OpenAI Whisper](https://huggingface.co/openai/whisper-base) with three backends: **PyTorch (transformers)**, **ONNX export**, and **ONNX Runtime inference**.

## Install

```bash
pip install -e .
```

> Requires Python ≥ 3.10. For GPU support install the CUDA variant of PyTorch first.

## Usage

### 1. Transcribe with Transformers (PyTorch)

```bash
whisper-transcribe samples/transcribing_1.mp3
whisper-transcribe samples/transcribing_1.mp3 --model openai/whisper-small --language en
whisper-transcribe samples/transcribing_1.mp3 --task translate --language fr   # French → English
```

### 2. Export Whisper to ONNX

```bash
whisper-export-onnx                                  # exports whisper-base → ./whisper-onnx/
whisper-export-onnx --model openai/whisper-small --output ./whisper-small-onnx
whisper-export-onnx --optimize O2                    # with ORT graph optimizations
```

### 3. Transcribe with ONNX Runtime

```bash
whisper-transcribe-ort samples/transcribing_1.mp3                                  # uses ./whisper-onnx/
whisper-transcribe-ort samples/transcribing_1.mp3 --model-dir ./whisper-small-onnx
whisper-transcribe-ort samples/transcribing_1.mp3 --language en --task transcribe
```

### 4. Transcribe with Deno + TypeScript (direct ONNX runtime)

```bash
deno task whisper-transcribe-deno -- samples/transcribing_1.mp3
deno task whisper-transcribe-deno -- samples/transcribing_1.mp3 --model-dir ./whisper-small-onnx
deno task whisper-transcribe-deno -- samples/transcribing_1.mp3 --language en --task transcribe
deno task whisper-transcribe-deno -- samples/transcribing_1.mp3 --chunk-length-s 20 --stride-length-s 3 --max-new-tokens 768
```

Note: this command expects ONNX files exported by the current `whisper-export-onnx` command (which generates `decoder_model_merged.onnx`).
For long audio files, tune `--chunk-length-s`, `--stride-length-s`, and `--max-new-tokens` if the transcript seems cut.

## CLI Reference

| Command | Description |
|---|---|
| `whisper-transcribe` | Run Whisper inference with PyTorch |
| `whisper-export-onnx` | Export Whisper to ONNX format |
| `whisper-transcribe-ort` | Run Whisper inference with ONNX Runtime |
| `deno task whisper-transcribe-deno -- ...` | Run Whisper inference in Deno (TypeScript + ONNX) |

Use `--help` on any command for full argument details.

## Project Structure

```
src/whisper_onnx_repack/
├── __init__.py
├── audio.py            # Audio loading (librosa, 16 kHz mono)
├── transcribe.py       # CLI: whisper-transcribe (transformers)
├── export_onnx.py      # CLI: whisper-export-onnx (optimum)
└── transcribe_ort.py   # CLI: whisper-transcribe-ort (ORT)
```
