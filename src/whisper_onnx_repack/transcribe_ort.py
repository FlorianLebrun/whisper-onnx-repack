"""Transcribe audio using a Whisper ONNX model via ONNX Runtime."""

import argparse
from pathlib import Path
import time

from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
from transformers import WhisperProcessor

from .audio import SAMPLE_RATE, load_audio

DEFAULT_MODEL_DIR = "./whisper-onnx"


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio with Whisper ONNX (ORT)")
    parser.add_argument("audio", help="Path to an audio file")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help=f"Path to exported ONNX model dir (default: {DEFAULT_MODEL_DIR})")
    parser.add_argument("--language", default=None, help="Language code, e.g. 'en', 'fr' (auto-detect if omitted)")
    parser.add_argument("--task", choices=["transcribe", "translate"], default="transcribe", help="Task (default: transcribe)")
    args = parser.parse_args()

    print(f"Loading ONNX model from {args.model_dir} …")
    processor = WhisperProcessor.from_pretrained(args.model_dir)
    merged_model_path = Path(args.model_dir) / "decoder_model_merged.onnx"
    use_merged = merged_model_path.exists()
    model = ORTModelForSpeechSeq2Seq.from_pretrained(args.model_dir, use_merged=use_merged)

    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=args.language,
        task=args.task,
    ) if args.language else None

    print(f"Loading audio from {args.audio} …")
    audio = load_audio(args.audio)
    input_features = processor(
        audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    ).input_features

    print("Transcribing (ORT) …")
    t0 = time.perf_counter()
    predicted_ids = model.generate(
        input_features,
        forced_decoder_ids=forced_decoder_ids,
    )
    elapsed = time.perf_counter() - t0

    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
    print(f"\n{text}")
    print(f"\n[{elapsed:.2f}s on ONNX Runtime]")


if __name__ == "__main__":
    main()
