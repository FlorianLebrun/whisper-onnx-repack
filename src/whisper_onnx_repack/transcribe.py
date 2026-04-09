"""Transcribe audio using Whisper via HuggingFace Transformers (PyTorch)."""

import argparse
import time

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .audio import SAMPLE_RATE, load_audio

DEFAULT_MODEL = "openai/whisper-base"


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio with Whisper (transformers)")
    parser.add_argument("audio", help="Path to an audio file")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"HuggingFace model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--language", default=None, help="Language code, e.g. 'en', 'fr' (auto-detect if omitted)")
    parser.add_argument("--task", choices=["transcribe", "translate"], default="transcribe", help="Task (default: transcribe)")
    parser.add_argument("--device", default=None, help="Device: cpu, cuda, … (auto-detect if omitted)")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model {args.model} on {device} …")
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model).to(device)

    # Build forced decoder ids for language / task
    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=args.language,
        task=args.task,
    ) if args.language else None

    print(f"Loading audio from {args.audio} …")
    audio = load_audio(args.audio)
    input_features = processor(
        audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    ).input_features.to(device)

    print("Transcribing …")
    t0 = time.perf_counter()
    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            forced_decoder_ids=forced_decoder_ids,
        )
    elapsed = time.perf_counter() - t0

    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
    print(f"\n{text}")
    print(f"\n[{elapsed:.2f}s on {device}]")


if __name__ == "__main__":
    main()
