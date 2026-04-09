"""Export a Whisper model to ONNX using Optimum."""

import argparse

from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
from transformers import WhisperProcessor

DEFAULT_MODEL = "openai/whisper-base"
DEFAULT_OUTPUT = "./whisper-onnx"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Whisper to ONNX")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"HuggingFace model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"Output directory (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args()

    print(f"Exporting {args.model} → {args.output} …")
    model = ORTModelForSpeechSeq2Seq.from_pretrained(args.model, export=True, use_merged=True)
    processor = WhisperProcessor.from_pretrained(args.model)

    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)
    print(f"\nDone! ONNX model saved to {args.output}/")


if __name__ == "__main__":
    main()
