"""Export a Whisper model to ONNX using Optimum, with optional INT8 quantization."""

import argparse

from optimum.onnxruntime import ORTModelForSpeechSeq2Seq, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import WhisperProcessor

DEFAULT_MODEL = "openai/whisper-base"
DEFAULT_OUTPUT = "./whisper-onnx"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Whisper to ONNX")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"HuggingFace model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"Output directory (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--quantize-int8", action="store_true", help="Apply INT8 quantization optimized for CPU")
    args = parser.parse_args()

    print(f"Exporting {args.model} → {args.output} …")
    model = ORTModelForSpeechSeq2Seq.from_pretrained(args.model, export=True, use_merged=True)
    processor = WhisperProcessor.from_pretrained(args.model)

    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)

    if args.quantize_int8:
        print("Applying INT8 quantization for CPU …")
        qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=True)
        for fname in ("encoder_model.onnx", "decoder_model_merged.onnx"):
            print(f"  Quantizing {fname} …")
            quantizer = ORTQuantizer.from_pretrained(args.output, file_name=fname)
            quantizer.quantize(save_dir=args.output, quantization_config=qconfig)

    print(f"\nDone! ONNX model saved to {args.output}/")


if __name__ == "__main__":
    main()
