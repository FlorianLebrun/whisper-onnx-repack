"""Export a Whisper model to ONNX using Optimum."""

import argparse

from optimum.exporters.onnx import main_export

DEFAULT_MODEL = "openai/whisper-base"
DEFAULT_OUTPUT = "./whisper-onnx"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Whisper to ONNX")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"HuggingFace model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"Output directory (default: {DEFAULT_OUTPUT})")
    parser.add_argument(
        "--optimize",
        choices=["O1", "O2", "O3", "O4"],
        default=None,
        help="ORT optimization level (O1=basic, O2=extended, O3=+GELU approx, O4=+fp16 GPU)",
    )
    parser.add_argument("--opset", type=int, default=None, help="ONNX opset version (default: auto)")
    parser.add_argument("--device", default="cpu", help="Device for export tracing (default: cpu)")
    args = parser.parse_args()

    print(f"Exporting {args.model} → {args.output} …")
    main_export(
        model_name_or_path=args.model,
        output=args.output,
        task="automatic-speech-recognition",
        opset=args.opset,
        device=args.device,
        optimize=args.optimize,
    )
    print(f"\nDone! ONNX model saved to {args.output}/")


if __name__ == "__main__":
    main()
