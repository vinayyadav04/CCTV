"""Export YOLO weights to OpenVINO format for faster Intel CPU inference."""

from __future__ import annotations

import argparse
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO model to OpenVINO")
    parser.add_argument("--model", default="yolo26n.pt", help="Path or name of YOLO .pt model")
    parser.add_argument("--imgsz", type=int, default=640, help="Export image size")
    parser.add_argument("--half", action="store_true", help="Export FP16 weights")
    args = parser.parse_args()

    model = YOLO(args.model)
    exported = model.export(format="openvino", imgsz=args.imgsz, half=args.half)
    print(f"Exported OpenVINO model to: {exported}")


if __name__ == "__main__":
    main()
