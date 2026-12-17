"""Evaluate deterministic people-counting accuracy against expected IN/OUT counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2

from ml_service.main import load_camera_configs, seed_everything
from ml_service.pipeline.processor import FrameProcessor


def evaluate(config_path: Path, video_path: Path, expected_in: int, expected_out: int) -> dict[str, object]:
    seed_everything(42)
    configs = load_camera_configs(config_path)
    cfg = configs[0]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, round(fps / cfg.inference_fps))
    proc = FrameProcessor(cfg)

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx % stride == 0:
            proc.process(frame, now_mono=idx / fps)
        idx += 1
    cap.release()

    pred_in = proc.counter.stats.entries
    pred_out = proc.counter.stats.exits
    in_err = abs(pred_in - expected_in) / max(1, expected_in) * 100.0
    out_err = abs(pred_out - expected_out) / max(1, expected_out) * 100.0
    return {
        "camera": cfg.camera_name,
        "model": cfg.model_name,
        "frames_read": idx,
        "expected_in": expected_in,
        "predicted_in": pred_in,
        "in_error_pct": round(in_err, 2),
        "expected_out": expected_out,
        "predicted_out": pred_out,
        "out_error_pct": round(out_err, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark IN/OUT accuracy on an MP4")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--expected-in", type=int, required=True)
    parser.add_argument("--expected-out", type=int, required=True)
    args = parser.parse_args()
    report = evaluate(args.config, args.video, args.expected_in, args.expected_out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
