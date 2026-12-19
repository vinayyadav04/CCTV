"""Tests for pure ONNX Runtime YOLOv9 + ByteTrack-style tracker."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ml_service.config.models import CameraConfig
from ml_service.detection.onnx_tracker import OnnxYoloTracker, _SimpleByteTracker
from ml_service.detection.yolo_tracker import CameraYoloTracker


def test_simple_bytetracker_preserves_id_across_low_conf_dip() -> None:
    trk = _SimpleByteTracker(high_thresh=0.45, max_lost=5)
    # Frame 1: high-confidence detection
    r1 = trk.update(np.array([[100.0, 100.0, 200.0, 300.0]]), np.array([0.85]))
    assert len(r1) == 1
    tid1 = r1[0][0]

    # Frame 2: brief confidence dip (0.30 < 0.45) -> Stage 2 ByteTrack keeps same ID
    r2 = trk.update(np.array([[104.0, 102.0, 204.0, 302.0]]), np.array([0.30]))
    assert len(r2) == 1
    assert r2[0][0] == tid1


def test_camera_yolo_tracker_uses_yolov9t_onnx() -> None:
    model_path = Path(__file__).resolve().parents[1] / "models" / "yolov9t.onnx"
    if not model_path.is_file():
        return
    cfg = CameraConfig(
        camera_id=101,
        mall_id=1,
        floor_id=1,
        camera_name="YOLOv9 Cam",
        rtsp_url="webcam:0",
        model_name="yolov9t.onnx",
        imgsz=640,
    )
    tracker = CameraYoloTracker(cfg)
    assert isinstance(tracker._onnx_impl, OnnxYoloTracker)
    assert tracker._model is None

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    people, latency_ms = tracker.process_frame(frame)
    assert isinstance(people, list)
    assert latency_ms > 0.0
