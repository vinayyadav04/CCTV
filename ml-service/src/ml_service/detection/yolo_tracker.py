"""Per-camera YOLO human/head detector and ByteTrack/BoT-SORT object tracker."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from ml_service.config.models import CameraConfig, TrackedPerson
from ml_service.detection.onnx_tracker import OnnxYoloTracker


def _resolve_model_path(model_name: str) -> tuple[str, bool]:
    """Resolve local/Ultralytics weights or 'hf:<repo_id>/<filename>' weights.

    Returns (resolved_path, is_head_model).
    """
    is_head = "head" in model_name.lower()
    if model_name.startswith("hf:"):
        spec = model_name[3:]
        parts = spec.rsplit("/", 1)
        if len(parts) != 2:
            raise ValueError(f"Invalid Hugging Face model spec '{model_name}', expected 'hf:<owner>/<repo>/<file>'")
        repo_id, filename = parts
        return hf_hub_download(repo_id=repo_id, filename=filename), is_head
    p = Path(model_name)
    if not p.is_file() and model_name.lower().endswith(".onnx"):
        candidate = Path(__file__).resolve().parents[3] / "models" / p.name
        if candidate.is_file():
            return str(candidate), is_head
    return model_name, is_head


class CameraYoloTracker:
    """Maintains an isolated YOLO + tracker instance for a single camera."""

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        weights_path, self._is_head_model = _resolve_model_path(config.model_name)
        self._onnx_impl: OnnxYoloTracker | None = None
        if weights_path.lower().endswith(".onnx"):
            self._onnx_impl = OnnxYoloTracker(config, weights_path, is_head_model=self._is_head_model)
            self._model = None
        else:
            self._model = YOLO(weights_path)

    def process_frame(self, frame: Any) -> tuple[list[TrackedPerson], float]:
        """Run human/head detection + tracking on a BGR frame.

        Returns (tracked_people, inference_latency_ms).
        """
        if self._onnx_impl is not None:
            return self._onnx_impl.process_frame(frame)
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        track_kwargs: dict[str, Any] = {
            "persist": True,
            "tracker": self._config.tracker,
            "conf": self._config.conf_threshold,
            "imgsz": self._config.imgsz,
            "verbose": False,
        }
        if not self._is_head_model:
            track_kwargs["classes"] = [0]  # COCO class 0 = person

        results = self._model.track(frame, **track_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        tracked: list[TrackedPerson] = []
        if not results:
            return tracked, latency_ms

        boxes = results[0].boxes
        if boxes is None or boxes.id is None:
            return tracked, latency_ms

        xyxy_list = boxes.xyxy.cpu().tolist()
        ids_list = boxes.id.int().cpu().tolist()
        confs_list = boxes.conf.cpu().tolist()

        for (x1, y1, x2, y2), tid, conf in zip(xyxy_list, ids_list, confs_list):
            anchor_x = max(0.0, min(1.0, ((x1 + x2) * 0.5) / w))
            if self._is_head_model or self._config.anchor == "center":
                raw_y = (y1 + y2) * 0.5
            elif self._config.anchor == "torso":
                raw_y = y1 + 0.62 * (y2 - y1)
            else:
                raw_y = y2
            anchor_y = max(0.0, min(1.0, raw_y / h))
            tracked.append(
                TrackedPerson(
                    tracking_id=int(tid),
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    confidence=float(conf),
                    foot_point_norm=(anchor_x, anchor_y),
                )
            )

        return tracked, latency_ms
