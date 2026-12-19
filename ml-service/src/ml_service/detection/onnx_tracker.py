"""Pure ONNX Runtime YOLO (YOLOv9/YOLOX) + ByteTrack-style IoU tracker (no Ultralytics)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import cv2
import lap
import numpy as np
import onnxruntime as ort

from ml_service.config.models import CameraConfig, TrackedPerson


def _letterbox(
    frame: np.ndarray,
    new_shape: int = 640,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = frame.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    dw, dh = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, scale, (dw, dh)


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


@dataclass(slots=True)
class _Track:
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    vel: np.ndarray   # [dx1, dy1, dx2, dy2]
    conf: float
    lost_frames: int = 0


class _SimpleByteTracker:
    """Two-stage IoU + velocity ByteTrack-style tracker using lap.lapjv."""

    def __init__(self, high_thresh: float = 0.45, max_lost: int = 30) -> None:
        self._high_thresh = high_thresh
        self._max_lost = max_lost
        self._next_id = 1
        self._tracks: list[_Track] = []

    def update(self, det_boxes: np.ndarray, det_confs: np.ndarray) -> list[tuple[int, np.ndarray, float]]:
        for trk in self._tracks:
            trk.bbox = trk.bbox + trk.vel * 0.5

        high_mask = det_confs >= self._high_thresh
        high_idx = np.where(high_mask)[0]
        low_idx = np.where(~high_mask)[0]

        matched_trk_indices: set[int] = set()
        results: list[tuple[int, np.ndarray, float]] = []

        # Stage 1: High-confidence detections vs all tracks
        unmatched_high = list(high_idx)
        if self._tracks and len(high_idx) > 0:
            trk_boxes = np.stack([t.bbox for t in self._tracks])
            ious = _iou_matrix(trk_boxes, det_boxes[high_idx])
            cost = np.where(ious >= 0.20, 1.0 - ious, 1e6)
            _, x_assign, _ = lap.lapjv(cost, extend_cost=True, cost_limit=0.80)
            unmatched_high = []
            matched_det_local: set[int] = set()
            for ti, dj in enumerate(x_assign):
                if dj >= 0 and cost[ti, dj] <= 0.80:
                    det_i = int(high_idx[dj])
                    matched_det_local.add(dj)
                    matched_trk_indices.add(ti)
                    trk = self._tracks[ti]
                    new_box = det_boxes[det_i]
                    trk.vel = 0.6 * (new_box - trk.bbox) + 0.4 * trk.vel
                    trk.bbox = new_box
                    trk.conf = float(det_confs[det_i])
                    trk.lost_frames = 0
                    results.append((trk.track_id, trk.bbox, trk.conf))
            for dj, det_i in enumerate(high_idx):
                if dj not in matched_det_local:
                    unmatched_high.append(int(det_i))

        # Stage 2: Low-confidence detections vs remaining active tracks
        rem_trk_idx = [ti for ti, t in enumerate(self._tracks) if ti not in matched_trk_indices and t.lost_frames == 0]
        if rem_trk_idx and len(low_idx) > 0:
            trk_boxes = np.stack([self._tracks[ti].bbox for ti in rem_trk_idx])
            ious = _iou_matrix(trk_boxes, det_boxes[low_idx])
            cost = np.where(ious >= 0.20, 1.0 - ious, 1e6)
            _, x_assign, _ = lap.lapjv(cost, extend_cost=True, cost_limit=0.80)
            for ri, dj in enumerate(x_assign):
                if dj >= 0 and cost[ri, dj] <= 0.80:
                    ti = rem_trk_idx[ri]
                    det_i = int(low_idx[dj])
                    matched_trk_indices.add(ti)
                    trk = self._tracks[ti]
                    new_box = det_boxes[det_i]
                    trk.vel = 0.6 * (new_box - trk.bbox) + 0.4 * trk.vel
                    trk.bbox = new_box
                    trk.conf = float(det_confs[det_i])
                    trk.lost_frames = 0
                    results.append((trk.track_id, trk.bbox, trk.conf))

        # Age unmatched tracks & prune expired
        surviving: list[_Track] = []
        for ti, trk in enumerate(self._tracks):
            if ti in matched_trk_indices:
                surviving.append(trk)
            else:
                trk.lost_frames += 1
                if trk.lost_frames <= self._max_lost:
                    surviving.append(trk)
        self._tracks = surviving

        # Start new tracks for unmatched high-confidence detections
        for det_i in unmatched_high:
            box = det_boxes[det_i]
            tid = self._next_id
            self._next_id += 1
            trk = _Track(track_id=tid, bbox=box, vel=np.zeros(4, dtype=np.float64), conf=float(det_confs[det_i]))
            self._tracks.append(trk)
            results.append((tid, box, float(det_confs[det_i])))

        return results


class OnnxYoloTracker:
    """Per-camera ONNX Runtime YOLOv9/YOLO detector + ByteTrack-style tracker."""

    def __init__(self, config: CameraConfig, model_path: str, is_head_model: bool = False) -> None:
        self._config = config
        self._is_head_model = is_head_model
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        # Allow all detections >= conf_threshold to initialize tracks (essential for distant mall people)
        self._tracker = _SimpleByteTracker(high_thresh=config.conf_threshold)

    def process_frame(self, frame: Any) -> tuple[list[TrackedPerson], float]:
        h, w = frame.shape[:2]
        t0 = time.perf_counter()

        imgsz = self._config.imgsz
        padded, scale, (dw, dh) = _letterbox(frame, new_shape=imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        raw = self._session.run(None, {self._input_name: blob})[0]
        # Expected shape: (1, 4 + num_classes, num_anchors)
        preds = raw[0].T  # (num_anchors, 4 + num_classes)
        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        person_scores = class_scores[:, 0] if not self._is_head_model else np.max(class_scores, axis=1)

        mask = person_scores >= self._config.conf_threshold
        boxes_xywh = boxes_xywh[mask]
        confs = person_scores[mask]

        tracked: list[TrackedPerson] = []
        if len(boxes_xywh) == 0:
            self._tracker.update(np.empty((0, 4), dtype=np.float64), np.empty((0,), dtype=np.float64))
            return tracked, (time.perf_counter() - t0) * 1000.0

        # Convert cx, cy, bw, bh -> x1, y1, x2, y2 in original image coords
        x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5 - dw) / scale
        y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5 - dh) / scale
        x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5 - dw) / scale
        y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5 - dh) / scale

        x1 = np.clip(x1, 0, w)
        y1 = np.clip(y1, 0, h)
        x2 = np.clip(x2, 0, w)
        y2 = np.clip(y2, 0, h)

        nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), self._config.conf_threshold, 0.45)

        if len(indices) == 0:
            self._tracker.update(np.empty((0, 4), dtype=np.float64), np.empty((0,), dtype=np.float64))
            return tracked, (time.perf_counter() - t0) * 1000.0

        flat_idx = np.asarray(indices).flatten()
        det_boxes = np.stack([x1[flat_idx], y1[flat_idx], x2[flat_idx], y2[flat_idx]], axis=1).astype(np.float64)
        det_confs = confs[flat_idx].astype(np.float64)

        active = self._tracker.update(det_boxes, det_confs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        for tid, box, conf in active:
            bx1, by1, bx2, by2 = map(float, box)
            anchor_x = max(0.0, min(1.0, ((bx1 + bx2) * 0.5) / w))
            if self._is_head_model or self._config.anchor == "center":
                raw_y = (by1 + by2) * 0.5
            elif self._config.anchor == "torso":
                raw_y = by1 + 0.62 * (by2 - by1)
            else:
                raw_y = by2
            anchor_y = max(0.0, min(1.0, raw_y / h))
            tracked.append(
                TrackedPerson(
                    tracking_id=int(tid),
                    bbox=(bx1, by1, bx2, by2),
                    confidence=float(conf),
                    foot_point_norm=(anchor_x, anchor_y),
                )
            )

        return tracked, latency_ms
