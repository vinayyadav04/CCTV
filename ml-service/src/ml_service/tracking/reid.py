"""Privacy-preserving person appearance embedder for cross-camera ReID."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import onnxruntime as ort  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    ort = None  # type: ignore[assignment]


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Return cosine similarity in [-1, 1] for two L2-normalized 1-D vectors."""
    if vec_a is None or vec_b is None or vec_a.shape != vec_b.shape or vec_a.size == 0:
        return 0.0
    return float(np.clip(np.dot(vec_a, vec_b), -1.0, 1.0))


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


class ReIdEmbedder:
    """Extracts L2-normalized appearance embeddings (OSNet ONNX or Split-HSV fallback).

    No facial recognition is performed; only clothing/silhouette appearance is encoded.
    """

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._session: Any = None
        self._input_name: str | None = None
        self._batch_size: int = 1
        self.backend: str = "split_hsv"

        if model_path is not None and ort is not None:
            path = Path(model_path)
            if path.is_file():
                self._session = ort.InferenceSession(
                    str(path),
                    providers=["CPUExecutionProvider"],
                )
                inp = self._session.get_inputs()[0]
                self._input_name = inp.name
                if inp.shape and isinstance(inp.shape[0], int) and inp.shape[0] > 1:
                    self._batch_size = inp.shape[0]
                self.backend = "osnet_onnx"

    def extract(
        self,
        frame: np.ndarray | None,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        """Extract an L2-normalized appearance vector from ``bbox`` inside ``frame``."""
        if frame is None or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        if x2 - x1 < 8 or y2 - y1 < 12:
            return None

        crop = frame[y1:y2, x1:x2]
        if self._session is not None and self._input_name is not None:
            return self._extract_osnet(crop)
        return self._extract_split_hsv(crop)

    def _extract_osnet(self, crop: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normed = (resized - mean) / std
        blob = np.transpose(normed, (2, 0, 1))[None, ...]
        if self._batch_size > 1:
            batch = np.zeros((self._batch_size, 3, 256, 128), dtype=np.float32)
            batch[0] = blob[0]
            blob = batch
        out = self._session.run(None, {self._input_name: blob})[0][0]
        return _l2_normalize(np.asarray(out, dtype=np.float32).flatten())

    @staticmethod
    def _extract_split_hsv(crop: np.ndarray) -> np.ndarray:
        """3-stripe spatial HSV descriptor (upper/torso/lower) with Hellinger normalization."""
        resized = cv2.resize(crop, (48, 96), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

        # Horizontal stripes: head/shoulders (0..24), torso/shirt (24..60), legs/pants (60..96)
        stripes = (
            (hsv[0:24, 6:42], 0.7),
            (hsv[24:60, 6:42], 1.4),
            (hsv[60:96, 6:42], 1.2),
        )
        parts: list[np.ndarray] = []
        for stripe, weight in stripes:
            hs_hist = cv2.calcHist([stripe], [0, 1], None, [16, 8], [0, 180, 0, 256])
            hs_hist = cv2.GaussianBlur(hs_hist, (3, 3), 1.0).flatten()
            v_hist = cv2.calcHist([stripe], [2], None, [4], [0, 256]).flatten() * 0.25
            combined = np.concatenate([hs_hist, v_hist]).astype(np.float32)
            total = float(combined.sum())
            if total > 0.0:
                combined = np.sqrt(combined / total) * weight
            parts.append(combined)

        return _l2_normalize(np.concatenate(parts))


@dataclass(slots=True)
class _CachedTrack:
    hits: int = 0
    embedding: np.ndarray | None = None


@dataclass
class TrackEmbeddingCache:
    """Caches per-(camera_id, local_id) embeddings and refreshes periodically."""

    embedder: ReIdEmbedder = field(default_factory=ReIdEmbedder)
    min_hits: int = 3
    refresh_interval: int = 15
    ema_alpha: float = 0.35
    _tracks: dict[tuple[int, int], _CachedTrack] = field(default_factory=dict)

    def update(
        self,
        camera_id: int,
        local_id: int,
        frame: np.ndarray | None,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        """Increment track hits and extract/refresh embedding when due."""
        key = (camera_id, local_id)
        entry = self._tracks.get(key)
        if entry is None:
            entry = _CachedTrack()
            self._tracks[key] = entry
        entry.hits += 1

        should_extract = entry.hits == self.min_hits or (
            entry.hits > self.min_hits and (entry.hits - self.min_hits) % self.refresh_interval == 0
        )
        if should_extract or (entry.hits >= self.min_hits and entry.embedding is None):
            emb = self.embedder.extract(frame, bbox)
            if emb is not None:
                if entry.embedding is None:
                    entry.embedding = emb
                else:
                    blended = (1.0 - self.ema_alpha) * entry.embedding + self.ema_alpha * emb
                    entry.embedding = _l2_normalize(blended)

        return entry.embedding

    def prune_camera(self, camera_id: int, active_local_ids: set[int]) -> None:
        """Drop cached entries for tracks no longer active on ``camera_id``."""
        stale = [k for k in self._tracks if k[0] == camera_id and k[1] not in active_local_ids]
        for k in stale:
            self._tracks.pop(k, None)
