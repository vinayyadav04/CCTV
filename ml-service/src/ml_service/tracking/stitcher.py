"""Short-term spatial + appearance track stitcher for surviving brief occlusions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from ml_service.config.models import TrackedPerson


@dataclass(slots=True)
class _TrackMemory:
    canonical_id: int
    pos: tuple[float, float]
    vel: tuple[float, float]
    wh: tuple[float, float]
    hist: np.ndarray | None
    last_seen: float


def _compute_hsv_hist(frame: Any, bbox: tuple[float, float, float, float]) -> np.ndarray | None:
    if frame is None:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist.flatten()


class TrackStitcher:
    """Re-associates newly created tracker IDs to recently lost tracks."""

    def __init__(self, max_age_sec: float = 1.5, max_dist_norm: float = 0.04) -> None:
        self._max_age_sec = max_age_sec
        self._max_dist_norm = max_dist_norm
        self._active: dict[int, _TrackMemory] = {}
        self._lost: dict[int, _TrackMemory] = {}
        self._id_alias: dict[int, int] = {}

    def reset(self) -> None:
        self._active.clear()
        self._lost.clear()
        self._id_alias.clear()

    def stitch(
        self,
        people: list[TrackedPerson],
        now_mono: float,
        frame: Any | None = None,
    ) -> list[TrackedPerson]:
        if self._max_age_sec <= 0.0:
            return people

        # Prune expired lost tracks
        expired = [cid for cid, mem in self._lost.items() if (now_mono - mem.last_seen) > self._max_age_sec]
        for cid in expired:
            self._lost.pop(cid, None)

        seen_canonical: set[int] = set()
        result: list[TrackedPerson] = []

        for p in people:
            raw_id = p.tracking_id
            cid = self._id_alias.get(raw_id, raw_id)
            bw = max(1.0, p.bbox[2] - p.bbox[0])
            bh = max(1.0, p.bbox[3] - p.bbox[1])

            if cid not in self._active and self._lost:
                hist_curr = _compute_hsv_hist(frame, p.bbox)
                best_cid: int | None = None
                best_score = float("inf")

                for lost_cid, mem in self._lost.items():
                    if lost_cid in seen_canonical:
                        continue
                    dt = max(0.0, now_mono - mem.last_seen)
                    pred_x = mem.pos[0] + mem.vel[0] * dt
                    pred_y = mem.pos[1] + mem.vel[1] * dt
                    dist = math.hypot(p.foot_point_norm[0] - pred_x, p.foot_point_norm[1] - pred_y)
                    if dist > self._max_dist_norm:
                        continue

                    size_ratio = max(bw / mem.wh[0], mem.wh[0] / bw, bh / mem.wh[1], mem.wh[1] / bh)
                    if size_ratio > 1.8:
                        continue

                    app_penalty = 0.0
                    if hist_curr is not None and mem.hist is not None:
                        corr = float(cv2.compareHist(hist_curr, mem.hist, cv2.HISTCMP_CORREL))
                        if corr < 0.50:
                            continue
                        app_penalty = (1.0 - corr) * 0.03

                    score = dist + app_penalty
                    if score < best_score:
                        best_score = score
                        best_cid = lost_cid

                if best_cid is not None:
                    cid = best_cid
                    self._id_alias[raw_id] = cid
                    self._active[cid] = self._lost.pop(cid)

            prev_mem = self._active.get(cid)
            if prev_mem is not None:
                dt = max(1e-3, now_mono - prev_mem.last_seen)
                vx = (p.foot_point_norm[0] - prev_mem.pos[0]) / dt
                vy = (p.foot_point_norm[1] - prev_mem.pos[1]) / dt
                vel = (0.5 * vx + 0.5 * prev_mem.vel[0], 0.5 * vy + 0.5 * prev_mem.vel[1])
            else:
                vel = (0.0, 0.0)

            hist = _compute_hsv_hist(frame, p.bbox)
            self._active[cid] = _TrackMemory(
                canonical_id=cid,
                pos=p.foot_point_norm,
                vel=vel,
                wh=(bw, bh),
                hist=hist if hist is not None else (prev_mem.hist if prev_mem else None),
                last_seen=now_mono,
            )
            seen_canonical.add(cid)
            result.append(
                TrackedPerson(
                    tracking_id=cid,
                    bbox=p.bbox,
                    confidence=p.confidence,
                    foot_point_norm=p.foot_point_norm,
                )
            )

        # Move unseen active tracks to lost buffer
        for cid in list(self._active.keys()):
            if cid not in seen_canonical:
                self._lost[cid] = self._active.pop(cid)

        return result
