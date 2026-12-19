"""Shared FrameProcessor used by both live RTSP streams and deterministic --sync-file runs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import logging
from typing import Any

from ml_service.config.models import CameraConfig, CountingEvent, TrackedPerson
from ml_service.counting.gate_counter import DualLineGateCounter
from ml_service.counting.overlay import draw_camera_pane
from ml_service.detection.yolo_tracker import CameraYoloTracker
from ml_service.stabilization.adaptive import AdaptiveStabilizer
from ml_service.stabilization.homography import HomographyStabilizer
from ml_service.tracking.global_registry import GlobalTrackerRegistry
from ml_service.tracking.reid import ReIdEmbedder, TrackEmbeddingCache
from ml_service.tracking.stitcher import TrackStitcher

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ProcessedFrameResult:
    people: list[TrackedPerson]
    events: list[CountingEvent]
    latency_ms: float
    stab_status: str | None
    rendered_pane: Any | None


class FrameProcessor:
    """Runs detection, tracking, stitching, adaptive stabilization, and gate counting for one camera."""

    def __init__(
        self,
        config: CameraConfig,
        enable_detect: bool = True,
        global_registry: GlobalTrackerRegistry | None = None,
        reid_embedder: ReIdEmbedder | None = None,
    ) -> None:
        self.config = config
        self.tracker = CameraYoloTracker(config) if enable_detect else None
        self.stitcher = TrackStitcher(max_age_sec=config.stitch_max_age_sec)
        self.counter = DualLineGateCounter(config)
        self._global_registry = global_registry
        self._emb_cache = (
            TrackEmbeddingCache(embedder=reid_embedder or ReIdEmbedder(), min_hits=config.min_track_hits)
            if global_registry is not None
            else None
        )
        self.trails: dict[int, deque[tuple[float, float]]] = {}
        self.last_latency_ms = 0.0

        self._last_frame: Any | None = None
        self._last_people: list[TrackedPerson] = []
        self._last_ref_points: dict[int, tuple[float, float]] | None = None
        self._last_line_projector: Any | None = None
        self._last_stab_status: str | None = None

        if config.stabilization_mode == "AUTO":
            self.stabilizer: AdaptiveStabilizer | HomographyStabilizer | None = AdaptiveStabilizer(
                downscale_width=config.stabilize_width,
                min_inliers=config.min_inliers,
            )
        elif config.stabilization_mode == "HOMOGRAPHY":
            self.stabilizer = HomographyStabilizer(
                downscale_width=config.stabilize_width,
                min_inliers=config.min_inliers,
            )
        else:
            self.stabilizer = None

    def reset_on_reconnect(self) -> None:
        """Reset transient tracking/gate state on RTSP reconnect without zeroing totals."""
        self.stitcher.reset()
        self.counter.reset_transient()

    def rerender_last(
        self,
        pending_point: tuple[float, float] | None = None,
        selected_zone_id: int | None = None,
        paused: bool = False,
    ) -> Any | None:
        """Re-render the last frame (e.g. while paused after editing gates)."""
        if self._last_frame is None:
            return None
        floor_mapper = self._global_registry._homography if self._global_registry is not None else None
        self.counter.recompute_side_counts(
            self._last_people, self._last_ref_points, reset_baseline=True, floor_mapper=floor_mapper
        )
        if self.tracker is None:
            return self._last_frame
        return draw_camera_pane(
            self._last_frame,
            self.config,
            self._last_people,
            self.last_latency_ms,
            trails=self.trails,
            pending_point=pending_point,
            line_projector=self._last_line_projector,
            stab_status=self._last_stab_status,
            selected_zone_id=selected_zone_id,
            paused=paused,
            track_statuses=self.counter.track_statuses,
            floor_mapper=floor_mapper,
        )

    def process(
        self,
        frame: Any,
        captured_at: datetime | None = None,
        now_mono: float | None = None,
        reset_reference: bool = False,
        render: bool = False,
        pending_point: tuple[float, float] | None = None,
        selected_zone_id: int | None = None,
        paused: bool = False,
    ) -> ProcessedFrameResult:
        self._last_frame = frame
        if self.tracker is None:
            return ProcessedFrameResult(
                people=[],
                events=[],
                latency_ms=0.0,
                stab_status=None,
                rendered_pane=frame if render else None,
            )

        raw_people, latency_ms = self.tracker.process_frame(frame)
        self.last_latency_ms = latency_ms

        mono = now_mono if now_mono is not None else (captured_at.timestamp() if captured_at else 0.0)
        people = self.stitcher.stitch(raw_people, now_mono=mono, frame=frame)

        if self._global_registry is not None and self._emb_cache is not None:
            fh, fw = frame.shape[:2]
            active_ids = {p.tracking_id for p in people}
            self._emb_cache.prune_camera(self.config.camera_id, active_ids)
            embeddings = {
                p.tracking_id: self._emb_cache.update(self.config.camera_id, p.tracking_id, frame, p.bbox)
                for p in people
            }
            people = self._global_registry.assign_global_ids(
                self.config.camera_id, people, embeddings, (fw, fh), mono
            )

        zone_active = True
        ref_points: dict[int, tuple[float, float]] | None = None
        line_projector = None
        stab_status: str | None = None

        if isinstance(self.stabilizer, AdaptiveStabilizer):
            if not self.stabilizer.has_reference or reset_reference:
                if self.stabilizer.set_reference(frame, people):
                    logger.info("Captured reference keyframe for Cam %d", self.config.camera_id)
            stab = self.stabilizer.estimate(frame, people)
            stab_status = f"{stab.state}:{stab.inliers}"
            zone_active = stab.zone_active
            if stab.state == "MOVING" and stab.m_curr_to_ref is not None and stab.m_ref_to_curr is not None:
                ref_points = {
                    p.tracking_id: self.stabilizer.project_norm_point(p.foot_point_norm, stab.m_curr_to_ref)
                    for p in people
                }
                m_inv = stab.m_ref_to_curr
                stab_obj = self.stabilizer
                line_projector = lambda pt, _m=m_inv, _s=stab_obj: _s.project_norm_point(pt, _m)
        elif isinstance(self.stabilizer, HomographyStabilizer):
            if not self.stabilizer.has_reference or reset_reference:
                if self.stabilizer.set_reference(frame, people):
                    logger.info("Captured reference keyframe for Cam %d", self.config.camera_id)
            stab_h = self.stabilizer.estimate(frame, people)
            stab_status = f"{stab_h.status_label}:{stab_h.inliers}"
            zone_active = stab_h.is_locked
            if stab_h.is_locked and stab_h.h_curr_to_ref is not None and stab_h.h_ref_to_curr is not None:
                ref_points = {
                    p.tracking_id: self.stabilizer.project_norm_point(p.foot_point_norm, stab_h.h_curr_to_ref)
                    for p in people
                }
                h_inv = stab_h.h_ref_to_curr
                stab_h_obj = self.stabilizer
                line_projector = lambda pt, _h=h_inv, _s=stab_h_obj: _s.project_norm_point(pt, _h)

        for p in people:
            buf = self.trails.setdefault(p.tracking_id, deque(maxlen=8))
            buf.append(p.foot_point_norm)

        floor_mapper = self._global_registry._homography if self._global_registry is not None else None
        events = self.counter.update(
            people,
            timestamp=captured_at,
            now_mono=mono,
            zone_active=zone_active,
            ref_points=ref_points,
            floor_mapper=floor_mapper,
        )
        if events:
            gid_by_local = {p.tracking_id: p.global_track_id for p in people if p.global_track_id is not None}
            for ev in events:
                ev.global_track_id = gid_by_local.get(ev.tracking_id)

        self._last_people = people
        self._last_ref_points = ref_points
        self._last_line_projector = line_projector
        self._last_stab_status = stab_status

        rendered = (
            draw_camera_pane(
                frame,
                self.config,
                people,
                latency_ms,
                trails=self.trails,
                pending_point=pending_point,
                line_projector=line_projector,
                stab_status=stab_status,
                selected_zone_id=selected_zone_id,
                paused=paused,
                track_statuses=self.counter.track_statuses,
                floor_mapper=floor_mapper,
            )
            if render
            else None
        )

        return ProcessedFrameResult(
            people=people,
            events=events,
            latency_ms=latency_ms,
            stab_status=stab_status,
            rendered_pane=rendered,
        )
