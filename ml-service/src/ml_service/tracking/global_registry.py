"""Cross-camera GlobalTrackerRegistry combining floor homography, topology, and ReID."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Iterable

import lap
import numpy as np

from ml_service.config.models import CameraLinkConfig, TopologyConfig, TrackedPerson
from ml_service.tracking.homography import FloorHomographyMapper
from ml_service.tracking.reid import cosine_similarity


@dataclass(slots=True)
class _ActiveTrack:
    global_id: int
    camera_id: int
    local_id: int
    embedding: np.ndarray | None
    floor_zone: str | None
    floor_xy: tuple[float, float] | None
    last_seen: float
    matched_from_link: bool = False


@dataclass(slots=True)
class _LostTrack:
    global_id: int
    last_camera_id: int
    embedding: np.ndarray | None
    floor_zone: str | None
    floor_xy: tuple[float, float] | None
    last_seen: float


class GlobalTrackerRegistry:
    """Maps per-camera local tracking IDs to unified Global IDs across cameras."""

    def __init__(self, topology: TopologyConfig | None = None) -> None:
        self._lock = threading.Lock()
        self._topology = topology or TopologyConfig()
        self._homography = FloorHomographyMapper(self._topology.homographies)
        self._active: dict[tuple[int, int], _ActiveTrack] = {}
        self._lost: dict[int, _LostTrack] = {}
        self._next_global_id: int = 1
        self._overlap_neighbors: dict[int, set[int]] = {}
        self._handoff_sources: dict[int, list[tuple[int, float, float]]] = {}
        self._rebuild_graph()

    def update_topology(self, topology: TopologyConfig) -> None:
        with self._lock:
            self._topology = topology
            self._homography.update(topology.homographies)
            self._rebuild_graph()

    def get_topology(self) -> TopologyConfig:
        with self._lock:
            return self._topology

    def _rebuild_graph(self) -> None:
        overlap: dict[int, set[int]] = {}
        handoff: dict[int, list[tuple[int, float, float]]] = {}

        def _add_link(src: int, dst: int, link: CameraLinkConfig) -> None:
            if link.link_type == "OVERLAPPING":
                overlap.setdefault(src, set()).add(dst)
            else:
                handoff.setdefault(dst, []).append(
                    (src, link.min_travel_sec, link.max_travel_sec)
                )

        for link in self._topology.links:
            _add_link(link.source_camera_id, link.target_camera_id, link)
            if link.bidirectional:
                _add_link(link.target_camera_id, link.source_camera_id, link)

        self._overlap_neighbors = overlap
        self._handoff_sources = handoff

    def assign_global_ids(
        self,
        camera_id: int,
        people: list[TrackedPerson],
        embeddings: dict[int, np.ndarray | None],
        frame_wh: tuple[int, int],
        now_mono: float,
    ) -> list[TrackedPerson]:
        """Assign ``global_track_id`` on each ``TrackedPerson`` for ``camera_id``."""
        w = max(1, int(frame_wh[0]))
        h = max(1, int(frame_wh[1]))

        with self._lock:
            self._prune_expired_lost(now_mono)

            active_local_ids = {p.tracking_id for p in people}
            self._move_disappeared_to_lost(camera_id, active_local_ids)

            unmatched_people: list[tuple[TrackedPerson, np.ndarray | None, str | None, tuple[float, float] | None]] = []

            for p in people:
                key = (camera_id, p.tracking_id)
                emb = embeddings.get(p.tracking_id)
                # Ground-plane contact point (bottom-center of bbox) for floor homography
                gx = ((p.bbox[0] + p.bbox[2]) * 0.5) / w
                gy = p.bbox[3] / h
                proj = self._homography.project(camera_id, (gx, gy))
                floor_zone = proj[0] if proj is not None else None
                floor_xy = proj[1] if proj is not None else None

                existing = self._active.get(key)
                if existing is not None:
                    existing.last_seen = now_mono
                    if emb is not None:
                        existing.embedding = emb
                    existing.floor_zone = floor_zone
                    existing.floor_xy = floor_xy
                    # If this track was provisionally minted before embedding arrived, allow one upgrade attempt
                    if not existing.matched_from_link and (emb is not None or floor_xy is not None):
                        upgraded = self._try_match_single(
                            camera_id, emb, floor_zone, floor_xy, now_mono, exclude_gid=existing.global_id
                        )
                        if upgraded is not None:
                            existing.global_id = upgraded
                            existing.matched_from_link = True
                    p.global_track_id = existing.global_id
                else:
                    unmatched_people.append((p, emb, floor_zone, floor_xy))

            if unmatched_people:
                self._match_new_tracks(camera_id, unmatched_people, now_mono)

            return people

    def _move_disappeared_to_lost(self, camera_id: int, active_local_ids: set[int]) -> None:
        disappeared = [
            key for key in self._active
            if key[0] == camera_id and key[1] not in active_local_ids
        ]
        for key in disappeared:
            act = self._active.pop(key)
            # Only move to lost pool if no other camera is actively tracking this global_id
            still_active = any(other.global_id == act.global_id for other in self._active.values())
            if not still_active:
                self._lost[act.global_id] = _LostTrack(
                    global_id=act.global_id,
                    last_camera_id=camera_id,
                    embedding=act.embedding,
                    floor_zone=act.floor_zone,
                    floor_xy=act.floor_xy,
                    last_seen=act.last_seen,
                )

    def _prune_expired_lost(self, now_mono: float) -> None:
        ttl = self._topology.track_ttl_sec
        expired = [gid for gid, lost in self._lost.items() if (now_mono - lost.last_seen) > ttl]
        for gid in expired:
            self._lost.pop(gid, None)

    def _active_gids_on_camera(self, camera_id: int) -> set[int]:
        return {act.global_id for (cid, _), act in self._active.items() if cid == camera_id}

    def _try_match_single(
        self,
        camera_id: int,
        emb: np.ndarray | None,
        floor_zone: str | None,
        floor_xy: tuple[float, float] | None,
        now_mono: float,
        exclude_gid: int | None = None,
    ) -> int | None:
        used_on_cam = self._active_gids_on_camera(camera_id)
        # 1. Check overlapping active neighbors
        overlap_cams = self._overlap_neighbors.get(camera_id, set())
        if overlap_cams:
            best_gid: int | None = None
            best_cost = float("inf")
            for act in self._active.values():
                if (
                    act.camera_id not in overlap_cams
                    or act.global_id == exclude_gid
                    or act.global_id in used_on_cam
                ):
                    continue
                cost = self._overlap_pair_cost(emb, floor_zone, floor_xy, act)
                if cost is not None and cost < best_cost:
                    best_cost = cost
                    best_gid = act.global_id
            if best_gid is not None:
                return best_gid

        # 2. Check handoff lost pool
        if emb is not None:
            best_gid = None
            best_sim = self._topology.reid_sim_thresh
            for lost in self._lost.values():
                if (
                    lost.global_id == exclude_gid
                    or lost.global_id in used_on_cam
                    or lost.embedding is None
                ):
                    continue
                if not self._is_valid_handoff(lost.last_camera_id, camera_id, now_mono - lost.last_seen):
                    continue
                sim = cosine_similarity(emb, lost.embedding)
                if sim >= best_sim:
                    best_sim = sim
                    best_gid = lost.global_id
            if best_gid is not None:
                self._lost.pop(best_gid, None)
                return best_gid
        return None

    def _match_new_tracks(
        self,
        camera_id: int,
        unmatched: list[tuple[TrackedPerson, np.ndarray | None, str | None, tuple[float, float] | None]],
        now_mono: float,
    ) -> None:
        n_new = len(unmatched)
        used_on_cam = self._active_gids_on_camera(camera_id)
        overlap_cams = self._overlap_neighbors.get(camera_id, set())
        # Deduplicate by global_id and exclude any global_id already active on this camera
        seen_overlap_gids: set[int] = set()
        overlap_candidates: list[_ActiveTrack] = []
        for act in self._active.values():
            if (
                act.camera_id in overlap_cams
                and act.global_id not in used_on_cam
                and act.global_id not in seen_overlap_gids
            ):
                seen_overlap_gids.add(act.global_id)
                overlap_candidates.append(act)

        assigned_gids: dict[int, tuple[int, bool]] = {}

        # Step A: Hungarian assignment against overlapping active tracks
        if overlap_candidates:
            m = len(overlap_candidates)
            cost_mat = np.full((n_new, m), 1e6, dtype=np.float64)
            for i, (_, emb, fz, fxy) in enumerate(unmatched):
                for j, act in enumerate(overlap_candidates):
                    c = self._overlap_pair_cost(emb, fz, fxy, act)
                    if c is not None:
                        cost_mat[i, j] = c
            _, x_assign, _ = lap.lapjv(cost_mat, extend_cost=True, cost_limit=1.0)
            for i, j in enumerate(x_assign):
                if j >= 0 and cost_mat[i, j] < 1.0:
                    assigned_gids[i] = (overlap_candidates[j].global_id, True)

        # Step B: Hungarian assignment against lost handoff tracks for remaining unmatched
        remaining_idx = [i for i in range(n_new) if i not in assigned_gids and unmatched[i][1] is not None]
        lost_candidates = [
            lost for lost in self._lost.values()
            if lost.embedding is not None
            and self._is_valid_handoff(lost.last_camera_id, camera_id, now_mono - lost.last_seen)
        ]
        if remaining_idx and lost_candidates:
            cost_mat = np.full((len(remaining_idx), len(lost_candidates)), 1e6, dtype=np.float64)
            max_cost = 1.0 - self._topology.reid_sim_thresh
            for r_i, orig_i in enumerate(remaining_idx):
                emb = unmatched[orig_i][1]
                assert emb is not None
                for j, lost in enumerate(lost_candidates):
                    assert lost.embedding is not None
                    sim = cosine_similarity(emb, lost.embedding)
                    if sim >= self._topology.reid_sim_thresh:
                        cost_mat[r_i, j] = 1.0 - sim
            _, x_assign, _ = lap.lapjv(cost_mat, extend_cost=True, cost_limit=max_cost + 1e-6)
            for r_i, j in enumerate(x_assign):
                if j >= 0 and cost_mat[r_i, j] <= max_cost + 1e-6:
                    gid = lost_candidates[j].global_id
                    assigned_gids[remaining_idx[r_i]] = (gid, True)
                    self._lost.pop(gid, None)

        # Step C: Commit active tracks (minting new global IDs for anything still unmatched)
        for i, (p, emb, fz, fxy) in enumerate(unmatched):
            if i in assigned_gids:
                gid, matched = assigned_gids[i]
            else:
                gid = self._next_global_id
                self._next_global_id += 1
                matched = False
            p.global_track_id = gid
            self._active[(camera_id, p.tracking_id)] = _ActiveTrack(
                global_id=gid,
                camera_id=camera_id,
                local_id=p.tracking_id,
                embedding=emb,
                floor_zone=fz,
                floor_xy=fxy,
                last_seen=now_mono,
                matched_from_link=matched,
            )

    def _overlap_pair_cost(
        self,
        emb: np.ndarray | None,
        floor_zone: str | None,
        floor_xy: tuple[float, float] | None,
        act: _ActiveTrack,
    ) -> float | None:
        # Both cameras calibrated on the same floor zone -> MMP-style floor Euclidean distance
        if (
            floor_xy is not None
            and act.floor_xy is not None
            and floor_zone == act.floor_zone
        ):
            dist = math.hypot(floor_xy[0] - act.floor_xy[0], floor_xy[1] - act.floor_xy[1])
            if dist > self._topology.overlap_floor_dist_thresh:
                return None
            sim = cosine_similarity(emb, act.embedding) if (emb is not None and act.embedding is not None) else 0.8
            if emb is not None and act.embedding is not None and sim < self._topology.overlap_reid_sim_thresh:
                return None
            norm_dist = dist / self._topology.overlap_floor_dist_thresh
            return max(0.0, 0.7 * norm_dist + 0.3 * (1.0 - sim))

        # Uncalibrated overlapping fallback -> pure appearance ReID
        if emb is not None and act.embedding is not None:
            sim = cosine_similarity(emb, act.embedding)
            if sim >= self._topology.reid_sim_thresh:
                return 1.0 - sim
        return None

    def _is_valid_handoff(self, src_cam: int, dst_cam: int, dt: float) -> bool:
        if src_cam == dst_cam:
            return False
        # Allow brief re-appearance across overlapping cameras too
        if src_cam in self._overlap_neighbors.get(dst_cam, set()) and dt <= 3.0:
            return True
        for allowed_src, min_t, max_t in self._handoff_sources.get(dst_cam, []):
            if allowed_src == src_cam and min_t <= dt <= max_t:
                return True
        return False

    def get_deduplicated_active_count(self, camera_ids: Iterable[int] | None = None) -> int:
        """Count unique Global IDs currently active across ``camera_ids`` (or all cameras)."""
        cam_filter = set(camera_ids) if camera_ids is not None else None
        with self._lock:
            gids = {
                act.global_id
                for (cid, _), act in self._active.items()
                if cam_filter is None or cid in cam_filter
            }
            return len(gids)
