"""Dual-Line Gate (tripwire-pair) counting state machine with min-age and stitch support."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import time
import uuid

from ml_service.config.models import (
    CameraConfig,
    CountingEvent,
    CountingZoneConfig,
    TrackedPerson,
)
from ml_service.counting.line_counter import CameraCountStats, ZoneCountStats


def _signed_dist_and_proj(
    a: tuple[float, float],
    b: tuple[float, float],
    p: tuple[float, float],
) -> tuple[float, float]:
    """Return (signed_perpendicular_distance, projection_ratio_0_to_1)."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-12:
        return 0.0, -1.0
    length = math.sqrt(len_sq)
    cross = dx * (p[1] - a[1]) - dy * (p[0] - a[0])
    proj = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq
    return cross / length, proj


class DualLineGateCounter:
    """Counts crossings only when a tracked person traverses the full A <-> B gate depth."""

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._anchor_side: dict[tuple[int, int], int] = {}
        self._hit_counts: dict[int, int] = {}
        self._last_seen_mono: dict[int, float] = {}
        self._cooldowns: dict[tuple[int, int], float] = {}
        self.track_statuses: dict[int, str] = {}
        self.stats = CameraCountStats()
        self.zone_stats: dict[int, ZoneCountStats] = {
            z.zone_id: ZoneCountStats(zone_id=z.zone_id, zone_name=z.zone_name)
            for z in config.zones
        }

    def _ensure_zone_stat(self, zone: CountingZoneConfig) -> ZoneCountStats:
        if zone.zone_id not in self.zone_stats:
            self.zone_stats[zone.zone_id] = ZoneCountStats(
                zone_id=zone.zone_id,
                zone_name=zone.zone_name,
            )
        return self.zone_stats[zone.zone_id]

    def reset_transient(self) -> None:
        """Clear transient track state (e.g. on RTSP reconnect or OUT_OF_VIEW) without zeroing totals."""
        self._anchor_side.clear()
        self._hit_counts.clear()
        self._last_seen_mono.clear()

    def transfer_track_state(self, old_id: int, new_id: int) -> None:
        """Carry gate state from a lost track ID to a stitched new track ID."""
        if old_id in self._hit_counts:
            self._hit_counts[new_id] = self._hit_counts.pop(old_id)
        for zone in self._config.zones:
            old_key = (zone.zone_id, old_id)
            new_key = (zone.zone_id, new_id)
            if old_key in self._anchor_side:
                self._anchor_side[new_key] = self._anchor_side.pop(old_key)
            if old_key in self._cooldowns:
                self._cooldowns[new_key] = self._cooldowns.pop(old_key)

    def _zone_geometry(
        self,
        zone: CountingZoneConfig,
        pt: tuple[float, float],
        floor_mapper: Any | None = None,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], float]:
        half = max(0.004, zone.gate_half_depth)
        if (
            zone.use_floor_plane
            and floor_mapper is not None
            and floor_mapper.has_camera(self._config.camera_id)
        ):
            r1 = floor_mapper.project(self._config.camera_id, zone.p1)
            r2 = floor_mapper.project(self._config.camera_id, zone.p2)
            rp = floor_mapper.project(self._config.camera_id, pt)
            if r1 is not None and r2 is not None and rp is not None:
                return r1[1], r2[1], rp[1], half * floor_mapper.floor_span(self._config.camera_id)
        return zone.p1, zone.p2, pt, half

    def recompute_side_counts(
        self,
        people: list[TrackedPerson],
        ref_points: dict[int, tuple[float, float]] | None = None,
        reset_baseline: bool = False,
        floor_mapper: Any | None = None,
    ) -> None:
        """Recompute live IN SIDE / OUT SIDE counts from current zones and people."""
        if not self._config.zones:
            self.stats.currently_in = 0
            self.stats.currently_out = 0
            self.stats.initial_inside = 0
            return

        z0 = self._config.zones[0]
        in_is_pos = z0.positive_cross_event in ("ENTRY", "TRANSFER_IN")
        curr_in = 0
        curr_out = 0
        for person in people:
            pt = (
                ref_points.get(person.tracking_id, person.foot_point_norm)
                if ref_points
                else person.foot_point_norm
            )
            zp1, zp2, zpt, _ = self._zone_geometry(z0, pt, floor_mapper)
            dist0, _ = _signed_dist_and_proj(zp1, zp2, zpt)
            if (dist0 >= 0 and in_is_pos) or (dist0 < 0 and not in_is_pos):
                curr_in += 1
            else:
                curr_out += 1
        self.stats.currently_in = curr_in
        self.stats.currently_out = curr_out
        if reset_baseline or self.stats.initial_inside is None:
            self.stats.initial_inside = curr_in

    def update(
        self,
        people: list[TrackedPerson],
        timestamp: datetime | None = None,
        now_mono: float | None = None,
        zone_active: bool = True,
        ref_points: dict[int, tuple[float, float]] | None = None,
        floor_mapper: Any | None = None,
    ) -> list[CountingEvent]:
        ts = timestamp or datetime.now(timezone.utc)
        mono = now_mono if now_mono is not None else time.monotonic()
        self.stats.in_frame = len(people)

        if not zone_active:
            self.reset_transient()
            return []

        events: list[CountingEvent] = []
        for person in people:
            tid = person.tracking_id
            self._hit_counts[tid] = self._hit_counts.get(tid, 0) + 1
            self._last_seen_mono[tid] = mono

            pt = (
                ref_points.get(tid, person.foot_point_norm)
                if ref_points
                else person.foot_point_norm
            )

            for zone in self._config.zones:
                self._ensure_zone_stat(zone)
                ev = self._check_gate(zone, tid, pt, ts, mono, floor_mapper=floor_mapper)
                if ev is not None:
                    events.append(ev)

        self.recompute_side_counts(people, ref_points, floor_mapper=floor_mapper)

        stale = [tid for tid, seen in self._last_seen_mono.items() if (mono - seen) > 30.0]
        for tid in stale:
            self._last_seen_mono.pop(tid, None)
            self._hit_counts.pop(tid, None)
            for key in [k for k in self._anchor_side if k[1] == tid]:
                self._anchor_side.pop(key, None)

        return events

    def _check_gate(
        self,
        zone: CountingZoneConfig,
        tracking_id: int,
        pt: tuple[float, float],
        ts: datetime,
        mono: float,
        floor_mapper: Any | None = None,
    ) -> CountingEvent | None:
        zp1, zp2, zpt, half = self._zone_geometry(zone, pt, floor_mapper)
        dist, proj = _signed_dist_and_proj(zp1, zp2, zpt)
        if proj < -0.02 or proj > 1.02:
            return None

        curr_side = 1 if dist > half else (-1 if dist < -half else 0)
        if curr_side == 0:
            return None

        key = (zone.zone_id, tracking_id)
        prev_side = self._anchor_side.get(key)
        if prev_side is None:
            self._anchor_side[key] = curr_side
            return None

        if curr_side == prev_side:
            return None

        # Require minimum track age before counting to filter 1-frame detector blips
        if self._hit_counts.get(tracking_id, 0) < self._config.min_track_hits:
            return None

        last_cross = self._cooldowns.get(key)
        if last_cross is not None and (mono - last_cross) < zone.cooldown_sec:
            return None

        self._anchor_side[key] = curr_side

        event_type = (
            zone.positive_cross_event if curr_side > prev_side else zone.negative_cross_event
        )
        self._cooldowns[key] = mono
        self.track_statuses[tracking_id] = event_type

        zstat = self._ensure_zone_stat(zone)
        if event_type == "ENTRY":
            self.stats.entries += 1
            zstat.entries += 1
        elif event_type == "EXIT":
            self.stats.exits += 1
            zstat.exits += 1
        elif event_type == "TRANSFER_IN":
            self.stats.transfers_in += 1
            zstat.transfers_in += 1
        elif event_type == "TRANSFER_OUT":
            self.stats.transfers_out += 1
            zstat.transfers_out += 1

        return CountingEvent(
            event_id=str(uuid.uuid4()),
            mall_id=self._config.mall_id,
            floor_id=self._config.floor_id,
            camera_id=self._config.camera_id,
            zone_id=zone.zone_id,
            tracking_id=tracking_id,
            event_type=event_type,
            timestamp=ts,
        )
