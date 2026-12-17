"""Virtual line crossing detection and counting event generator."""

from __future__ import annotations

from dataclasses import dataclass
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


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Return True if line segment p1-p2 intersects segment q1-q2."""
    r = (p2[0] - p1[0], p2[1] - p1[1])
    s = (q2[0] - q1[0], q2[1] - q1[1])
    rxs = _cross(r[0], r[1], s[0], s[1])
    if abs(rxs) < 1e-9:
        return False

    q_p = (q1[0] - p1[0], q1[1] - p1[1])
    t = _cross(q_p[0], q_p[1], s[0], s[1]) / rxs
    u = _cross(q_p[0], q_p[1], r[0], r[1]) / rxs
    return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0


def _signed_distance(
    a: tuple[float, float],
    b: tuple[float, float],
    p: tuple[float, float],
) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return 0.0
    return _cross(dx, dy, p[0] - a[0], p[1] - a[1]) / length


@dataclass(slots=True)
class ZoneCountStats:
    zone_id: int
    zone_name: str
    entries: int = 0
    exits: int = 0
    transfers_in: int = 0
    transfers_out: int = 0


@dataclass(slots=True)
class CameraCountStats:
    in_frame: int = 0
    entries: int = 0
    exits: int = 0
    transfers_in: int = 0
    transfers_out: int = 0
    currently_in: int = 0
    currently_out: int = 0
    initial_inside: int | None = None

    @property
    def net_occupancy(self) -> int:
        base = self.initial_inside or 0
        return max(0, base + self.entries + self.transfers_in - self.exits - self.transfers_out)


class LineCrossingCounter:
    """Tracks per-person movement across configured virtual lines for one camera."""

    def __init__(self, config: CameraConfig, hysteresis: float = 0.005) -> None:
        self._config = config
        self._hysteresis = hysteresis
        self._prev_positions: dict[int, tuple[float, float]] = {}
        self._armed_side: dict[tuple[int, int], int] = {}
        self._last_seen_mono: dict[int, float] = {}
        self._cooldowns: dict[tuple[int, int], float] = {}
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

    def update(
        self,
        people: list[TrackedPerson],
        timestamp: datetime | None = None,
        now_mono: float | None = None,
        zone_active: bool = True,
        ref_points: dict[int, tuple[float, float]] | None = None,
    ) -> list[CountingEvent]:
        ts = timestamp or datetime.now(timezone.utc)
        mono = now_mono if now_mono is not None else time.monotonic()
        self.stats.in_frame = len(people)

        if not zone_active:
            self._prev_positions.clear()
            self._armed_side.clear()
            return []

        events: list[CountingEvent] = []
        for person in people:
            tid = person.tracking_id
            curr = (
                ref_points.get(tid, person.foot_point_norm)
                if ref_points
                else person.foot_point_norm
            )
            prev = self._prev_positions.get(tid)

            for zone in self._config.zones:
                self._ensure_zone_stat(zone)
                ev = self._check_zone_crossing(zone, tid, prev, curr, ts, mono)
                if ev is not None:
                    events.append(ev)

            self._prev_positions[tid] = curr
            self._last_seen_mono[tid] = mono

        stale = [tid for tid, seen in self._last_seen_mono.items() if (mono - seen) > 30.0]
        for tid in stale:
            self._last_seen_mono.pop(tid, None)
            self._prev_positions.pop(tid, None)
            for key in [k for k in self._armed_side if k[1] == tid]:
                self._armed_side.pop(key, None)

        return events

    def _check_zone_crossing(
        self,
        zone: CountingZoneConfig,
        tracking_id: int,
        prev: tuple[float, float] | None,
        curr: tuple[float, float],
        ts: datetime,
        mono: float,
    ) -> CountingEvent | None:
        key = (zone.zone_id, tracking_id)
        dist_curr = _signed_distance(zone.p1, zone.p2, curr)
        curr_side = 1 if dist_curr > self._hysteresis else (-1 if dist_curr < -self._hysteresis else 0)

        prev_side = self._armed_side.get(key)
        if prev_side is None:
            if curr_side != 0:
                self._armed_side[key] = curr_side
            return None

        if prev is None or curr_side == 0 or curr_side == prev_side:
            return None

        # Person moved decisively from one side of the hysteresis band to the other;
        # also verify the trajectory intersects the finite segment (with small margin).
        if not _segments_intersect(prev, curr, zone.p1, zone.p2):
            # Update armed side if they walked around the endpoint without crossing the segment
            self._armed_side[key] = curr_side
            return None

        last_cross = self._cooldowns.get(key)
        self._armed_side[key] = curr_side
        if last_cross is not None and (mono - last_cross) < zone.cooldown_sec:
            return None

        event_type = (
            zone.positive_cross_event if curr_side > prev_side else zone.negative_cross_event
        )
        self._cooldowns[key] = mono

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
