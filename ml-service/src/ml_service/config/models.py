"""Configuration, detection, counting, and telemetry data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ConnectionStatus(str, Enum):
    ONLINE = "ONLINE"
    OFFLINE = "OFFLINE"
    DEGRADED = "DEGRADED"


EventTypeLiteral = Literal["ENTRY", "EXIT", "TRANSFER_IN", "TRANSFER_OUT"]


class CountingZoneConfig(BaseModel):
    zone_id: int
    zone_name: str
    zone_type: Literal["EXTERNAL_ENTRY_EXIT", "ELEVATOR", "ESCALATOR", "STAIRCASE"] = (
        "EXTERNAL_ENTRY_EXIT"
    )
    p1: tuple[float, float] = (0.0, 0.5)
    p2: tuple[float, float] = (1.0, 0.5)
    # Gate half-depth in normalized [0..1] coords for Dual-Line Gate (A <-> B).
    # Set to 0.0 to behave as a single line, or e.g. 0.03 for a 6% deep gate.
    gate_half_depth: float = Field(default=0.03, ge=0.0, le=0.25)
    use_floor_plane: bool = False
    positive_cross_event: EventTypeLiteral = "ENTRY"
    negative_cross_event: EventTypeLiteral = "EXIT"
    cooldown_sec: float = Field(default=2.0, ge=0.0)


class CameraConfig(BaseModel):
    camera_id: int
    mall_id: int
    floor_id: int
    camera_name: str
    rtsp_url: str
    is_active: bool = True
    camera_location: str = ""
    camera_role: Literal["ENTRANCE", "INTER_FLOOR", "CORRIDOR"] = "ENTRANCE"
    resolution: str = "1280x720"
    frame_rate: int = Field(default=25, ge=1)
    inference_fps: float = Field(default=5.0, gt=0.0)
    queue_size: int = Field(default=2, ge=1, le=30)
    reconnect_initial_sec: float = Field(default=1.0, gt=0.0)
    reconnect_max_sec: float = Field(default=30.0, gt=0.0)
    read_timeout_sec: float = Field(default=5.0, gt=0.0)
    model_name: str = "yolo26n.pt"
    tracker: str = "configs/bytetrack_cctv.yaml"
    conf_threshold: float = Field(default=0.30, ge=0.05, le=0.95)
    imgsz: int = Field(default=640, ge=160)
    anchor: Literal["foot", "center", "torso"] = "torso"
    stabilization_mode: Literal["AUTO", "HOMOGRAPHY", "NONE"] = "AUTO"
    min_inliers: int = Field(default=12, ge=4)
    stabilize_width: int = Field(default=320, ge=120)
    min_track_hits: int = Field(default=3, ge=1)
    stitch_max_age_sec: float = Field(default=1.5, ge=0.0)
    zones: list[CountingZoneConfig] = Field(default_factory=list)


@dataclass(slots=True)
class FramePacket:
    camera_id: int
    frame_index: int
    captured_at: datetime
    frame: Any


@dataclass(slots=True)
class TrackedPerson:
    tracking_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    foot_point_norm: tuple[float, float]
    global_track_id: int | None = None


@dataclass(slots=True)
class CountingEvent:
    event_id: str
    mall_id: int
    floor_id: int
    camera_id: int
    zone_id: int
    tracking_id: int
    event_type: str
    timestamp: datetime
    global_track_id: int | None = None


class CameraHomographyConfig(BaseModel):
    camera_id: int
    zone_group: str = "default"
    image_points: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    floor_points: list[tuple[float, float]] = Field(min_length=4, max_length=4)


class CameraLinkConfig(BaseModel):
    source_camera_id: int
    target_camera_id: int
    link_type: Literal["OVERLAPPING", "HANDOFF"] = "HANDOFF"
    min_travel_sec: float = Field(default=0.0, ge=0.0)
    max_travel_sec: float = Field(default=25.0, ge=0.0)
    bidirectional: bool = True


class TopologyConfig(BaseModel):
    links: list[CameraLinkConfig] = Field(default_factory=list)
    homographies: list[CameraHomographyConfig] = Field(default_factory=list)
    overlap_floor_dist_thresh: float = Field(default=1.2, gt=0.0)
    reid_sim_thresh: float = Field(default=0.60, ge=0.0, le=1.0)
    overlap_reid_sim_thresh: float = Field(default=0.50, ge=0.0, le=1.0)
    track_ttl_sec: float = Field(default=30.0, gt=0.0)


@dataclass(slots=True)
class StreamHealthSnapshot:
    camera_id: int
    status: ConnectionStatus
    received_frames: int = 0
    sampled_frames: int = 0
    dropped_frames: int = 0
    decode_errors: int = 0
    last_frame_received: datetime | None = None
    last_sampled_at: datetime | None = None
    reconnect_attempts: int = 0
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
