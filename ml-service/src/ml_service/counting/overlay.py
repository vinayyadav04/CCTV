"""OpenCV visualization overlay for camera feeds (multi-gate lines, IN/OUT sides, tracks)."""

from __future__ import annotations

from collections import deque
import math
from typing import Any

import cv2
import numpy as np

from ml_service.config.models import CameraConfig, TrackedPerson


def draw_camera_pane(
    frame: Any,
    config: CameraConfig,
    people: list[TrackedPerson],
    latency_ms: float,
    trails: dict[int, deque[tuple[float, float]]] | None = None,
    pending_point: tuple[float, float] | None = None,
    line_projector: Any | None = None,
    stab_status: str | None = None,
    selected_zone_id: int | None = None,
    paused: bool = False,
    track_statuses: dict[int, str] | None = None,
    floor_mapper: Any | None = None,
) -> np.ndarray:
    """Return an annotated camera frame with multi-gate lines, IN/OUT arrows, and tracks."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # 1. Virtual counting gates (Middle=White, Inside/IN=Green, Outside/OUT=Red)
    for zone in config.zones:
        is_sel = selected_zone_id is None or zone.zone_id == selected_zone_id
        thickness = 3 if is_sel else 2
        white_col = (255, 255, 255) if is_sel else (190, 190, 190)
        green_col = (40, 230, 40)
        red_col = (50, 60, 245)

        zp1, zp2 = (zone.p1, zone.p2)
        if line_projector is not None:
            zp1 = line_projector(zp1)
            zp2 = line_projector(zp2)
        p1 = (int(zp1[0] * w), int(zp1[1] * h))
        p2 = (int(zp2[0] * w), int(zp2[1] * h))
        cv2.line(canvas, p1, p2, white_col, thickness, cv2.LINE_AA)

        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2
        cv2.putText(
            canvas,
            f"{zone.zone_name}{'*' if is_sel and len(config.zones) > 1 else ''}",
            (max(12, p1[0] + 6), max(24, mid_y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            white_col,
            2,
            cv2.LINE_AA,
        )

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.hypot(dx, dy)
        if length > 1.0:
            nx = -dy / length
            ny = dx / length
            in_is_pos = zone.positive_cross_event in ("ENTRY", "TRANSFER_IN")
            pos_col = green_col if in_is_pos else red_col
            neg_col = red_col if in_is_pos else green_col

            if zone.gate_half_depth > 0.0:
                if (
                    zone.use_floor_plane
                    and floor_mapper is not None
                    and floor_mapper.has_camera(config.camera_id)
                ):
                    r1 = floor_mapper.project(config.camera_id, zp1)
                    r2 = floor_mapper.project(config.camera_id, zp2)
                    if r1 is not None and r2 is not None:
                        fp1, fp2 = r1[1], r2[1]
                        flen = max(1e-6, math.hypot(fp2[0] - fp1[0], fp2[1] - fp1[1]))
                        fnx = -(fp2[1] - fp1[1]) / flen
                        fny = (fp2[0] - fp1[0]) / flen
                        f_half = zone.gate_half_depth * floor_mapper.floor_span(config.camera_id)
                        pos1 = floor_mapper.project_to_image(config.camera_id, (fp1[0] + fnx * f_half, fp1[1] + fny * f_half))
                        pos2 = floor_mapper.project_to_image(config.camera_id, (fp2[0] + fnx * f_half, fp2[1] + fny * f_half))
                        neg1 = floor_mapper.project_to_image(config.camera_id, (fp1[0] - fnx * f_half, fp1[1] - fny * f_half))
                        neg2 = floor_mapper.project_to_image(config.camera_id, (fp2[0] - fnx * f_half, fp2[1] - fny * f_half))
                        if pos1 and pos2 and neg1 and neg2:
                            cv2.line(canvas, (int(pos1[0] * w), int(pos1[1] * h)), (int(pos2[0] * w), int(pos2[1] * h)), pos_col, 2, cv2.LINE_AA)
                            cv2.line(canvas, (int(neg1[0] * w), int(neg1[1] * h)), (int(neg2[0] * w), int(neg2[1] * h)), neg_col, 2, cv2.LINE_AA)
                else:
                    dnx = -(zp2[1] - zp1[1]) / max(1e-6, math.hypot(zp2[0] - zp1[0], zp2[1] - zp1[1]))
                    dny = (zp2[0] - zp1[0]) / max(1e-6, math.hypot(zp2[0] - zp1[0], zp2[1] - zp1[1]))
                    off_x = int(dnx * zone.gate_half_depth * w)
                    off_y = int(dny * zone.gate_half_depth * h)
                    cv2.line(canvas, (p1[0] + off_x, p1[1] + off_y), (p2[0] + off_x, p2[1] + off_y), pos_col, 2, cv2.LINE_AA)
                    cv2.line(canvas, (p1[0] - off_x, p1[1] - off_y), (p2[0] - off_x, p2[1] - off_y), neg_col, 2, cv2.LINE_AA)

            # Arrow toward positive side
            in_end = (int(mid_x + nx * 26), int(mid_y + ny * 26))
            out_end = (int(mid_x - nx * 22), int(mid_y - ny * 22))
            cv2.arrowedLine(canvas, (mid_x, mid_y), in_end, pos_col, 2, tipLength=0.35)
            cv2.putText(canvas, zone.positive_cross_event, (in_end[0] + 4, in_end[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, pos_col, 1, cv2.LINE_AA)
            cv2.putText(canvas, zone.negative_cross_event, (out_end[0] + 4, out_end[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, neg_col, 1, cv2.LINE_AA)

    if pending_point is not None:
        px = int(pending_point[0] * w)
        py = int(pending_point[1] * h)
        cv2.circle(canvas, (px, py), 6, (0, 0, 255), -1)

    # 2. Tracked people bounding boxes, trails, and anchor dots
    # Color code (BGR): IN -> Green, OUT -> Red, Uncounted -> White
    for p in people:
        id_label = (
            f"G:{p.global_track_id} (L:{p.tracking_id})"
            if p.global_track_id is not None
            else f"ID:{p.tracking_id}"
        )
        status = (track_statuses or {}).get(p.tracking_id)
        if status in ("ENTRY", "TRANSFER_IN"):
            box_col = (40, 230, 40)
            tag = f"{id_label} [IN]"
        elif status in ("EXIT", "TRANSFER_OUT"):
            box_col = (50, 60, 245)
            tag = f"{id_label} [OUT]"
        else:
            box_col = (180, 60, 0)  # Dark blue (BGR) for uncounted boxes
            tag = id_label

        x1, y1, x2, y2 = map(int, p.bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_col, 2)
        fx = int(p.foot_point_norm[0] * w)
        fy = int(p.foot_point_norm[1] * h)
        cv2.circle(canvas, (fx, fy), 4, (0, 150, 255), -1)

        if trails and p.tracking_id in trails:
            pts = [(int(tx * w), int(ty * h)) for tx, ty in trails[p.tracking_id]]
            for i in range(1, len(pts)):
                cv2.line(canvas, pts[i - 1], pts[i], (0, 150, 255), 2)

        label_y = max(20, y1 - 6)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(canvas, (x1, max(0, label_y - th - 4)), (x1 + tw + 6, label_y + 4), (160, 50, 0), -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 3, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # 3. Subtle bottom-left camera badge
    parts = [f"Cam {config.camera_id}", f"{latency_ms:.0f}ms"]
    if stab_status:
        parts.append(stab_status)
    if paused:
        parts.append("PAUSED (Space=Play, N=Step)")
    cv2.putText(
        canvas,
        " | ".join(parts),
        (14, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (40, 200, 255) if paused else (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return canvas
