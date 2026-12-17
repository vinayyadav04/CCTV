"""Mall People Counter window renderer (camera feed on left, dark stats sidebar with controls)."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from ml_service.counting.line_counter import ZoneCountStats


@dataclass(slots=True)
class PaneLayout:
    camera_id: int
    x: int
    y: int
    w: int
    h: int


@dataclass(slots=True)
class ButtonRect:
    action: str  # "toggle_pause" | "step" | "toggle_mode" | "delete_gate" | "clear_gates"
    x: int
    y: int
    w: int
    h: int


def build_single_camera_window(
    camera_id: int,
    pane: np.ndarray | None,
    zone_stats: list[ZoneCountStats],
    total_in: int,
    total_out: int,
    tracked_persons: int,
    system_status: str = "RUNNING",
    paused: bool = False,
    view_mode: str | None = None,
    currently_in: int = 0,
    currently_out: int = 0,
    current_occupancy: int | None = None,
    left_width: int = 720,
    pane_height: int = 510,
    sidebar_width: int = 280,
) -> tuple[np.ndarray, PaneLayout, list[ButtonRect]]:
    """Compose one camera feed on the left with the dark Mall People Counter sidebar on the right."""
    total_w = left_width + sidebar_width
    canvas = np.full((pane_height, total_w, 3), (34, 30, 28), dtype=np.uint8)
    layout = PaneLayout(camera_id=camera_id, x=0, y=0, w=left_width, h=pane_height)
    buttons: list[ButtonRect] = []

    if pane is None:
        cv2.rectangle(canvas, (0, 0), (left_width, pane_height), (24, 24, 24), -1)
        cv2.putText(
            canvas,
            f"Cam {camera_id}: Connecting...",
            (30, pane_height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (180, 180, 180),
            2,
            cv2.LINE_AA,
        )
    else:
        resized = cv2.resize(pane, (left_width, pane_height), interpolation=cv2.INTER_AREA)
        canvas[0:pane_height, 0:left_width] = resized

    sx = left_width + 18
    sx_col2 = left_width + 150
    line_col = (70, 66, 62)

    cv2.putText(canvas, "MALL PEOPLE COUNTER", (sx, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.line(canvas, (sx, 48), (total_w - 16, 48), line_col, 1)

    # TOTAL IN / TOTAL OUT
    cv2.putText(canvas, "TOTAL IN", (sx, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 220, 140), 1, cv2.LINE_AA)
    cv2.putText(canvas, "TOTAL OUT", (sx_col2, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 130, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, str(total_in), (sx, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (80, 225, 80), 3, cv2.LINE_AA)
    cv2.putText(canvas, str(total_out), (sx_col2, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (75, 95, 245), 3, cv2.LINE_AA)
    cv2.line(canvas, (sx, 128), (total_w - 16, 128), line_col, 1)

    # CURRENT OCCUPANCY + LIVE SIDE COUNTS
    occupancy = current_occupancy if current_occupancy is not None else max(0, total_in - total_out)
    cv2.putText(canvas, "CURRENT OCCUPANCY", (sx, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 215, 215), 1, cv2.LINE_AA)
    cv2.putText(canvas, str(occupancy), (sx, 194), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 200, 255), 3, cv2.LINE_AA)
    cv2.putText(canvas, f"IN SIDE: {currently_in}", (sx_col2, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 225, 80), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"OUT SIDE: {currently_out}", (sx_col2, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (75, 95, 245), 1, cv2.LINE_AA)
    cv2.line(canvas, (sx, 212), (total_w - 16, 212), line_col, 1)

    # ENTRANCE STATISTICS
    cv2.putText(canvas, "ENTRANCE STATISTICS", (sx, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 175, 70), 2, cv2.LINE_AA)
    cy = 258
    step_y = 40 if len(zone_stats) <= 2 else 32
    for zs in zone_stats[:3]:
        cv2.putText(canvas, zs.zone_name, (sx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"IN: {zs.entries}", (sx, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 225, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"OUT: {zs.exits}", (sx_col2, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (75, 95, 245), 1, cv2.LINE_AA)
        cy += step_y

    # Clickable DEL GATE + CLEAR + optional MODE + PLAY/PAUSE + STEP buttons
    gate_btn_y = pane_height - 162
    cv2.rectangle(canvas, (sx, gate_btn_y), (sx + 118, gate_btn_y + 24), (60, 50, 120), -1)
    cv2.rectangle(canvas, (sx, gate_btn_y), (sx + 118, gate_btn_y + 24), (170, 160, 200), 1)
    cv2.putText(canvas, "DEL GATE (D)", (sx + 10, gate_btn_y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 240, 245), 1, cv2.LINE_AA)
    buttons.append(ButtonRect(action="delete_gate", x=sx, y=gate_btn_y, w=118, h=24))

    btn2_x = sx + 128
    cv2.rectangle(canvas, (btn2_x, gate_btn_y), (btn2_x + 118, gate_btn_y + 24), (65, 62, 60), -1)
    cv2.rectangle(canvas, (btn2_x, gate_btn_y), (btn2_x + 118, gate_btn_y + 24), (170, 170, 170), 1)
    cv2.putText(canvas, "CLEAR ALL (C)", (btn2_x + 8, gate_btn_y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)
    buttons.append(ButtonRect(action="clear_gates", x=btn2_x, y=gate_btn_y, w=118, h=24))

    if view_mode is not None:
        mode_y = pane_height - 130
        mode_w = 246
        cv2.rectangle(canvas, (sx, mode_y), (sx + mode_w, mode_y + 26), (55, 65, 85), -1)
        cv2.rectangle(canvas, (sx, mode_y), (sx + mode_w, mode_y + 26), (160, 180, 210), 1)
        cv2.putText(
            canvas,
            f"MODE: {view_mode}  (Click / M)",
            (sx + 14, mode_y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (240, 245, 255),
            1,
            cv2.LINE_AA,
        )
        buttons.append(ButtonRect(action="toggle_mode", x=sx, y=mode_y, w=mode_w, h=26))

    btn_y = pane_height - 96
    btn_h = 30
    btn1_w = 118
    btn2_w = 118
    btn1_col = (55, 145, 60) if paused else (40, 140, 190)
    cv2.rectangle(canvas, (sx, btn_y), (sx + btn1_w, btn_y + btn_h), btn1_col, -1)
    cv2.rectangle(canvas, (sx, btn_y), (sx + btn1_w, btn_y + btn_h), (210, 210, 210), 1)
    if paused:
        # Play triangle icon
        tri = np.array([[sx + 14, btn_y + 7], [sx + 14, btn_y + 23], [sx + 27, btn_y + 15]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri], (255, 255, 255))
        cv2.putText(canvas, "PLAY", (sx + 36, btn_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        # Pause bars icon
        cv2.rectangle(canvas, (sx + 13, btn_y + 7), (sx + 18, btn_y + 23), (255, 255, 255), -1)
        cv2.rectangle(canvas, (sx + 22, btn_y + 7), (sx + 27, btn_y + 23), (255, 255, 255), -1)
        cv2.putText(canvas, "PAUSE", (sx + 36, btn_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
    buttons.append(ButtonRect(action="toggle_pause", x=sx, y=btn_y, w=btn1_w, h=btn_h))

    btn2_x = sx + btn1_w + 10
    cv2.rectangle(canvas, (btn2_x, btn_y), (btn2_x + btn2_w, btn_y + btn_h), (75, 72, 68), -1)
    cv2.rectangle(canvas, (btn2_x, btn_y), (btn2_x + btn2_w, btn_y + btn_h), (180, 180, 180), 1)
    # Step forward icon (>|)
    tri2 = np.array([[btn2_x + 12, btn_y + 7], [btn2_x + 12, btn_y + 23], [btn2_x + 23, btn_y + 15]], dtype=np.int32)
    cv2.fillPoly(canvas, [tri2], (255, 255, 255))
    cv2.rectangle(canvas, (btn2_x + 25, btn_y + 7), (btn2_x + 28, btn_y + 23), (255, 255, 255), -1)
    cv2.putText(canvas, "+1 FRM", (btn2_x + 35, btn_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    buttons.append(ButtonRect(action="step", x=btn2_x, y=btn_y, w=btn2_w, h=btn_h))

    # TRACKING STATUS
    status_y = pane_height - 46
    cv2.line(canvas, (sx, status_y - 14), (total_w - 16, status_y - 14), line_col, 1)
    cv2.putText(canvas, f"Tracked persons: {tracked_persons}", (sx, status_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 225, 225), 1, cv2.LINE_AA)
    status_col = (80, 225, 80) if "RUNNING" in system_status or "SYNC" in system_status else (40, 200, 255)
    cv2.putText(canvas, f"SYSTEM: {system_status}", (sx, status_y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, status_col, 2, cv2.LINE_AA)

    return canvas, layout, buttons
