"""ML service entrypoint: RTSP/webcam ingestion and deterministic MP4 benchmarking."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import random
import time
import yaml

import cv2
import numpy as np
import torch

from ml_service.config.models import CameraConfig, ConnectionStatus, CountingZoneConfig
from ml_service.counting.dashboard_view import ButtonRect, PaneLayout, build_single_camera_window
from ml_service.ingestion.frame_queue import BoundedLatestFrameQueue
from ml_service.ingestion.rtsp_worker import RtspStreamWorker
from ml_service.pipeline.processor import FrameProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ml_service.main")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed)


def load_camera_configs(path: Path) -> list[CameraConfig]:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return [CameraConfig(**item) for item in raw.get("cameras", [])]


def save_camera_zones(config_path: Path, configs: list[CameraConfig]) -> None:
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg_by_id = {c.camera_id: c for c in configs}
    for cam_dict in raw.get("cameras", []):
        cid = cam_dict.get("camera_id")
        if cid in cfg_by_id:
            cam_dict["zones"] = [
                {
                    "zone_id": z.zone_id,
                    "zone_name": z.zone_name,
                    "zone_type": z.zone_type,
                    "p1": [round(z.p1[0], 3), round(z.p1[1], 3)],
                    "p2": [round(z.p2[0], 3), round(z.p2[1], 3)],
                    "gate_half_depth": round(z.gate_half_depth, 3),
                    "positive_cross_event": z.positive_cross_event,
                    "negative_cross_event": z.negative_cross_event,
                    "cooldown_sec": z.cooldown_sec,
                }
                for z in cfg_by_id[cid].zones
            ]
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh, sort_keys=False)
    logger.info("Saved updated gate zones to %s", config_path)


def _register_window_mouse(
    win_name: str,
    cfg: CameraConfig,
    proc: FrameProcessor,
    layout_ref: dict[int, PaneLayout],
    buttons_ref: dict[int, list[ButtonRect]],
    pending_points: dict[int, tuple[float, float] | None],
    selected_zones: dict[int, int | None],
    ui_state: dict[str, bool],
) -> None:
    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            for btn in buttons_ref.get(cfg.camera_id, []):
                if btn.x <= x < btn.x + btn.w and btn.y <= y < btn.y + btn.h:
                    if btn.action == "toggle_pause":
                        ui_state["paused"] = not ui_state["paused"]
                        ui_state["redraw"] = True
                    elif btn.action == "step":
                        ui_state["paused"] = True
                        ui_state["step_once"] = True
                    elif btn.action == "toggle_mode":
                        ui_state["cycle_mode"] = True
                    elif btn.action == "delete_gate":
                        ui_state["delete_gate"] = True
                    elif btn.action == "clear_gates":
                        ui_state["clear_gates"] = True
                    return

        lay = layout_ref.get(cfg.camera_id)
        if lay is None or x < lay.x or x >= lay.x + lay.w or y < lay.y or y >= lay.y + lay.h:
            return

        nx = round(max(0.0, min(1.0, (x - lay.x) / lay.w)), 3)
        ny = round(max(0.0, min(1.0, (y - lay.y) / lay.h)), 3)

        if event == cv2.EVENT_LBUTTONDOWN:
            first = pending_points.get(cfg.camera_id)
            if first is None:
                pending_points[cfg.camera_id] = (nx, ny)
                ui_state["redraw"] = True
            else:
                next_id = max((z.zone_id for z in cfg.zones), default=0) + 1
                new_zone = CountingZoneConfig(
                    zone_id=next_id,
                    zone_name=f"Gate {next_id}",
                    p1=first,
                    p2=(nx, ny),
                )
                cfg.zones.append(new_zone)
                proc.counter._ensure_zone_stat(new_zone)
                selected_zones[cfg.camera_id] = next_id
                pending_points[cfg.camera_id] = None
                ui_state["redraw"] = True
                logger.info(
                    "Added Cam %d Gate %d: p1=[%s, %s] p2=[%s, %s]",
                    cfg.camera_id,
                    next_id,
                    first[0],
                    first[1],
                    nx,
                    ny,
                )
        elif event == cv2.EVENT_RBUTTONDOWN and cfg.zones:
            sel_id = selected_zones.get(cfg.camera_id)
            target = next((z for z in cfg.zones if z.zone_id == sel_id), cfg.zones[0])
            target.positive_cross_event, target.negative_cross_event = (
                target.negative_cross_event,
                target.positive_cross_event,
            )
            ui_state["redraw"] = True
            logger.info(
                "Flipped Cam %d %s: positive=%s negative=%s",
                cfg.camera_id,
                target.zone_name,
                target.positive_cross_event,
                target.negative_cross_event,
            )

    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, on_mouse)


def _handle_gate_key(
    key: int,
    config_path: Path,
    configs: list[CameraConfig],
    procs: list[FrameProcessor],
    selected_zones: dict[int, int | None],
    pending_points: dict[int, tuple[float, float] | None],
) -> bool:
    """Handle Tab/f/d/c/+/-/s gate editing keys. Returns True if redraw is needed."""
    if key == 9:  # Tab: cycle selected gate
        for cfg in configs:
            if not cfg.zones:
                selected_zones[cfg.camera_id] = None
                continue
            ids = [z.zone_id for z in cfg.zones]
            cur = selected_zones.get(cfg.camera_id)
            nxt = ids[(ids.index(cur) + 1) % len(ids)] if cur in ids else ids[0]
            selected_zones[cfg.camera_id] = nxt
            logger.info("Cam %d selected Gate %d", cfg.camera_id, nxt)
        return True

    if key == ord("f"):
        for cfg in configs:
            if not cfg.zones:
                continue
            sel = selected_zones.get(cfg.camera_id)
            target = next((z for z in cfg.zones if z.zone_id == sel), cfg.zones[0])
            target.positive_cross_event, target.negative_cross_event = (
                target.negative_cross_event,
                target.positive_cross_event,
            )
            logger.info("Flipped Cam %d %s", cfg.camera_id, target.zone_name)
        return True

    if key in (ord("d"), 8):  # d or Backspace: delete selected gate
        for cfg, proc in zip(configs, procs):
            if not cfg.zones:
                continue
            sel = selected_zones.get(cfg.camera_id)
            target_id = sel if sel is not None else cfg.zones[-1].zone_id
            cfg.zones = [z for z in cfg.zones if z.zone_id != target_id]
            proc.counter.zone_stats.pop(target_id, None)
            selected_zones[cfg.camera_id] = cfg.zones[0].zone_id if cfg.zones else None
            logger.info("Deleted Cam %d Gate %d", cfg.camera_id, target_id)
        return True

    if key == ord("c"):  # Clear all gates
        for cfg, proc in zip(configs, procs):
            cfg.zones.clear()
            proc.counter.zone_stats.clear()
            selected_zones[cfg.camera_id] = None
            pending_points[cfg.camera_id] = None
            logger.info("Cleared all gates on Cam %d", cfg.camera_id)
        return True

    if key in (ord("+"), ord("="), ord("-")):
        delta = 0.005 if key in (ord("+"), ord("=")) else -0.005
        for cfg in configs:
            if not cfg.zones:
                continue
            sel = selected_zones.get(cfg.camera_id)
            target = next((z for z in cfg.zones if z.zone_id == sel), cfg.zones[0])
            target.gate_half_depth = max(0.0, min(0.20, target.gate_half_depth + delta))
            logger.info("Cam %d %s half_depth=%.3f", cfg.camera_id, target.zone_name, target.gate_half_depth)
        return True

    if key == ord("s"):
        save_camera_zones(config_path, configs)
        return False

    return False


def _is_visible(cfg: CameraConfig, view_mode: str) -> bool:
    if view_mode == "BOTH":
        return True
    is_head = "head" in cfg.model_name.lower()
    return is_head if view_mode == "HEAD" else (not is_head)


def _render_windows(
    pipelines: list[tuple[CameraConfig, FrameProcessor, str]],
    latest_panes: dict[int, object | None],
    layout_ref: dict[int, PaneLayout],
    buttons_ref: dict[int, list[ButtonRect]],
    view_mode: str,
    is_compare: bool,
    sys_status: str,
    paused: bool,
) -> None:
    if is_compare and view_mode in ("BODY", "HEAD"):
        # Single-window in-place toggle: show only the active model in one window
        active = next(
            (item for item in pipelines if _is_visible(item[0], view_mode)),
            pipelines[0],
        )
        cfg, proc, _ = active
        single_name = "Mall People Counter"
        composite, lay, btns = build_single_camera_window(
            camera_id=cfg.camera_id,
            pane=latest_panes[cfg.camera_id],  # type: ignore[arg-type]
            zone_stats=list(proc.counter.zone_stats.values()),
            total_in=proc.counter.stats.entries,
            total_out=proc.counter.stats.exits,
            tracked_persons=proc.counter.stats.in_frame,
            system_status=f"{sys_status} ({view_mode})",
            paused=paused,
            view_mode=view_mode,
            currently_in=proc.counter.stats.currently_in,
            currently_out=proc.counter.stats.currently_out,
            current_occupancy=proc.counter.stats.net_occupancy,
        )
        layout_ref[cfg.camera_id] = lay
        buttons_ref[cfg.camera_id] = btns
        # Also mirror under primary window camera_id so mouse clicks work in either BODY or HEAD view
        primary_id = pipelines[0][0].camera_id
        layout_ref[primary_id] = lay
        buttons_ref[primary_id] = btns
        cv2.imshow(single_name, composite)
        return

    all_zone_stats = [zs for _, proc, _ in pipelines for zs in proc.counter.zone_stats.values()]
    total_in = sum(proc.counter.stats.entries for _, proc, _ in pipelines)
    total_out = sum(proc.counter.stats.exits for _, proc, _ in pipelines)
    tracked_persons = sum(proc.counter.stats.in_frame for _, proc, _ in pipelines)

    for cfg, proc, win_name in pipelines:
        if not _is_visible(cfg, view_mode):
            try:
                cv2.destroyWindow(win_name)
            except cv2.error:
                pass
            continue
        w_zones = list(proc.counter.zone_stats.values()) if is_compare else all_zone_stats
        w_in = proc.counter.stats.entries if is_compare else total_in
        w_out = proc.counter.stats.exits if is_compare else total_out
        w_tracked = proc.counter.stats.in_frame if is_compare else tracked_persons
        w_curr_in = proc.counter.stats.currently_in if is_compare else sum(p.counter.stats.currently_in for _, p, _ in pipelines)
        w_curr_out = proc.counter.stats.currently_out if is_compare else sum(p.counter.stats.currently_out for _, p, _ in pipelines)
        w_occ = proc.counter.stats.net_occupancy if is_compare else sum(p.counter.stats.net_occupancy for _, p, _ in pipelines)
        composite, lay, btns = build_single_camera_window(
            camera_id=cfg.camera_id,
            pane=latest_panes[cfg.camera_id],  # type: ignore[arg-type]
            zone_stats=w_zones,
            total_in=w_in,
            total_out=w_out,
            tracked_persons=w_tracked,
            system_status=f"{sys_status} ({view_mode})" if is_compare else sys_status,
            paused=paused,
            view_mode=view_mode if is_compare else None,
            currently_in=w_curr_in,
            currently_out=w_curr_out,
            current_occupancy=w_occ,
        )
        layout_ref[cfg.camera_id] = lay
        buttons_ref[cfg.camera_id] = btns
        cv2.imshow(win_name, composite)


def _run_sync_file(
    config_path: Path,
    configs: list[CameraConfig],
    video_path: Path,
    display: bool,
    no_detect: bool,
    initial_mode: str,
) -> None:
    """Process a local MP4 deterministically with pause/play, frame-stepping, and multi-gate editing."""
    seed_everything(42)
    if not video_path.exists():
        raise SystemExit(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video file: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if video_fps <= 0:
        video_fps = 25.0

    pipelines: list[tuple[CameraConfig, FrameProcessor, str, int]] = []
    pending_points: dict[int, tuple[float, float] | None] = {}
    selected_zones: dict[int, int | None] = {
        cfg.camera_id: (cfg.zones[0].zone_id if cfg.zones else None) for cfg in configs
    }
    latest_panes: dict[int, object | None] = {cfg.camera_id: None for cfg in configs}
    layout_ref: dict[int, PaneLayout] = {}
    buttons_ref: dict[int, list[ButtonRect]] = {}
    # When display=True on a video file, start paused on frame 0 so user can draw/verify gates first
    ui_state = {
        "paused": display,
        "step_once": display,
        "redraw": False,
        "cycle_mode": False,
        "delete_gate": False,
        "clear_gates": False,
    }

    for cfg in configs:
        proc = FrameProcessor(config=cfg, enable_detect=not no_detect)
        stride = max(1, round(video_fps / cfg.inference_fps))
        win_name = "Mall People Counter" if (len(configs) > 1 and initial_mode != "BOTH") else f"Cam {cfg.camera_id} - {cfg.camera_name}"
        if display and (win_name != "Mall People Counter" or cfg == configs[0]):
            _register_window_mouse(win_name, cfg, proc, layout_ref, buttons_ref, pending_points, selected_zones, ui_state)
        pipelines.append((cfg, proc, win_name, stride))

    view_modes = ["BODY", "HEAD"] if initial_mode != "BOTH" else ["BOTH", "BODY", "HEAD"]
    view_mode = initial_mode
    is_compare = len(configs) > 1
    frame_idx = 0
    reset_ref_requested = False
    finished = False

    try:
        while True:
            if not finished and (not ui_state["paused"] or ui_state["step_once"]):
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        finished = True
                        logger.info("=== VIDEO ENDED: FINAL COMPARISON SUMMARY ===")
                        for cfg, proc, _, _ in pipelines:
                            logger.info(
                                "FINAL Cam %d (%s): IN=%d OUT=%d Occupancy=%d",
                                cfg.camera_id,
                                cfg.camera_name,
                                proc.counter.stats.entries,
                                proc.counter.stats.exits,
                                proc.counter.stats.net_occupancy,
                            )
                        break

                    sim_mono = frame_idx / video_fps
                    processed_any = False
                    for cfg, proc, _, stride in pipelines:
                        if frame_idx % stride != 0:
                            continue
                        processed_any = True
                        res = proc.process(
                            frame,
                            now_mono=sim_mono,
                            reset_reference=reset_ref_requested,
                            render=display,
                            pending_point=pending_points.get(cfg.camera_id),
                            selected_zone_id=selected_zones.get(cfg.camera_id),
                            paused=ui_state["paused"],
                        )
                        if display:
                            latest_panes[cfg.camera_id] = res.rendered_pane
                    reset_ref_requested = False
                    frame_idx += 1
                    if processed_any or not ui_state["step_once"]:
                        break
                ui_state["step_once"] = False
                if finished and not display:
                    break

            if display:
                if ui_state["cycle_mode"]:
                    view_mode = view_modes[(view_modes.index(view_mode) + 1) % len(view_modes)]
                    ui_state["cycle_mode"] = False
                    ui_state["redraw"] = True
                    logger.info("Switched view mode to %s", view_mode)
                if ui_state["delete_gate"]:
                    ui_state["delete_gate"] = False
                    _handle_gate_key(ord("d"), config_path, configs, [p for _, p, _, _ in pipelines], selected_zones, pending_points)
                    ui_state["redraw"] = True
                if ui_state["clear_gates"]:
                    ui_state["clear_gates"] = False
                    _handle_gate_key(ord("c"), config_path, configs, [p for _, p, _, _ in pipelines], selected_zones, pending_points)
                    ui_state["redraw"] = True

                if ui_state["redraw"] or ui_state["paused"]:
                    for cfg, proc, _, _ in pipelines:
                        pane = proc.rerender_last(
                            pending_point=pending_points.get(cfg.camera_id),
                            selected_zone_id=selected_zones.get(cfg.camera_id),
                            paused=ui_state["paused"],
                        )
                        if pane is not None:
                            latest_panes[cfg.camera_id] = pane
                    ui_state["redraw"] = False

                base_status = "FINISHED (Press Q)" if finished else ("PAUSED" if ui_state["paused"] else "SYNC FILE")
                _render_windows(
                    [(c, p, w) for c, p, w, _ in pipelines],
                    latest_panes,
                    layout_ref,
                    buttons_ref,
                    view_mode,
                    is_compare,
                    base_status,
                    ui_state["paused"],
                )
                key = cv2.waitKey(30 if (finished or ui_state["paused"]) else 1) & 0xFF
                if key == ord("q"):
                    break
                if key in (ord(" "), ord("p")) and not finished:
                    ui_state["paused"] = not ui_state["paused"]
                    ui_state["redraw"] = True
                elif key in (ord("n"), ord(".")) and not finished:
                    ui_state["paused"] = True
                    ui_state["step_once"] = True
                elif key == ord("r") and not finished:
                    reset_ref_requested = True
                    ui_state["redraw"] = True
                elif key == ord("m"):
                    view_mode = view_modes[(view_modes.index(view_mode) + 1) % len(view_modes)]
                    logger.info("Switched view mode to %s", view_mode)
                elif _handle_gate_key(
                    key,
                    config_path,
                    configs,
                    [p for _, p, _, _ in pipelines],
                    selected_zones,
                    pending_points,
                ):
                    ui_state["redraw"] = True
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        cap.release()
        if display:
            cv2.destroyAllWindows()


def main() -> None:
    seed_everything(42)
    parser = argparse.ArgumentParser(description="Mall Occupancy ML Service")
    parser.add_argument("--config", type=Path, default=Path("configs/cameras.example.yaml"))
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--no-detect", action="store_true")
    parser.add_argument("--mode", choices=["BOTH", "BODY", "HEAD"], default="BODY")
    parser.add_argument("--stop-on-eof", action="store_true")
    parser.add_argument("--sync-file", type=Path, default=None)
    args = parser.parse_args()

    configs = load_camera_configs(args.config)
    if not configs:
        raise SystemExit(f"No cameras configured in {args.config}")

    if args.sync_file is not None:
        _run_sync_file(
            config_path=args.config,
            configs=configs,
            video_path=args.sync_file,
            display=args.display,
            no_detect=args.no_detect,
            initial_mode=args.mode,
        )
        return

    live_pipelines: list[tuple[CameraConfig, BoundedLatestFrameQueue, RtspStreamWorker, FrameProcessor, str]] = []
    pending_points: dict[int, tuple[float, float] | None] = {}
    selected_zones: dict[int, int | None] = {
        cfg.camera_id: (cfg.zones[0].zone_id if cfg.zones else None) for cfg in configs
    }
    latest_panes: dict[int, object | None] = {cfg.camera_id: None for cfg in configs}
    layout_ref: dict[int, PaneLayout] = {}
    buttons_ref: dict[int, list[ButtonRect]] = {}
    ui_state = {
        "paused": False,
        "step_once": False,
        "redraw": False,
        "cycle_mode": False,
        "delete_gate": False,
        "clear_gates": False,
    }

    for cfg in configs:
        queue = BoundedLatestFrameQueue(max_size=cfg.queue_size)
        proc = FrameProcessor(config=cfg, enable_detect=not args.no_detect)

        def _on_alert(_cid: int, msg: str, _proc: FrameProcessor = proc) -> None:
            if "-> ONLINE" in msg:
                _proc.reset_on_reconnect()

        worker = RtspStreamWorker(config=cfg, queue=queue, on_alert=_on_alert)
        win_name = f"Cam {cfg.camera_id} - {cfg.camera_name}"
        if args.display:
            _register_window_mouse(win_name, cfg, proc, layout_ref, buttons_ref, pending_points, selected_zones, ui_state)
        worker.start()
        live_pipelines.append((cfg, queue, worker, proc, win_name))

    last_report = time.monotonic()
    reset_ref_requested = False
    view_modes = ["BOTH", "BODY", "HEAD"]
    view_mode = args.mode
    urls = [c.rtsp_url for c in configs]
    is_compare = len(urls) > len(set(urls))
    was_online: dict[int, bool] = {cfg.camera_id: False for cfg in configs}
    finished = False

    try:
        while True:
            updated_any = False
            for cfg, queue, worker, proc, _ in live_pipelines:
                packet = queue.pop_latest(timeout=0.01)
                if packet is None or (ui_state["paused"] and not ui_state["step_once"]):
                    continue
                updated_any = True
                res = proc.process(
                    packet.frame,
                    captured_at=packet.captured_at,
                    now_mono=packet.captured_at.timestamp(),
                    reset_reference=reset_ref_requested,
                    render=args.display,
                    pending_point=pending_points.get(cfg.camera_id),
                    selected_zone_id=selected_zones.get(cfg.camera_id),
                    paused=ui_state["paused"],
                )
                for ev in res.events:
                    logger.info(
                        "COUNT EVENT id=%s cam=%d floor=%d zone=%d track=%d type=%s",
                        ev.event_id,
                        ev.camera_id,
                        ev.floor_id,
                        ev.zone_id,
                        ev.tracking_id,
                        ev.event_type,
                    )
                if args.display:
                    latest_panes[cfg.camera_id] = res.rendered_pane

            ui_state["step_once"] = False
            reset_ref_requested = False

            statuses = [w.health_snapshot().status for _, _, w, _, _ in live_pipelines]
            for cfg, s in zip(configs, statuses):
                if s == ConnectionStatus.ONLINE:
                    was_online[cfg.camera_id] = True

            just_finished = (
                args.stop_on_eof
                and not finished
                and all(was_online.values())
                and all(s == ConnectionStatus.OFFLINE for s in statuses)
            )
            if just_finished:
                finished = True
                for _, _, w, _, _ in live_pipelines:
                    w.stop()
                logger.info("=== VIDEO ENDED: FINAL COMPARISON SUMMARY ===")
                for cfg, _, _, proc, _ in live_pipelines:
                    logger.info(
                        "FINAL Cam %d (%s): IN=%d OUT=%d Occupancy=%d",
                        cfg.camera_id,
                        cfg.camera_name,
                        proc.counter.stats.entries,
                        proc.counter.stats.exits,
                        proc.counter.stats.net_occupancy,
                    )
                if not args.display:
                    break

            if args.display:
                if ui_state["cycle_mode"]:
                    view_mode = view_modes[(view_modes.index(view_mode) + 1) % len(view_modes)]
                    ui_state["cycle_mode"] = False
                    ui_state["redraw"] = True
                    logger.info("Switched view mode to %s", view_mode)
                if ui_state["delete_gate"]:
                    ui_state["delete_gate"] = False
                    _handle_gate_key(ord("d"), args.config, configs, [p for _, _, _, p, _ in live_pipelines], selected_zones, pending_points)
                    ui_state["redraw"] = True
                if ui_state["clear_gates"]:
                    ui_state["clear_gates"] = False
                    _handle_gate_key(ord("c"), args.config, configs, [p for _, _, _, p, _ in live_pipelines], selected_zones, pending_points)
                    ui_state["redraw"] = True
                if ui_state["delete_gate"]:
                    ui_state["delete_gate"] = False
                    _handle_gate_key(ord("d"), config_path, configs, [p for _, p, _, _ in pipelines], selected_zones, pending_points)
                    ui_state["redraw"] = True
                if ui_state["clear_gates"]:
                    ui_state["clear_gates"] = False
                    _handle_gate_key(ord("c"), config_path, configs, [p for _, p, _, _ in pipelines], selected_zones, pending_points)
                    ui_state["redraw"] = True

                if ui_state["redraw"]:
                    for cfg, _, _, proc, _ in live_pipelines:
                        pane = proc.rerender_last(
                            pending_point=pending_points.get(cfg.camera_id),
                            selected_zone_id=selected_zones.get(cfg.camera_id),
                            paused=ui_state["paused"],
                        )
                        if pane is not None:
                            latest_panes[cfg.camera_id] = pane
                    ui_state["redraw"] = False
                    updated_any = True

                if updated_any or len(layout_ref) < len(live_pipelines) or just_finished:
                    sys_status = (
                        "FINISHED (Press Q)"
                        if finished
                        else ("PAUSED" if ui_state["paused"] else ("RUNNING" if all(s == ConnectionStatus.ONLINE for s in statuses) else "CONNECTING"))
                    )
                    _render_windows(
                        [(c, p, w) for c, _, _, p, w in live_pipelines],
                        latest_panes,
                        layout_ref,
                        buttons_ref,
                        view_mode,
                        is_compare,
                        sys_status,
                        ui_state["paused"],
                    )

                key = cv2.waitKey(30 if (finished or ui_state["paused"]) else 1) & 0xFF
                if key == ord("q"):
                    break
                if key in (ord(" "), ord("p")) and not finished:
                    ui_state["paused"] = not ui_state["paused"]
                    ui_state["redraw"] = True
                elif key in (ord("n"), ord(".")) and not finished:
                    ui_state["paused"] = True
                    ui_state["step_once"] = True
                elif key == ord("r") and not finished:
                    reset_ref_requested = True
                elif key == ord("m"):
                    view_mode = view_modes[(view_modes.index(view_mode) + 1) % len(view_modes)]
                    logger.info("Switched view mode to %s", view_mode)
                elif _handle_gate_key(
                    key,
                    args.config,
                    configs,
                    [p for _, _, _, p, _ in live_pipelines],
                    selected_zones,
                    pending_points,
                ):
                    ui_state["redraw"] = True

            if time.monotonic() - last_report >= 5.0:
                last_report = time.monotonic()
                for cfg, _, worker, proc, _ in live_pipelines:
                    h = worker.health_snapshot()
                    s = proc.counter.stats
                    logger.info(
                        "Status cam=%d health=%s in_frame=%d entries=%d exits=%d net=%d latency=%.0fms dropped=%d",
                        h.camera_id,
                        h.status.value,
                        s.in_frame,
                        s.entries,
                        s.exits,
                        s.net_occupancy,
                        proc.last_latency_ms,
                        h.dropped_frames,
                    )
                total_in = sum(p.counter.stats.entries for _, _, _, p, _ in live_pipelines)
                total_out = sum(p.counter.stats.exits for _, _, _, p, _ in live_pipelines)
                logger.info(
                    "MALL TOTAL: occupancy=%d total_in=%d total_out=%d",
                    max(0, total_in - total_out),
                    total_in,
                    total_out,
                )
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        for _, _, worker, _, _ in live_pipelines:
            worker.stop()
        if args.display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
