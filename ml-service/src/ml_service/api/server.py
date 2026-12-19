"""FastAPI Configuration & Control Plane for multi-camera RTSP & gate management."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import csv
import io
from pathlib import Path
import threading
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from ml_service.config.credentials import NvrBrand, build_nvr_rtsp_url, build_rtsp_url
from ml_service.config.models import CameraConfig, CountingZoneConfig, TopologyConfig
from ml_service.pipeline.manager import StreamManager

STATIC_DIR = Path(__file__).parent / "static"


class CameraUpsertRequest(BaseModel):
    camera_id: int | None = None
    mall_id: int = 1
    floor_id: int = 1
    camera_name: str
    rtsp_url: str = ""
    rtsp_username: str = ""
    rtsp_password: str = ""
    camera_location: str = ""
    camera_role: Literal["ENTRANCE", "INTER_FLOOR", "CORRIDOR"] = "ENTRANCE"
    is_active: bool = True
    inference_fps: float = Field(default=10.0, gt=0.0)
    model_name: str = "yolo26n.pt"
    anchor: Literal["foot", "center", "torso"] = "torso"
    stabilization_mode: Literal["AUTO", "HOMOGRAPHY", "NONE"] = "AUTO"
    conf_threshold: float = Field(default=0.30, ge=0.05, le=0.95)
    imgsz: int = Field(default=640, ge=160)
    zones: list[CountingZoneConfig] = Field(default_factory=list)


class StreamTestRequest(BaseModel):
    rtsp_url: str
    rtsp_username: str = ""
    rtsp_password: str = ""


class BulkNvrRequest(BaseModel):
    nvr_ip: str
    brand: NvrBrand = "hikvision"
    username: str = "admin"
    password: str = ""
    port: int = Field(default=554, ge=1, le=65535)
    start_channel: int = Field(default=1, ge=1, le=256)
    end_channel: int = Field(default=16, ge=1, le=256)
    floor_id: int = 1
    name_prefix: str = "NVR Cam"
    inference_fps: float = Field(default=5.0, gt=0.0)
    model_name: str = "yolo26n.pt"
    substream: bool = True


class ZonesUpdateRequest(BaseModel):
    zones: list[CountingZoneConfig]


class PauseRequest(BaseModel):
    paused: bool


class BrowserRegisterRequest(BaseModel):
    camera_name: str = "Browser Cam"
    floor_id: int = 1
    inference_fps: float = Field(default=10.0, gt=0.0)
    anchor: Literal["foot", "center", "torso"] = "center"
    device_id: str = ""


def create_app(manager: StreamManager) -> FastAPI:
    shutdown_flag = threading.Event()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        prev_handler = loop.get_exception_handler()

        def _quiet_winerror_handler(lp: asyncio.AbstractEventLoop, ctx: dict) -> None:
            exc = ctx.get("exception")
            if isinstance(exc, ConnectionResetError):
                return
            if prev_handler is not None:
                prev_handler(lp, ctx)
            else:
                lp.default_exception_handler(ctx)

        loop.set_exception_handler(_quiet_winerror_handler)
        shutdown_flag.clear()
        manager.load_and_start()
        try:
            yield
        finally:
            shutdown_flag.set()
            manager.stop_all()

    app = FastAPI(title="Mall Occupancy Config Portal", version="2.0", lifespan=lifespan)

    @app.get("/api/cameras")
    def list_cameras():
        return {"cameras": manager.list_cameras()}

    @app.post("/api/cameras/register-browser")
    def register_browser_camera(req: BrowserRegisterRequest):
        existing = manager.list_cameras()
        source_tag = f"browser:{req.device_id.strip()}" if req.device_id.strip() else ""
        match = (
            next((c for c in existing if c["rtsp_url_masked"] == source_tag), None)
            if source_tag
            else None
        )
        cid = match["camera_id"] if match else (max((c["camera_id"] for c in existing), default=100) + 1)
        prev_zones = manager._configs[cid].zones if cid in manager._configs else []
        cfg = CameraConfig(
            camera_id=cid,
            mall_id=1,
            floor_id=req.floor_id,
            camera_name=req.camera_name,
            rtsp_url=source_tag or f"browser:{cid}",
            is_active=True,
            inference_fps=req.inference_fps,
            anchor=req.anchor,
            zones=prev_zones,
        )
        manager.add_or_update_camera(cfg, persist=True)
        return {"camera_id": cid, "ws_path": f"/ws/ingest/{cid}"}

    @app.websocket("/ws/ingest/{camera_id}")
    async def ws_ingest(websocket: WebSocket, camera_id: int):
        await websocket.accept()
        try:
            while not shutdown_flag.is_set():
                data = await websocket.receive_bytes()
                manager.push_external_frame(camera_id, data)
        except (WebSocketDisconnect, ConnectionResetError, RuntimeError):
            pass

    @app.websocket("/ws/grid")
    async def ws_grid(websocket: WebSocket):
        """Single multiplexed WebSocket pushing [4B big-endian cam_id][JPEG] for subscribed tiles."""
        await websocket.accept()
        subscribed: list[int] = []
        fps = 4.0

        async def _recv_loop():
            nonlocal subscribed, fps
            while not shutdown_flag.is_set():
                msg = await websocket.receive_json()
                if isinstance(msg, dict):
                    if "subscribe" in msg and isinstance(msg["subscribe"], list):
                        subscribed = [int(x) for x in msg["subscribe"][:24]]
                    if "fps" in msg:
                        fps = max(1.0, min(15.0, float(msg["fps"])))

        recv_task = asyncio.create_task(_recv_loop())
        try:
            while not shutdown_flag.is_set():
                interval = 1.0 / max(1.0, fps)
                for cid in list(subscribed):
                    jpeg = manager.get_grid_thumbnail_jpeg(cid)
                    if jpeg is not None:
                        header = int(cid).to_bytes(4, "big")
                        await websocket.send_bytes(header + jpeg)
                await asyncio.sleep(interval)
        except (WebSocketDisconnect, ConnectionResetError, RuntimeError):
            pass
        finally:
            recv_task.cancel()

    @app.post("/api/cameras")
    def create_camera(req: CameraUpsertRequest):
        if not req.rtsp_url.strip():
            raise HTTPException(status_code=400, detail="rtsp_url is required")
        existing = manager.list_cameras()
        cid = req.camera_id or (max((c["camera_id"] for c in existing), default=100) + 1)
        final_url = build_rtsp_url(req.rtsp_url, req.rtsp_username, req.rtsp_password)
        cfg = CameraConfig(
            camera_id=cid,
            mall_id=req.mall_id,
            floor_id=req.floor_id,
            camera_name=req.camera_name,
            rtsp_url=final_url,
            camera_location=req.camera_location,
            camera_role=req.camera_role,
            is_active=req.is_active,
            inference_fps=req.inference_fps,
            model_name=req.model_name,
            anchor=req.anchor,
            stabilization_mode=req.stabilization_mode,
            conf_threshold=req.conf_threshold,
            imgsz=req.imgsz,
            zones=req.zones,
        )
        manager.add_or_update_camera(cfg, persist=True)
        return {"camera_id": cid, "status": "saved"}

    @app.put("/api/cameras/{camera_id}")
    def update_camera(camera_id: int, req: CameraUpsertRequest):
        existing = manager._configs.get(camera_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Camera not found")

        new_url = req.rtsp_url.strip()
        if not new_url or "***:***" in new_url:
            new_url = existing.rtsp_url
        if req.rtsp_username.strip() or req.rtsp_password:
            new_url = build_rtsp_url(new_url, req.rtsp_username, req.rtsp_password)

        cfg = CameraConfig(
            camera_id=camera_id,
            mall_id=req.mall_id,
            floor_id=req.floor_id,
            camera_name=req.camera_name,
            rtsp_url=new_url,
            camera_location=req.camera_location,
            camera_role=req.camera_role,
            is_active=req.is_active,
            inference_fps=req.inference_fps,
            model_name=req.model_name,
            anchor=req.anchor,
            stabilization_mode=req.stabilization_mode,
            conf_threshold=req.conf_threshold,
            imgsz=req.imgsz,
            zones=req.zones if req.zones else existing.zones,
        )
        manager.add_or_update_camera(cfg, persist=True)
        return {"camera_id": camera_id, "status": "updated"}

    @app.delete("/api/cameras/{camera_id}")
    def delete_camera(camera_id: int):
        if not manager.remove_camera(camera_id, persist=True):
            raise HTTPException(status_code=404, detail="Camera not found")
        return {"camera_id": camera_id, "status": "deleted"}

    @app.put("/api/cameras/{camera_id}/zones")
    def update_zones(camera_id: int, req: ZonesUpdateRequest):
        if not manager.update_zones(camera_id, req.zones, persist=True):
            raise HTTPException(status_code=404, detail="Camera not found")
        return {"camera_id": camera_id, "zones": len(req.zones), "status": "applied"}

    @app.post("/api/cameras/{camera_id}/pause")
    def set_pause(camera_id: int, req: PauseRequest):
        if not manager.set_paused(camera_id, req.paused):
            raise HTTPException(status_code=404, detail="Camera not running")
        return {"camera_id": camera_id, "paused": req.paused}

    @app.post("/api/cameras/{camera_id}/step")
    def step_camera(camera_id: int):
        if not manager.step_frame(camera_id):
            raise HTTPException(status_code=404, detail="Camera not running")
        return {"camera_id": camera_id, "stepped": True}

    @app.post("/api/cameras/bulk-nvr")
    def bulk_add_nvr(req: BulkNvrRequest):
        if not req.nvr_ip.strip():
            raise HTTPException(status_code=400, detail="nvr_ip is required")
        if req.end_channel < req.start_channel:
            raise HTTPException(status_code=400, detail="end_channel must be >= start_channel")
        existing = manager.list_cameras()
        next_cid = max((c["camera_id"] for c in existing), default=100) + 1
        added_ids: list[int] = []
        for ch in range(req.start_channel, req.end_channel + 1):
            url = build_nvr_rtsp_url(
                brand=req.brand,
                ip=req.nvr_ip,
                channel=ch,
                username=req.username,
                password=req.password,
                port=req.port,
                substream=req.substream,
            )
            cfg = CameraConfig(
                camera_id=next_cid,
                mall_id=1,
                floor_id=req.floor_id,
                camera_name=f"{req.name_prefix} Ch {ch}",
                rtsp_url=url,
                inference_fps=req.inference_fps,
                model_name=req.model_name,
            )
            manager.add_or_update_camera(cfg, persist=False)
            added_ids.append(next_cid)
            next_cid += 1
        manager.save_config()
        return {"added_count": len(added_ids), "camera_ids": added_ids}

    @app.post("/api/cameras/import-csv")
    async def import_cameras_csv(file: UploadFile = File(...)):
        raw_bytes = await file.read()
        text = raw_bytes.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        existing = manager.list_cameras()
        next_cid = max((c["camera_id"] for c in existing), default=100) + 1
        added_ids: list[int] = []
        for row in reader:
            norm = {str(k).strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
            name = norm.get("camera_name") or norm.get("name") or f"Cam {next_cid}"
            floor_id = int(norm.get("floor_id") or 1)
            fps = float(norm.get("inference_fps") or norm.get("fps") or 5.0)
            model_name = norm.get("model_name") or "yolo26n.pt"
            user = norm.get("username") or norm.get("user") or ""
            pwd = norm.get("password") or norm.get("pass") or ""
            url = norm.get("rtsp_url") or norm.get("url") or ""
            if not url and norm.get("ip"):
                brand_val = (norm.get("brand") or "hikvision").lower()
                ch_val = int(norm.get("channel") or 1)
                port_val = int(norm.get("port") or 554)
                url = build_nvr_rtsp_url(
                    brand=brand_val,  # type: ignore[arg-type]
                    ip=norm["ip"],
                    channel=ch_val,
                    username=user,
                    password=pwd,
                    port=port_val,
                )
            else:
                url = build_rtsp_url(url, user, pwd)
            if not url:
                continue
            cfg = CameraConfig(
                camera_id=next_cid,
                mall_id=1,
                floor_id=floor_id,
                camera_name=name,
                rtsp_url=url,
                inference_fps=fps,
                model_name=model_name,
            )
            manager.add_or_update_camera(cfg, persist=False)
            added_ids.append(next_cid)
            next_cid += 1
        if added_ids:
            manager.save_config()
        return {"added_count": len(added_ids), "camera_ids": added_ids}

    @app.post("/api/cameras/test")
    def test_stream(req: StreamTestRequest):
        final_url = build_rtsp_url(req.rtsp_url, req.rtsp_username, req.rtsp_password)
        return manager.test_stream(final_url)

    @app.post("/api/videos/upload")
    async def upload_video(file: UploadFile = File(...)):
        videos_dir = Path("data/videos")
        videos_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename or "test_video.mp4").name
        dest = videos_dir / safe_name
        content = await file.read()
        dest.write_bytes(content)
        return {"path": str(dest.resolve()), "filename": safe_name}

    @app.get("/api/cameras/{camera_id}/snapshot")
    def get_snapshot(camera_id: int, raw: bool = True):
        jpeg = manager.get_snapshot_jpeg(camera_id, raw=raw)
        if jpeg is None:
            raise HTTPException(status_code=404, detail="Snapshot not yet available")
        return Response(content=jpeg, media_type="image/jpeg")

    @app.get("/api/cameras/{camera_id}/stream")
    async def stream_camera(camera_id: int):
        async def frame_gen():
            while not shutdown_flag.is_set():
                jpeg = manager.get_snapshot_jpeg(camera_id, raw=False)
                if jpeg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                await asyncio.sleep(0.1)

        return StreamingResponse(
            frame_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/occupancy")
    def get_occupancy():
        return manager.get_occupancy_summary()

    @app.get("/api/compute")
    def get_compute():
        return manager.get_compute_metrics()

    @app.get("/api/events")
    def get_events(limit: int = 100, floor_id: int | None = None, camera_id: int | None = None):
        if manager.store is None:
            return {"events": []}
        return {"events": manager.store.get_recent_events(limit=limit, floor_id=floor_id, camera_id=camera_id)}

    @app.get("/api/history")
    def get_history(floor_id: int | None = None, limit: int = 120):
        if manager.store is None:
            return {"history": []}
        return {"history": manager.store.get_occupancy_history(floor_id=floor_id, limit=limit)}

    @app.get("/api/reports/footfall")
    def get_footfall():
        if manager.store is None:
            return {"floors": []}
        rows = manager.store.get_footfall_report()
        cams = manager.list_cameras()
        live_by_floor: dict[int, int] = {}
        for c in cams:
            fid = c["floor_id"]
            live_by_floor[fid] = live_by_floor.get(fid, 0) + c.get("currently_in", 0)
        for r in rows:
            r["CurrentlyInside"] = live_by_floor.get(r["FloorId"], 0)
        return {"floors": rows}

    @app.get("/api/health/db")
    def get_db_health():
        if manager.store is None:
            return {"enabled": False}
        return {"enabled": True, **manager.store.get_db_stats()}

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/api/topology")
        def get_topology():
            return manager.get_topology()

        @app.put("/api/topology")
        def update_topology(topology: TopologyConfig):
            return manager.update_topology(topology)

        @app.get("/")
        def index():
            return FileResponse(str(STATIC_DIR / "index.html"))

        @app.get("/cam-sender")
        def cam_sender():
            return FileResponse(str(STATIC_DIR / "cam_sender.html"))

    return app


def _ensure_self_signed_cert(cert_dir: Path) -> tuple[Path, Path]:
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_file = cert_dir / "server.crt"
    key_file = cert_dir / "server.key"
    if cert_file.exists() and key_file.exists():
        return cert_file, key_file

    from datetime import datetime, timedelta, timezone
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "mall-occupancy-local")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=365))
        .sign(key, hashes.SHA256())
    )
    key_file.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_file, key_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Mall Occupancy Web Configuration Portal")
    parser.add_argument("--config", type=Path, default=Path("configs/cameras.site.yaml"))
    parser.add_argument("--db", type=Path, default=Path("data/mall_occupancy.db"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--https", action="store_true", help="Serve with self-signed HTTPS for LAN browser camera sharing")
    parser.add_argument("--no-detect", action="store_true")
    args = parser.parse_args()

    mgr = StreamManager(
        config_path=args.config,
        enable_detect=not args.no_detect,
        db_path=args.db,
    )
    app = create_app(mgr)
    ssl_kwargs = {}
    if args.https:
        cert, key = _ensure_self_signed_cert(Path("data/certs"))
        ssl_kwargs = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=2, **ssl_kwargs)


if __name__ == "__main__":
    main()
