"""FastAPI Configuration & Control Plane for multi-camera RTSP & gate management."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from ml_service.config.models import CameraConfig, CountingZoneConfig
from ml_service.pipeline.manager import StreamManager

STATIC_DIR = Path(__file__).parent / "static"


class CameraUpsertRequest(BaseModel):
    camera_id: int | None = None
    mall_id: int = 1
    floor_id: int = 1
    camera_name: str
    rtsp_url: str = ""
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


class ZonesUpdateRequest(BaseModel):
    zones: list[CountingZoneConfig]


class PauseRequest(BaseModel):
    paused: bool


def create_app(manager: StreamManager) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        manager.load_and_start()
        try:
            yield
        finally:
            manager.stop_all()

    app = FastAPI(title="Mall Occupancy Config Portal", version="2.0", lifespan=lifespan)

    @app.get("/api/cameras")
    def list_cameras():
        return {"cameras": manager.list_cameras()}

    @app.post("/api/cameras")
    def create_camera(req: CameraUpsertRequest):
        if not req.rtsp_url.strip():
            raise HTTPException(status_code=400, detail="rtsp_url is required")
        existing = manager.list_cameras()
        cid = req.camera_id or (max((c["camera_id"] for c in existing), default=100) + 1)
        cfg = CameraConfig(
            camera_id=cid,
            mall_id=req.mall_id,
            floor_id=req.floor_id,
            camera_name=req.camera_name,
            rtsp_url=req.rtsp_url.strip(),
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

    @app.post("/api/cameras/test")
    def test_stream(req: StreamTestRequest):
        return manager.test_stream(req.rtsp_url.strip())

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
            while True:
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

        @app.get("/")
        def index():
            return FileResponse(str(STATIC_DIR / "index.html"))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Mall Occupancy Web Configuration Portal")
    parser.add_argument("--config", type=Path, default=Path("configs/cameras.site.yaml"))
    parser.add_argument("--db", type=Path, default=Path("data/mall_occupancy.db"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-detect", action="store_true")
    args = parser.parse_args()

    mgr = StreamManager(
        config_path=args.config,
        enable_detect=not args.no_detect,
        db_path=args.db,
    )
    app = create_app(mgr)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
