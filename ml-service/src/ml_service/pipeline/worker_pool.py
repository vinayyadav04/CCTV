"""Multi-worker process sharding and FastAPI Gateway for 100+ cameras (bypasses Python GIL)."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from typing import Any
import yaml

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import httpx
import uvicorn

from ml_service.storage.sqlite_store import SqliteOccupancyStore

STATIC_DIR = Path(__file__).resolve().parent.parent / "api" / "static"


@dataclass(frozen=True, slots=True)
class ShardDescriptor:
    shard_id: int
    base_url: str
    config_path: Path


def partition_cameras(cameras: list[dict[str, Any]], num_shards: int) -> list[list[dict[str, Any]]]:
    """Distribute camera dicts evenly across ``num_shards`` worker shards."""
    n = max(1, num_shards)
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for idx, cam in enumerate(sorted(cameras, key=lambda c: int(c.get("camera_id", 0)))):
        buckets[idx % n].append(cam)
    return buckets


def write_shard_configs(
    master_config: Path,
    num_shards: int,
    out_dir: Path,
) -> list[Path]:
    """Split ``master_config`` into ``num_shards`` per-worker YAML files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw: dict[str, Any] = {}
    if master_config.exists():
        with master_config.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    cameras = raw.get("cameras", [])
    topology = raw.get("topology", {})
    buckets = partition_cameras(cameras, num_shards)

    paths: list[Path] = []
    for idx, cams in enumerate(buckets):
        p = out_dir / f"cameras.shard_{idx}.yaml"
        payload = {"cameras": cams, "topology": topology}
        with p.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(payload, fh, sort_keys=False)
        paths.append(p)
    return paths


def create_gateway_app(
    shards: list[ShardDescriptor],
    db_path: Path | None = None,
) -> FastAPI:
    """Create a FastAPI Gateway aggregating N worker shards behind one Web Portal."""
    cam_to_shard: dict[int, ShardDescriptor] = {}
    client_holder: dict[str, httpx.AsyncClient] = {}
    store = SqliteOccupancyStore(db_path) if db_path is not None else None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        client_holder["client"] = httpx.AsyncClient(timeout=5.0)
        try:
            yield
        finally:
            await client_holder["client"].aclose()
            if store is not None:
                store.close()

    app = FastAPI(title="Mall Occupancy Sharded Gateway", version="2.0", lifespan=lifespan)

    def _client() -> httpx.AsyncClient:
        return client_holder["client"]

    async def _fetch_all_cameras() -> list[dict[str, Any]]:
        c = _client()
        tasks = [c.get(f"{s.base_url}/api/cameras") for s in shards]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        merged: list[dict[str, Any]] = []
        for shard, resp in zip(shards, responses):
            if isinstance(resp, Exception) or resp.status_code != 200:
                continue
            for cam in resp.json().get("cameras", []):
                cam_to_shard[int(cam["camera_id"])] = shard
                merged.append(cam)
        merged.sort(key=lambda x: int(x["camera_id"]))
        return merged

    async def _resolve_shard(camera_id: int) -> ShardDescriptor:
        shard = cam_to_shard.get(camera_id)
        if shard is None:
            await _fetch_all_cameras()
            shard = cam_to_shard.get(camera_id)
        if shard is None:
            raise HTTPException(status_code=404, detail=f"Camera {camera_id} not found on any shard")
        return shard

    @app.get("/api/cameras")
    async def list_cameras():
        return {"cameras": await _fetch_all_cameras()}

    @app.get("/api/occupancy")
    async def get_occupancy():
        c = _client()
        responses = await asyncio.gather(
            *[c.get(f"{s.base_url}/api/occupancy") for s in shards],
            return_exceptions=True,
        )
        total_cams = online = total_in = total_out = total_occ = dedup = 0
        floors: dict[int, dict[str, int]] = {}
        for resp in responses:
            if isinstance(resp, Exception) or resp.status_code != 200:
                continue
            d = resp.json()
            total_cams += d.get("total_cameras", 0)
            online += d.get("online_cameras", 0)
            total_in += d.get("total_in", 0)
            total_out += d.get("total_out", 0)
            total_occ += d.get("total_occupancy", 0)
            dedup += d.get("deduplicated_active_visitors", 0)
            for fl in d.get("floors", []):
                fid = int(fl["floor_id"])
                agg = floors.setdefault(fid, {"floor_id": fid, "entries": 0, "exits": 0, "occupancy": 0})
                agg["entries"] += fl.get("entries", 0)
                agg["exits"] += fl.get("exits", 0)
                agg["occupancy"] += fl.get("occupancy", 0)
        return {
            "total_cameras": total_cams,
            "online_cameras": online,
            "total_in": total_in,
            "total_out": total_out,
            "total_occupancy": total_occ,
            "deduplicated_active_visitors": dedup,
            "floors": list(floors.values()),
            "shards": len(shards),
        }

    @app.get("/api/compute")
    async def get_compute():
        c = _client()
        responses = await asyncio.gather(
            *[c.get(f"{s.base_url}/api/compute") for s in shards],
            return_exceptions=True,
        )
        all_cams: list[dict[str, Any]] = []
        total_fps = 0.0
        total_ram = 0.0
        base: dict[str, Any] = {}
        for resp in responses:
            if isinstance(resp, Exception) or resp.status_code != 200:
                continue
            d = resp.json()
            if not base:
                base = dict(d)
            total_fps += d.get("total_actual_fps", 0.0)
            total_ram += d.get("process_ram_mb", 0.0)
            all_cams.extend(d.get("cameras", []))
        base["cameras"] = all_cams
        base["total_actual_fps"] = round(total_fps, 1)
        base["process_ram_mb"] = round(total_ram, 1)
        base["shards"] = len(shards)
        return base

    @app.post("/api/cameras")
    async def create_camera(request: Request):
        body = await request.json()
        cid = body.get("camera_id")
        if cid is not None and int(cid) in cam_to_shard:
            target = cam_to_shard[int(cid)]
        else:
            all_cams = await _fetch_all_cameras()
            counts = {s.shard_id: 0 for s in shards}
            for cam in all_cams:
                sh = cam_to_shard.get(int(cam["camera_id"]))
                if sh:
                    counts[sh.shard_id] += 1
            target = min(shards, key=lambda s: counts[s.shard_id])
        resp = await _client().post(f"{target.base_url}/api/cameras", json=body)
        return Response(content=resp.content, status_code=resp.status_code, media_type="application/json")

    @app.api_route("/api/cameras/{camera_id}/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def proxy_camera_subpath(camera_id: int, subpath: str, request: Request):
        shard = await _resolve_shard(camera_id)
        url = f"{shard.base_url}/api/cameras/{camera_id}/{subpath}"
        if request.url.query:
            url = f"{url}?{request.url.query}"
        body = await request.body()
        resp = await _client().request(request.method, url, content=body)
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )

    @app.delete("/api/cameras/{camera_id}")
    async def proxy_delete_camera(camera_id: int):
        shard = await _resolve_shard(camera_id)
        resp = await _client().delete(f"{shard.base_url}/api/cameras/{camera_id}")
        cam_to_shard.pop(camera_id, None)
        return Response(content=resp.content, status_code=resp.status_code, media_type="application/json")

    @app.get("/api/events")
    def get_events(limit: int = 100, floor_id: int | None = None, camera_id: int | None = None):
        if store is None:
            return {"events": []}
        return {"events": store.get_recent_events(limit=limit, floor_id=floor_id, camera_id=camera_id)}

    @app.get("/api/history")
    def get_history(floor_id: int | None = None, limit: int = 120):
        if store is None:
            return {"history": []}
        return {"history": store.get_occupancy_history(floor_id=floor_id, limit=limit)}

    @app.get("/api/health/db")
    def get_db_health():
        if store is None:
            return {"enabled": False}
        return {"enabled": True, **store.get_db_stats()}

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/")
        def index():
            return FileResponse(str(STATIC_DIR / "index.html"))

        @app.get("/cam-sender")
        def cam_sender():
            return FileResponse(str(STATIC_DIR / "cam_sender.html"))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Sharded ML Worker Pool + FastAPI Gateway")
    parser.add_argument("--config", type=Path, default=Path("configs/cameras.site.yaml"))
    parser.add_argument("--db", type=Path, default=Path("data/mall_occupancy.db"))
    parser.add_argument("--shards", type=int, default=4, help="Number of worker processes")
    parser.add_argument("--base-port", type=int, default=8101)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-detect", action="store_true")
    args = parser.parse_args()

    shard_paths = write_shard_configs(args.config, args.shards, Path("data/shards"))
    shards: list[ShardDescriptor] = []
    procs: list[subprocess.Popen[bytes]] = []

    for i, cfg_path in enumerate(shard_paths):
        sport = args.base_port + i
        shards.append(ShardDescriptor(shard_id=i, base_url=f"http://127.0.0.1:{sport}", config_path=cfg_path))
        cmd = [
            sys.executable,
            "-m",
            "ml_service.api.server",
            "--config",
            str(cfg_path),
            "--db",
            str(args.db),
            "--host",
            "127.0.0.1",
            "--port",
            str(sport),
        ]
        if args.no_detect:
            cmd.append("--no-detect")
        procs.append(subprocess.Popen(cmd))

    try:
        app = create_gateway_app(shards, db_path=args.db)
        uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=2)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
