from pathlib import Path
import time

from fastapi.testclient import TestClient
import cv2
import numpy as np

from ml_service.api.server import create_app
from ml_service.pipeline.manager import StreamManager, mask_rtsp_url


class FakeCap:
    def __init__(self, _url: str) -> None:
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, object]:
        time.sleep(0.01)
        return True, np.zeros((240, 320, 3), dtype=np.uint8)

    def release(self) -> None:
        self._opened = False


def test_mask_rtsp_url_hides_credentials() -> None:
    assert mask_rtsp_url("rtsp://admin:secret123@192.168.1.50:554/stream1") == (
        "rtsp://***:***@192.168.1.50:554/stream1"
    )
    assert mask_rtsp_url("webcam:0") == "webcam:0"


def test_config_api_crud_hot_reload_and_snapshot(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cameras.yaml"
    mgr = StreamManager(config_path=cfg_file, enable_detect=False, capture_factory=FakeCap)
    app = create_app(mgr)

    with TestClient(app) as client:
        # 1. Test stream probe
        res = client.post("/api/cameras/test", json={"rtsp_url": "rtsp://admin:pw@10.0.0.5/s1"})
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] is True
        assert body["width"] == 320 and body["height"] == 240
        assert len(body["snapshot_b64"]) > 0

        # 2. Add camera & verify masked URL
        res = client.post(
            "/api/cameras",
            json={
                "camera_name": "East Gate",
                "floor_id": 2,
                "rtsp_url": "rtsp://admin:pw@10.0.0.5:554/s1",
            },
        )
        assert res.status_code == 200
        cid = res.json()["camera_id"]

        cams = client.get("/api/cameras").json()["cameras"]
        assert len(cams) == 1
        assert cams[0]["rtsp_url_masked"] == "rtsp://***:***@10.0.0.5:554/s1"

        # 3. Wait briefly for fake capture to populate snapshot
        deadline = time.monotonic() + 2.0
        snap_ok = False
        while time.monotonic() < deadline:
            if client.get(f"/api/cameras/{cid}/snapshot").status_code == 200:
                snap_ok = True
                break
            time.sleep(0.05)
        assert snap_ok is True

        # 4. Update camera with masked URL -> preserves original credentials
        res = client.put(
            f"/api/cameras/{cid}",
            json={
                "camera_name": "East Gate Updated",
                "floor_id": 2,
                "rtsp_url": "rtsp://***:***@10.0.0.5:554/s1",
                "inference_fps": 8.0,
            },
        )
        assert res.status_code == 200
        assert mgr._configs[cid].rtsp_url == "rtsp://admin:pw@10.0.0.5:554/s1"

        # 5. Hot-update zones in-place
        res = client.put(
            f"/api/cameras/{cid}/zones",
            json={
                "zones": [
                    {
                        "zone_id": 1,
                        "zone_name": "Gate 1",
                        "p1": [0.1, 0.5],
                        "p2": [0.9, 0.5],
                    }
                ]
            },
        )
        assert res.status_code == 200
        assert res.json()["zones"] == 1

        # 6. Occupancy summary, compute metrics & delete
        occ = client.get("/api/occupancy").json()
        assert occ["total_cameras"] == 1
        cmp = client.get("/api/compute").json()
        assert cmp["cpu_cores"] >= 1
        assert len(cmp["cameras"]) == 1
        assert client.delete(f"/api/cameras/{cid}").status_code == 200
        assert client.get("/api/cameras").json()["cameras"] == []


def test_browser_websocket_ingest(tmp_path: Path) -> None:
    mgr = StreamManager(config_path=tmp_path / "cams.yaml", enable_detect=False)
    app = create_app(mgr)

    with TestClient(app) as client:
        reg = client.post(
            "/api/cameras/register-browser",
            json={"camera_name": "Teammate Phone", "floor_id": 1, "inference_fps": 10},
        ).json()
        cid = reg["camera_id"]

        ok, buf = cv2.imencode(".jpg", np.zeros((120, 160, 3), dtype=np.uint8))
        assert ok is True
        with client.websocket_connect(reg["ws_path"]) as ws:
            ws.send_bytes(buf.tobytes())
            deadline = time.monotonic() + 2.0
            got_snap = False
            while time.monotonic() < deadline:
                if client.get(f"/api/cameras/{cid}/snapshot").status_code == 200:
                    got_snap = True
                    break
                time.sleep(0.05)
            assert got_snap is True

        cams = client.get("/api/cameras").json()["cameras"]
        assert cams[0]["status"] == "ONLINE"
