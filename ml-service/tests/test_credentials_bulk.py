"""Tests for RTSP credential URL builder, Fernet encryption at rest, NVR bulk generator, and CSV import."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from ml_service.api.server import create_app
from ml_service.config.credentials import CredentialVault, build_nvr_rtsp_url, build_rtsp_url
from ml_service.pipeline.manager import StreamManager


def test_build_rtsp_url_encodes_special_chars() -> None:
    url = build_rtsp_url("rtsp://192.168.1.50:554/Streaming/Channels/102", "admin", "p@ss#word$")
    assert url == "rtsp://admin:p%40ss%23word%24@192.168.1.50:554/Streaming/Channels/102"


def test_build_nvr_rtsp_url_brands() -> None:
    assert "Streaming/Channels/302" in build_nvr_rtsp_url("hikvision", "10.0.0.5", 3, "admin", "1234")
    assert "channel=3&subtype=1" in build_nvr_rtsp_url("dahua", "10.0.0.5", 3, "admin", "1234")
    assert "channel=3&subtype=1" in build_nvr_rtsp_url("cpplus", "10.0.0.5", 3, "admin", "1234")
    assert "/unicast/c3/s1/live" in build_nvr_rtsp_url("uniview", "10.0.0.5", 3, "admin", "1234")


def test_credential_vault_encrypts_and_decrypts(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / ".cred.key")
    plain = "rtsp://admin:Secret%40123@192.168.1.50:554/stream1"
    enc = vault.encrypt_rtsp_url(plain)
    assert enc.startswith("enc:")
    assert "Secret" not in enc
    assert vault.decrypt_rtsp_url(enc) == plain


def test_bulk_nvr_csv_and_encrypted_yaml_persistence(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cameras.yaml"
    mgr = StreamManager(config_path=cfg_path, enable_detect=False)

    with TestClient(create_app(mgr)) as client:
        # 1. Single camera with separate username/password
        r1 = client.post(
            "/api/cameras",
            json={
                "camera_name": "Gate 1",
                "floor_id": 1,
                "rtsp_url": "rtsp://10.0.0.10:554/Streaming/Channels/102",
                "rtsp_username": "admin",
                "rtsp_password": "M@ll#2026",
            },
        )
        assert r1.status_code == 200

        # 2. Bulk NVR 4 channels
        r2 = client.post(
            "/api/cameras/bulk-nvr",
            json={
                "nvr_ip": "10.0.0.20",
                "brand": "dahua",
                "username": "viewer",
                "password": "Nvr@Pass",
                "start_channel": 1,
                "end_channel": 4,
                "floor_id": 2,
                "name_prefix": "Atrium",
            },
        )
        assert r2.status_code == 200
        assert r2.json()["added_count"] == 4

        # 3. CSV import
        csv_body = (
            "camera_name,floor_id,ip,brand,channel,username,password\n"
            "FoodCourt 1,3,10.0.0.30,uniview,1,admin,Fc#99\n"
            "FoodCourt 2,3,10.0.0.30,uniview,2,admin,Fc#99\n"
        )
        r3 = client.post(
            "/api/cameras/import-csv",
            files={"file": ("cams.csv", csv_body.encode("utf-8"), "text/csv")},
        )
        assert r3.status_code == 200
        assert r3.json()["added_count"] == 2

    # Verify passwords are NOT plaintext in YAML on disk
    yaml_text = cfg_path.read_text(encoding="utf-8")
    assert "M@ll#2026" not in yaml_text
    assert "Nvr@Pass" not in yaml_text
    assert "Fc#99" not in yaml_text
    assert "enc:" in yaml_text

    # Verify reloading decrypts all 7 cameras cleanly
    mgr2 = StreamManager(config_path=cfg_path, enable_detect=False)
    mgr2.load_and_start()
    try:
        assert len(mgr2._configs) == 7
        first_cfg = next(iter(mgr2._configs.values()))
        assert "M%40ll%232026" in first_cfg.rtsp_url
    finally:
        mgr2.stop_all()
