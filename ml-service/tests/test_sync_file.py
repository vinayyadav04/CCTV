from pathlib import Path

import cv2
import numpy as np

from ml_service.config.models import CameraConfig
from ml_service.main import _run_sync_file


def test_sync_file_reads_mp4_deterministically_without_display(tmp_path: Path) -> None:
    mp4_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(
        str(mp4_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (160, 120),
    )
    for i in range(10):
        frame = np.full((120, 160, 3), i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    cfg = CameraConfig(
        camera_id=101,
        mall_id=1,
        floor_id=1,
        camera_name="Sync Test",
        rtsp_url="unused",
        inference_fps=5.0,
    )
    _run_sync_file(
        config_path=tmp_path / "cfg.yaml",
        configs=[cfg],
        video_path=mp4_path,
        display=False,
        no_detect=True,
        initial_mode="BOTH",
    )
