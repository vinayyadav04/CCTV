"""2D planar floor-homography mapper for overlapping camera zones."""

from __future__ import annotations

import cv2
import numpy as np

from ml_service.config.models import CameraHomographyConfig


class FloorHomographyMapper:
    """Projects normalized camera ground points [0..1] onto shared 2D floor coords."""

    def __init__(self, configs: list[CameraHomographyConfig] | None = None) -> None:
        self._matrices: dict[int, tuple[str, np.ndarray]] = {}
        if configs:
            self.update(configs)

    def update(self, configs: list[CameraHomographyConfig]) -> None:
        matrices: dict[int, tuple[str, np.ndarray]] = {}
        for cfg in configs:
            if len(cfg.image_points) != 4 or len(cfg.floor_points) != 4:
                continue
            src = np.asarray(cfg.image_points, dtype=np.float32)
            dst = np.asarray(cfg.floor_points, dtype=np.float32)
            h_mat, _ = cv2.findHomography(src, dst)
            if h_mat is not None:
                matrices[cfg.camera_id] = (cfg.zone_group, h_mat.astype(np.float64))
        self._matrices = matrices

    def has_camera(self, camera_id: int) -> bool:
        return camera_id in self._matrices

    def project(
        self,
        camera_id: int,
        ground_point_norm: tuple[float, float],
    ) -> tuple[str, tuple[float, float]] | None:
        """Return ``(zone_group, (floor_x, floor_y))`` or ``None`` if uncalibrated."""
        entry = self._matrices.get(camera_id)
        if entry is None:
            return None
        zone_group, h_mat = entry
        pt = np.array([[[float(ground_point_norm[0]), float(ground_point_norm[1])]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, h_mat)
        fx, fy = float(mapped[0, 0, 0]), float(mapped[0, 0, 1])
        return zone_group, (fx, fy)
