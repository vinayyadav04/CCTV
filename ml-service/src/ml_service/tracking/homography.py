"""2D planar floor-homography mapper for overlapping camera zones."""

from __future__ import annotations

import cv2
import numpy as np

from ml_service.config.models import CameraHomographyConfig


class FloorHomographyMapper:
    """Projects normalized camera ground points [0..1] onto shared 2D floor coords."""

    def __init__(self, configs: list[CameraHomographyConfig] | None = None) -> None:
        self._matrices: dict[int, tuple[str, np.ndarray, np.ndarray, float]] = {}
        if configs:
            self.update(configs)

    def update(self, configs: list[CameraHomographyConfig]) -> None:
        matrices: dict[int, tuple[str, np.ndarray, np.ndarray, float]] = {}
        for cfg in configs:
            if len(cfg.image_points) != 4 or len(cfg.floor_points) != 4:
                continue
            src = np.asarray(cfg.image_points, dtype=np.float32)
            dst = np.asarray(cfg.floor_points, dtype=np.float32)
            h_mat, _ = cv2.findHomography(src, dst)
            if h_mat is not None:
                h64 = h_mat.astype(np.float64)
                try:
                    h_inv = np.linalg.inv(h64)
                except np.linalg.LinAlgError:
                    continue
                span_x = max(1e-3, float(dst[:, 0].max() - dst[:, 0].min()))
                span_y = max(1e-3, float(dst[:, 1].max() - dst[:, 1].min()))
                floor_span = max(span_x, span_y)
                matrices[cfg.camera_id] = (cfg.zone_group, h64, h_inv, floor_span)
        self._matrices = matrices

    def has_camera(self, camera_id: int) -> bool:
        return camera_id in self._matrices

    def floor_span(self, camera_id: int) -> float:
        entry = self._matrices.get(camera_id)
        return entry[3] if entry is not None else 1.0

    def project(
        self,
        camera_id: int,
        ground_point_norm: tuple[float, float],
    ) -> tuple[str, tuple[float, float]] | None:
        """Return ``(zone_group, (floor_x, floor_y))`` or ``None`` if uncalibrated."""
        entry = self._matrices.get(camera_id)
        if entry is None:
            return None
        zone_group, h_mat, _, _ = entry
        pt = np.array([[[float(ground_point_norm[0]), float(ground_point_norm[1])]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, h_mat)
        fx, fy = float(mapped[0, 0, 0]), float(mapped[0, 0, 1])
        return zone_group, (fx, fy)

    def project_to_image(
        self,
        camera_id: int,
        floor_xy: tuple[float, float],
    ) -> tuple[float, float] | None:
        """Inverse project ``(floor_x, floor_y)`` back to normalized camera coords [0..1]."""
        entry = self._matrices.get(camera_id)
        if entry is None:
            return None
        _, _, h_inv, _ = entry
        pt = np.array([[[float(floor_xy[0]), float(floor_xy[1])]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, h_inv)
        return float(mapped[0, 0, 0]), float(mapped[0, 0, 1])
