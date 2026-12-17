"""Adaptive 4-DOF camera stabilizer supporting STATIC, MOVING, and OUT_OF_VIEW states."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ml_service.config.models import TrackedPerson


@dataclass(slots=True)
class AdaptiveStabilizationResult:
    zone_active: bool
    state: str  # "STATIC", "MOVING", "OUT_OF_VIEW", "NO_REF"
    inliers: int
    median_shift_px: float
    m_curr_to_ref: np.ndarray | None  # 2x3 affine matrix in downscaled space
    m_ref_to_curr: np.ndarray | None  # 2x3 inverse affine matrix


class AdaptiveStabilizer:
    """Automatically distinguishes static vs moving cameras using person-masked 4-DOF affine alignment."""

    def __init__(
        self,
        downscale_width: int = 320,
        min_inliers: int = 12,
        static_threshold_px: float = 1.0,
        ema_alpha: float = 0.7,
        n_features: int = 500,
    ) -> None:
        self._downscale_width = downscale_width
        self._min_inliers = min_inliers
        self._static_threshold_px = static_threshold_px
        self._ema_alpha = ema_alpha
        self._orb = cv2.ORB_create(nfeatures=n_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self._ref_shape: tuple[int, int] | None = None
        self._ref_kp: tuple[cv2.KeyPoint, ...] | None = None
        self._ref_desc: np.ndarray | None = None
        self._scale_x = 1.0
        self._scale_y = 1.0
        self._ema_m: np.ndarray | None = None

    @property
    def has_reference(self) -> bool:
        return self._ref_desc is not None and self._ref_kp is not None

    def _prepare_gray_and_mask(
        self,
        frame: Any,
        people: list[TrackedPerson],
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        orig_h, orig_w = frame.shape[:2]
        scale = min(1.0, self._downscale_width / float(orig_w))
        new_w = max(64, int(round(orig_w * scale)))
        new_h = max(64, int(round(orig_h * scale)))
        sx = new_w / float(orig_w)
        sy = new_h / float(orig_h)

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        mask = np.full((new_h, new_w), 255, dtype=np.uint8)
        for p in people:
            x1, y1, x2, y2 = p.bbox
            pad_x = (x2 - x1) * 0.12
            pad_y = (y2 - y1) * 0.12
            mx1 = max(0, int((x1 - pad_x) * sx))
            my1 = max(0, int((y1 - pad_y) * sy))
            mx2 = min(new_w, int((x2 + pad_x) * sx))
            my2 = min(new_h, int((y2 + pad_y) * sy))
            if mx2 > mx1 and my2 > my1:
                mask[my1:my2, mx1:mx2] = 0

        return gray, mask, sx, sy

    def set_reference(self, frame: Any, people: list[TrackedPerson] | None = None) -> bool:
        """Capture a reference keyframe with detected people masked out."""
        orig_h, orig_w = frame.shape[:2]
        gray, mask, sx, sy = self._prepare_gray_and_mask(frame, people or [])
        kp, desc = self._orb.detectAndCompute(gray, mask)
        if desc is None or len(kp) < self._min_inliers:
            return False

        self._ref_shape = (orig_h, orig_w)
        self._ref_kp = kp
        self._ref_desc = desc
        self._scale_x = sx
        self._scale_y = sy
        self._ema_m = None
        return True

    def estimate(self, frame: Any, people: list[TrackedPerson]) -> AdaptiveStabilizationResult:
        """Classify camera as STATIC, MOVING, or OUT_OF_VIEW and compute 4-DOF transform."""
        if not self.has_reference or self._ref_kp is None or self._ref_desc is None:
            return AdaptiveStabilizationResult(
                zone_active=False,
                state="NO_REF",
                inliers=0,
                median_shift_px=0.0,
                m_curr_to_ref=None,
                m_ref_to_curr=None,
            )

        cv2.setRNGSeed(42)
        gray, mask, _, _ = self._prepare_gray_and_mask(frame, people)
        kp, desc = self._orb.detectAndCompute(gray, mask)
        if desc is None or len(kp) < self._min_inliers:
            self._ema_m = None
            return AdaptiveStabilizationResult(
                zone_active=False,
                state="OUT_OF_VIEW",
                inliers=0,
                median_shift_px=0.0,
                m_curr_to_ref=None,
                m_ref_to_curr=None,
            )

        raw_matches = self._matcher.knnMatch(desc, self._ref_desc, k=2)
        good = [
            pair[0]
            for pair in raw_matches
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
        ]
        if len(good) < self._min_inliers:
            self._ema_m = None
            return AdaptiveStabilizationResult(
                zone_active=False,
                state="OUT_OF_VIEW",
                inliers=len(good),
                median_shift_px=0.0,
                m_curr_to_ref=None,
                m_ref_to_curr=None,
            )

        src_pts = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([self._ref_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        m_affine, inlier_mask = cv2.estimateAffinePartial2D(
            src_pts,
            dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=1000,
            confidence=0.99,
        )
        inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
        if m_affine is None or inliers < self._min_inliers:
            self._ema_m = None
            return AdaptiveStabilizationResult(
                zone_active=False,
                state="OUT_OF_VIEW",
                inliers=inliers,
                median_shift_px=0.0,
                m_curr_to_ref=None,
                m_ref_to_curr=None,
            )

        # Measure median displacement across inlier matches in downscaled pixels
        inlier_idx = inlier_mask.ravel().astype(bool)
        diffs = np.linalg.norm(dst_pts[inlier_idx, 0] - src_pts[inlier_idx, 0], axis=1)
        median_shift = float(np.median(diffs)) if len(diffs) > 0 else 0.0

        # If camera is effectively stationary, bypass warping completely for zero jitter
        if median_shift < self._static_threshold_px:
            ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            self._ema_m = ident
            return AdaptiveStabilizationResult(
                zone_active=True,
                state="STATIC",
                inliers=inliers,
                median_shift_px=median_shift,
                m_curr_to_ref=None,
                m_ref_to_curr=None,
            )

        # Smooth 4-DOF affine matrix with EMA
        if self._ema_m is None:
            smoothed = m_affine.astype(np.float64)
        else:
            smoothed = self._ema_alpha * m_affine + (1.0 - self._ema_alpha) * self._ema_m
        self._ema_m = smoothed

        m_inv = cv2.invertAffineTransform(smoothed)
        return AdaptiveStabilizationResult(
            zone_active=True,
            state="MOVING",
            inliers=inliers,
            median_shift_px=median_shift,
            m_curr_to_ref=smoothed,
            m_ref_to_curr=m_inv,
        )

    def project_norm_point(
        self,
        pt_norm: tuple[float, float],
        m_affine: np.ndarray,
    ) -> tuple[float, float]:
        """Project a normalized [0..1] point through a 2x3 downscaled affine matrix."""
        if self._ref_shape is None:
            return pt_norm
        orig_h, orig_w = self._ref_shape
        px = pt_norm[0] * orig_w * self._scale_x
        py = pt_norm[1] * orig_h * self._scale_y
        ox = m_affine[0, 0] * px + m_affine[0, 1] * py + m_affine[0, 2]
        oy = m_affine[1, 0] * px + m_affine[1, 1] * py + m_affine[1, 2]
        nx = float(ox / (orig_w * self._scale_x))
        ny = float(oy / (orig_h * self._scale_y))
        return (nx, ny)
