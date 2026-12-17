"""Person-masked ORB + RANSAC homography stabilizer for moving cameras."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ml_service.config.models import TrackedPerson


@dataclass(slots=True)
class StabilizationResult:
    is_locked: bool
    inliers: int
    h_curr_to_ref: np.ndarray | None
    h_ref_to_curr: np.ndarray | None
    status_label: str


class HomographyStabilizer:
    """Aligns moving camera frames to a static reference keyframe."""

    def __init__(
        self,
        downscale_width: int = 320,
        min_inliers: int = 15,
        n_features: int = 600,
    ) -> None:
        self._downscale_width = downscale_width
        self._min_inliers = min_inliers
        self._orb = cv2.ORB_create(nfeatures=n_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self._ref_shape: tuple[int, int] | None = None  # (h, w) of original frame
        self._ref_kp: tuple[cv2.KeyPoint, ...] | None = None
        self._ref_desc: np.ndarray | None = None
        self._scale_x = 1.0
        self._scale_y = 1.0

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
            pad_x = (x2 - x1) * 0.1
            pad_y = (y2 - y1) * 0.1
            mx1 = max(0, int((x1 - pad_x) * sx))
            my1 = max(0, int((y1 - pad_y) * sy))
            mx2 = min(new_w, int((x2 + pad_x) * sx))
            my2 = min(new_h, int((y2 + pad_y) * sy))
            if mx2 > mx1 and my2 > my1:
                mask[my1:my2, mx1:mx2] = 0

        return gray, mask, sx, sy

    def set_reference(self, frame: Any, people: list[TrackedPerson] | None = None) -> bool:
        """Capture a reference keyframe, masking out any detected people."""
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
        return True

    def estimate(self, frame: Any, people: list[TrackedPerson]) -> StabilizationResult:
        """Estimate homography from current frame to reference frame."""
        if not self.has_reference or self._ref_kp is None or self._ref_desc is None:
            return StabilizationResult(
                is_locked=False,
                inliers=0,
                h_curr_to_ref=None,
                h_ref_to_curr=None,
                status_label="NO_REF",
            )

        gray, mask, _, _ = self._prepare_gray_and_mask(frame, people)
        kp, desc = self._orb.detectAndCompute(gray, mask)
        if desc is None or len(kp) < self._min_inliers:
            return StabilizationResult(
                is_locked=False,
                inliers=0,
                h_curr_to_ref=None,
                h_ref_to_curr=None,
                status_label="OUT_OF_VIEW",
            )

        raw_matches = self._matcher.knnMatch(desc, self._ref_desc, k=2)
        good = []
        for pair in raw_matches:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])

        if len(good) < self._min_inliers:
            return StabilizationResult(
                is_locked=False,
                inliers=len(good),
                h_curr_to_ref=None,
                h_ref_to_curr=None,
                status_label="OUT_OF_VIEW",
            )

        src_pts = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([self._ref_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        h_mat, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
        inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0

        if h_mat is None or inliers < self._min_inliers:
            return StabilizationResult(
                is_locked=False,
                inliers=inliers,
                h_curr_to_ref=None,
                h_ref_to_curr=None,
                status_label="OUT_OF_VIEW",
            )

        try:
            h_inv = np.linalg.inv(h_mat)
        except np.linalg.LinAlgError:
            return StabilizationResult(
                is_locked=False,
                inliers=inliers,
                h_curr_to_ref=None,
                h_ref_to_curr=None,
                status_label="OUT_OF_VIEW",
            )

        return StabilizationResult(
            is_locked=True,
            inliers=inliers,
            h_curr_to_ref=h_mat,
            h_ref_to_curr=h_inv,
            status_label="LOCKED",
        )

    def project_norm_point(
        self,
        pt_norm: tuple[float, float],
        h_mat: np.ndarray,
    ) -> tuple[float, float]:
        """Project a normalized [0..1] point through a downscaled homography matrix."""
        if self._ref_shape is None:
            return pt_norm
        orig_h, orig_w = self._ref_shape
        px = pt_norm[0] * orig_w * self._scale_x
        py = pt_norm[1] * orig_h * self._scale_y
        vec = np.array([[[px, py]]], dtype=np.float32)
        out = cv2.perspectiveTransform(vec, h_mat)[0][0]
        nx = float(out[0] / (orig_w * self._scale_x))
        ny = float(out[1] / (orig_h * self._scale_y))
        return (nx, ny)
