"""Multi-camera MOT evaluator (top-down Euclidean & 2D IoU), modeled on MMP benchmark scripts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import lap
import numpy as np

try:
    import motmetrics as mm  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    mm = None  # type: ignore[assignment]


@dataclass(frozen=True, slots=True)
class EvalSummary:
    mota: float
    idf1: float
    id_switches: int
    false_positives: int
    misses: int
    num_objects: int


def _iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def evaluate_tracks(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    pred_by_frame: dict[int, list[dict[str, Any]]],
    mode: str = "topdown",
    dist_thresh: float = 1.2,
    iou_thresh: float = 0.5,
) -> EvalSummary:
    """Compute MOTA, IDF1, IDSW, FP, and FN across frames.

    Each item in ``gt_by_frame[f]`` / ``pred_by_frame[f]`` is a dict with:
    - ``id``: int
    - for ``mode='topdown'``: ``x``, ``y`` (floats in floor coords)
    - for ``mode='cameraview'``: ``x``, ``y``, ``w``, ``h`` (bbox)
    """
    frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))
    last_gt_to_pred: dict[int, int] = {}
    id_switches = 0
    false_positives = 0
    misses = 0
    num_objects = 0

    gt_counts: dict[int, int] = defaultdict(int)
    pred_counts: dict[int, int] = defaultdict(int)
    pair_matches: dict[tuple[int, int], int] = defaultdict(int)

    for f in frames:
        gts = gt_by_frame.get(f, [])
        preds = pred_by_frame.get(f, [])
        num_objects += len(gts)
        for g in gts:
            gt_counts[int(g["id"])] += 1
        for p in preds:
            pred_counts[int(p["id"])] += 1

        if not gts:
            false_positives += len(preds)
            continue
        if not preds:
            misses += len(gts)
            continue

        cost = np.full((len(gts), len(preds)), 1e6, dtype=np.float64)
        limit = dist_thresh if mode == "topdown" else (1.0 - iou_thresh)
        for i, g in enumerate(gts):
            for j, p in enumerate(preds):
                if mode == "topdown":
                    d = math.hypot(float(g["x"]) - float(p["x"]), float(g["y"]) - float(p["y"]))
                    if d <= dist_thresh:
                        cost[i, j] = d
                else:
                    ov = _iou(
                        (float(g["x"]), float(g["y"]), float(g["w"]), float(g["h"])),
                        (float(p["x"]), float(p["y"]), float(p["w"]), float(p["h"])),
                    )
                    if ov >= iou_thresh:
                        cost[i, j] = 1.0 - ov

        _, x_assign, _ = lap.lapjv(cost, extend_cost=True, cost_limit=limit + 1e-6)
        matched_preds = set()
        matched_gts = set()
        for i, j in enumerate(x_assign):
            if j >= 0 and cost[i, j] <= limit + 1e-6:
                gid = int(gts[i]["id"])
                pid = int(preds[j]["id"])
                matched_gts.add(i)
                matched_preds.add(j)
                pair_matches[(gid, pid)] += 1
                prev_pid = last_gt_to_pred.get(gid)
                if prev_pid is not None and prev_pid != pid:
                    id_switches += 1
                last_gt_to_pred[gid] = pid

        misses += len(gts) - len(matched_gts)
        false_positives += len(preds) - len(matched_preds)

    mota = 1.0 - ((misses + false_positives + id_switches) / max(1, num_objects))

    # Global IDTP via optimal assignment between GT IDs and Pred IDs
    gt_ids = sorted(gt_counts.keys())
    pred_ids = sorted(pred_counts.keys())
    idtp = 0
    if gt_ids and pred_ids:
        id_cost = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                id_cost[i, j] = -float(pair_matches.get((gid, pid), 0))
        _, id_assign, _ = lap.lapjv(id_cost, extend_cost=True)
        for i, j in enumerate(id_assign):
            if j >= 0:
                idtp += pair_matches.get((gt_ids[i], pred_ids[j]), 0)

    total_gt_obs = sum(gt_counts.values())
    total_pred_obs = sum(pred_counts.values())
    idf1 = (2.0 * idtp) / max(1, total_gt_obs + total_pred_obs)

    return EvalSummary(
        mota=round(mota, 4),
        idf1=round(idf1, 4),
        id_switches=id_switches,
        false_positives=false_positives,
        misses=misses,
        num_objects=num_objects,
    )


def _load_frames(path: Path) -> dict[int, list[dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): v for k, v in raw.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Multi-Camera Tracking (MMP-style MOTA/IDF1/IDSW)")
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth JSON {frame_id: [{id, x, y, ...}]}")
    parser.add_argument("--pred", type=Path, required=True, help="Predicted JSON {frame_id: [{id, x, y, ...}]}")
    parser.add_argument("--mode", choices=["topdown", "cameraview"], default="topdown")
    parser.add_argument("--distth", type=float, default=1.2)
    parser.add_argument("--iouth", type=float, default=0.5)
    args = parser.parse_args()

    summary = evaluate_tracks(
        _load_frames(args.gt),
        _load_frames(args.pred),
        mode=args.mode,
        dist_thresh=args.distth,
        iou_thresh=args.iouth,
    )
    print(
        f"Mode={args.mode} | MOTA={summary.mota:.4f} | IDF1={summary.idf1:.4f} "
        f"| IDSW={summary.id_switches} | FP={summary.false_positives} | FN={summary.misses} | GT={summary.num_objects}"
    )


if __name__ == "__main__":
    main()
