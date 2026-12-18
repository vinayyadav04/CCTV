"""Unit tests for Phase G1 ReIdEmbedder and TrackEmbeddingCache."""

from __future__ import annotations

import numpy as np

from ml_service.tracking.reid import ReIdEmbedder, TrackEmbeddingCache, cosine_similarity


def _make_person_crop(shirt_bgr: tuple[int, int, int], pants_bgr: tuple[int, int, int]) -> np.ndarray:
    rng = np.random.default_rng(42)
    frame = np.zeros((240, 200, 3), dtype=np.uint8)
    # Person bbox at (50, 20, 150, 220) with subtle camera/fabric texture
    frame[20:70, 50:150] = (180, 160, 150)  # head/shoulders
    frame[70:145, 50:150] = shirt_bgr
    frame[145:220, 50:150] = pants_bgr
    noise = rng.integers(-8, 9, size=frame.shape, dtype=np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_reid_embedder_same_vs_different_clothing() -> None:
    embedder = ReIdEmbedder()
    assert embedder.backend == "split_hsv"

    # Person A in bright red shirt + blue jeans
    frame_a1 = _make_person_crop((20, 20, 220), (200, 60, 20))
    # Slight brightness/crop shift for same person A in another camera
    frame_a2 = _make_person_crop((25, 25, 205), (185, 55, 25))
    # Person B in green shirt + yellow pants
    frame_b = _make_person_crop((20, 210, 20), (20, 210, 210))

    emb_a1 = embedder.extract(frame_a1, (50, 20, 150, 220))
    emb_a2 = embedder.extract(frame_a2, (52, 22, 148, 218))
    emb_b = embedder.extract(frame_b, (50, 20, 150, 220))

    assert emb_a1 is not None and emb_a2 is not None and emb_b is not None
    assert abs(float(np.linalg.norm(emb_a1)) - 1.0) < 1e-4

    same_sim = cosine_similarity(emb_a1, emb_a2)
    diff_sim = cosine_similarity(emb_a1, emb_b)
    assert same_sim >= 0.80
    assert diff_sim < 0.50


def test_track_embedding_cache_extracts_at_min_hits_and_prunes() -> None:
    cache = TrackEmbeddingCache(min_hits=3, refresh_interval=5)
    frame = _make_person_crop((20, 20, 220), (200, 60, 20))
    bbox = (50.0, 20.0, 150.0, 220.0)

    assert cache.update(101, 1, frame, bbox) is None  # hit 1
    assert cache.update(101, 1, frame, bbox) is None  # hit 2
    emb = cache.update(101, 1, frame, bbox)          # hit 3 -> extracted
    assert emb is not None

    cache.prune_camera(101, active_local_ids=set())
    assert (101, 1) not in cache._tracks


def test_reid_osnet_onnx_extracts_512d_unit_embedding() -> None:
    from pathlib import Path
    model_path = Path(__file__).resolve().parents[1] / "models" / "osnet_x0_25.onnx"
    if not model_path.is_file():
        return
    embedder = ReIdEmbedder(model_path)
    assert embedder.backend == "osnet_onnx"
    frame = _make_person_crop((20, 20, 220), (200, 60, 20))
    emb = embedder.extract(frame, (50, 20, 150, 220))
    assert emb is not None
    assert emb.shape == (512,)
    assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4
