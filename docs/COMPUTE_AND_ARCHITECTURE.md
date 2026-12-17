# Mall Occupancy Monitoring System — Architecture & Compute Sizing Guide

## 1. Implemented System Overview

This repository implements the **Real-Time CCTV-Based Mall Occupancy Monitoring System (v2.0)** with deterministic local MP4 benchmarking, live RTSP/webcam ingestion, adaptive stabilization for static & moving cameras, and a real-time interactive counter UI.

### Key Modules (`ml-service/`)
- **Ingestion & Bounded Queue**: `src/ml_service/ingestion/rtsp_worker.py`, `frame_queue.py` (`BoundedLatestFrameQueue` evicting stale frames under backpressure, automatic exponential-backoff reconnect, local webcam support).
- **Detection & Tracking**: `src/ml_service/detection/yolo_tracker.py` (Ultralytics `yolo26n.pt` body detector + Hugging Face `wesjos/YOLO-head-detection` `11n-head.pt` head detector, isolated per-camera `ByteTrack` via `configs/bytetrack_cctv.yaml`).
- **Track Stitching**: `src/ml_service/tracking/stitcher.py` (`TrackStitcher` re-associating brief occlusions using velocity prediction, bbox size, and OpenCV HSV histograms).
- **Adaptive Stabilization (`AUTO`)**: `src/ml_service/stabilization/adaptive.py` (`AdaptiveStabilizer` classifying frames as `STATIC`, `MOVING` via person-masked 4-DOF `estimateAffinePartial2D` + EMA smoothing, or `OUT_OF_VIEW`).
- **Dual-Line Gate Counting**: `src/ml_service/counting/gate_counter.py` (`DualLineGateCounter` requiring full `A ↔ B` gate traversal, `min_track_hits`, cooldown, live `IN SIDE` / `OUT SIDE`, and `initial_inside` occupancy).
- **Interactive UI**: `src/ml_service/counting/overlay.py`, `dashboard_view.py` (color-coded `IN`=Green, `OUT`=Red, Default=White; 3-line gate Red/White/Green; clickable `PLAY/PAUSE`, `+1 FRM`, `MODE`, `DEL GATE`, `CLEAR ALL`; multi-gate drawing at any angle `0°–360°`).
- **Database Schema**: `database/migrations/001_init.sql` (MySQL 8.0+ DDL for `Mall`, `Floor`, `Camera`, `CameraCountingZone`, `CountingEvent`, `FloorOccupancy`, `OccupancyHistory`, `CameraHealth`, `OccupancyAuditLog`).
- **RTSP Simulator**: `tools/rtsp-simulator/` (`mediamtx.exe` + FFmpeg/yt-dlp scripts).

---

## 2. Compute & Performance Analysis

### 2.1 Observed Laptop Benchmark (CPU-Only)
- **Hardware**: Dell Latitude 5420, Intel Core i5-1145G7 (4 cores / 8 threads @ 2.60 GHz, 16 GB RAM, no NVIDIA GPU).
- **Observed Latency**: `~38–65 ms/frame` typical (spiking to `100–160 ms` on heavier frames) for `yolo26n.pt` (`imgsz=640`) + `ByteTrack` + `TrackStitcher` + `AUTO` stabilization.
- **CPU Throughput**: ~`10–15` inference FPS total across all streams (~`1–1.5 GB` RAM).
- **Laptop Capacity**: `1–2` cameras at `5–10 FPS`.

### 2.2 Per-Stage Compute Breakdown (Per Camera)
1. **YOLO Inference (`yolo26n`)**: ~`75–85%` of total compute (scales linearly with `cameras × inference_fps` and quadratically with `imgsz`).
2. **RTSP Decoding (FFmpeg @ 25 FPS)**: ~`10–15%` CPU (offloadable to **NVDEC** or Intel QuickSync).
3. **Adaptive Stabilization (`320px` ORB + 4-DOF Affine)**: `~3–8 ms/frame` (bypassed when `STATIC`).
4. **ByteTrack + TrackStitcher + DualLineGate**: `< 2–3 ms/frame`.

### 2.3 Production Sizing Estimates (`YOLO26n` / `YOLO26s` @ `imgsz=640`)

$$\text{Required Inference FPS} = N_{\text{cameras}} \times \text{Inference FPS}$$

| Mall Scale | Cameras | Target Rate | Total Inference FPS | Recommended Edge Server | Backend + MySQL Server |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **POC / Small** | 1–4 | 5 FPS | 5–20 FPS | 6–8 core CPU (OpenVINO) or entry GPU, 16 GB RAM | Co-hosted |
| **Medium Mall** | 8–16 | 5–10 FPS | 40–160 FPS | **NVIDIA T4 / L4 / RTX 3060 (12–16 GB VRAM)** + NVDEC, 8+ CPU cores, 32 GB RAM | 4 vCPU, 8–16 GB RAM, SSD |
| **Large Mall** | 16–32+ | 5–10 FPS | 80–320 FPS | **NVIDIA L4 / RTX 4080+ (16–24 GB VRAM)** or 2× edge nodes, 16 CPU cores, 64 GB RAM | 8 vCPU, 16–32 GB RAM, SSD |

### 2.4 Optimization Levers
- **OpenVINO (`tools/export_openvino.py`)**: Accelerates inference on Intel CPUs.
- **TensorRT FP16 + NVDEC**: Essential for 8–32+ camera GPU servers.
- **Per-Camera Tuning**: Use `inference_fps: 5.0` on corridors, `10–12 FPS` on main entrances, and `imgsz: 480` on close-range doors.

---

## 3. Quick-Start Commands

### Deterministic MP4 Testing (Starts Paused on Frame 0)
```powershell
cd c:\Mellivo\Camera\ml-service
$mp4 = (Get-ChildItem "$env:USERPROFILE\Downloads\WhatsApp Video*.mp4" | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
.\.venv\Scripts\python.exe -m ml_service.main --config configs\cameras.whatsapp_compare.yaml --sync-file $mp4 --display
```

### Live RTSP Testing
```powershell
# Terminal 1
cd c:\Mellivo\Camera\tools\rtsp-simulator
.\start_whatsapp.ps1

# Terminal 2
cd c:\Mellivo\Camera\ml-service
.\.venv\Scripts\python.exe -m ml_service.main --config configs\cameras.whatsapp_compare.yaml --display
```

### Interactive Window Controls
- **`PLAY` / `PAUSE`** (`Space` / `p`), **`+1 FRM`** (`n` / `.`), **`MODE: BODY / HEAD`** (`m`)
- **Left-click 2 points**: Add a gate at any angle; **Right-click** (`f`): Flip `IN ↔ OUT`
- **`Tab`**: Select gate; **`DEL GATE`** (`d`): Delete selected; **`CLEAR ALL`** (`c`): Clear all; **`+`/`-`**: Gate depth; **`s`**: Save to YAML; **`r`**: Reset stabilization reference; **`q`**: Quit
