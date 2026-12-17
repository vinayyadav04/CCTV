# Detailed Client Technical Proposal & Sizing Report: Real-Time CCTV-Based Mall Occupancy Monitoring System (100 Cameras)

**Prepared For:** Mall Operations, Security & IT Infrastructure Team  
**Deployment Scale:** 100 CCTV Cameras (Multi-Floor Shopping Mall)  
**Architecture Version:** 2.0 (Live Stream Processing)

---

## 1. Executive Summary

The **Real-Time CCTV-Based Mall Occupancy Monitoring System** leverages **100 existing mall CCTV cameras** to deliver continuous, floor-wise, and mall-wide occupancy intelligence—without installing physical turnstiles, beam sensors, or wearable trackers.

### Key Business Outcomes
- **Live Occupancy Visibility**: Real-time **Total Mall Occupancy**, **Floor-Wise Occupancy**, **Entries (`IN`)**, and **Exits (`OUT`)** pushed to operations dashboards within **< 2 seconds**.
- **Inter-Floor Movement Tracking**: Dedicated directional counting at **elevators, escalators, and staircases** so inter-floor transfers update floor counts accurately while keeping total mall occupancy invariant.
- **Operational Resilience**: Automatic RTSP reconnection, bounded memory queues, and continuous camera health alerts ensure a disconnected camera is **never** misinterpreted as zero occupancy.
- **100% Privacy-Compliant**: No facial recognition, no demographic classification, and no personal identity tracking.

---

## 2. Scope & Functional Capabilities

### 2.1 In-Scope Capabilities
1. **Simultaneous 100-Stream Ingestion**: Continuous RTSP stream consumption across all configured mall zones.
2. **Real-Time Human Detection & Tracking**: Anonymous bounding-box detection (`YOLO26`) paired with per-camera multi-object tracking (`ByteTrack` + short-term `TrackStitcher`).
3. **Directional Line-Crossing & Multi-Gate Support**: Arbitrary-angle virtual gates (`0°–360°`) supporting multiple gates per camera (e.g., wide entrance lobbies, adjacent doors).
4. **Static & Moving Camera Support (`AUTO` Stabilization)**: Automatically distinguishes fixed cameras from vibrating/panning cameras—bypassing warp math when steady and engaging 4-DOF affine stabilization when moving.
5. **Idempotent Occupancy & Audit Trail**: Unique `eventId` deduplication prevents double counting; manual reconciliations are recorded with user, reason, and timestamp.
6. **Historical Footfall & Peak Analytics**: Hourly and daily occupancy trends, peak utilization vs. floor `MaximumCapacity`, and footfall reports.

### 2.2 Out of Scope (Privacy Guarantee)
- Facial recognition or biometric matching.
- Identifying or storing individual visitor histories.
- Age/gender/demographic classification.

---

## 3. End-to-End System Architecture

1. **100 CCTV Cameras (RTSP 720p Sub-Streams)** → 2. **Edge Ingestion & NVDEC Hardware Decode** → 3. **AI Human Detection (`YOLO26` TensorRT)** → 4. **Per-Camera Tracking (`ByteTrack` + `TrackStitcher`)** → 5. **`AUTO` Stabilization & Dual-Line Gate** → 6. **RabbitMQ Event Broker** → 7. **ASP.NET Core Web API & Occupancy Engine** → 8. **MySQL 8.0 Database** & **Real-Time Dashboard (SignalR)**

### 3.1 Component Responsibilities
1. **Edge AI Processing Tier (DeepStream / Python + TensorRT + NVDEC)**:
   - Connects to 100 RTSP streams, decodes frames on GPU hardware (`NVDEC`), samples at `5–10 FPS` per camera, and runs batched `YOLO26` inference.
   - Executes per-camera `ByteTrack`, `TrackStitcher`, `AdaptiveStabilizer`, and `DualLineGateCounter`, emitting lightweight JSON `CountingEvent` and `CameraHealth` payloads.
2. **Messaging Tier (RabbitMQ — High-Availability Option)**:
   - Decouples video inference from database writes, buffering bursts during peak weekend footfall.
3. **Backend Application Tier (ASP.NET Core Web API + SignalR)**:
   - Processes events idempotently (`CountingEvent.EventId` primary key + optimistic concurrency `Version` on `FloorOccupancy`).
   - Broadcasts live updates to connected dashboards via **SignalR** (eliminating database polling).
   - Runs background watchdogs for stale/offline camera alerts and 1-minute `OccupancyHistory` snapshots.
4. **Database Tier (MySQL 8.0+)**:
   - Stores `Mall`, `Floor`, `Camera`, `CameraCountingZone`, `CountingEvent`, `FloorOccupancy`, `OccupancyHistory`, `CameraHealth`, and `OccupancyAuditLog`.

### 3.2 Why Edge AI (On-Premise) vs. Cloud AI

**Edge AI** runs video decoding and YOLO inference on local servers inside the mall's CCTV network rather than uploading 100 live video streams to the cloud:

| Factor | **Edge AI (Recommended — On-Premise)** | **Cloud AI** |
| :--- | :--- | :--- |
| **Internet Bandwidth** | **Minimal** (only tiny JSON event counts leave the mall) | **200–400 Mbps** continuous 24/7 video upload |
| **Update Latency** | **< 2 seconds** over local LAN | Higher (depends on internet upload & cloud round-trip) |
| **Video Privacy** | **100% on-site** (CCTV footage never leaves the mall) | Raw video streams transmitted off-site |
| **Internet Outage Resilience** | **Continues counting** even if internet drops | Stops counting during internet outages |
| **Ongoing Cloud Cost** | **Zero** cloud GPU/egress bills | High recurring monthly cloud GPU + bandwidth fees |

---

## 4. Accuracy & Reliability Engineering

To achieve high counting accuracy in crowded mall conditions, the pipeline incorporates four safeguards validated during our POC:

| Challenge in Mall CCTV | Implemented Solution | Operational Benefit |
| :--- | :--- | :--- |
| **People hovering or swaying on thresholds** | **Dual-Line Gate (`A ↔ B`)** requiring full gate-depth traversal (`Outside → Gate → Inside`) | Eliminates false counts from stationary/oscillating visitors |
| **Brief crowd occlusions near doorways** | **`TrackStitcher`** (velocity + bbox size + HSV appearance matching) + `min_track_hits` filter | Bridges 1–2s ID drops and filters 1-frame detector blips |
| **Camera vibration or PTZ movement** | **`AUTO` 4-DOF Adaptive Stabilization** (person-masked background alignment) | Keeps virtual gates locked to physical doorways; pauses counting if `OUT_OF_VIEW` |
| **Camera disconnection / network drop** | **Bounded latest-frame queue + exponential-backoff reconnect** + health watchdog | Prevents memory spikes and alerts operators without zeroing floor counts |

### POC Validation Summary
- Evaluated body detection (`YOLO26n`) vs. head detection (`11n-head`) on real mall entrance footage: **Body detection (`YOLO26n`)** achieved higher recall, lower ID churn, and balanced `IN`/`OUT` accuracy on angled entrance views.
- On a standard CPU-only laptop (*Intel Core i5-1145G7, 16 GB RAM*), the pipeline ran at **`~38–65 ms/frame`**, validating its efficiency ahead of GPU server deployment.

---

## 5. Network, Bandwidth & Storage Calculations (100 Cameras)

### 5.1 Video Network Bandwidth
- **Recommended Stream Profile**: Configure cameras to expose a **720p H.264/H.265 sub-stream** at `15–25 FPS` (`~2.0–3.0 Mbps` per camera) rather than 4K main streams.
  - **Minimum Setup (5 FPS sampling, ~2.0 Mbps/cam)**: `100 × 2.0 Mbps = ~200 Mbps` sustained LAN traffic (fits comfortably on **1 Gbps**; **Dual 1 Gbps** recommended).
  - **Maximum Setup (10–15 FPS sampling, ~3.0–4.0 Mbps/cam)**: `100 × 3.5 Mbps = ~350–400 Mbps` sustained LAN traffic (**10 Gbps SFP+** uplink recommended for headroom and cluster sync).

### 5.2 Database Storage Growth
- Assuming **30,000–60,000** total mall visitors/day (~`150,000–300,000` `CountingEvent` rows/day across 100 cameras, ~500 bytes/row with indexes):
  - **Daily Event Growth**: `~75 – 150 MB / day`
  - **Annual Event + History Growth**: `~30 – 55 GB / year` (raw video is **not** stored by the occupancy system; existing NVR/VMS retention remains unchanged).
  - **Recommendation**: **500 GB NVMe SSD** (Minimum) to **2 TB NVMe SSD** (Maximum, RAID-10 with monthly table partitioning).

---

## 6. Hardware & Infrastructure Sizing (100 Cameras)

| Component | **Minimum Configuration** *(Cost-Optimized / Single Node)* | **Maximum Configuration** *(High-FPS / High-Accuracy / Full HA)* |
| :--- | :--- | :--- |
| **Workload Profile** | 100 cams @ **5 FPS** (`500` inference FPS), `YOLO26n`, 720p | 100 cams @ **10–15 FPS** (`1,000–1,500` inference FPS), `YOLO26s`/`m`, 1080p |
| **Edge AI Server Base** *(Chassis, CPU, RAM, NVMe, NIC)* | **1 Server** (`16c`, `64 GB RAM`, `500 GB NVMe`, Dual `1GbE`)<br>**Est. Cost: ~₹2.5 – 3.5 Lakhs** (~\\$3,000 – \\$4,200) | **2 Servers** (`32c`, `128 GB RAM`, `500 GB NVMe`, Dual `10GbE` each)<br>**Est. Cost: ~₹7.5 – 10.0 Lakhs** (~\\$9,000 – \\$12,000) |
| **GPU (Edge AI)** | **2× NVIDIA L4 (24 GB)** *(~₹2.25–2.75L each)*<br>**Est. Cost: ~₹4.5 – 5.5 Lakhs** (~\\$5,400 – \\$6,600) | **4× NVIDIA L4 (24 GB)** *(2 per server, ~₹2.25–2.75L each)*<br>**Est. Cost: ~₹9.0 – 11.0 Lakhs** (~\\$10,800 – \\$13,200) |
| **Message Broker + Backend API (SignalR)** | Co-hosted on Edge server (Direct HTTP REST, `4 vCPU, 8 GB RAM`)<br>**Est. Cost: ₹0** *(included in Edge server)* | **2× RabbitMQ + 2× API/SignalR Nodes** (HA / LB)<br>**Est. Cost: ~₹2.0 – 3.0 Lakhs** (~\\$2,400 – \\$3,600) |
| **MySQL 8.0 Database** | Co-hosted on Edge server (`4 vCPU, 16 GB RAM, 500 GB NVMe`)<br>**Est. Cost: ₹0** *(included in Edge server)* | **2× Dedicated DB Nodes** (Primary + Replica, `8c, 32 GB, 1 TB NVMe` each)<br>**Est. Cost: ~₹3.0 – 4.0 Lakhs** (~\\$3,600 – \\$4,800) |
| **Fault Tolerance** | Single-node; automatic RTSP & process restart | Zero single point of failure (GPU, API, Broker, and DB redundancy) |
| **Total Estimated Hardware Cost** *(Ballpark CapEx)* | **~₹7.0 – 9.0 Lakhs** (~\\$8,400 – \\$10,800) | **~₹21.5 – 28.0 Lakhs** (~\\$25,800 – \\$33,600) |
| **Total Estimated Hardware Cost** *(Ballpark CapEx)* | **~₹7.0 – 9.0 Lakhs** (~\\$8,400 – \\$10,800) | **~₹21.5 – 28.0 Lakhs** (~\\$25,800 – \\$33,600) |

> *Notes: Hardware estimates exclude existing CCTV cameras/NVRs, LAN cabling, and software/integration services. A non-rackmount workstation POC (`16c`, `64 GB RAM`, `2× RTX 3060/4070`) is ~₹2.5–3.5 Lakhs (~\\$3,000–\\$4,200). Compared to 24/7 Cloud GPU VMs (~₹1.25–2.1 Lakhs/month), on-premise Edge hardware typically pays for itself in ~5–7 months.*

---

## 7. Engineering Targets & Operational SLAs

| Metric | Target |
| :--- | :--- |
| **Occupancy Update Latency** | **< 2 seconds** (event detection to dashboard UI) |
| **Event Duplication** | **Zero** duplicate committed events (idempotent `EventId`) |
| **Stream Recovery** | **Automatic** exponential-backoff reconnection on camera/network drop |
| **Monitoring & Alerting** | Per-camera FPS, dropped frames, inference latency, GPU/CPU/RAM, and `OFFLINE` alerts |

---

## 8. Phased Implementation Roadmap

| Phase | Deliverables | Acceptance Criteria |
| :--- | :--- | :--- |
| **Phase 1–4: CV Pipeline (Completed POC)** | RTSP ingestion, `YOLO26n`, `ByteTrack` + `TrackStitcher`, `AUTO` stabilization, Dual-Line Gate | Verified on mall clips & live RTSP streams; interactive gate calibration ready |
| **Phase 5: Backend & Database** | MySQL 8.0 schema, ASP.NET Core Web API, idempotent event engine, SignalR hub, audit log | Integration tests pass for idempotency, concurrency, and inter-floor transfers |
| **Phase 6: Operations Dashboard** | Live mall/floor occupancy cards, trend charts, camera health monitor, web zone editor | Real-time SignalR updates without polling; offline alerts verified |
| **Phase 7: 100-Camera Production Rollout** | TensorRT FP16 + NVDEC tuning, 100-stream soak test, failover drill, accuracy sign-off | Stable 24h+ 100-stream run within `< 2s` latency and agreed accuracy target |
