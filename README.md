# Real-Time CCTV-Based Mall Occupancy Monitoring System (v2.0)

## Structure

- `docs/` — Architecture & compute sizing guide ([COMPUTE_AND_ARCHITECTURE.md](docs/COMPUTE_AND_ARCHITECTURE.md))
- `database/migrations/` — MySQL 8.0+ DDL scripts (`001_init.sql`)
- `tools/rtsp-simulator/` — Local MediaMTX + FFmpeg/yt-dlp YouTube-to-RTSP test stream scripts
- `ml-service/` — Python RTSP ingestion, bounded frame queue, YOLO26n detection, tracking, and line-crossing service
- `backend/` — ASP.NET Core Web API + SignalR + EF Core (MySQL)
- `dashboard/` — React + TypeScript + Vite real-time occupancy dashboard
