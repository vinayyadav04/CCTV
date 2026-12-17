# Local RTSP Simulator (YouTube / Video File -> RTSP)

This folder provides a lightweight local RTSP server setup using **MediaMTX** and **FFmpeg** (plus **yt-dlp** for YouTube URLs) so you can test the ML ingestion service without physical CCTV cameras.

## Prerequisites (Windows)

Install via `winget`:

```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
winget install yt-dlp.yt-dlp
```

Download **MediaMTX** (Windows amd64 zip) from https://github.com/bluenviron/mediamtx/releases and place `mediamtx.exe` and `mediamtx.yml` in this directory (or on `PATH`).

## Usage

1. Start MediaMTX in Terminal 1:
   ```powershell
   .\mediamtx.exe .\mediamtx.yml
   ```
2. Stream a YouTube video (or local `.mp4`) to `rtsp://localhost:8554/mall-cam-1` in Terminal 2:
   ```powershell
   .\stream_youtube.ps1 -Source "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
   ```
   Or with a local file:
   ```powershell
   .\stream_youtube.ps1 -Source "C:\path\to\mall_footage.mp4"
   ```
