param(
    [Parameter(Mandatory = $true)]
    [string]$Source,

    [string]$StreamPath = "mall-cam-1",
    [int]$RtspPort = 8554,
    [int]$Fps = 25
)

$ErrorActionPreference = "Stop"

$rtspTarget = "rtsp://127.0.0.1:$RtspPort/$StreamPath"
$inputFile = $Source

# If Source looks like a URL, download a 720p MP4 once into cache so looping is reliable and low-CPU
if ($Source -match "^https?://") {
    $cacheDir = Join-Path $PSScriptRoot "cache"
    if (-not (Test-Path $cacheDir)) {
        New-Item -ItemType Directory -Path $cacheDir | Out-Null
    }
    $hash = [System.BitConverter]::ToString(
        [System.Security.Cryptography.SHA256]::Create().ComputeHash([System.Text.Encoding]::UTF8.GetBytes($Source))
    ).Replace("-", "").Substring(0, 12)
    $cachedMp4 = Join-Path $cacheDir "$hash.mp4"

    if (-not (Test-Path $cachedMp4)) {
        Write-Host "Downloading YouTube video (max 720p mp4) to $cachedMp4..."
        yt-dlp -f "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best" --merge-output-format mp4 -o $cachedMp4 $Source
        if ($LASTEXITCODE -ne 0) { throw "yt-dlp failed with exit code $LASTEXITCODE" }
    } else {
        Write-Host "Using cached video: $cachedMp4"
    }
    $inputFile = $cachedMp4
}

if (-not (Test-Path $inputFile)) {
    throw "Input file not found: $inputFile"
}

Write-Host "Streaming $inputFile -> $rtspTarget at $Fps FPS (looping). Press Ctrl+C to stop."
ffmpeg -re -stream_loop -1 -i $inputFile -r $Fps -an -c:v libx264 -preset ultrafast -tune zerolatency -f rtsp -rtsp_transport tcp $rtspTarget
