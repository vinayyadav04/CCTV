param(
    [int]$RtspPort = 8554,
    [int]$Fps = 25
)

$ErrorActionPreference = "Stop"

$downloads = Join-Path $env:USERPROFILE "Downloads"
$found = Get-ChildItem -Path $downloads -Filter "*SharpView*.mp4" | Select-Object -First 1
if (-not $found) {
    throw "No '*SharpView*.mp4' file found in $downloads."
}

$mediamtxExe = Join-Path $PSScriptRoot "mediamtx.exe"
$mediamtxCfg = Join-Path $PSScriptRoot "mediamtx.yml"

Write-Host "Starting MediaMTX on RTSP port $RtspPort..."
$mtxProc = Start-Process -FilePath $mediamtxExe -ArgumentList $mediamtxCfg -WorkingDirectory $PSScriptRoot -PassThru
Start-Sleep -Seconds 2

$url1 = "rtsp://127.0.0.1:$RtspPort/mall-cam-1"
Write-Host "Streaming SharpView CCTV: $($found.FullName) -> $url1"
$ff1 = Start-Process -FilePath "ffmpeg" -ArgumentList @(
    "-re", "-stream_loop", "-1", "-i", "`"$($found.FullName)`"",
    "-r", "$Fps", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
    "-f", "rtsp", "-rtsp_transport", "tcp", $url1
) -NoNewWindow -PassThru

Write-Host ""
Write-Host "SharpView RTSP stream is running: $url1"
Write-Host "Press Enter to stop MediaMTX and FFmpeg..."
[void][System.Console]::ReadLine()

foreach ($p in @($ff1, $mtxProc)) {
    if ($p -and -not $p.HasExited) {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    }
}
Write-Host "Stopped simulator."
