param(
    [string]$Video1 = "",
    [string]$Video2 = "",
    [int]$RtspPort = 8554,
    [int]$Fps = 25
)

$ErrorActionPreference = "Stop"

if (-not $Video1 -or -not $Video2) {
    $downloads = Join-Path $env:USERPROFILE "Downloads"
    $found = Get-ChildItem -Path $downloads -Filter "vidssave.com*.mp4" | Sort-Object LastWriteTime
    if ($found.Count -lt 2) {
        throw "Expected at least 2 'vidssave.com*.mp4' files in $downloads, found $($found.Count). Pass -Video1 and -Video2 explicitly."
    }
    if (-not $Video1) { $Video1 = $found[0].FullName }
    if (-not $Video2) { $Video2 = $found[1].FullName }
}

$mediamtxExe = Join-Path $PSScriptRoot "mediamtx.exe"
$mediamtxCfg = Join-Path $PSScriptRoot "mediamtx.yml"
if (-not (Test-Path $mediamtxExe)) {
    throw "mediamtx.exe not found in $PSScriptRoot"
}

Write-Host "Starting MediaMTX on RTSP port $RtspPort..."
$mtxProc = Start-Process -FilePath $mediamtxExe -ArgumentList $mediamtxCfg -WorkingDirectory $PSScriptRoot -PassThru
Start-Sleep -Seconds 2

$url1 = "rtsp://127.0.0.1:$RtspPort/mall-cam-1"
$url2 = "rtsp://127.0.0.1:$RtspPort/mall-cam-2"

Write-Host "Streaming Cam 1: $Video1 -> $url1"
$ff1 = Start-Process -FilePath "ffmpeg" -ArgumentList @(
    "-re", "-stream_loop", "-1", "-i", "`"$Video1`"",
    "-r", "$Fps", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
    "-f", "rtsp", "-rtsp_transport", "tcp", $url1
) -NoNewWindow -PassThru

Write-Host "Streaming Cam 2: $Video2 -> $url2"
$ff2 = Start-Process -FilePath "ffmpeg" -ArgumentList @(
    "-re", "-stream_loop", "-1", "-i", "`"$Video2`"",
    "-r", "$Fps", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
    "-f", "rtsp", "-rtsp_transport", "tcp", $url2
) -NoNewWindow -PassThru

Write-Host ""
Write-Host "Both RTSP streams are running!"
Write-Host "  Cam 1: $url1"
Write-Host "  Cam 2: $url2"
Write-Host "Press Enter to stop MediaMTX and both FFmpeg streams..."
[void][System.Console]::ReadLine()

foreach ($p in @($ff1, $ff2, $mtxProc)) {
    if ($p -and -not $p.HasExited) {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    }
}
Write-Host "Stopped all simulator processes."
