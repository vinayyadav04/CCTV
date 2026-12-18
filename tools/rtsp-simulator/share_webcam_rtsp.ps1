param(
    [string]$StreamPath = "webcam",
    [int]$RtspPort = 8554,
    [int]$Fps = 25,
    [string]$DeviceName = ""
)

$ErrorActionPreference = "Stop"

# Stop any leftover simulator processes
Get-Process ffmpeg, mediamtx -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 300

if (-not $DeviceName) {
    $dshowOut = & ffmpeg -list_devices true -f dshow -i dummy 2>&1 | Out-String
    if ($dshowOut -match '"([^"]+)"\s*\(video\)') {
        $DeviceName = $Matches[1]
    } else {
        throw "Could not auto-detect a webcam via DirectShow. Pass -DeviceName explicitly."
    }
}

$lanIp = (Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.PrefixOrigin -ne "WellKnown" } |
    Select-Object -First 1 -ExpandProperty IPAddress)
if (-not $lanIp) { $lanIp = "127.0.0.1" }

$mediamtxExe = Join-Path $PSScriptRoot "mediamtx.exe"
$mediamtxCfg = Join-Path $PSScriptRoot "mediamtx.yml"
if (-not (Test-Path $mediamtxExe)) {
    throw "mediamtx.exe not found in $PSScriptRoot"
}

Write-Host "Starting MediaMTX on port $RtspPort..."
$mtxProc = Start-Process -FilePath $mediamtxExe -ArgumentList $mediamtxCfg -WorkingDirectory $PSScriptRoot -PassThru
Start-Sleep -Seconds 2

$localTarget = "rtsp://127.0.0.1:$RtspPort/$StreamPath"
Write-Host "Publishing webcam '$DeviceName' -> $localTarget"
$ffProc = Start-Process -FilePath "ffmpeg" -ArgumentList @(
    "-f", "dshow", "-framerate", "$Fps", "-i", "video=`"$DeviceName`"",
    "-an", "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
    "-f", "rtsp", "-rtsp_transport", "tcp", $localTarget
) -NoNewWindow -PassThru

Write-Host ""
Write-Host "========================================================="
Write-Host " Webcam RTSP Stream Ready!"
Write-Host " Use this URL in the Portal (Add Camera):"
Write-Host "   rtsp://${lanIp}:${RtspPort}/${StreamPath}"
Write-Host "========================================================="
Write-Host "Press Enter to stop streaming..."
[void][System.Console]::ReadLine()

foreach ($p in @($ffProc, $mtxProc)) {
    if ($p -and -not $p.HasExited) {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    }
}
Write-Host "Stopped webcam stream."
