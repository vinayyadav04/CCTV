param(
    [int]$RtspPort = 8554,
    [int]$Fps = 25
)

$ErrorActionPreference = "Stop"

$downloads = Join-Path $env:USERPROFILE "Downloads"
$found = Get-ChildItem -Path $downloads -Filter "gemini_generated_video_*.mp4" | Sort-Object LastWriteTime
if ($found.Count -lt 2) {
    throw "Expected at least 2 'gemini_generated_video_*.mp4' files in $downloads, found $($found.Count)."
}

& (Join-Path $PSScriptRoot "start_2cams.ps1") -Video1 $found[0].FullName -Video2 $found[1].FullName -RtspPort $RtspPort -Fps $Fps
