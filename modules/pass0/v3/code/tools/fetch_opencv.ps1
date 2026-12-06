$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$third = Join-Path $root 'third_party'
$archive = Join-Path $third 'opencv-4.13.0.zip'
$source = Join-Path $third 'opencv-4.13.0'
$expected = '431CB489D275DA26526581C6735D7D7C0B00F190FE940B3217D386B77AEF52C7'
if (!(Test-Path -LiteralPath $third)) { New-Item -ItemType Directory -Path $third | Out-Null }
if (!(Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest -Uri 'https://codeload.github.com/opencv/opencv/zip/refs/tags/4.13.0' -OutFile $archive
}
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) { throw 'OpenCV archive SHA256 mismatch' }
if (!(Test-Path -LiteralPath $source)) { Expand-Archive -LiteralPath $archive -DestinationPath $third }
Write-Output "Verified OpenCV 4.13.0 source: $source"
$pocket = Join-Path $third 'pocketfft_hdronly.h'
if (!(Test-Path -LiteralPath $pocket)) {
    Invoke-WebRequest 'https://raw.githubusercontent.com/mreineck/pocketfft/33ae5dc94c9cdc7f1c78346504a85de87cadaa12/pocketfft_hdronly.h' -OutFile $pocket
}
if ((Get-FileHash -LiteralPath $pocket -Algorithm SHA256).Hash -ne '50F4DDBE60432325F560C706B6F1C49F9E0949FC7F20AE6499F2299E37D9790C') { throw 'PocketFFT SHA256 mismatch' }
Write-Output 'Verified PocketFFT header pinned to the NumPy 2.2.6 dependency commit'
