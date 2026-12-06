param([switch]$Deploy,[string]$Serial='16239705AH000411')
$ErrorActionPreference='Stop'
$v2=Split-Path -Parent $PSScriptRoot
& (Join-Path $v2 'bench\build_android.ps1')
if($LASTEXITCODE -ne 0){throw 'V2 build failed'}
$library=Join-Path $v2 'bench\build-android\libfourier_ncc.so'
$plugin=Join-Path $PSScriptRoot 'pass0_user\libpass0_user.so'
Copy-Item -LiteralPath $library -Destination $plugin
Write-Output "Built V2 plugin from fourier.cpp: $plugin"
if($Deploy){& (Join-Path $PSScriptRoot 'push_pass0.ps1') -Plugin $plugin -Serial $Serial}
