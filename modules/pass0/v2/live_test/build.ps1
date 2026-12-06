param([string]$Ndk = "$env:LOCALAPPDATA\Android\Sdk\ndk\29.0.14206865")
$ErrorActionPreference = 'Stop'
$clang = Join-Path $Ndk 'toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android29-clang++.cmd'
if (!(Test-Path -LiteralPath $clang)) { throw "Compiler missing: $clang" }
$outDir = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force $outDir | Out-Null
$flags = @('-std=c++17','-O2','-Wall','-Wextra','-static-libstdc++')
& $clang @flags -shared -fPIC -fvisibility=hidden (Join-Path $PSScriptRoot 'realtime_layer.cpp') -lEGL -lGLESv3 -llog -o (Join-Path $outDir 'libFrameInterposer.so')
if ($LASTEXITCODE -ne 0) { throw 'Host compilation failed' }
& $clang @flags (Join-Path $PSScriptRoot 'runner.cpp') -ldl -o (Join-Path $outDir 'pass0_runner')
if ($LASTEXITCODE -ne 0) { throw 'Runner compilation failed' }
& $clang @flags (Join-Path $PSScriptRoot 'replay.cpp') -ldl -o (Join-Path $outDir 'pass0_replay')
if ($LASTEXITCODE -ne 0) { throw 'Replay compilation failed' }
Write-Output "Built: $outDir"
