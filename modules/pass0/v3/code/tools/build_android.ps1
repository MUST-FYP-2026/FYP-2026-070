param([string]$Ndk="$env:LOCALAPPDATA/Android/Sdk/ndk/26.1.10909125",[int]$Jobs=4)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$toolchain=Join-Path $Ndk 'build/cmake/android.toolchain.cmake'
if (!(Test-Path -LiteralPath $toolchain)) {throw 'NDK 26.1.10909125 is required; supply -Ndk'}
& "$PSScriptRoot/fetch_opencv.ps1"
& "$PSScriptRoot/prepare_orb_kernel.ps1"
& cmake -S $root -B "$root/build-android" -G Ninja "-DCMAKE_TOOLCHAIN_FILE=$toolchain" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_shared -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) {throw 'CMake configure failed'}
& cmake --build "$root/build-android" --target g_cpu -j $Jobs
if ($LASTEXITCODE -ne 0) {throw 'Build failed'}
$dest=Join-Path $root 'lib/arm64-v8a'
New-Item -ItemType Directory -Force "$root/rebuilt/arm64-v8a" | Out-Null
Copy-Item -LiteralPath "$root/build-android/libg_cpu.so" -Destination "$root/rebuilt/arm64-v8a/libg_cpu.so"
Copy-Item -LiteralPath "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" -Destination "$root/rebuilt/arm64-v8a/libc++_shared.so"
Write-Output "Rebuilt libraries: $root/rebuilt/arm64-v8a; supplied tested libraries left unchanged."
