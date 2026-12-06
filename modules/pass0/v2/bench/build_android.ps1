param(
    [string]$AndroidSdk = "$env:LOCALAPPDATA\Android\Sdk",
    [string]$OpenCvSdk = "$env:LOCALAPPDATA\Android\opencv-4.13.0",
    [switch]$RunOnPhone
)
$ErrorActionPreference = 'Stop'
$cmake = Join-Path $AndroidSdk 'cmake\4.1.2\bin\cmake.exe'
$ninja = Join-Path $AndroidSdk 'cmake\4.1.2\bin\ninja.exe'
$ndk = Join-Path $AndroidSdk 'ndk\29.0.14206865'
$toolchain = Join-Path $ndk 'build\cmake\android.toolchain.cmake'
$opencvDir = Join-Path $OpenCvSdk 'sdk\native\jni'
$build = Join-Path $PSScriptRoot 'build-android'
foreach ($path in @($cmake, $ninja, $toolchain, (Join-Path $opencvDir 'OpenCVConfig.cmake'))) {
    if (!(Test-Path -LiteralPath $path)) { throw "Missing dependency: $path" }
}
& $cmake -S $PSScriptRoot -B $build -G Ninja "-DCMAKE_TOOLCHAIN_FILE=$toolchain" "-DCMAKE_MAKE_PROGRAM=$ninja" "-DOpenCV_DIR=$opencvDir" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_shared -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed' }
& $cmake --build $build --target fourier_ncc fourier_bench -j 4
if ($LASTEXITCODE -ne 0) { throw 'Android build failed' }
Write-Output "Library: $(Join-Path $build 'libfourier_ncc.so')"
if ($RunOnPhone) {
    $adb = Join-Path $AndroidSdk 'platform-tools\adb.exe'
    $runtime = Join-Path $ndk 'toolchains\llvm\prebuilt\windows-x86_64\sysroot\usr\lib\aarch64-linux-android\libc++_shared.so'
    & $adb shell mkdir -p /data/local/tmp/fourier_ncc/data
    & $adb push (Join-Path $build 'libfourier_ncc.so') /data/local/tmp/fourier_ncc/libfourier_ncc.so
    & $adb push (Join-Path $build 'fourier_bench') /data/local/tmp/fourier_ncc/fourier_bench
    & $adb push $runtime /data/local/tmp/fourier_ncc/libc++_shared.so
    & $adb push (Join-Path $PSScriptRoot 'data\.') /data/local/tmp/fourier_ncc/data/
    & $adb shell 'cd /data/local/tmp/fourier_ncc && chmod 755 fourier_bench && LD_LIBRARY_PATH=. ./fourier_bench data'
    if ($LASTEXITCODE -ne 0) { throw 'Phone run failed' }
}
