param(
    [string]$Serial = '16239705AH000411',
    [string]$Plugin = (Join-Path $PSScriptRoot 'pass0_user\libpass0_user.so'),
    [string]$Ndk = "$env:LOCALAPPDATA\Android\Sdk\ndk\29.0.14206865"
)
$ErrorActionPreference = 'Stop'
function Invoke-Adb {
    & adb -s $Serial @args
    if ($LASTEXITCODE -ne 0) { throw "ADB failed: $args" }
}
$hostLibrary = Join-Path $PSScriptRoot 'build\libFrameInterposer.so'
$runner = Join-Path $PSScriptRoot 'build\pass0_runner'
$runtime = Join-Path $Ndk 'toolchains\llvm\prebuilt\windows-x86_64\sysroot\usr\lib\aarch64-linux-android\libc++_shared.so'
foreach ($file in @($hostLibrary,$runner,$Plugin,$runtime)) {
    if (!(Test-Path -LiteralPath $file)) { throw "Missing: $file" }
}
$uid = & adb -s $Serial shell id -u
if ($LASTEXITCODE -ne 0 -or $uid.Trim() -ne '0') { throw 'Root ADB is required on this development phone.' }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$backupDir = Join-Path $PSScriptRoot "backup\$stamp"
New-Item -ItemType Directory -Force $backupDir | Out-Null
Invoke-Adb pull /data/local/debug/gles/libFrameInterposer.so (Join-Path $backupDir 'libFrameInterposer.so')
Invoke-Adb shell mkdir -p /data/local/tmp/pass0_test/results /data/local/tmp/pass0_test/plugin /data/local/debug/gles
Invoke-Adb push $runner /data/local/tmp/pass0_test/pass0_runner.new
Invoke-Adb push $Plugin /data/local/tmp/pass0_test/plugin/libpass0_user.so.new
Invoke-Adb push $runtime /data/local/tmp/pass0_test/libc++_shared.so.new
Invoke-Adb push $hostLibrary /data/local/debug/gles/libFrameInterposer.so.new
Invoke-Adb shell 'chmod 755 /data/local/tmp/pass0_test/pass0_runner.new && chmod 644 /data/local/tmp/pass0_test/plugin/libpass0_user.so.new /data/local/tmp/pass0_test/libc++_shared.so.new /data/local/debug/gles/libFrameInterposer.so.new && chcon u:object_r:system_file:s0 /data/local/debug/gles/libFrameInterposer.so.new'
# Stop before replacing the layer. All replacements are atomic renames.
Invoke-Adb shell am force-stop com.tencent.tmgp.pubgmhd
Invoke-Adb shell 'mv /data/local/tmp/pass0_test/pass0_runner.new /data/local/tmp/pass0_test/pass0_runner && mv /data/local/tmp/pass0_test/plugin/libpass0_user.so.new /data/local/tmp/pass0_test/plugin/libpass0_user.so && mv /data/local/tmp/pass0_test/libc++_shared.so.new /data/local/tmp/pass0_test/libc++_shared.so && mv /data/local/debug/gles/libFrameInterposer.so.new /data/local/debug/gles/libFrameInterposer.so'
Invoke-Adb shell settings put global enable_gpu_debug_layers 1
Invoke-Adb shell settings put global gpu_debug_app com.tencent.tmgp.pubgmhd
Invoke-Adb shell settings put global gpu_debug_layers_gles libFrameInterposer.so
Invoke-Adb shell monkey -p com.tencent.tmgp.pubgmhd -c android.intent.category.LAUNCHER 1
Write-Output "Installed. Previous host backup: $backupDir"
