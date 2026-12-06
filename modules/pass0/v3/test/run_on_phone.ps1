param(
    [string]$Serial='16239705AH000411',
    [string]$Ndk="$env:LOCALAPPDATA\Android\Sdk\ndk\29.0.14206865"
)
$ErrorActionPreference='Stop'
$v3=Split-Path -Parent $PSScriptRoot
$compiler=Join-Path $Ndk 'toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android29-clang++.cmd'
$library=Join-Path $v3 'code\lib\arm64-v8a\libg_cpu.so'
$runtime=Join-Path $v3 'code\lib\arm64-v8a\libc++_shared.so'
$exe=Join-Path $PSScriptRoot 'test_v3'
foreach($path in @($compiler,$library,$runtime)){if(!(Test-Path -LiteralPath $path)){throw "Missing: $path"}}
& $compiler -std=c++17 -O2 -static-libstdc++ -I (Join-Path $v3 'code\include') (Join-Path $PSScriptRoot 'test_v3.cpp') -L (Join-Path $v3 'code\lib\arm64-v8a') -lg_cpu -o $exe
if($LASTEXITCODE -ne 0){throw 'V3 harness build failed'}
$remote='/data/local/tmp/pass0_v3_package_test'
& adb -s $Serial shell "mkdir -p $remote/data"
if($LASTEXITCODE -ne 0){throw 'ADB setup failed'}
foreach($item in @(@($exe,'test_v3'),@($library,'libg_cpu.so'),@($runtime,'libc++_shared.so'))){
    & adb -s $Serial push $item[0] "$remote/$($item[1])"
    if($LASTEXITCODE -ne 0){throw "ADB push failed: $($item[1])"}
}
$fixtures=Join-Path $PSScriptRoot '..\..\v2\bench\data\.'
& adb -s $Serial push $fixtures "$remote/data/"
if($LASTEXITCODE -ne 0){throw 'Fixture push failed'}
& adb -s $Serial shell "chmod 755 $remote/test_v3 && LD_LIBRARY_PATH=$remote $remote/test_v3 $remote/data"
if($LASTEXITCODE -ne 0){throw 'V3 phone test failed'}
