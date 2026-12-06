param(
    [string]$Plugin=(Join-Path $PSScriptRoot 'pass0_user\libpass0_user.so'),
    [string]$Serial='16239705AH000411'
)
$ErrorActionPreference='Stop'
if(!(Test-Path -LiteralPath $Plugin -PathType Leaf)) { throw "Missing plugin: $Plugin" }
& adb -s $Serial shell test -e /data/local/debug/gles/pass0_test_start
if($LASTEXITCODE -eq 0) { throw 'A test is active (or a stale trigger exists). Finish the test before replacing the plugin.' }
& adb -s $Serial push $Plugin /data/local/tmp/pass0_test/plugin/libpass0_user.so.new
if($LASTEXITCODE -ne 0) { throw 'Plugin push failed' }
& adb -s $Serial shell 'chmod 644 /data/local/tmp/pass0_test/plugin/libpass0_user.so.new && mv /data/local/tmp/pass0_test/plugin/libpass0_user.so.new /data/local/tmp/pass0_test/plugin/libpass0_user.so'
if($LASTEXITCODE -ne 0) { throw 'Plugin install failed' }
Write-Output 'Plugin installed. The next test loads it; no game restart is needed.'
Get-FileHash -Algorithm SHA256 -LiteralPath $Plugin
