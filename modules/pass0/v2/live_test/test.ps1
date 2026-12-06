param([ValidateRange(1,300)][int]$Seconds=5,[string]$Serial='16239705AH000411')
$ErrorActionPreference='Stop'
$output = & adb -s $Serial shell "cd /data/local/tmp/pass0_test && LD_LIBRARY_PATH=/data/local/tmp/pass0_test:/data/local/tmp/pass0_test/plugin ./pass0_runner /data/local/tmp/pass0_test/plugin/libpass0_user.so $Seconds /data/local/tmp/pass0_test/results" 2>&1
$code=$LASTEXITCODE
$output | ForEach-Object { Write-Output $_ }
$match = [regex]::Match(($output -join "`n"),'RESULT_DIR=(/data/local/tmp/pass0_test/results/run_[A-Za-z0-9]+)')
if($match.Success) {
    $remote=$match.Groups[1].Value
    $dest=Join-Path (Join-Path $PSScriptRoot 'results') ($remote.Split('/')[-1])
    New-Item -ItemType Directory -Force $dest | Out-Null
    # Pull files individually: adb directory creation mishandles some Windows Unicode paths.
    foreach($name in @('frames.csv','summary.json','input_1.pgm','input_2.pgm')) {
        & adb -s $Serial shell test -f "$remote/$name"
        if($LASTEXITCODE -eq 0) {
            # adb uses ANSI Windows paths. Stage under ASCII TEMP, then move with PowerShell.
            $staging=Join-Path $env:TEMP ("pass0_"+[guid]::NewGuid().ToString('N')+'_'+$name)
            & adb -s $Serial pull "$remote/$name" $staging
            if($LASTEXITCODE -ne 0) { throw "Result pull failed: $name" }
            Move-Item -LiteralPath $staging -Destination (Join-Path $dest $name)
        }
    }
    Write-Output "Local results: $dest"
}
if($code -ne 0) { throw "Test failed (exit $code); inspect output and summary.json." }
