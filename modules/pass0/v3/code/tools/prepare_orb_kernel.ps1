param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$target = Join-Path $root 'third_party/opencv-4.13.0/modules/features2d/src/orb.cpp'
$originalHash = '29676A96D22816AD3BB7C9217B92FB9829FFAE800E26B1E8DC479F819A9C405E'
if (!(Test-Path -LiteralPath $target)) { throw 'Fetch OpenCV 4.13.0 first using tools/fetch_opencv.ps1' }
$source = [IO.File]::ReadAllText($target)
if ($source.Contains('g_orb_descriptor4(center, step, pattern, a, b, desc, dsize)')) {
    Write-Output 'ORB descriptor hook already present.'
    return
}
if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $originalHash) { throw 'Unexpected ORB source; original file left unchanged.' }
$backupDir = Join-Path $root 'backups/opencv_orb_original'
New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
$backup = Join-Path $backupDir 'orb.cpp'
if (!(Test-Path -LiteralPath $backup)) { Copy-Item -LiteralPath $target -Destination $backup }
if ((Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash -ne $originalHash) { throw 'Unexpected ORB backup; no changes made.' }
$source = $source.Replace('#include <iterator>', @'
#include <iterator>
#if defined(G_ORB_VECTOR) && defined(__aarch64__)
#include "orb_descriptor.h"
#endif
'@)
$needle = "        if( wta_k == 2 )`n        {`n            for (i = 0; i < dsize; ++i, pattern += 16)"
$replacement = @'
        if( wta_k == 2 )
        {
#if defined(G_ORB_VECTOR) && defined(__aarch64__)
            g_orb_descriptor4(center, step, pattern, a, b, desc, dsize);
            continue;
#endif
            for (i = 0; i < dsize; ++i, pattern += 16)
'@
if (!$source.Contains($needle)) { throw 'ORB insertion point not found; original file left unchanged.' }
$source = $source.Replace($needle, $replacement)
[IO.File]::WriteAllText($target, $source, [Text.UTF8Encoding]::new($false))
Write-Output 'Prepared optional ORB descriptor kernel; original source backed up.'
