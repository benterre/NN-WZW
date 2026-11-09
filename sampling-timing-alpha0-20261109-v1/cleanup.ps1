$ErrorActionPreference='Stop'
$studyRoot=(Resolve-Path -LiteralPath $PSScriptRoot).Path
$verification=Get-Content -LiteralPath (Join-Path $studyRoot 'DELIVERY_VERIFICATION.json') -Raw | ConvertFrom-Json
if (-not $verification.visual_inspection_completed) { throw 'Inspect the exported PDFs/PNGs before cleanup.' }
$records=@()
foreach ($relative in @('scratch','__pycache__')) {
    $candidate=Join-Path $studyRoot $relative
    if (-not (Test-Path -LiteralPath $candidate)) { continue }
    $resolved=(Resolve-Path -LiteralPath $candidate).Path
    if ($resolved -ne $candidate -or -not $resolved.StartsWith($studyRoot+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Cleanup target escaped its declared study root.' }
    $all=@(Get-Item -LiteralPath $resolved)+@(Get-ChildItem -LiteralPath $resolved -Force -Recurse)
    if (@($all | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count -gt 0) { throw 'Refusing to follow a reparse point.' }
    foreach ($file in $all | Where-Object { -not $_.PSIsContainer }) {
        $records += [ordered]@{path=$file.FullName.Substring($studyRoot.Length+1);bytes=$file.Length;sha256=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
    }
    Remove-Item -LiteralPath $resolved -Recurse -Force
}
[ordered]@{scope='Only disposable status files and bytecode in this study; requested full CSV/JSON results, source and figures retained';deleted_files=$records.Count;files=$records} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $studyRoot 'CLEANUP.json') -Encoding utf8
Write-Output "Removed $($records.Count) disposable files. Requested CSV/JSON findings retained."
