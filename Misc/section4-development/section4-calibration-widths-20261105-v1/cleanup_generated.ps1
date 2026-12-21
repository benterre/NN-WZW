# Delete only this reconstruction's disposable numerical outputs after QA.
# Native PowerShell throughout; every resolved target is checked before deletion.
$ErrorActionPreference = 'Stop'
$studyRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$verificationPath = Join-Path $studyRoot 'DELIVERY_VERIFICATION.json'
if (-not (Test-Path -LiteralPath $verificationPath)) { throw 'Run the numerical/build verification before cleanup.' }
$verified = Get-Content -LiteralPath $verificationPath -Raw | ConvertFrom-Json
if (-not $verified.visual_inspection.completed) { throw 'Complete and record visual inspection before deleting the raw results.' }
$records = @()
$targets = @('raw', 'smoke', '__pycache__')
foreach ($relative in $targets) {
    $candidate = Join-Path $studyRoot $relative
    if (-not (Test-Path -LiteralPath $candidate)) { continue }
    $resolved = (Resolve-Path -LiteralPath $candidate).Path
    if ($resolved -ne $candidate -or -not $resolved.StartsWith($studyRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Resolved deletion path is outside the requested study output.'
    }
    $all = @(Get-Item -LiteralPath $resolved) + @(Get-ChildItem -LiteralPath $resolved -Force -Recurse)
    if (@($all | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count -gt 0) {
        throw 'Refusing to follow a reparse point during numerical-output cleanup.'
    }
    foreach ($file in $all | Where-Object { -not $_.PSIsContainer }) {
        $records += [pscustomobject]@{
            path = $file.FullName.Substring($studyRoot.Length + 1)
            bytes = $file.Length
            sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    }
    Remove-Item -LiteralPath $resolved -Recurse -Force
}
$manifest = Join-Path $studyRoot 'RAW_DATA_DELETION.json'
if (Test-Path -LiteralPath $manifest) {
    if ($records.Count -eq 0) {
        Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json | Select-Object deleted_files, deleted_bytes
        return
    }
    $previous = Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json
    $records = @($previous.files) + $records
}
$summary = [ordered]@{
    user_authorization = 'Reproduce computations and figures, retain reproduction source, then delete data.'
    scope = 'Only this new reconstruction raw/, smoke/ and Python bytecode cache; source, figures, compact findings and prior archives retained. Repeated cleanup preserves prior deletion records.'
    deleted_files = $records.Count
    deleted_bytes = ($records | Measure-Object -Property bytes -Sum).Sum
    files = $records
}
$summary | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifest -Encoding utf8
[pscustomobject]@{deleted_files=$records.Count; deleted_bytes=$summary.deleted_bytes}
