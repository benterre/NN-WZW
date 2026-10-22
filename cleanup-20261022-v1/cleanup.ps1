param([switch]$Apply)
$ErrorActionPreference='Stop'
$workspaceRoot=[System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$workspacePrefix=$workspaceRoot.TrimEnd('\')+'\'
$inventoryPath=Join-Path $PSScriptRoot 'inventory-before.json'
$inventory=Get-Content -LiteralPath $inventoryPath -Raw | ConvertFrom-Json
$scan=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'scan-status.json') -Raw | ConvertFrom-Json
$dataExtensions=@('.npz','.npy','.pkl','.pickle','.zip','.gz','.xz','.csv','.tsv','.parquet','.h5','.hdf5','.mat','.pt','.pth','.ckpt','.bin','.png','.pdf','.svg','.webp','.jpg','.jpeg','.gif','.html','.log','.pyc','.pyo','.aux','.out','.toc','.fdb_latexmk','.fls','.bbl','.blg','.synctex','.xml','.dll','.pyd','.obj','.o','.lib','.exp','.db')
$sourceExtensions=@('.py','.ipynb','.c','.cpp','.cxx','.h','.hpp','.pyx','.pxd','.f','.f90','.rs','.js','.ts','.css','.ps1','.sh','.bat','.cmd','.cmake','.whl','.tex','.bib','.bst','.sty','.cls','.md','.patch','.ini','.toml','.yaml','.yml','.sha256')
$candidates=[System.Collections.Generic.List[object]]::new()
$kept=[System.Collections.Generic.List[object]]::new()
foreach ($record in $inventory) {
    $relative=$record.Path
    if ($relative -match '^(\.git|\.venv)/') { continue }
    $name=[System.IO.Path]::GetFileName($relative)
    $reason=$null
    if ($relative -match '^cleanup-20261022-v1/' -and $record.Extension -eq '.json') { $kept.Add($record); continue }
    if ($relative -match '(^|/)(__pycache__|\.pytest_cache|isolated_browser_profile)/') { $reason='disposable tool cache' }
    elseif ($name -eq 'coefficient_tables.tex') { $reason='generated numerical coefficient table' }
    elseif ($record.Extension -in $sourceExtensions) { $kept.Add($record); continue }
    elseif ($record.Extension -in $dataExtensions) { $reason='generated numerical/output/build artifact' }
    elseif ($record.Extension -eq '.json') {
        $isRecipe=$name -match '(?i)(protocol|config|configuration|settings|recipe|source_hash|source_identifier)'
        $isRecipe=$isRecipe -or $relative -in @('current-direct-coset-20261022-v1/SOURCE_MANIFEST.json','current-direct-coset-20261022-v1/RESULT_INVENTORY.json','recovered-results-20261021/evidence_audit.json')
        $isComputedRecipe=$name -match '(?i)(coefficient_recipes|radial_recipes|figure|gui_data|cached|cache_manifest|pilot_cache)'
        if ($isRecipe -and -not $isComputedRecipe -and $record.Bytes -lt 500000) { $kept.Add($record); continue }
        $reason='computed numerical result or generated index'
    }
    elseif ($record.Extension -eq '.jsonl' -and $name -notmatch '(?i)EVIDENCE\.jsonl$') { $reason='generated event/memory log' }
    elseif ($record.Extension -eq '.txt' -and ($name -match '(?i)(stdout|compiler_output|compile|build|tests_final|original_pytest|independent_tests)' -or $relative -match '^tmp/pdfs/')) { $reason='generated command/build output' }
    elseif ($name -match '(?i)(\.cache\.lock|\.tex\.bak)$') { $reason='obsolete lock or manuscript backup' }
    if ($reason) {
        $candidates.Add([pscustomobject]@{Path=$relative;Bytes=[long]$record.Bytes;Reason=$reason})
    } else { $kept.Add($record) }
}
$summary=[ordered]@{
    Root=$workspaceRoot;ScannedFiles=$inventory.Count;ScannedBytes=[long]$scan.Bytes
    CandidateFiles=$candidates.Count;CandidateBytes=[long](($candidates | Measure-Object Bytes -Sum).Sum)
    PreservedResearchFiles=$kept.Count;PreservedResearchBytes=[long](($kept | Measure-Object Bytes -Sum).Sum)
    Protected=@('.git/','.venv/','source code','input protocols/configuration','text reports/manuscript sources','provenance hashes')
}
$summary | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'cleanup-plan.json') -Encoding utf8
$candidates | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'candidates.json') -Encoding utf8
$kept | Sort-Object Bytes -Descending | Select-Object -First 15 Path,Bytes | Format-Table -Wrap
$summary | ConvertTo-Json -Depth 4
if (-not $Apply) { return }

function Assert-WorkspaceTarget([string]$relative) {
    $target=[System.IO.Path]::GetFullPath((Join-Path $workspaceRoot $relative))
    if (-not $target.StartsWith($workspacePrefix,[System.StringComparison]::OrdinalIgnoreCase)) { throw "Outside workspace: $relative" }
    $normalized=[System.IO.Path]::GetRelativePath($workspaceRoot,$target).Replace('\','/')
    if ($normalized -match '^(\.git|\.venv)(/|$)') { throw "Protected root: $relative" }
    foreach ($alias in $scan.ReparsePoints) {
        if ($target.StartsWith($alias.TrimEnd('\')+'\',[System.StringComparison]::OrdinalIgnoreCase)) { throw "Alias traversal: $relative" }
    }
    return $target
}

# Every file is explicitly classified. Delete files, never inferred parent trees;
# recursive removal is reserved for already empty directories below.
$deleted=0;$removedBytes=[long]0;$missing=0;$failed=[System.Collections.Generic.List[object]]::new()
foreach ($record in $candidates) {
    $target=Assert-WorkspaceTarget $record.Path
    if (-not (Test-Path -LiteralPath $target -PathType Leaf)) { $missing++;continue }
    try {
        $item=Get-Item -LiteralPath $target -Force
        if ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) { throw 'New reparse point appeared' }
        if ($item.Length -ne $record.Bytes) { throw 'File changed after inventory; rescan required' }
        Remove-Item -LiteralPath $target -Force
        $deleted++;$removedBytes+=$record.Bytes
        if ($deleted % 1000 -eq 0) { Write-Progress -Activity 'Remove generated research artifacts' -Status "$deleted files removed" -PercentComplete (100*$deleted/$candidates.Count) }
    } catch { $failed.Add([pscustomobject]@{Path=$record.Path;Error=$_.Exception.Message}) }
}
Write-Progress -Activity 'Remove generated research artifacts' -Completed
$summary['DeletedFiles']=$deleted;$summary['RemovedBytes']=$removedBytes;$summary['AlreadyAbsent']=$missing;$summary['Failures']=$failed.ToArray()
$summary | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'cleanup-result.json') -Encoding utf8
$summary | ConvertTo-Json -Depth 5
if ($failed.Count) { throw 'Some files could not be removed; see cleanup-result.json' }
