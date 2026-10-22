# Rebuild the cleanup inventory; never follow directory junctions/symlinks.
$ErrorActionPreference='Stop'
$scanRoot=[System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$items=[System.Collections.Generic.List[object]]::new()
$links=[System.Collections.Generic.List[string]]::new()
$pending=[System.Collections.Generic.Stack[System.IO.DirectoryInfo]]::new()
$pending.Push([System.IO.DirectoryInfo]::new($scanRoot))
$directories=0;$timer=[System.Diagnostics.Stopwatch]::StartNew()
while ($pending.Count) {
    $directory=$pending.Pop()
    foreach ($entry in $directory.EnumerateFileSystemInfos()) {
        if ($entry.Attributes -band [System.IO.FileAttributes]::ReparsePoint) { $links.Add($entry.FullName);continue }
        if ($entry.Attributes -band [System.IO.FileAttributes]::Directory) { $pending.Push($entry);continue }
        $relative=[System.IO.Path]::GetRelativePath($scanRoot,$entry.FullName).Replace('\','/')
        # Do not include the scanner's own large temporary inventories in a new plan.
        if ($relative -in @('cleanup-20261022-v1/inventory-before.json','cleanup-20261022-v1/candidates.json')) { continue }
        $items.Add([pscustomobject]@{Path=$relative;Bytes=[long]$entry.Length;Extension=$entry.Extension.ToLowerInvariant()})
    }
    $directories++
    if ($directories % 200 -eq 0) { Write-Progress -Activity 'Inventory workspace' -Status "$directories folders; $($items.Count) files" }
}
Write-Progress -Activity 'Inventory workspace' -Completed
$items | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'inventory-before.json') -Encoding utf8
@{Root=$scanRoot;FileCount=$items.Count;Bytes=[long](($items | Measure-Object Bytes -Sum).Sum);ReparsePoints=$links.ToArray();Errors=@();Seconds=$timer.Elapsed.TotalSeconds} |
    ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'scan-status.json') -Encoding utf8
Write-Output "Inventoried $($items.Count) files in $directories directories."
