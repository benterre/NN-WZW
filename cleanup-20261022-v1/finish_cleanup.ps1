# Apply the SAME audited file whitelist efficiently to wholly disposable trees.
$ErrorActionPreference='Stop'
$workspace=[System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$prefix=$workspace.TrimEnd('\')+'\'
$inventory=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'inventory-before.json') -Raw | ConvertFrom-Json
$selected=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'candidates.json') -Raw | ConvertFrom-Json
$scan=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'scan-status.json') -Raw | ConvertFrom-Json
$selectedPaths=[System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
foreach ($record in $selected) { [void]$selectedPaths.Add($record.Path) }
$protectedDirectories=[System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
function Protect-Ancestors([string]$path) {
    while ($path.Contains('/')) { $path=$path.Substring(0,$path.LastIndexOf('/'));[void]$protectedDirectories.Add($path) }
}
foreach ($record in $inventory) {
    if ($record.Path -match '^(\.git|\.venv)/') { continue }
    if (-not $selectedPaths.Contains($record.Path)) { Protect-Ancestors $record.Path }
}
foreach ($alias in $scan.ReparsePoints) {
    $relative=[System.IO.Path]::GetRelativePath($workspace,$alias).Replace('\','/')
    [void]$protectedDirectories.Add($relative);Protect-Ancestors ($relative+'/placeholder')
}
$trees=[System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
$files=[System.Collections.Generic.List[object]]::new()
foreach ($record in $selected) {
    $pieces=$record.Path.Split('/');$found=$false
    for ($i=1;$i -lt $pieces.Length;$i++) {
        $directory=($pieces[0..($i-1)] -join '/')
        if (-not $protectedDirectories.Contains($directory)) { [void]$trees.Add($directory);$found=$true;break }
    }
    if (-not $found) { $files.Add($record) }
}
function Checked-Target([string]$relative) {
    $target=[System.IO.Path]::GetFullPath((Join-Path $workspace $relative))
    if (-not $target.StartsWith($prefix,[System.StringComparison]::OrdinalIgnoreCase)) { throw "Outside workspace: $relative" }
    if ($relative -match '^(\.git|\.venv)(/|$)') { throw "Protected root: $relative" }
    foreach ($alias in $scan.ReparsePoints) {
        if ($target.Equals($alias,[System.StringComparison]::OrdinalIgnoreCase) -or
            $target.StartsWith($alias.TrimEnd('\')+'\',[System.StringComparison]::OrdinalIgnoreCase)) { throw "Alias target: $relative" }
    }
    return $target
}
$errors=[System.Collections.Generic.List[object]]::new();$completed=0
foreach ($tree in $trees) {
    $target=Checked-Target $tree
    if (-not (Test-Path -LiteralPath $target)) { continue }
    try {
        # Check every extant descendant before any recursive mutation. Unknown
        # files and all reparse points block deletion of that entire subtree.
        $pending=[System.Collections.Generic.Stack[System.IO.DirectoryInfo]]::new()
        $pending.Push([System.IO.DirectoryInfo]::new($target))
        while ($pending.Count) {
            foreach ($entry in $pending.Pop().EnumerateFileSystemInfos()) {
                if ($entry.Attributes -band [System.IO.FileAttributes]::ReparsePoint) { throw 'Reparse point in target tree' }
                if ($entry.Attributes -band [System.IO.FileAttributes]::Directory) { $pending.Push($entry) }
                else {
                    $relative=[System.IO.Path]::GetRelativePath($workspace,$entry.FullName).Replace('\','/')
                    if (-not $selectedPaths.Contains($relative)) { throw "Unclassified file in tree: $relative" }
                }
            }
        }
        Remove-Item -LiteralPath $target -Force -Recurse
    } catch { $errors.Add([pscustomobject]@{Path=$tree;Error=$_.Exception.Message}) }
    $completed++
    if ($completed % 20 -eq 0) { Write-Progress -Activity 'Remove verified output trees' -Status "$completed directories processed" }
}
foreach ($record in $files) {
    $target=Checked-Target $record.Path
    if (-not (Test-Path -LiteralPath $target -PathType Leaf)) { continue }
    try {
        $item=Get-Item -LiteralPath $target -Force
        if ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) { throw 'New reparse point' }
        Remove-Item -LiteralPath $target -Force
    } catch { $errors.Add([pscustomobject]@{Path=$record.Path;Error=$_.Exception.Message}) }
}
Write-Progress -Activity 'Remove verified output trees' -Completed
@{TreeCount=$trees.Count;StandaloneFiles=$files.Count;Errors=$errors.ToArray()} |
    ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'tree-deletion-status.json') -Encoding utf8
if ($errors.Count) { throw 'Some verified trees were blocked; see tree-deletion-status.json' }
