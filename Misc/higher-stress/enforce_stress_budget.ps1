<#
Enforce the user's one-day wall-clock budget for this exact campaign.
Only explicitly registered roots, verified by PID and creation time, and their
descendants can be stopped. Numerical files and checkpoints are never deleted.
#>
param([string]$RunDirectory = (Join-Path $PSScriptRoot 'finite-width-stress-four-five-20261029-v1'))
$ErrorActionPreference = 'Stop'
$budgetPath = Join-Path $RunDirectory 'campaign_budget.json'
$budget = Get-Content -LiteralPath $budgetPath -Raw | ConvertFrom-Json
$deadline = [DateTimeOffset]::FromUnixTimeMilliseconds([long]$budget.deadline_unix_ms)
$publicationPath = Join-Path $RunDirectory 'publication_verification.json'
while ([DateTimeOffset]::UtcNow -lt $deadline) {
    if (Test-Path -LiteralPath $publicationPath) {
        try {
            $publication = Get-Content -LiteralPath $publicationPath -Raw | ConvertFrom-Json
            if ($publication.completed -eq $true -and $publication.families -eq 6) {
                [ordered]@{ status='finished before deadline'; recorded_at_utc=[DateTimeOffset]::UtcNow.ToString('o') } |
                    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $RunDirectory 'budget_watch_status.json') -Encoding utf8
                exit 0
            }
        } catch { }
    }
    $secondsLeft = ($deadline - [DateTimeOffset]::UtcNow).TotalSeconds
    Start-Sleep -Seconds ([math]::Max(1, [math]::Min(30, [math]::Ceiling($secondsLeft))))
}

$registered = Get-Content -LiteralPath (Join-Path $RunDirectory 'budget_owned_processes.json') -Raw | ConvertFrom-Json
$inventory = @(Get-CimInstance Win32_Process)
$owned = @{}
foreach ($entry in $registered.roots) {
    $candidate = $inventory | Where-Object { $_.ProcessId -eq $entry.pid } | Select-Object -First 1
    if ($candidate -and [string]$candidate.CreationDate.ToUniversalTime().Ticks -eq [string]$entry.creation_time_ticks -and
        $candidate.CommandLine.Contains($entry.command_marker)) {
        $owned[[int]$candidate.ProcessId] = $candidate
    }
}
# Traverse only descendants of verified roots. Do not retain or log unrelated
# command lines from the inventory.
do {
    $added = $false
    foreach ($candidate in $inventory) {
        if (-not $owned.ContainsKey([int]$candidate.ProcessId) -and $owned.ContainsKey([int]$candidate.ParentProcessId)) {
            $parent = $owned[[int]$candidate.ParentProcessId]
            if ($candidate.CreationDate -ge $parent.CreationDate) {
                $owned[[int]$candidate.ProcessId] = $candidate
                $added = $true
            }
        }
    }
} while ($added)

$stopped = @()
# Stop controllers first so that no next scientific case is dispatched.
$ordered = @($owned.Values | Sort-Object @{Expression={ if ($_.Name -eq 'pwsh.exe') {0} else {1} }})
foreach ($candidate in $ordered) {
    $current = Get-CimInstance Win32_Process -Filter "ProcessId=$($candidate.ProcessId)"
    if ($current -and $current.CreationDate -eq $candidate.CreationDate) {
        Stop-Process -Id $current.ProcessId -ErrorAction SilentlyContinue
        $stopped += [ordered]@{ pid=$current.ProcessId; parent_pid=$current.ParentProcessId; name=$current.Name }
    }
}
$report = [ordered]@{
    status='one-day computation budget exhausted'
    recorded_at_utc=[DateTimeOffset]::UtcNow.ToString('o')
    campaign_start_utc=$budget.campaign_start_utc
    deadline_utc=$budget.deadline_utc
    stopped_owned_processes=$stopped
    checkpoints_preserved=$true
    unfinished_channels_are_not_completed=$true
    forced_stop_terminal_relay_flush_confirmed=$false
    coverage_source='channel_registry.json, direct_preview_verification.json, publication_verification.json'
}
$report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $RunDirectory 'budget_termination.json') -Encoding utf8
try {
    $taskPath = Join-Path $RunDirectory 'CURRENT_TASK.json'
    $taskState = Get-Content -LiteralPath $taskPath -Raw | ConvertFrom-Json
    $taskState.status = 'budget exhausted; report unfinished channels'
    $taskState.recorded_at = [DateTimeOffset]::UtcNow.ToString('o')
    $taskState | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath $taskPath -Encoding utf8
} catch { }
'One-day budget reached; owned scientific jobs stopped and saved state preserved.'
