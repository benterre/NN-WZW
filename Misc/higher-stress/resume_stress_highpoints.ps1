<#
Resume the six existing high-point stress jobs, publishing each completed
matched W/C family as soon as it is ready. This is a command queue only:
Failed cases are recorded and never represented by placeholder data.
#>
param(
    [int]$WaitForPid = 0,
    [int]$NodeBudget = 32000000,
    [int]$IntegrationWorkers = 2,
    [switch]$NoCleanup
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$repository = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$pythonPath = Join-Path $repository '.venv/Scripts/python.exe'
$section = Join-Path $repository '04-finite-width-presentations-and-regulator-design'
$env:PYTHONPATH = $repository + [IO.Path]::PathSeparator + $section
$outputPath = Join-Path $PSScriptRoot 'finite-width-stress-four-five-20261029-v1'
$queuePath = Join-Path $outputPath 'production_queue.json'
$failures = @()
$budgetPath = Join-Path $outputPath 'campaign_budget.json'
$deadlineUtc = $null
if (Test-Path -LiteralPath $budgetPath) {
    $budgetRecord = Get-Content -LiteralPath $budgetPath -Raw | ConvertFrom-Json
    $deadlineUtc = [DateTimeOffset]::FromUnixTimeMilliseconds([long]$budgetRecord.deadline_unix_ms)
}

function Write-QueueState([string]$phase, [string]$caseName) {
    [ordered]@{
        recorded_at = (Get-Date).ToString('o')
        phase = $phase
        current_case = $caseName
        failed_cases = @($script:failures)
        completed = ($phase -eq 'completed')
    } | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $queuePath -Encoding utf8
}

function Invoke-ScientificStep([string[]]$stepArguments) {
    if ($script:deadlineUtc -and [DateTimeOffset]::UtcNow -ge $script:deadlineUtc) {
        throw 'One-day campaign budget exhausted; no further computation is dispatched.'
    }
    & $pythonPath 'stress_highpoints.py' @stepArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Scientific step exited with code $LASTEXITCODE"
    }
}

if ($WaitForPid -gt 0) {
    $ownedProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$WaitForPid"
    if ($ownedProcess -and $ownedProcess.CommandLine -notmatch 'stress_highpoints[.]py') {
        throw 'The requested wait PID does not belong to this stress campaign.'
    }
    if ($ownedProcess) {
        $startedAt = (Get-Process -Id $WaitForPid).StartTime
        Write-QueueState 'waiting for existing exact compiler' '23_C_TTTT'
        while ($true) {
            $waitingProcess = Get-Process -Id $WaitForPid -ErrorAction SilentlyContinue
            if (-not $waitingProcess -or $waitingProcess.StartTime -ne $startedAt) { break }
            Start-Sleep -Seconds 15
        }
    }
}

foreach ($momentOrder in @(4, 5)) {
    foreach ($physicalPair in @('23', '24', '34')) {
        $caseName = "${physicalPair}_T${momentOrder}"
        try {
            Write-QueueState 'compile exact readouts' $caseName
            Invoke-ScientificStep -stepArguments @('--stage', 'compile', '--pairs', $physicalPair,
                '--orders', "$momentOrder", '--compile-workers', '1',
                '--elimination-order', 'minimum-overlap', '--amplitude-method', 'streamed',
                '--flatten-summands', '--streaming-threshold', '500000',
                '--kernel-expansion-limit', '64', '--max-nodes', "$NodeBudget",
                '--max-local-terms', '1000000')
            Write-QueueState 'integrate missing values' $caseName
            Invoke-ScientificStep -stepArguments @('--stage', 'evaluate', '--pairs', $physicalPair,
                '--orders', "$momentOrder", '--workers', "$IntegrationWorkers")
            Write-QueueState 'render matched family' $caseName
            Invoke-ScientificStep -stepArguments @('--stage', 'render', '--pairs', $physicalPair,
                '--orders', "$momentOrder")
            Write-QueueState 'publish available matched families' $caseName
            Invoke-ScientificStep -stepArguments @('--stage', 'publish', '--publish-available')
        }
        catch {
            $failures += [ordered]@{ case = $caseName; error = $_.Exception.Message }
            Write-QueueState 'case failed; preserving checkpoints and continuing' $caseName
            Write-Warning "${caseName}: $($_.Exception.Message)"
            if ($deadlineUtc -and [DateTimeOffset]::UtcNow -ge $deadlineUtc) {
                Write-QueueState 'one-day budget exhausted' $caseName
                exit 2
            }
        }
    }
}

if ($failures.Count -gt 0) {
    Write-QueueState 'incomplete' ''
    exit 1
}
if (-not $NoCleanup) {
    Write-QueueState 'final publication and disposable-grid cleanup' ''
    Invoke-ScientificStep -stepArguments @('--stage', 'publish', '--cleanup')
}
Write-QueueState 'completed' ''
