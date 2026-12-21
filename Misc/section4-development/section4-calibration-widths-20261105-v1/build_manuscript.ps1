param([string]$ManuscriptDirectory = '')
$ErrorActionPreference = 'Stop'
$studyRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$repoRoot = Split-Path $studyRoot -Parent
if (-not $ManuscriptDirectory) {
    $ManuscriptDirectory = Join-Path (Split-Path $repoRoot -Parent) 'WZW-project-notes'
}
$notesRoot = (Resolve-Path -LiteralPath $ManuscriptDirectory).Path
$buildDirectory = Join-Path $studyRoot 'build'
New-Item -ItemType Directory -Path $buildDirectory -Force | Out-Null
$texBin = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Programs\MiKTeX\miktex\bin\x64'
$pdfLatex = Join-Path $texBin 'pdflatex.exe'
$bibTex = Join-Path $texBin 'bibtex.exe'
$oldInputs = $env:TEXINPUTS
Push-Location $notesRoot
try {
    $env:TEXINPUTS = $buildDirectory + ';' + $oldInputs
    & $pdfLatex --disable-installer -interaction=nonstopmode -halt-on-error "-output-directory=$buildDirectory" draft.tex > (Join-Path $buildDirectory 'latex-initial.log')
    if ($LASTEXITCODE -ne 0) { throw 'Initial full-manuscript compilation failed; inspect build/latex-initial.log.' }
    & $bibTex (Join-Path $buildDirectory 'draft') > (Join-Path $buildDirectory 'bibtex.log')
    if ($LASTEXITCODE -ne 0) { throw 'Bibliography compilation failed; inspect build/bibtex.log.' }
    foreach ($pass in 1..3) {
        & $pdfLatex --disable-installer -interaction=nonstopmode -halt-on-error "-output-directory=$buildDirectory" draft.tex > (Join-Path $buildDirectory "latex-final-$pass.log")
        if ($LASTEXITCODE -ne 0) { throw "Full manuscript pass $pass failed; inspect build log." }
    }
    [pscustomobject]@{PDF=(Join-Path $buildDirectory 'draft.pdf'); SHA256=(Get-FileHash -LiteralPath (Join-Path $buildDirectory 'draft.pdf')).Hash}
}
finally {
    $env:TEXINPUTS = $oldInputs
    Pop-Location
}
