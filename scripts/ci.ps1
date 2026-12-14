<#
.SYNOPSIS
    The project's gate: lint, then the tests with coverage. .github/workflows/ci.yml runs this same script.

.DESCRIPTION
    lint   ruff check .
    test   pytest with coverage; writes junit.xml and coverage.xml in the project folder
    -Audit also runs pip-audit on the pinned requirements (needs the internet)
    -LikeCI sets CI=true, so the Edge and internet tests skip exactly as they do on GitHub
    Stops at the first failing step and exits with its code. Works in Windows PowerShell 5.1 and PowerShell 7.

.EXAMPLE
    .\scripts\ci.ps1
    .\scripts\ci.ps1 -Audit
    .\scripts\ci.ps1 -Step lint
#>
[CmdletBinding()]
param(
    [ValidateSet("all", "lint", "test")]
    [string]$Step = "all",
    [switch]$Audit,
    [switch]$LikeCI,
    [string]$Python = ""
)

# Exit codes decide; a tool writing warnings to stderr must not stop the run (GitHub's shell sets 'Stop').
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not $Python) {
    $venvPython = Join-Path $root ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) { $Python = $venvPython } else { $Python = "python" }
}
if ($LikeCI) { $env:CI = "true" }

function Invoke-Step {
    param([string]$Name, [string[]]$Arguments)
    Write-Host ""
    Write-Host "==> $Name" -ForegroundColor Cyan
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $Name (exit code $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

& $Python --version
if (-not $? -or $LASTEXITCODE -ne 0) {
    Write-Host "No Python at '$Python'. Create .venv first (README.md)." -ForegroundColor Red
    exit 1
}

if ($Step -eq "all" -or $Step -eq "lint") {
    Invoke-Step "ruff check" @("-m", "ruff", "check", ".")
}
if ($Step -eq "all" -or $Step -eq "test") {
    Invoke-Step "pytest with coverage" @("-m", "pytest", "-rs", "--cov", "--cov-report=term", "--cov-report=xml",
                                         "--junitxml=junit.xml")
}
if ($Audit) {
    # both files by name: with --no-deps pip-audit does not follow the "-r requirements.txt" line
    Invoke-Step "pip-audit (pinned requirements)" @("-m", "pip_audit", "-r", "requirements.txt", "-r", "requirements-dev.txt",
                                                    "--no-deps", "--disable-pip", "--progress-spinner", "off")
}

Write-Host ""
Write-Host "All checks passed." -ForegroundColor Green
exit 0
