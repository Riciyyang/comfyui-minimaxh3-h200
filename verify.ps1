<#
.SYNOPSIS
    Verification entrypoint for G0-G5 acceptance suites.
#>
[CmdletBinding()]
param(
    [ValidateSet('G0', 'G1', 'G2', 'G3', 'G4', 'G5', 'ALL')]
    [string]$Stage = 'G0',
    [switch]$RunM3Live,
    [switch]$RunLLMLive,
    [string]$LLMProvider = 'deepseek',
    [switch]$RunHeavyGPU
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'scripts\env_bootstrap.ps1')
$env:NTV_NETWORK_POLICY = 'runtime'

$venvPy = Join-Path $env:PROJECT_ROOT 'envs\comfyui\Scripts\python.exe'
if (Test-Path -LiteralPath $venvPy) {
    $pyExec = $venvPy
} else {
    $pyExec = (& py -3.12 -c "import sys; print(sys.executable)").Trim()
}

Write-Host "[VERIFY] Stage=$Stage | Python=$pyExec"

Push-Location $env:PROJECT_ROOT
try {
    if ($Stage -eq 'G0' -or $Stage -eq 'ALL') {
        Write-Host "[VERIFY] Running G0 isolation & ModelScope policy tests..."
        & $pyExec (Join-Path $env:PROJECT_ROOT 'tests\test_g0_isolation.py') -v
        if ($LASTEXITCODE -ne 0) { throw "G0 verification failed!" }
        if (Test-Path (Join-Path $env:PROJECT_ROOT 'tests\test_g2_g4_units.py')) {
            & $pyExec (Join-Path $env:PROJECT_ROOT 'tests\test_g2_g4_units.py') -v
            if ($LASTEXITCODE -ne 0) { throw "Multi-venv / helper unit tests failed!" }
        }
    }

    if ($Stage -eq 'G1' -or $Stage -eq 'ALL') {
        if ($RunHeavyGPU -or -not (Test-Path (Join-Path $env:PROJECT_ROOT 'reports\g1_benchmark.json'))) {
            Write-Host "[VERIFY] Running G1 minimal SDXL -> Wan2.2 GPU loop..."
            & $pyExec -u -m src.g1_benchmark
            if ($LASTEXITCODE -ne 0) { throw "G1 benchmark failed!" }
        } else {
            Write-Host "[VERIFY] G1 benchmark report present: reports\g1_benchmark.json"
        }
    }

    if ($Stage -eq 'G2' -or $Stage -eq 'ALL') {
        if ($RunHeavyGPU -or -not (Test-Path (Join-Path $env:PROJECT_ROOT 'reports\g2_characters_report.json'))) {
            Write-Host "[VERIFY] Running G2 character Workflow A end-to-end..."
            & $pyExec -u -m src.run_g2_characters
            if ($LASTEXITCODE -ne 0) { throw "G2 character workflow failed!" }
        } else {
            Write-Host "[VERIFY] G2 character report present: reports\g2_characters_report.json"
        }
    }

    if ($Stage -eq 'G3' -or $Stage -eq 'ALL') {
        Write-Host "[VERIFY] Running G3 director, traceability & continuity conflict tests..."
        & $pyExec (Join-Path $env:PROJECT_ROOT 'tests\test_g3_director.py') -v
        if ($LASTEXITCODE -ne 0) { throw "G3 verification failed!" }
        if ($RunLLMLive -or $RunM3Live) {
            $prov = if ($RunM3Live -and -not $RunLLMLive) { 'minimax' } else { $LLMProvider }
            Write-Host "[VERIFY] Running live Director LLM probe (provider=$prov)..."
            & $pyExec -m src.llm_client --provider $prov --probe
            if ($LASTEXITCODE -ne 0) { throw "Director LLM ($prov) live probe failed!" }
        }
    }

    if ($Stage -eq 'G4' -or $Stage -eq 'G5' -or $Stage -eq 'ALL') {
        if ($RunHeavyGPU -or -not (Test-Path (Join-Path $env:PROJECT_ROOT 'reports\g5_delivery_summary.json'))) {
            Write-Host "[VERIFY] Running G4/G5 end-to-end audio-video delivery acceptance..."
            & $pyExec -u -m src.run_g5_delivery
            if ($LASTEXITCODE -ne 0) { throw "G4/G5 delivery acceptance failed!" }
        } else {
            Write-Host "[VERIFY] G5 delivery report present: reports\g5_delivery_summary.json"
        }
    }
} finally {
    Pop-Location
}

Write-Host "[VERIFY] Stage $Stage verification passed."
