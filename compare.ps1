# compare.ps1 - trains and scores Dhee-Pravega and Google Gemma 4 E2B on the SAME data, then prints a table.
# Usage (venv active, inside pravega_test):
#   .\compare.ps1 -SmallOnly     # ~1-2 hours: 800 examples each, shows which model learns faster
#   .\compare.ps1                # small runs first, then full runs (leave it running overnight)
param([switch]$SmallOnly)
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null

$runs = @(
    @{ name = "pravega_small"; model = "dheeyantra/dhee-pravega"; limit = 800;  epochs = 3; every = 25 },
    @{ name = "gemma_small";   model = "google/gemma-4-E2B-it";   limit = 800;  epochs = 3; every = 25 }
)
if (-not $SmallOnly) {
    $runs += @{ name = "pravega_full"; model = "dheeyantra/dhee-pravega"; limit = 0; epochs = 2; every = 100 }
    $runs += @{ name = "gemma_full";   model = "google/gemma-4-E2B-it";   limit = 0; epochs = 2; every = 100 }
}

$done = @()
foreach ($r in $runs) {
    $out = "out_$($r.name)"
    if (Test-Path "$out\adapter_best") {
        Write-Host "`n===== $($r.name): already trained, skipping training =====" -ForegroundColor Yellow
    } else {
        Write-Host "`n===== $($r.name): training ($($r.model)) =====" -ForegroundColor Cyan
        python kc_train.py train --model $r.model --out $out --limit $r.limit --epochs $r.epochs `
            --eval-every $r.every --no-eval 2>&1 | Tee-Object -FilePath "logs\$($r.name)_train.txt"
        if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $($r.name) training (see logs\$($r.name)_train.txt)" -ForegroundColor Red; continue }
    }

    Write-Host "===== $($r.name): scoring =====" -ForegroundColor Cyan
    python kc_train.py eval --model $r.model --out $out 2>&1 | Tee-Object -FilePath "logs\$($r.name)_eval.txt"
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $($r.name) eval" -ForegroundColor Red; continue }
    $done += $out
}

if ($done.Count -gt 0) {
    Write-Host "`n===== RESULTS =====" -ForegroundColor Green
    python kc_train.py compare @done
}
