param(
    [ValidateSet('bigru_ctc', 'tds_bigru_ctc')]
    [string]$Model = 'tds_bigru_ctc',
    [string]$DataRoot = (Join-Path $PSScriptRoot '../../89335547'),
    [ValidateSet('cpu', 'gpu')]
    [string]$Accelerator = 'cpu',
    [int]$Epochs = 40,
    [int]$BatchSize = 8,
    [int]$Seed = 1501,
    [string]$Checkpoint = '',
    [switch]$EvaluateTest,
    [switch]$Smoke
)

$ErrorActionPreference = 'Stop'
if ($EvaluateTest -and -not $Checkpoint) {
    throw 'Provide -Checkpoint for final test evaluation.'
}
if ($Smoke -and ($Checkpoint -or $EvaluateTest)) {
    throw 'Smoke is a training-only pipeline check.'
}
$resolvedData = (Resolve-Path -LiteralPath $DataRoot).Path.Replace('\', '/')
$resolvedCheckpoint = ''
if ($Checkpoint) {
    $resolvedCheckpoint = (Resolve-Path -LiteralPath $Checkpoint).Path.Replace('\', '/')
}
$runName = '{0}_{1}' -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'), $Model
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $runArgs = @(
        '-m', 'emg2qwerty.train', "model=$Model", 'user=single_user',
        "dataset.root='$resolvedData'", "trainer.accelerator=$Accelerator",
        'trainer.devices=1', 'num_workers=0', "batch_size=$BatchSize",
        "seed=$Seed", "trainer.max_epochs=$Epochs", 'decoder=ctc_greedy',
        "hydra.run.dir=logs/$runName", 'evaluate_test=false'
    )
    if ($Checkpoint) {
        $runArgs += @('train=false', "checkpoint='$resolvedCheckpoint'")
    }
    if ($EvaluateTest) {
        $runArgs = $runArgs | Where-Object { $_ -ne 'evaluate_test=false' }
        $runArgs += 'evaluate_test=true'
    }
    if ($Smoke) {
        $runArgs = $runArgs | Where-Object { $_ -notlike 'trainer.max_epochs=*' }
        $runArgs += @(
            'trainer.max_epochs=1', '+trainer.limit_train_batches=2',
            '+trainer.limit_val_batches=2', '+trainer.num_sanity_val_steps=0'
        )
    }
    & python @runArgs
    if ($LASTEXITCODE -ne 0) { throw "Model run failed (exit $LASTEXITCODE)." }
    Write-Host "Results: logs/$runName/results.json"
} finally {
    Pop-Location
}
