param(
    [ValidateSet("distill", "continue")]
    [string]$Mode = "distill",
    [string]$Preset = "v7_seed_224",
    [string]$OutDir = "data/v7_stage1_local",
    [string]$BundleDir = "data/colab_l4_bundle_v9",
    [string]$TrainBin = "",
    [string]$ValBin = "",
    [string]$TeacherCkpt = "data/v6_stage1_local/best_v6.pt",
    [int]$TotalSteps = 12000,
    [int]$Steps = 12000,
    [double]$MaxHours = 0,
    [int]$BatchSize = 32,
    [int]$SeqLen = 512,
    [int]$Threads = 12,
    [double]$Lr = 3e-4,
    [double]$MinLr = 3e-5,
    [int]$WarmupSteps = 300,
    [double]$AlphaStart = 0.35,
    [double]$AnnealEndFrac = 0.25,
    [int]$EvalEvery = 200,
    [int]$ValBatches = 12,
    [int]$CrossEventEvery = 20,
    [int]$ElasticEvery = 25,
    [double]$ElasticLambda = 0.15,
    [int]$GrowMaxParams = 20000000,
    [double]$GrowPressureThreshold = 0.45,
    [int]$GrowBusStep = 32,
    [int]$GrowMaxUnitsDelta = 16,
    [int]$PruneEveryEvals = 16,
    [switch]$NoAutoGrow,
    [switch]$DisablePrune,
    [switch]$ContinueLrSchedule
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Resolve-RepoPath {
    param([string]$InputPath)
    if ([string]::IsNullOrWhiteSpace($InputPath)) {
        return ""
    }
    if ([System.IO.Path]::IsPathRooted($InputPath)) {
        return $InputPath
    }
    return (Join-Path $RepoRoot $InputPath)
}

function Resolve-FirstExisting {
    param([string[]]$Candidates)
    foreach ($cand in $Candidates) {
        if (-not [string]::IsNullOrWhiteSpace($cand) -and (Test-Path $cand)) {
            return (Resolve-Path $cand).Path
        }
    }
    return ""
}

$OutDirResolved = Resolve-RepoPath $OutDir
$BundleDirResolved = Resolve-RepoPath $BundleDir

if ($Mode -eq "continue") {
    if (-not $PSBoundParameters.ContainsKey("Lr")) {
        $Lr = 2.5e-4
    }
    if (-not $PSBoundParameters.ContainsKey("WarmupSteps")) {
        $WarmupSteps = 200
    }
}

if ([string]::IsNullOrWhiteSpace($TrainBin)) {
    $TrainBinResolved = Resolve-FirstExisting @(
        (Join-Path $BundleDirResolved "train_v9_curriculum_zh.bin"),
        (Join-Path $RepoRoot "data/colab_l4_bundle_v9/train_v9_curriculum_zh.bin"),
        (Join-Path $RepoRoot "data/colab_l4_bundle_v6/train_v9_curriculum_zh.bin")
    )
} else {
    $TrainBinResolved = Resolve-RepoPath $TrainBin
}

if ([string]::IsNullOrWhiteSpace($ValBin)) {
    $ValBinResolved = Resolve-FirstExisting @(
        (Join-Path $BundleDirResolved "val_v9_curriculum_zh.bin"),
        (Join-Path $RepoRoot "data/colab_l4_bundle_v9/val_v9_curriculum_zh.bin"),
        (Join-Path $RepoRoot "data/colab_l4_bundle_v6/val_v9_curriculum_zh.bin")
    )
} else {
    $ValBinResolved = Resolve-RepoPath $ValBin
}

$TeacherResolved = Resolve-RepoPath $TeacherCkpt

Push-Location $RepoRoot
try {
    if (-not (Test-Path $TrainBinResolved)) {
        throw "Missing train bin: $TrainBinResolved"
    }
    if (-not (Test-Path $ValBinResolved)) {
        throw "Missing val bin: $ValBinResolved"
    }
    New-Item -ItemType Directory -Force -Path $OutDirResolved | Out-Null

    if ($Mode -eq "distill") {
        if (-not (Test-Path $TeacherResolved)) {
            throw "Missing teacher checkpoint: $TeacherResolved"
        }
        $LatestCkpt = Join-Path $OutDirResolved "latest_v7.pt"
        $RunSteps = $TotalSteps
        $PyArgs = New-Object System.Collections.Generic.List[string]
        $PyArgs.Add("-u")
        $PyArgs.Add("-m")
        $PyArgs.Add("scripts.training.distill_v6_to_v7_stage1")
        $PyArgs.Add("--preset"); $PyArgs.Add($Preset)
        $PyArgs.Add("--teacher-ckpt"); $PyArgs.Add($TeacherResolved)

        if (Test-Path $LatestCkpt) {
            $CurStepRaw = & python -c "import sys, torch; ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); print(int(ck.get('opt_step', 0)))" $LatestCkpt
            if ($LASTEXITCODE -ne 0) {
                exit $LASTEXITCODE
            }
            $CurStep = [int]($CurStepRaw.Trim())
            if ($CurStep -ge $TotalSteps) {
                Write-Host "[local_v7] opt_step=$CurStep already reached TotalSteps=$TotalSteps. Use -Mode continue."
                exit 0
            }
            $RunSteps = $TotalSteps - $CurStep
            Write-Host "[local_v7] Resuming distill from opt_step=$CurStep -> target TotalSteps=$TotalSteps (remaining=$RunSteps)"
            $PyArgs.Add("--resume"); $PyArgs.Add($LatestCkpt)
            $PyArgs.Add("--continue-lr-schedule")
            $PyArgs.Add("--total-lr-steps"); $PyArgs.Add("$TotalSteps")
        } else {
            Write-Host "[local_v7] Starting fresh V6->V7 local distill: preset=$Preset total_steps=$TotalSteps B=$BatchSize L=$SeqLen th=$Threads"
        }

        $PyArgs.Add("--train-bin"); $PyArgs.Add($TrainBinResolved)
        $PyArgs.Add("--val-bin"); $PyArgs.Add($ValBinResolved)
        $PyArgs.Add("--out-dir"); $PyArgs.Add($OutDirResolved)
        $PyArgs.Add("--steps"); $PyArgs.Add("$RunSteps")
        $PyArgs.Add("--batch-size"); $PyArgs.Add("$BatchSize")
        $PyArgs.Add("--seq-len"); $PyArgs.Add("$SeqLen")
        $PyArgs.Add("--lr"); $PyArgs.Add("$Lr")
        $PyArgs.Add("--min-lr"); $PyArgs.Add("$MinLr")
        $PyArgs.Add("--warmup-steps"); $PyArgs.Add("$WarmupSteps")
        $PyArgs.Add("--weight-decay"); $PyArgs.Add("0.01")
        $PyArgs.Add("--alpha-start"); $PyArgs.Add("$AlphaStart")
        $PyArgs.Add("--anneal-end-frac"); $PyArgs.Add("$AnnealEndFrac")
        $PyArgs.Add("--temperature"); $PyArgs.Add("2.0")
        $PyArgs.Add("--eval-every"); $PyArgs.Add("$EvalEvery")
        $PyArgs.Add("--val-batches"); $PyArgs.Add("$ValBatches")
        $PyArgs.Add("--val-select-batches"); $PyArgs.Add("$ValBatches")
        $PyArgs.Add("--val-ctrl-batches"); $PyArgs.Add("$ValBatches")
        $PyArgs.Add("--cross-event-every"); $PyArgs.Add("$CrossEventEvery")
        $PyArgs.Add("--cross-event-weight"); $PyArgs.Add("0.15")
        $PyArgs.Add("--elastic-every"); $PyArgs.Add("$ElasticEvery")
        $PyArgs.Add("--elastic-lambda"); $PyArgs.Add("$ElasticLambda")
        $PyArgs.Add("--grow-max-params"); $PyArgs.Add("$GrowMaxParams")
        $PyArgs.Add("--grow-pressure-threshold"); $PyArgs.Add("$GrowPressureThreshold")
        $PyArgs.Add("--grow-bus-step"); $PyArgs.Add("$GrowBusStep")
        $PyArgs.Add("--grow-max-units-delta"); $PyArgs.Add("$GrowMaxUnitsDelta")
        $PyArgs.Add("--device"); $PyArgs.Add("cpu")
        $PyArgs.Add("--threads"); $PyArgs.Add("$Threads")
        if ($MaxHours -gt 0) {
            $MaxWallSec = [int][math]::Round($MaxHours * 3600.0)
            $PyArgs.Add("--max-wall-s"); $PyArgs.Add("$MaxWallSec")
        }

        if (-not $DisablePrune) {
            $PyArgs.Add("--enable-equal-prune")
            $PyArgs.Add("--prune-every-evals"); $PyArgs.Add("$PruneEveryEvals")
        }
        if ($NoAutoGrow) {
            $PyArgs.Add("--no-auto-grow")
        }

        & python @PyArgs
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    } elseif ($Mode -eq "continue") {
        $LatestCkpt = Join-Path $OutDirResolved "latest_v7.pt"
        if (-not (Test-Path $LatestCkpt)) {
            Write-Error "Missing checkpoint for continue mode: $LatestCkpt"
            exit 1
        }
        $MaxHoursNote = ""
        if ($MaxHours -gt 0) {
            $MaxHoursNote = ", max_hours=$MaxHours"
        }
        $ContLrNote = ""
        if ($ContinueLrSchedule) {
            $ContLrNote = ", continue_lr_schedule=True"
        }
        Write-Host "[local_v7] Continuing pure V7 local training from $LatestCkpt for steps=$Steps (alpha=0.0, lr=$Lr$MaxHoursNote$ContLrNote)"
        $PyArgs = New-Object System.Collections.Generic.List[string]
        $PyArgs.Add("-u")
        $PyArgs.Add("-m")
        $PyArgs.Add("scripts.training.distill_v6_to_v7_stage1")
        $PyArgs.Add("--preset"); $PyArgs.Add($Preset)
        $PyArgs.Add("--resume"); $PyArgs.Add($LatestCkpt)
        if ($ContinueLrSchedule) {
            $PyArgs.Add("--continue-lr-schedule")
        }
        $PyArgs.Add("--no-warmstart-organ")
        $PyArgs.Add("--train-bin"); $PyArgs.Add($TrainBinResolved)
        $PyArgs.Add("--val-bin"); $PyArgs.Add($ValBinResolved)
        $PyArgs.Add("--out-dir"); $PyArgs.Add($OutDirResolved)
        $PyArgs.Add("--steps"); $PyArgs.Add("$Steps")
        $PyArgs.Add("--batch-size"); $PyArgs.Add("$BatchSize")
        $PyArgs.Add("--seq-len"); $PyArgs.Add("$SeqLen")
        $PyArgs.Add("--lr"); $PyArgs.Add("$Lr")
        $PyArgs.Add("--min-lr"); $PyArgs.Add("$MinLr")
        $PyArgs.Add("--warmup-steps"); $PyArgs.Add("$WarmupSteps")
        $PyArgs.Add("--weight-decay"); $PyArgs.Add("0.01")
        $PyArgs.Add("--alpha-start"); $PyArgs.Add("0.0")
        $PyArgs.Add("--anneal-end-frac"); $PyArgs.Add("0.15")
        $PyArgs.Add("--temperature"); $PyArgs.Add("2.0")
        $PyArgs.Add("--eval-every"); $PyArgs.Add("$EvalEvery")
        $PyArgs.Add("--val-batches"); $PyArgs.Add("$ValBatches")
        $PyArgs.Add("--val-select-batches"); $PyArgs.Add("$ValBatches")
        $PyArgs.Add("--val-ctrl-batches"); $PyArgs.Add("$ValBatches")
        $PyArgs.Add("--cross-event-every"); $PyArgs.Add("$CrossEventEvery")
        $PyArgs.Add("--cross-event-weight"); $PyArgs.Add("0.15")
        $PyArgs.Add("--elastic-every"); $PyArgs.Add("$ElasticEvery")
        $PyArgs.Add("--elastic-lambda"); $PyArgs.Add("$ElasticLambda")
        $PyArgs.Add("--grow-max-params"); $PyArgs.Add("$GrowMaxParams")
        $PyArgs.Add("--grow-pressure-threshold"); $PyArgs.Add("$GrowPressureThreshold")
        $PyArgs.Add("--grow-bus-step"); $PyArgs.Add("$GrowBusStep")
        $PyArgs.Add("--grow-max-units-delta"); $PyArgs.Add("$GrowMaxUnitsDelta")
        $PyArgs.Add("--device"); $PyArgs.Add("cpu")
        $PyArgs.Add("--threads"); $PyArgs.Add("$Threads")
        if ($MaxHours -gt 0) {
            $MaxWallSec = [int][math]::Round($MaxHours * 3600.0)
            $PyArgs.Add("--max-wall-s"); $PyArgs.Add("$MaxWallSec")
        }

        if (-not $DisablePrune) {
            $PyArgs.Add("--enable-equal-prune")
            $PyArgs.Add("--prune-every-evals"); $PyArgs.Add("$PruneEveryEvals")
        }
        if ($NoAutoGrow) {
            $PyArgs.Add("--no-auto-grow")
        }

        & python @PyArgs
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }
} finally {
    Pop-Location
}
