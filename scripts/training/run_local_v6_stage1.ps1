param(
    [ValidateSet("distill", "continue", "eval", "export_colab")]
    [string]$Mode = "distill",
    [string]$Preset = "v6_seed_small",
    [string]$OutDir = "data/v6_stage1_local",
    [string]$BundleDir = "data/colab_l4_bundle_v6",
    [string]$TrainBin = "",
    [string]$ValBin = "",
    [string]$ValV7Bin = "",
    [string]$TeacherCkpt = "data/v5_stage1_l4_r11/best_v5.pt",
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
    [int]$GrowMaxParams = 20000000,
    [double]$GrowPressureThreshold = 0.45,
    [int]$GrowBusStep = 16,
    [int]$GrowMaxUnitsDelta = 16,
    [int]$PruneEveryEvals = 16,
    [switch]$NoAutoGrow,
    [switch]$DisablePrune,
    [switch]$ContinueLrSchedule,
    [switch]$UseBest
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
        (Join-Path $RepoRoot "data/colab_l4_bundle_v6/train_v9_curriculum_zh.bin"),
        (Join-Path $RepoRoot "data/colab_l4_bundle_v9/train_v9_curriculum_zh.bin")
    )
} else {
    $TrainBinResolved = Resolve-RepoPath $TrainBin
}

if ([string]::IsNullOrWhiteSpace($ValBin)) {
    $ValBinResolved = Resolve-FirstExisting @(
        (Join-Path $BundleDirResolved "val_v9_curriculum_zh.bin"),
        (Join-Path $RepoRoot "data/colab_l4_bundle_v6/val_v9_curriculum_zh.bin"),
        (Join-Path $RepoRoot "data/colab_l4_bundle_v9/val_v9_curriculum_zh.bin")
    )
} else {
    $ValBinResolved = Resolve-RepoPath $ValBin
}

if ([string]::IsNullOrWhiteSpace($ValV7Bin)) {
    $ValV7BinResolved = Resolve-FirstExisting @(
        (Join-Path $BundleDirResolved "val_v7_1_clean.bin"),
        (Join-Path $RepoRoot "data/colab_l4_bundle_v6/val_v7_1_clean.bin"),
        (Join-Path $RepoRoot "data/colab_l4_bundle_v9/val_v7_1_clean.bin")
    )
} else {
    $ValV7BinResolved = Resolve-RepoPath $ValV7Bin
}

$TeacherResolved = Resolve-RepoPath $TeacherCkpt
if (-not (Test-Path $TeacherResolved) -and -not $PSBoundParameters.ContainsKey("TeacherCkpt")) {
    $TeacherFallback = Join-Path $RepoRoot "data/colab_l4_bundle_v6/v5_r11_teacher.pt"
    if (Test-Path $TeacherFallback) {
        $TeacherResolved = $TeacherFallback
    }
}

Push-Location $RepoRoot
try {
    if ($Mode -eq "distill" -or $Mode -eq "continue") {
        if (-not (Test-Path $TrainBinResolved)) {
            throw "Missing train bin: $TrainBinResolved"
        }
        if (-not (Test-Path $ValBinResolved)) {
            throw "Missing val bin: $ValBinResolved"
        }
        New-Item -ItemType Directory -Force -Path $OutDirResolved | Out-Null
    }

    if ($Mode -eq "distill") {
        $LatestCkpt = Join-Path $OutDirResolved "latest_v6.pt"
        $RunSteps = $TotalSteps
        $PyArgs = New-Object System.Collections.Generic.List[string]
        $PyArgs.Add("-u")
        $PyArgs.Add("-m")
        $PyArgs.Add("scripts.training.distill_v5_to_v6_stage1")
        $PyArgs.Add("--preset"); $PyArgs.Add($Preset)
        $PyArgs.Add("--teacher-ckpt"); $PyArgs.Add($TeacherResolved)

        if (Test-Path $LatestCkpt) {
            $CurStepRaw = & python -c "import sys, torch; ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); print(int(ck.get('opt_step', 0)))" $LatestCkpt
            if ($LASTEXITCODE -ne 0) {
                exit $LASTEXITCODE
            }
            $CurStep = [int]($CurStepRaw.Trim())
            if ($CurStep -ge $TotalSteps) {
                Write-Host "[local_v6] opt_step=$CurStep already reached TotalSteps=$TotalSteps. Use -Mode continue or -Mode export_colab."
                exit 0
            }
            $RunSteps = $TotalSteps - $CurStep
            Write-Host "[local_v6] Resuming distill from opt_step=$CurStep -> target TotalSteps=$TotalSteps (remaining=$RunSteps)"
            $PyArgs.Add("--resume"); $PyArgs.Add($LatestCkpt)
            $PyArgs.Add("--continue-lr-schedule")
            $PyArgs.Add("--total-lr-steps"); $PyArgs.Add("$TotalSteps")
        } else {
            Write-Host "[local_v6] Starting fresh V5->V6 local distill: preset=$Preset total_steps=$TotalSteps B=$BatchSize L=$SeqLen th=$Threads"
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
        $LatestCkpt = Join-Path $OutDirResolved "latest_v6.pt"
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
        Write-Host "[local_v6] Continuing pure V6 local training from $LatestCkpt for steps=$Steps (alpha=0.0, lr=$Lr$MaxHoursNote$ContLrNote)"
        $PyArgs = New-Object System.Collections.Generic.List[string]
        $PyArgs.Add("-u")
        $PyArgs.Add("-m")
        $PyArgs.Add("scripts.training.distill_v5_to_v6_stage1")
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
    } elseif ($Mode -eq "eval") {
        $BestCkpt = Join-Path $OutDirResolved "best_v6.pt"
        $LatestCkpt = Join-Path $OutDirResolved "latest_v6.pt"
        $EvalCkpt = ""
        if ($UseBest) {
            if (Test-Path $BestCkpt) { $EvalCkpt = $BestCkpt }
        } else {
            if (Test-Path $BestCkpt) { $EvalCkpt = $BestCkpt }
            elseif (Test-Path $LatestCkpt) { $EvalCkpt = $LatestCkpt }
        }
        if ([string]::IsNullOrWhiteSpace($EvalCkpt) -or -not (Test-Path $EvalCkpt)) {
            Write-Error "No checkpoint found in $OutDirResolved for eval"
            exit 1
        }
        $ScoreJson = Join-Path $OutDirResolved "v6_local_scorecard.json"
        Write-Host "[local_v6] Evaluating $EvalCkpt -> $ScoreJson"
        $EvalArgs = New-Object System.Collections.Generic.List[string]
        $EvalArgs.Add("-m")
        $EvalArgs.Add("scripts.training.eval_v6_capability_suite")
        $EvalArgs.Add("--ckpt"); $EvalArgs.Add($EvalCkpt)
        if (-not [string]::IsNullOrWhiteSpace($ValV7BinResolved) -and (Test-Path $ValV7BinResolved)) {
            $EvalArgs.Add("--val-v7"); $EvalArgs.Add($ValV7BinResolved)
        }
        if (-not [string]::IsNullOrWhiteSpace($ValBinResolved) -and (Test-Path $ValBinResolved)) {
            $EvalArgs.Add("--val-v9"); $EvalArgs.Add($ValBinResolved)
        }
        $EvalArgs.Add("--out-json"); $EvalArgs.Add($ScoreJson)
        $EvalArgs.Add("--threads"); $EvalArgs.Add("$Threads")

        & python @EvalArgs
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    } elseif ($Mode -eq "export_colab") {
        $BestCkpt = Join-Path $OutDirResolved "best_v6.pt"
        $LatestCkpt = Join-Path $OutDirResolved "latest_v6.pt"
        if ($UseBest) {
            $SrcCkpt = $BestCkpt
        } else {
            $SrcCkpt = $LatestCkpt
        }
        if (-not (Test-Path $SrcCkpt)) {
            Write-Error "Missing source checkpoint for export_colab: $SrcCkpt"
            exit 1
        }
        New-Item -ItemType Directory -Force -Path $BundleDirResolved | Out-Null
        $DstSeed = Join-Path $BundleDirResolved "local_seed_v6.pt"
        Copy-Item -Force $SrcCkpt $DstSeed
        $TarPath = Join-Path $BundleDirResolved "seed_code.tar.gz"
        $ShPath = Join-Path $BundleDirResolved "run_colab_l4_v6_r1.sh"

        @'
import json
import sys
import tarfile
from pathlib import Path
import torch
from taiji.event_graph_v6 import TaijiEventGraphV6

dst_seed = Path(sys.argv[1])
repo_root = Path(sys.argv[2])
tar_path = Path(sys.argv[3])
bundle_dir = Path(sys.argv[4])

ck = torch.load(dst_seed, map_location="cpu", weights_only=False)
m = TaijiEventGraphV6.from_capsule(ck["capsule"], device="cpu")
print(
    f"[local_v6] Exported local_seed_v6.pt: opt_step={ck.get('opt_step')} "
    f"val_bpb={ck.get('val_bpb')} params={m.count_parameters()} "
    f"topo={json.dumps(m.topology_summary(), sort_keys=True)}"
)

files_to_pack: list[Path] = []
for fixed in (repo_root / "pyproject.toml", repo_root / "scripts" / "__init__.py"):
    if fixed.exists():
        files_to_pack.append(fixed)
for folder in (repo_root / "taiji", repo_root / "scripts" / "training"):
    for p in sorted(folder.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            files_to_pack.append(p)
for pattern in ("test_v6_*.py", "test_v5_*.py"):
    for p in sorted((repo_root / "tests").glob(pattern)):
        if p.is_file():
            files_to_pack.append(p)

with tarfile.open(tar_path, "w:gz") as tf:
    for p in files_to_pack:
        tf.add(p, arcname=p.relative_to(repo_root).as_posix(), recursive=False)

print(f"[local_v6] Repacked {tar_path.name} ({len(files_to_pack)} files, {tar_path.stat().st_size} bytes)")
print("[local_v6] Minimal Colab upload set (v5_r11_teacher.pt is NOT required):")
for fname in ("run_colab_l4_v6_r1.sh", "seed_code.tar.gz", "local_seed_v6.pt"):
    fpath = bundle_dir / fname
    if fpath.is_file():
        print(f"  - {fpath} ({fpath.stat().st_size} bytes)")
    else:
        print(f"  - {fpath} (not present)")
'@ | & python - $DstSeed $RepoRoot $TarPath $BundleDirResolved
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
        if (-not (Test-Path $ShPath)) {
            Write-Host "[local_v6] Note: $ShPath not found in BundleDir (copy from data/colab_l4_bundle_v6 if needed)."
        }
    }
} finally {
    Pop-Location
}
