param(
    [Parameter(Mandatory = $true)]
    [string]$Data,

    [Parameter(Mandatory = $true)]
    [string]$Config,

    [ValidateSet("latent", "noiseless_fmri")]
    [string]$Stage = "latent",

    [Parameter(Mandatory = $true)]
    [int]$Seed,

    [int]$SplitSeed = 1,

    [Parameter(Mandatory = $true)]
    [string]$Output,

    [int]$Steps = 20000,
    [int]$MinSteps = 10000,
    [int]$ConvergenceCheckEvery = 500,
    [int]$ConvergencePatience = 3,
    [double]$ConvLossRel = 0.005,
    [double]$ConvTauRms = 0.0005,
    [double]$ConvDriveRms = 0.00005,
    [double]$ConvFunctionRms = 0.00005,
    [int]$CheckpointEvery = 500,

    [double]$LrTau = 0.005,
    [double]$LrDrive = 0.005,
    [double]$LrRbf = 0.01,
    [string]$LrSchedule = "d14_late_piecewise",
    [int]$LbfgsSteps = 300,
    [double]$ParityTol = 0.0000005,
    [string]$Device = "cuda",

    [switch]$AdaptiveStop,
    [double]$LossTarget,
    [switch]$Overwrite
)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path $Output | Out-Null

$log = Join-Path $Output ("D14_{0}_seed{1:D2}.log" -f $Stage, $Seed)

$pythonArgs = @(
    "-m", "gbb.scripts.d14_joint_recovery",
    "--data", $Data,
    "--config", $Config,
    "--stage", $Stage,
    "--seed", $Seed,
    "--split-seed", $SplitSeed,
    "--steps", $Steps,
    "--min-steps", $MinSteps,
    "--convergence-check-every", $ConvergenceCheckEvery,
    "--convergence-patience", $ConvergencePatience,
    "--conv-loss-rel", $ConvLossRel,
    "--conv-tau-rms", $ConvTauRms,
    "--conv-drive-rms", $ConvDriveRms,
    "--conv-function-rms", $ConvFunctionRms,
    "--checkpoint-every", $CheckpointEvery,
    "--lr-tau", $LrTau,
    "--lr-drive", $LrDrive,
    "--lr-rbf", $LrRbf,
    "--lr-schedule", $LrSchedule,
    "--lbfgs-steps", $LbfgsSteps,
    "--parity-tol", $ParityTol,
    "--device", $Device,
    "--output", $Output
)

if ($AdaptiveStop) { $pythonArgs += "--adaptive-stop" }
if ($PSBoundParameters.ContainsKey("LossTarget")) {
    $pythonArgs += @("--loss-target", $LossTarget.ToString("R", [Globalization.CultureInfo]::InvariantCulture))
}

if ($Overwrite) {
    $pythonArgs += "--overwrite"
}

Write-Host "D14 convergence-controlled run"
Write-Host "  seed: $Seed"
Write-Host "  output: $Output"
Write-Host "  log: $log"
Write-Host "  Adam range: $MinSteps-$Steps"
Write-Host "  convergence check: every $ConvergenceCheckEvery, patience $ConvergencePatience"
Write-Host

& python @pythonArgs 2>&1 | Tee-Object -FilePath $log

if ($LASTEXITCODE -ne 0) {
    throw "D14 runner exited with code $LASTEXITCODE. See $log"
}
