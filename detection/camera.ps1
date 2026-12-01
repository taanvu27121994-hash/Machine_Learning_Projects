param(
    [int]$CameraIndex = 0,
    [ValidateSet('auto', 'cpu')][string]$Device = 'auto',
    [double]$Confidence = 0.25,
    [ValidateSet('dshow', 'auto')][string]$Backend = 'dshow'
)
$detectorPython = Join-Path $PSScriptRoot '..\.venv-train\Scripts\python.exe'
$program = Join-Path $PSScriptRoot 'food_detector.py'
if (-not (Test-Path -LiteralPath $detectorPython)) {
    Write-Error "找不到训练环境，请先按 README 配置：$detectorPython"
    exit 1
}
& $detectorPython -B -X utf8 $program camera --index $CameraIndex --device $Device --conf $Confidence --backend $Backend
exit $LASTEXITCODE
