$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '../../..')
try {
    $python='.venv/Scripts/python.exe'
    foreach ($check in 'audit_flasks','audit') {
        & $python "$PSScriptRoot/$check.py"
        if ($LASTEXITCODE) {throw "Failed $check"}
    }
    $ids=@(& "$PSScriptRoot/replay.ps1" eai) + @(& "$PSScriptRoot/replay.ps1" vlabench)
    foreach ($jobId in $ids) {
        $job=Get-Process -Id $jobId -ErrorAction SilentlyContinue
        if ($job) {$job.WaitForExit()}
    }
    & $python "$PSScriptRoot/compare.py"
    if ($LASTEXITCODE) {throw 'Failed comparison'}
} finally {
    Pop-Location
}
