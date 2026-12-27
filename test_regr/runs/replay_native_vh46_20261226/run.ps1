$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '../../..')
try {
    $python='.venv/Scripts/python.exe'
    foreach ($check in 'native','unity','final_audit') {
        & $python "$PSScriptRoot/$check.py"
        if ($LASTEXITCODE) {throw "Failed $check"}
    }
    $ids=@(& "$PSScriptRoot/replay.ps1" vlabench)
    $ids+=@(& "$PSScriptRoot/final.ps1" eai)
    foreach ($jobId in $ids) {
        $job=Get-Process -Id $jobId -ErrorAction SilentlyContinue
        if ($job) {$job.WaitForExit()}
    }
    & $python "$PSScriptRoot/final_compare.py"
    if ($LASTEXITCODE) {throw 'Failed comparison'}
} finally {
    Pop-Location
}
