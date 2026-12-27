$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '../../..')
try {
    $python='.venv/Scripts/python.exe'
    foreach ($check in 'audit_flasks','native','audit') {
        & $python "$PSScriptRoot/$check.py"
        if ($LASTEXITCODE) {throw "Failed $check"}
    }
    foreach ($run in 'replay.ps1','validated.ps1') {
        $ids=@(& "$PSScriptRoot/$run" eai)
        if ($run -eq 'replay.ps1') { $ids+=@(& "$PSScriptRoot/$run" vlabench) }
        foreach ($jobId in $ids) {
            $job=Get-Process -Id $jobId -ErrorAction SilentlyContinue
            if ($job) {$job.WaitForExit()}
        }
    }
    & $python "$PSScriptRoot/compare.py"
    if ($LASTEXITCODE) {throw 'Failed comparison'}
} finally {
    Pop-Location
}

