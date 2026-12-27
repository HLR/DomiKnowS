$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '../../..')
try {
    $d = "test_regr/runs/$(Split-Path $PSScriptRoot -Leaf)"
    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:CUDA_VISIBLE_DEVICES = ''
    $children = foreach ($mode in 'standalone','joint') {
        $params = @('-u','-m','test_regr.JointEmbodiedAgentInterface.utils.framework_replay',
            $mode,"$d/$mode.jsonl",'--domain','eai','--profile','safety-integrated',
            '--eai-repaired-references','--igibson-capabilities','test_regr/runs/replay_eai_controller_20261225/complete.json',
            '--vh-validation','calibrated-reconstruction','--vh-reconstruction',"$d/calibrated-reconstruction.json",
            '--vh-commands','test_regr/runs/replay_eai_controller_20261225/scripts13.json')
        $child = Start-Process -FilePath (Resolve-Path .venv/Scripts/python.exe) -ArgumentList $params -RedirectStandardOutput "$d/$mode.log" -RedirectStandardError "$d/$mode.err" -WindowStyle Hidden -PassThru
        Write-Host "$mode CPU PID $($child.Id) $d/$mode.log"
        $child
    }
    foreach ($child in $children) {
        $child.WaitForExit()
        if ($child.ExitCode -ne 0) {throw "Replay failed for PID $($child.Id)"}
    }
    & .venv/Scripts/python.exe "$d/compare.py"
    if ($LASTEXITCODE) {throw 'Comparison failed'}
} finally {
    Pop-Location
}
