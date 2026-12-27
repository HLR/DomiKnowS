import pytest
import subprocess
from tempfile import TemporaryDirectory
import sys
import os
from pathlib import Path


# Each test builds and trains its own model, and DomiKnowS sensor assignments
# stack up inside one process, so in-process runs after the first one score
# 0.0 (a stale sensor from the previous test feeds the new graph).  Subprocess
# mode (one process per test) is therefore the default, as the README says;
# USE_SUBPROCESS=false runs a single test in-process for debugging.
USE_SUBPROCESS = os.environ.get('USE_SUBPROCESS', 'true').lower() == 'true'

def run_test(args_list):
    """
    Run test either via subprocess (CI/CD) or direct call (local debugging)
    """
    test_dir = Path(__file__).parent
    main_script = test_dir / 'main.py'
    
    if USE_SUBPROCESS:
        command = [sys.executable, str(main_script)] + args_list
        # Keep each training process's checkpoints and solver files separate.
        runs = test_dir.parent / "runs"
        runs.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=runs, prefix=".safety-conll-") as work:
            env = dict(os.environ, DOMIKNOWS_LOG_DIR=str(Path(work) / "logs"))
            env.setdefault("OMP_NUM_THREADS", "1")
            result = subprocess.run(command, capture_output=True, text=True, cwd=work, env=env)
        print(result.stdout)
        print(result.stderr)
        assert result.returncode == 0, result.stderr[result.stderr.find("Traceback"):] if "Traceback" in result.stderr else result.stderr
        return result.returncode
    else:
        # Direct call for debugging
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys, "argv", ["main.py", *args_list])
            patch.chdir(test_dir)
            from test_regr.ConllQA.main import main, parse_arguments
            args = parse_arguments()
            result = main(args)
            assert result == 0
            return result

def test_zero_counting_godel():
    run_test(["--epochs", "1", "--train_portion", "zero_counting_YN"])

def test_zero_counting_lukas():
    run_test(["--epochs", "1", "--train_portion", "zero_counting_YN", "--counting_tnorm", "L"])

def test_zero_counting_product():
    run_test(["--epochs", "1", "--train_portion", "zero_counting_YN", "--counting_tnorm", "P"])

def test_zero_counting_simple_product():
    run_test(["--epochs", "1", "--train_portion", "zero_counting_YN", "--counting_tnorm", "SP"])

def test_over_counting_godel():
    run_test(["--epochs", "1", "--train_portion", "over_counting_YN", "--counting_tnorm", "G"])

def test_over_counting_lukas():
    run_test(["--epochs", "1", "--train_portion", "over_counting_YN", "--counting_tnorm", "L"])

def test_over_counting_product():
    run_test(["--epochs", "1", "--train_portion", "over_counting_YN", "--counting_tnorm", "P"])

def test_over_counting_simple_product():
    run_test(["--epochs", "1", "--train_portion", "over_counting_YN", "--counting_tnorm", "SP"])

def test_general_run():
    run_test(["--epochs", "5", "--checked_acc", "0.8"])