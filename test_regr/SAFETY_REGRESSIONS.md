# Safety and replay regressions

After the one-time setup below, running `pytest` from `test_regr` discovers
the safety, replay and path tests alongside the rest of the regression suite.
No custom import mode or separate runner is needed for normal discovery.

From the repository root on Windows with the project Python 3.12 x64 environment,
NumPy 2, uv and SSH access to gpu2, run

```powershell
.\.venv\Scripts\python.exe -B -m test_regr.run_safety_regressions
```

The first run installs supplemental MuJoCo, dm_control and PyBullet packages
under `test_regr/runs/.safety-physics`. The safety pytest configuration also loads
these packages for subsequent direct pytest runs. The full command runs the path
checks, safety suite and archived replay tests. It fails on skips, fewer than
917 local or four remote cases, or remote errors. The JUnit report is
`test_regr/runs/.safety-results/pytest.xml`.

The four `gpu2` cases check the real VLABench registry and three door positions.
The runner sends the current Python sources, selected tests and required JSON
fixtures over SSH to a temporary directory under `~/DomiKnowS/test_regr/runs`
in the existing `embodied_native_1227` container. Set `DOMIKNOWS_GPU2_CONTAINER`
to select a replacement with VLABench installed. These checks use CPU physics.
The temporary source copy is removed after the run.

To route marked cases during direct pytest calls too, enable this once per checkout
with `git config --local domiknows.safetyGpu2 true`. The full command always enables
routing. Direct pytest calls without routing use the local VLABench installation
when available. Keep replay folders containing duplicate test filenames as
Python packages with an `__init__.py` so pytest imports each module separately.
