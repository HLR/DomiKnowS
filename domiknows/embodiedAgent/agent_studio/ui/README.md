# Embodied Agent Studio GUI

Use the browser interface to edit a [DomiKnowS embodied agent](../../README.md),
validate its configuration and see how observations affect a plan. The first
example runs on CPU and requires no simulator, training data or checkpoint.

## Start Studio

Use a standalone Python 3.12+ environment with DomiKnowS installed, plus Node.js
and npm. The launcher rejects Conda environments. Run these PowerShell commands
from the repository root using the project's existing virtual environment.

```powershell
.venv/Scripts/python.exe -m pip install -r domiknows/embodiedAgent/agent_studio/requirements.txt
npm --prefix domiknows/embodiedAgent/agent_studio/ui ci
npm --prefix domiknows/embodiedAgent/agent_studio/ui run build
.venv/Scripts/python.exe -m domiknows.embodiedAgent.agent_studio
```

Open [Agent Studio](http://127.0.0.1:8731). The Python server serves both the
API and the built UI. For later sessions, repeat just the last command. If the
port is busy, append `--port 8732` and open [port 8732](http://127.0.0.1:8732).

## Try the cabinet agent

1. Open a **cabinet** tab. Keep the **local** host and **cpu** device.
2. In **Designer**, choose **Validate agent** to check the
   [cabinet configuration](../../examples/cabinet.yaml).
3. In **Playground**, keep the supplied example and choose **Generate plan**.
   The cabinet starts closed. The planner should choose `open`, then `insert`.
   Inspect the trace to see when `opened` and `stored` become true.
4. In **Examples · editable JSON array**, change only `allowed` to `false`.
   Keep `transferring` true and generate the plan again. The permission rule
   now blocks insertion, so the planner reports `No admissible plan`.

To see exactly which action fails, paste this example into the same editor
and choose **Generate plan**. The explicit proposal lets Studio evaluate
each step even when the planner cannot find a valid solution.

```json
[
  {
    "instruction": "Store the item in the cabinet",
    "observation": {
      "opened": false,
      "stored": false,
      "allowed": false,
      "transferring": true
    },
    "proposal": [
      {"name": "open", "params": {}},
      {"name": "insert", "params": {"destination": "cabinet"}}
    ]
  }
]
```

The trace should accept `open` and reject `insert`. The item stays unstored.
Remove `proposal` to return to automatic planning.

## Runs and troubleshooting

- **Overview** shows job events and logs. Closing a tab leaves the job running.
  Use the job controls to stop it. Press Ctrl+C in the terminal to stop the server.
- **Training** launches training jobs. **Checkpoints** lets you select a saved
  model for the playground. See the [Studio guide](../README.md) for EAI,
  VLABench, joint runs, datasets and remote workers.
- If the page is missing or stale, rebuild the UI from the repository root
  with `npm --prefix domiknows/embodiedAgent/agent_studio/ui run build` and refresh the browser.
  The backend serves `domiknows/embodiedAgent/agent_studio/ui/dist`. Edit [app.tsx](app.tsx) and
  [app.css](app.css) in this directory, then rebuild.
- Run `npm --prefix domiknows/embodiedAgent/agent_studio/ui test` to check the UI logic. The test
  runner requires Node.js with `--experimental-strip-types` support.
