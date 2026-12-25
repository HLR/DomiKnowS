# Embodied Agent Studio

New to the GUI? [Run the cabinet example and inspect a denied action](ui/README.md).

Studio is a single-user web IDE for this DomiKnowS checkout. It runs from the Git root. The Python backend owns the queue and catalog. Local processes, remote SSH jobs and persistent workers run independently of the browser.

## Start

Use the repository's existing Python 3.12+ virtual environment with its benchmark dependencies. Run these commands in PowerShell from the repository root.

```powershell
.venv/Scripts/python -m pip install -r domiknows/embodiedAgent/agent_studio/requirements.txt
npm --prefix domiknows/embodiedAgent/agent_studio/ui ci
npm --prefix domiknows/embodiedAgent/agent_studio/ui run build
.venv/Scripts/python -m domiknows.embodiedAgent.agent_studio
```

Open [Studio on your workstation](http://127.0.0.1:8731). The optional `--environment PATH` switch creates or reuses a dedicated Python venv and installs the project and Studio dependencies on creation. Add `--uv` to use uv. Use a standalone Python installation. Conda is excluded. On a server use the same commands with the corresponding Unix interpreter and forward port 8731 over SSH.

Run a single backend process per catalog. Stop it with Ctrl+C. A restart picks up pending work and checks existing run IDs. Set `STUDIO_HOME` before launch to change the default backend directory of `~/.agent-studio`. With scheduling stopped, back up the entire directory, including catalog.db, sources, datasets and run folders. Remote artifacts that have never been retrieved also require a backup on the execution host.

## First run

1. Open a cabinet tab and choose **Designer → Validate agent**. Edit the graph or YAML. The local example uses Boolean state, a required open cabinet and an explicit permission rule.
2. Open **Training**. Start with one seed, the CPU device and the supplied example. The example defines three stages. Four epochs means twelve checkpoints. For sweeps enter comma-separated seeds and learning rates. An explicit stage learning rate takes precedence over the optimizer default.
3. **Overview** shows per-run events and logs. Select a history entry or open it in a new tab. Pause built-in training at the next epoch boundary. Resume creates a new run pinned to the original snapshot. Stopping a job is separate from closing its tab.
4. **Checkpoints** ranks matching agent configurations and modes. A negative weight minimizes a metric. Missing mandatory values remain unverified. Choose a checkpoint to open it in the playground. These scores are training measurements unless an adapter emits validation measurements.
5. In **Playground**, try a custom instruction or edit the JSON array. Use a second example with permission denied. Inspect the trace and select a step to copy its resulting symbolic state as input for replanning. Use Split and Link inputs to compare models on the same inputs. A user-supplied proposal is evaluated as a proposal. Remove it for generation.
6. For a new domain, use **Blank agent**, import a declarative definition or place an example YAML in `domiknows/embodiedAgent/examples`. Registered Python extensions can expose a callable under the `domiknows.studio` entry-point group. Install the same extension in the backend and worker environments. The callable receives the job dictionary, YAML path and an event function, and returns a terminal status. Emit numeric fields with `emit("metric", loss=...)` and use simple filenames such as `epoch-1.pt` for checkpoints. Only install trusted plugins.

## Benchmark modes

The built-in Studio training path fits a small next-action model for declarative agents or an instruction and position model for EAI and VLABench. It uses the framework training objectives and the selected domain DFA. **Joint benchmark** selects the joint runtime and vocabulary. The small model is trained for one domain per run. It does not replace the full joint vision-language model or its controller.

- EAI accepts an example index, an optional local eai_path on the first input, or an observation with the domain's required fields. The default loader uses the benchmark cache.
- VLABench uses `[{"example":0,"root":"/absolute/path/to/planning"}]`. Use independent training data for actual training. A custom instruction overrides the example instruction. The lightweight model is text-based. Use a native adapter for visual training.
- Use **Datasets** to version a dedicated backend directory and reference it as `dataset:/` in root or eai_path. A host-visible shared directory can instead be referenced directly. Absolute paths are interpreted on the worker. Joint mode also requires EAI vocabulary data.
- **Native benchmark commands** accepts a JSON array of CLI arguments. Use worker-visible paths for model weights and data. A relative output path is resolved in the job directory. The native programs own their model formats and resume arguments. Use **Prepare native evaluation** on a completed training run to review the matching model arguments, then **native-evaluate** to start a fresh process. For standalone VLABench, select the evaluation corpus and split explicitly when evaluating outside the training validation split.
- Joint native evaluation with `--both-domains` loads a shared Stage 1 checkpoint and the matching controller using the training vocabulary, data limits, vision encoder and graph. It evaluates the held-out EAI and VLABench examples through their respective native heads. Use the original training dataset roots for this operation. The original joint `evaluate-planning` command remains available for VLABench-only evaluation without that flag. Custom model architectures and training protocols can require additional arguments. Check them before launch.
- Use `cuda:0` in native arguments for a single assigned GPU. The scheduler sets `CUDA_VISIBLE_DEVICES` to the selected physical index. The native card reports that index, worker PID, optimizer step count and peak allocator memory. Review the Events panel for gradient-bearing CUDA parameter counts. Check the actual predictions and metrics separately from process exit status. The small Studio models cannot load native checkpoints.
- **Replay** evaluates reference plans through framework_replay and is separate from prediction. Pass `["--root","/path/to/planning"]` for VLABench. Physical observations and simulator-specific resources are separate inputs. An accepted plan can still have pending safety evidence. The built-in playground performs symbolic simulation and DFA inspection only. It never commands hardware.

## Remote execution

The browser connects only to the loopback backend. Treat access to it as access to your local account and configured execution hosts. Keep credentials in the SSH agent, host configuration or environment variables. Do not enter secrets in YAML, datasets, arguments, logs or source files. Review **Sources** before transferring. The snapshot filter covers the relevant source trees, includes eligible untracked files by default and supports per-tab exclusions. It excludes common generated paths, credential filenames and files over 16 MB. It is not a general secret scanner.

Use **Hosts** to save profiles and inspect each environment. An SSH profile requires a noninteractive OpenSSH alias, an absolute interpreter path and a POSIX host. The bootstrap copies the supervisor and transport under `~/.agent-studio`. The optional container field selects an existing Docker container with the same home path mounted. Alternatively set apptainer to an absolute image path. Example profiles follow.

```json
{
  "lab": {"mode":"ssh","alias":"research-node","python":"/opt/studio/bin/python","slots":2,"reserved":[0],"maxLoad":80},
  "worker": {"mode":"worker","port":9100}
}
```

For a persistent worker, set the same high-entropy `STUDIO_TOKEN_9100` environment variable in the backend and worker processes before launch. Run `python -m domiknows.embodiedAgent.agent_studio --worker --port 9100` on the target and use `ssh -N -L 9100:127.0.0.1:9100 research-node` from the backend host. The worker accepts executable snapshots. Keep it on loopback and use a separate trusted account.

Select cpu, auto for GPU placement, or a physical device index visible to the selected host. Reserve devices shared with other workloads. Memory and utilization are sampled through nvidia-smi. The scheduler coordinates its own jobs and cannot reserve a device against unrelated external processes. Preemption is opt-in and limited to lower-priority Studio training with a recorded checkpoint. Worker provisioning, host access, dataset licenses and a functioning GPU driver remain deployment requirements.

## Verification

```powershell
.venv/Scripts/python -m pytest domiknows/embodiedAgent/agent_studio/test_studio.py test_regr/JointEmbodiedAgentInterface/test/test_agent_framework.py -q
npm --prefix domiknows/embodiedAgent/agent_studio/ui test
npm --prefix domiknows/embodiedAgent/agent_studio/ui run build
```

The Python tests also need pytest and httpx. The frontend tests use Node 24. Test the host probe, a small CPU run and a checkpoint round trip before scheduling a large experiment. Full reference counts measure DFA acceptance, independently of model quality or physical task success.

See [native decoding validation](NATIVE_PROGRESS_VALIDATION.md) for GPU results, training margin configuration and decision traces.
