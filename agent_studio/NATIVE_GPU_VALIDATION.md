# Native GPU validation on gpu2

Chrome drove the Studio GUI on 2026-12-23. Runs used **Training → Native benchmark commands** and **Experiments → Prepare native evaluation → native-evaluate**. The browser displayed the selected physical GPU, process ID, CUDA allocation and optimizer steps. Every inference job started a fresh Python process on the execution host. The following results cover short training and decoding runs, without simulator rollouts or full benchmark evaluation.

## Environment and scheduling

The host could enumerate the GPUs while the existing Docker container reported an NVML initialization error. Restarting the idle container restored access to all seven NVIDIA H100 NVL cards. The driver and host were left running. The host and container reported the same GPU 1 UUID. If this recurs, compare the host and container inventories and check for running jobs before restarting any container. **Hosts → Inspect** now exposes the GPU probe error. A failed probe supplies no CUDA targets to the scheduler.

Studio used the SSH profile `gpu2-native`, Docker container `vigorous_easley` and Python virtual environment `/opt/dominows/venv`. The test reserved cards 0 and 2–6, required 52,000 MiB free, and temporarily allowed 100% utilization on shared GPU 1. Jobs requested automatic GPU placement. The scheduler ran them serially. Each worker saw only physical GPU 1 as `cuda:0`. The process IDs below are container PIDs. Studio also resumed monitoring the same remote job after a backend restart.

## Models and evidence

All three training paths used the local Qwen3-VL-8B-Instruct backbone. Standalone EAI used the native causal LM with LoRA. Standalone VLABench trained the planner adapter and graph decoder. The joint run used JointQwenVLPlanner and the SigLIP base patch16-224 controller in one alternating Stage 1 round. The post-step hooks observed gradients on CUDA parameters for every optimizer.

The standalone VLABench training corpus passed the provenance check with zero overlap against the official evaluation corpus. The training directory contains independently generated simulator resets and expert plan labels. The audit does not certify physical execution. The joint VLABench result uses a validation split of this independent corpus.

| Training run | PID | Updates | CUDA parameters with gradients per update | Checkpoint relative to job |
|---|---:|---:|---:|---|
| EAI BEHAVIOR | 657 | 4 | 22,089,598 | `standalone.pth` |
| VLABench | 2808 | 4 | 47,401,551 | `standalone/planner_stage1` |
| Joint | 9859 | 2 | 44,515,540 planner and 1,208,692 controller | `joint/joint_stage1_epoch_000.pt` |
| EAI VirtualHome | 11550 | 4 | 22,087,648 | `standalone.pth` |

Joint training losses were 2.0682 for EAI, 0.6414 for VLABench and 0.6790 for controller behavior cloning. On one validation example per domain the EAI goal succeeded and the VLABench plan was valid. Neither was an exact match.

## Fresh checkpoint inference

Standalone EAI on BEHAVIOR exhausted the 10,000-state DFA search budget for the held-out mopping task. A separate diagnostic on collecting cans, which overlapped the training split, also exhausted that budget. Both count as failures. Standalone VLABench matched one training-corpus validation example but its official add-condiment evaluation produced a valid plan with no strict match. These individual outcomes cannot estimate model accuracy.

Standalone VirtualHome example `11_1` produced a nonempty, DFA-valid plan, goal success 1/1 and exact sequence 0/1. Joint checkpoint epoch 0 loaded with both heads and the controller. On the modem task goal success was 1/1 and exact sequence 0/1. On the generated add-condiment example, validity was 1/1 and strict match 0/1. Both successful EAI decodes repeated actions. The goal metrics come from symbolic evaluation. No physical success is claimed.

## Run log index

On gpu2, open `~/.agent-studio/jobs/<run ID>/log`. The same directory contains `events`, `state` and `job.json`. In Studio, search Experiments by the first eight characters. Each row used physical GPU 1. Inference jobs took zero optimizer steps.

| Operation | Run ID | PID | Peak CUDA GiB |
|---|---|---:|---:|
| EAI BEHAVIOR training | `e9202d5041df596e8c09b2549f259717` | 657 | 18.91 |
| EAI mopping inference | `55371dfb4935569c837a8b4e55923ba8` | 5515 | 32.85 |
| EAI cans diagnostic | `709358126c855b82a1ddbf6c9b055c23` | 8887 | 32.85 |
| EAI VirtualHome training | `0e9ee8b7551350f4bcf2f17533900e39` | 11550 | 19.17 |
| EAI VirtualHome inference | `9eeaf7acc79650aabe09093a541e9b49` | 13752 | 32.85 |
| VLABench training | `cad1d4bde7f95ef497ead8e8e505b4f8` | 2808 | 11.04 |
| VLABench official inference | `121af6897a6654a9b9c8cb7a9af7fe47` | 6515 | 10.30 |
| Joint training | `0588f9f4da865f1bb7e0b898180dce07` | 9859 | 11.21 |
| Joint inference | `b52354b802d55c098cd209aaa3254c57` | 12672 | 10.66 |

Two earlier joint attempts exposed a shared dataset cache permission error (`f0b72bc1`) and an uncaught EAI search budget exception during validation (`6d1eedf6`). Workers now use a job-specific dataset cache. Joint evaluation records an exhausted search as a failure and continues with the denominator unchanged. The successful retry used 13 EAI examples instead of 10, which changed the first validation case. The failing case remains unresolved.

After the last job, Studio confirmed seven devices with no probe error. The test profile retains its GPU reservations and now uses the standard 85% load threshold. At the final probe GPU 1 was still reporting 100% utilization, so subsequent jobs may queue until load falls.
