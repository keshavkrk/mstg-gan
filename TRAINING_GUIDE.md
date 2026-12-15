# Training and experimental protocol

Read [GPU_HANDOVER.md](GPU_HANDOVER.md) first. Run commands in the project root with the 3.11 virtual environment active. Use one output root per experiment family. Default production output is `outputs/a4000`. The examples assume a reviewed full paired root in PowerShell variable `$root`.

## Master and individual commands

~~~powershell
python -m mstg run --root $root
python -m mstg run --root $root --resume
~~~

Both commands resume compatible runs. Explicit --resume requires at least one saved phase in this workflow. The first epoch of production single-stage training uses only content loss. Each subsequent GAN update includes all four baseline losses. Phases are defined under `phases` in [configs/base.yaml](configs/base.yaml). Run any one of these after its parent completes.

| Individual command | Best initialization | Default epochs | Batch | Objective |
|---|---|---:|---:|---|
| `python -m mstg phase --root $root --name single` | Fresh | 30 | 2 | Adjacent clean views |
| `python -m mstg phase --root $root --name two` | single | 5 | 1 | Up to two adjacent corrections |
| `python -m mstg phase --root $root --name baseline` | two | 50 | 1 | Full recursion, clean |
| `python -m mstg phase --root $root --name estimator` | Fresh | 20 | 32 | All angles, supervised severity MSE |
| `python -m mstg phase --root $root --name robust` | baseline | 30 | 1 | Degraded mixture, no conditioning |
| `python -m mstg phase --root $root --name warm` | robust + estimator | 5 | 1 | Only new MLPs train on the G side |
| `python -m mstg phase --root $root --name proposed` | warm | 30 | 1 | Generator and conditioning, estimator frozen |
| `python -m mstg phase --root $root --name landmark` | proposed | 10 | 1 | Add reliable frontal landmarks |
| `python -m mstg phase --root $root --name joint` | landmark | 5 | 1 | Optional estimator supervision at 0.1× learning rate |
| `python -m mstg phase --root $root --name landmark_only` | robust | 10 | 1 | Optional standalone landmark experiment |

Append `--resume` to require an existing latest checkpoint for a phase. Append `--repeat` to archive that phase directory under a timestamp and restart it. Downstream phases reject changed parent hashes. Repeat affected descendants explicitly in order, or use a new output root. For a compatible custom parent, use `--init-from path/to/best.pt` with the same manifest and architecture. Use the same override to resume that phase. Fresh phases inherit model states and start fresh optimizers. Phase transfer permits only the complete set of added conditioning keys. Resume restores strict model states, Adam, schedulers, AMP scaler, best metrics, epoch, optimizer step, consumed batches and random states. Keep the same code and software environment. Source hashes are recorded for audit.

## Profiles

| YAML under configs | Use |
|---|---|
| base, a4000 | Full 256² FP32. Two microbatches per update and non-reentrant recomputation |
| smoke, cpu | Short fixture checks with explicit analytical features. CPU enables recomputation |
| integration | Short CPU fixture with actual SphereFace, VGG, FAN, ArcFace and LPIPS |
| amp | Optional CUDA mixed precision. Benchmark separately in a fresh directory after FP32 |
| qualification | Full-width FP32 CUDA smoke with eight approved subjects. Restricted to hardware checks and preprocessing |
| evaluation, inference | Full metric settings and CPU inference respectively |
| ablation, ablation_cpu | Optional matched training on the GPU and offline integration exercise |

Each YAML can inherit a parent with `extends`. Mapping keys merge recursively. Lists replace the parent list. Store approved split changes in a separate YAML. For example, to preserve an official test list, extend a4000 and set `official: data/official_test_ids.txt` to a whitespace-separated list of exactly 127 subject folder names. Default training uses an independent seed-42 split. The retained counts must sum to the complete retained population. Never pick the split after seeing scores.

## Optimization and monitoring

- Five adjacent pairs per subject. A 45° input has targets 30, 15, 0. The two-stage curriculum takes only its first two targets. The multi-stage generator always consumes its prior output.
- Adam uses learning rate 0.0001 and betas 0.9/0.999. Exponential scheduler factor 1 preserves the rate. FP32 is the default. The optional autocast path uses FP32 for DCN, statistics and feature losses. Nonfinite losses and FP32 gradient failures stop the run. AMP logs skipped updates per optimizer and adjusts the scale after the window. Any measured skip fails the qualification benchmark.
- Windows contain length-homogeneous microbatches. D sees real paired views and detached generator outputs. After stepping D, the engine freezes it and recomputes generated paths and logits. Weighting by actual sample count handles a partial final window. Validation uses fixed seeds. Best G minimizes the mean of clean and training-mixture validation final matched-view MSE. Best estimator minimizes validation MSE. Report component MAE and RMSE alongside a constant predictor derived from the configured mixture.
- Inspect loss components, weighted contributions, denominator distances, gradients, coverage and samples. The printed ETA uses measured training throughput and excludes future validation and evaluation. Plan workstation time only after 100 representative measured optimizer windows. Verify repeated validation and generated samples before accepting model quality.
- Checkpoint writes use temporary files and replacement on the same filesystem. A sudden stop replays work after the last durable update. Avoid changing CUDA, worker settings or config during recovery. CUDA kernels may still vary.
- Data and test transforms are deterministic per sample. Stage targets remain untouched. Synthetic order is Gaussian blur, area reduction and bilinear resize, additive Gaussian noise, JPEG. Parameters are sigma 3b, factor 1+7r, pixel std 25n and integer quality 95−75c. Zero components skip operations. Mixture probabilities are 25% clean, 40% single and 35% two to four active components.

## Evaluation, ablations and inference

~~~powershell
python -m mstg evaluate --root $root --config configs/evaluation.yaml
python -m mstg evaluate --root $root --checkpoint outputs/a4000/checkpoints/landmark/best.pt
python -m mstg run --config configs/ablation.yaml --root $root
python -m mstg infer --config configs/inference.yaml --image data/example.png --angle 75 --box 120 60 280
python -m mstg demo --baseline outputs/a4000/checkpoints/baseline/best.pt
~~~

The optional ablation uses the same approved core output folder. M1 is the clean baseline. From robust, control_base and conditioned_base each train 20 epochs without MLP warmup. M2 and M4 branch from the same best control_base. M3 and M5 branch from the same best conditioned_base. All four branches run 10 epochs with fresh optimizer states, with only M4 and M5 receiving landmark supervision. This preserves the 80 additional epoch budget. Earlier optional branch checkpoints are incompatible. Use a clean copy of the approved core run without prior optional branches. M1 versus M2 and the standard core trajectory are descriptive because their training budgets differ. Controlled comparisons live under `ablation/metrics`. Single-checkpoint evaluations live under `individual/PHASE/metrics`.

Test scoring runs only after validation-based selection. Each angle receives one clean case and each single type plus an all-component case at severities .25, .5, 1. Integration restricts severity to .5. Per-image outputs include seeds, labels, estimator outputs where active, coverage and latency. Tables group by model, angle, degradation and severity. Paired differences are computed within case, averaged within subject, then bootstrapped across subjects separately for clean and degraded conditions. Confidence bounds are omitted with a single subject. No tuning on these results.

Use `--prepared` for an already reviewed square or `--box LEFT TOP SIDE` in source pixels. Without either, a unique cascade detection is required. Supported angles are 0, 15, 30, 45, 60 and 75. Zero returns the prepared input unchanged. Inspect `inference/final.png`, individual stage files and result.json. Use a fresh output for another image to preserve earlier results.
