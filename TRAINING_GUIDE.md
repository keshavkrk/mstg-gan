# Training and experimental protocol

Read [GPU_HANDOVER.md](GPU_HANDOVER.md) first. Run commands in the project root with the 3.11 virtual environment active. Use one output root per experiment family. Default production output is `outputs/a4000`. The PowerShell examples assume the approved `$prod`, `$py`, `$trainDir` and `$abl` variables from the GPU handover. Stop before any production command until the project lead grants authorization.

## Master and individual commands

~~~powershell
& $py -m mstg run @prod --authorize-training
& $py -m mstg run @prod --authorize-training --resume
~~~

Both commands resume compatible runs. Explicit --resume requires at least one saved phase in this workflow. The first epoch of production single-stage training uses only content loss. Each subsequent GAN update includes all four baseline losses. Phases are defined under `phases` in [configs/base.yaml](configs/base.yaml). The master runs the first eight rows automatically. Individual commands are for authorized recovery or extra experiments.

| Individual command | Best initialization | Default epochs | Batch | Objective |
|---|---|---:|---:|---|
| `& $py -m mstg phase @prod --authorize-training --name single` | Fresh | 30 | 2 | Adjacent clean views |
| `& $py -m mstg phase @prod --authorize-training --name two` | single | 5 | 1 | Up to two adjacent corrections |
| `& $py -m mstg phase @prod --authorize-training --name baseline` | two | 50 | 1 | Full recursion, clean |
| `& $py -m mstg phase @prod --authorize-training --name estimator` | Fresh | 20 | 32 | All angles, supervised severity MSE |
| `& $py -m mstg phase @prod --authorize-training --name robust` | baseline | 30 | 1 | Degraded mixture, no conditioning |
| `& $py -m mstg phase @prod --authorize-training --name warm` | robust + estimator | 5 | 1 | Only new MLPs train on the G side |
| `& $py -m mstg phase @prod --authorize-training --name proposed` | warm | 30 | 1 | Generator and conditioning, estimator frozen |
| `& $py -m mstg phase @prod --authorize-training --name landmark` | proposed | 10 | 1 | Add reliable frontal landmarks |
| `& $py -m mstg phase @prod --authorize-training --name joint` | landmark | 5 | 1 | Optional estimator supervision at 0.1× learning rate |
| `& $py -m mstg phase @prod --authorize-training --name landmark_only` | robust | 10 | 1 | Optional standalone landmark experiment |

Append `--resume` to require an existing latest checkpoint for a phase. Append `--repeat` to archive that phase directory under a timestamp and restart it. Downstream phases reject changed parent hashes. Repeat affected descendants explicitly in order, or use a new output root. For a compatible custom parent, use `--init-from path/to/best.pt` with the same manifest and architecture. Use the same override to resume that phase. Fresh phases inherit model states and start fresh optimizers. Phase transfer permits only the complete set of added conditioning keys. Resume restores strict model states, Adam, schedulers, AMP scaler, best metrics, epoch, optimizer step, consumed batches and random states. Keep the same code and software environment. Source hashes are recorded for audit.

## Profiles

| YAML under configs | Use |
|---|---|
| base, a4000 | Full 256² FP32. Two microbatches per update and non-reentrant recomputation |
| smoke, cpu | Short fixture checks with explicit analytical features. CPU enables recomputation |
| integration | Short CPU fixture with actual SphereFace, VGG, FAN, ArcFace and LPIPS |
| amp | Optional CUDA mixed precision. Benchmark separately in a fresh directory after FP32 |
| qualification, qco_qualification | Eight subject full-width FP32 hardware checks only |
| available472 | Provisional 378/47/47 profile extending a4000. Selectable with `--profile available472` across commands |
| evaluation, inference | Full metric settings and CPU inference respectively |
| ablation, ablation_cpu | Optional matched training on the GPU and offline integration exercise |

Each YAML can inherit a parent with `extends`. Mapping keys merge recursively. Lists replace the parent list. Store approved split changes in a separate YAML. For example, to preserve an official test list, extend a4000 and set `official: data/official_test_ids.txt` to a whitespace-separated list of exactly 127 subject folder names. Default training uses an independent seed-42 split. The retained counts must sum to the complete retained population. Never pick the split after seeing scores.

## Dataset approval

The [TFD authors' README](https://github.com/huang1204510135/DFD/blob/master/README.md) lists 927 + 472 subjects and 5,562 + 2,832 images. The local paired inventory contains exactly 472 complete groups. Its count matches the second entry. We have no provenance record linking the folders to that entry, no verified official ID list and no evidence that the collections are identity-disjoint. Never merge them or noisepic. The paper reports 800 train and 127 test for the original collection. These are independent project protocols.

| Profile | Subjects train / val / test | Images train / val / test | Use |
|---|---|---|---|
| original927 | 720 / 80 / 127 | 4,320 / 480 / 762 | Existing original-collection target, unavailable locally |
| available472 | 378 / 47 / 47 | 2,268 / 282 / 282 | Provisional, needs provenance and guide decisions |
| fixture8 | 6 / 1 / 1 | 36 / 6 / 6 | Integration and hardware only |

Subject IDs sort as strings before seed-42 shuffling. Splits persist in `manifest.csv`. If authoritative IDs arrive, obtain approval before changing the protocol. All views 0?75? in 15? steps are mandatory. Raw SHA-256, decoded RGB, processed file hash and decoded crop checks catch exact copies across subjects. They cannot exclude the same person under two IDs in different photographs. Review the raw sources before trusting a manifest. Portable use verifies a separately supplied digest, seed, splits, review actions, canonical relative paths, PNG size, crop digest and RGB duplication. Without the raw tree it relies on the original approval for source decoding and subject identity. Protect the private manifest.

Excluding one view excludes its whole group. Inspect `data/excluded.csv` and `data/remaining.json`. Stop if counts change. The lead must approve revised counts, the exact exclusions and a new manifest. Use a separately named inherited YAML with `source_subjects` equal to the initial population and `counts` equal to the authorized retained split. Omit the named profile override for custom production data. A custom pilot profile needs a separate protocol decision and registration. Never fill missing slots. The approval digest binds the reviewed content, not the operator's research authorization.

## Pilot interpretation and recovery

`mstg pilot` never calls the phase scheduler. Select one phase, one mode, Eq. 5, one dataset and either scratch, matching pilot parent or resume. Default 100 attempts, batch one, accumulation two, full width and 256? on the workstation. The bounded single phase deliberately uses batch one. Production single uses batch two. At the stock pilot batch size a complete single-stage epoch takes 945 windows for 378 subjects or 1,800 for 720. The default 100 windows cannot finish that first content-only epoch. Do not describe the pilots as completing the curriculum. Compare validation after genuine phase boundaries only with further approved budgets and matched sampling.

On scratch starts, seed the selected model and copy all non-FSTMM weights from the seeded legacy initialization to QCO. Reseed D independently. Architecture-specific tensors use native initializers. `--pilot-seed` drives initialization and training order without changing the approved split. Keep identical data, order, clean curriculum policy, parents, coefficients and budgets across modes. The five-stage validation panel remains fixed even for shorter training caps. It records the actual phase prefix separately. [Stage 2 diagnostics](docs/pose_diagnostics.md) define the interpretation. No diagnostic runs in ordinary training.

`attempt.json` reserves each window before work. A fatal error stops the command. Resume consumes a lost reservation as interrupted and rolls back to the last durable state. Review `failure.json` and any uncommitted final log row against `latest.pt`. A partial D-only update is not a successful window. The summary tracks G and D executions separately. Timed windows include loading, optimization and gradient observations. Diagnostic panels and checkpoint writes are outside that timer. Peak CUDA counters include diagnostics. No gradient clipping is configured. Atomic `latest.pt` is the continuation point. Keep a single writer per run. An explicit pilot transfer uses the completed predecessor's last state, fresh Adam and the recorded parent digest. Production uses validation bests and rejects pilot states. Strict resume checks config, architecture, profile, weights, manifest, seed and parents, and restores RNG, optimizer, scaler, scheduler and cursor. Legacy production snapshots use their saved configuration where metadata is absent.

## Workload and runtime

Run `python -m scripts.workload --profile available472` and `python -m scripts.workload --profile original927`. Each cell with two values uses **472 / 927** in that order. These are scheduled windows assuming no interruptions. An AMP skip consumes a window. Estimator batch size is 32 and all other phases use one except single (two). Accumulation is two everywhere.

| Phase | Epochs | Train batches per epoch | Windows per epoch | Windows total | Validation batches per epoch | Latest writes |
|---|---:|---:|---:|---:|---:|---:|
| single | 30 | 945 / 1,800 | 473 / 900 | 14,190 / 27,000 | 236 / 400 | 86 / 138 |
| two | 5 | 1,890 / 3,600 | 945 / 1,800 | 4,725 / 9,000 | 470 / 800 | 23 / 41 |
| baseline | 50 | 1,890 / 3,600 | 945 / 1,800 | 47,250 / 90,000 | 470 / 800 | 239 / 410 |
| estimator | 20 | 71 / 135 | 36 / 68 | 720 / 1,360 | 9 / 15 | 22 / 25 |
| robust | 30 | 1,890 / 3,600 | 945 / 1,800 | 28,350 / 54,000 | 470 / 800 | 143 / 246 |
| warm | 5 | 1,890 / 3,600 | 945 / 1,800 | 4,725 / 9,000 | 470 / 800 | 23 / 41 |
| proposed | 30 | 1,890 / 3,600 | 945 / 1,800 | 28,350 / 54,000 | 470 / 800 | 143 / 246 |
| landmark | 10 | 1,890 / 3,600 | 945 / 1,800 | 9,450 / 18,000 | 470 / 800 | 47 / 82 |
| **Core** | **180** | | | **137,760 / 262,360** | | |
| control_base, conditioned_base (each) | 20 | 1,890 / 3,600 | 945 / 1,800 | 18,900 / 36,000 | 470 / 800 | 95 / 164 |
| control, conditioned, control_lm, conditioned_lm (each) | 10 | 1,890 / 3,600 | 945 / 1,800 | 9,450 / 18,000 | 470 / 800 | 47 / 82 |
| **Optional** | **80** | | | **75,600 / 144,000** | | |

Each generator epoch has 5n examples (1,890 or 3,600). Inputs 15?75? occur once each per subject. Length counts are [5n], [n,4n] and [n,n,n,n,n] for caps 1, 2 and 5. The estimator includes 0? for 6n examples (2,268 or 4,320) and no recursion. Sum the ceiling of each length bucket divided by batch size, then take the ceiling divided by accumulation. Retain partial batches and flush the last window each epoch. Validation repeats once per epoch, clean and mixed for generator phases, mixed only for the estimator. Latest writes count every 250 phase windows plus each epoch boundary, including coincident writes. Add one to E validation-best writes per phase. Sample strips start at window 1 and repeat every 250 windows.

For runtime use `python -m scripts.workload --profile available472 --rates rates.json --out outputs/runtime.json`. Supply a JSON object with `core` keyed by each of the eight phase names. Each phase needs measured `windows_s` (windows per second), `validation_s_epoch` (seconds for all validation passes) and `checkpoint_s` (seconds per write). Single also needs `content_windows_s` for epoch one. Supply `optional` with all six branch measurements if available. Add separate seconds for `qualification_s` (setup, probes, benchmarks and pilots), `evaluation_s` and `ablation_evaluation_s`. Unmeasured overhead stays unspecified. Measure at least 100 representative windows per distinct training setting on the intended GPU before forecasting. Do not extrapolate the landmark benchmark across phases or substitute batch-one pilot throughput for production single. The calculator divides window counts by their own rates and adds validation and a checkpoint range. Add the selected overhead and optional components separately. No GPU runtime estimate is available yet.

**Contingency only, inactive.** If the measured total exceeds the granted hours, the guide may consider 10/2/15/10/10/2/10/5 core epochs in the same order (64 total) plus matched 8/8/4/4/4/4 ablation epochs. Keep common parents, preprocessing, losses and validation selection fixed. Recalculate and preregister any reduction before launching a new experiment. Report reduced results separately.

## Optimization and monitoring

- Five adjacent pairs per subject. A 45° input has targets 30, 15, 0. The two-stage curriculum takes only its first two targets. The multi-stage generator always consumes its prior output.
- Adam uses learning rate 0.0001 and betas 0.9/0.999. Exponential scheduler factor 1 preserves the rate. FP32 is the default. The optional autocast path uses FP32 for DCN, statistics and feature losses. Nonfinite losses and FP32 gradient failures stop the run. AMP logs skipped updates per optimizer and adjusts the scale after the window. Any measured skip fails the qualification benchmark.
- Windows contain length-homogeneous microbatches. D sees real paired views and detached generator outputs. After stepping D, the engine freezes it and recomputes generated paths and logits. Weighting by actual sample count handles a partial final window. Validation uses fixed seeds. Best G minimizes the mean of clean and training-mixture validation final matched-view MSE. Best estimator minimizes validation MSE. Report component MAE and RMSE alongside a constant predictor derived from the configured mixture.
- Inspect loss components, weighted contributions, denominator distances, gradients, coverage and samples. The printed ETA uses measured training throughput and excludes future validation and evaluation. Plan workstation time only after 100 representative measured optimizer windows. Verify repeated validation and generated samples before accepting model quality.
- Checkpoint writes use temporary files and replacement on the same filesystem. A sudden stop replays work after the last durable update. Avoid changing CUDA, worker settings or config during recovery. CUDA kernels may still vary.
- Data and test transforms are deterministic per sample. Stage targets remain untouched. Synthetic order is Gaussian blur, area reduction and bilinear resize, additive Gaussian noise, JPEG. Parameters are sigma 3b, factor 1+7r, pixel std 25n and integer quality 95−75c. Zero components skip operations. Mixture probabilities are 25% clean, 40% single and 35% two to four active components.

## Evaluation, ablations and inference

~~~powershell
& $py -m mstg evaluate @prod
& $py -m mstg evaluate @prod --checkpoint "$trainDir/checkpoints/landmark/best.pt"
& $py -m mstg run @abl --authorize-training
& $py -m mstg evaluate @abl
& $py -m mstg infer --checkpoint "$trainDir/checkpoints/landmark/best.pt" --image data/example.png --angle 75 --box 120 60 280
& $py -m mstg demo --out $trainDir --baseline "$trainDir/checkpoints/baseline/best.pt"
~~~

The optional ablation uses the same approved core output folder. M1 is the clean baseline. From robust, control_base and conditioned_base each train 20 epochs without MLP warmup. M2 and M4 branch from the same best control_base. M3 and M5 branch from the same best conditioned_base. All four branches run 10 epochs with fresh optimizer states, with only M4 and M5 receiving landmark supervision. This preserves the 80 additional epoch budget. Earlier optional branch checkpoints are incompatible. Use a clean copy of the approved core run without prior optional branches. M1 versus M2 and the standard core trajectory are descriptive because their training budgets differ. Controlled comparisons live under `ablation/metrics`. Single-checkpoint evaluations live under `individual/PHASE/metrics`.

Test scoring runs only after validation-based selection. Each angle receives one clean case and each single type plus an all-component case at severities .25, .5, 1. Integration restricts severity to .5. Per-image outputs include seeds, labels, estimator outputs where active, coverage and latency. Tables group by model, angle, degradation and severity. Paired differences are computed within case, averaged within subject, then bootstrapped across subjects separately for clean and degraded conditions. Confidence bounds are omitted with a single subject. No tuning on these results.

Use `--prepared` for an already reviewed square or `--box LEFT TOP SIDE` in source pixels. Without either, a unique cascade detection is required. Supported angles are 0, 15, 30, 45, 60 and 75. Zero returns the prepared input unchanged. Inspect `inference/final.png`, individual stage files and result.json. Use a fresh output for another image to preserve earlier results.
