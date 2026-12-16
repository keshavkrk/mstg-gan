# Implementation status

**Release candidate.** [Test report](TEST_REPORT.md), [Stage 2 measurements](docs/pose_diagnostics.md) and [prior recursive evidence](docs/recursive_qualification.md) are linked to the [operator guide](GPU_HANDOVER.md). The CPU suite reached 78 PASS. The final `mstg/__main__.py` preflight isolates the FP32 convolution reference from TF32 and `scripts/pose_attribution.py` matches the CUDA determinism policy. The independent verification record next to the ZIP binds the final checkout and extracted suite to the archive checksum. Next external action is RTX A4000 setup and FP32 qualification. Hold study pilots for manifest and hardware approval. Hold full training for validation evidence, guide decisions, budget and explicit authorization. No GPU or exact reproduction claim.

## Integration history

**Integration 4.** Added `scripts/workload.py` and `tests/test_{workload,operator}.py`. `GPU_HANDOVER.md` and `TRAINING_GUIDE.md` now cover approved data, qualification, separate budgets, recovery and the 180+80 epoch workloads. `docs/pose_diagnostics.md` records the matched five-stage result. Pose accounts for essentially all of Stage 2 in both variants. Updated README, project plan dataset paragraph, architecture decisions, limitations and all three milestone documents. All 78 CPU tests passed, along with static parsing of 18 PowerShell blocks and 35 expanded module commands. No GPU or research schedule executed. Next package the transfer archive and rerun independently.

**Integration 3.** Added `mstg/pilot.py`, extended `mstg/attribution.py` and `scripts/pose_attribution.py`, and tested deterministic continuation, failures, skips and isolation in `tests/test_{pilot,attribution}.py` (9 passed). A one-window QCO CPU integration pilot with real weights completed G and D, two panels and 189/189 nonzero gradient tensors at width 4. No GPU run. Added DCN and environment reporting in `mstg/__main__.py` and restricted `operator.ps1`. Next cross-check the workload and GPU command sequence.

**Integration 2.** Added explicit profiles and approved portable crop verification in `configs/available472.yaml`, `mstg/{__main__,profiles,data,crops}.py` and `tests/test_profiles.py`. Hardened production checkpoint compatibility and split evaluation from training in `mstg/{inference,evaluation,training,runtime}.py`. Benchmarks retain separate measured-attempt reports. The profile, crop, pipeline and FSTMM integration suite passed 13 tests on CPU. No new data approved. Next verify bounded execution, resume and workload accounting.

**Integration 1.** Retained Eq. 5 and existing dilation settings. Added per-layer tracing in `mstg/losses.py`, common-set attribution in `mstg/attribution.py` and `scripts/pose_attribution.py`, joint landmark coverage and numerical/isolation checks in `tests/test_attribution.py`. The focused CPU suite passed 16 tests. Production attribution is in progress. Next implement approved dataset portability and pilot limits.

## Historical FSTMM milestone

The [recursive-gradient assessment](docs/recursive_qualification.md) reproduced the tiny long-range image gradients. All 189 QCO core tensors received finite nonzero gradients on the paired CPU fixture. The second loss dominated the shared parameter gradient. The [bounded GPU pilot](GPU_HANDOVER.md#mandatory-recursive-gradient-check-for-qco_v1) now requires a gradient report. Full training remains on hold. The complete CPU suite passed 61 tests.

**Opt-in qco_v1 passed CPU qualification.** The [implementation report](docs/fstmm_implementation.md) records source conflicts, numerical checks and production-size measurements. The full suite passed 56 tests. Both modes completed five conditioned 256² stages with checkpointed backward on CPU. Final-only gradients were finite but extremely small. The default remains local_stats. Pre-integration archives predate this milestone. Only use the newly checksummed release.

Use the current checkout and [QCO qualification profile](configs/qco_qualification.yaml). After CUDA setup, run `python -m scripts.probe_fstmm --device cuda --recursive` from the activated environment. RTX A4000 memory, AMP and quality remain unverified. Hold full training.

## Prior repository gates

**CPU engineering gates passed. GPU qualification and full-data research acceptance remain open.** No full training was started. Read the [final audit](docs/pretraining_audit.md) before the workstation run. The source archive is created with `python -m scripts.package`. It excludes datasets, local software installations, weights and private artifacts.

| Plan gate | State | Evidence or remaining work |
|---|---|---|
| M0 environment | CPU passed | Clean second Windows environment, package check, real DCN backward. CUDA and Linux pending |
| M1 data | Fixture passed | All 472 subjects inventoried. Reviewed 48 views from eight subjects, 6/1/1 split. Full root and provenance pending |
| M2 degradation and batches | Passed | Clean identity, RGB, fixed seeds, severity bounds, target order and length buckets tested |
| M3 baseline | CPU passed | All encoder and decoder levels, gated sampling, offset gradients, recursion and 256² production update |
| M4 losses and recovery | CPU passed | Real frozen feature paths, optimizer isolation, partial accumulation, best/latest checkpoint recovery |
| M5 baseline training | Open | Tiny content loss decreased. Workstation smoke, 100-window benchmark, full training and meaningful validation remain |
| M6 estimator and conditioning | Code passed | Estimator-only updates, component errors and theoretical-mean comparison, zero-init transfer and MLP gradients |
| M7 landmark variant | Code passed | Frozen FAN, valid and invalid targets, final-only supervision. Calibrate confidence on validation data |
| M8 evaluation | Pipeline passed | Real-feature fixture evaluation and matched offline ablation flow exercised. Research comparisons, coverage and uncertainty remain open |
| M9 inference and demo | CPU launch passed | Stage files, passthrough, manual crop and local Gradio startup. Evaluate final trained models and operator usability later |

See [test report](TEST_REPORT.md), [known limitations](KNOWN_LIMITATIONS.md) and [workstation handover](GPU_HANDOVER.md). The next workstation command after installing the prerequisites is `powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 cuda`.
