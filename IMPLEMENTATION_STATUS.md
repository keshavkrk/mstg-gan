# Implementation status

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
