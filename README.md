# Degradation-Aware MSTG-GAN

Research code for supervised downward-pitch face frontalization on authorized paired TFD images. A shared generator predicts a sequence of 15° corrections. The proposed model estimates four added degradations once and modulates three decoder levels. It produces no separate restored image.

**GO for GPU qualification. NO-GO for full training.** The Windows CPU workflow ran on eight subjects with real pretrained losses. The full paired dataset, GPU memory use and model quality remain unverified. See the [pre-training audit](docs/pretraining_audit.md) for corrections, research limitations and release gates. Start with [GPU_HANDOVER.md](GPU_HANDOVER.md) on the workstation.

## Local CPU quick start

Install Python 3.11 x64. From PowerShell in the project root run

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 cpu
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q
& $py -m mstg inspect --root dataset/temp_face --out outputs/inventory
& $py -m mstg prepare --config configs/smoke.yaml --root dataset/temp_face --out outputs/quick
& $py -m mstg review --config configs/smoke.yaml --root dataset/temp_face --out outputs/quick
~~~

Check the boxes and save corrections before approving. If a graphical desktop is unavailable, follow the sheet instructions in [GPU_HANDOVER.md](GPU_HANDOVER.md).

~~~powershell
& $py -m mstg prepare --config configs/smoke.yaml --root dataset/temp_face --out outputs/quick --approve-crops
& $py -m mstg run --config configs/smoke.yaml --root dataset/temp_face --out outputs/quick
& $py -m mstg infer --checkpoint outputs/quick/checkpoints/landmark/best.pt --image outputs/quick/data/crops/1/75.png --prepared --angle 75 --out outputs/quick
~~~

The smoke profile uses 64² images, four base channels, the real DCN, analytical test features and pixel metrics. For the short real-feature experiment, install authorized weights with `& $py -m mstg weights`, then replace the profile with `configs/integration.yaml` and use an independent output directory. Both expect folders 1 through 8. All paths are relative to the current project directory. Linux setup is `bash setup.sh cpu` or `bash setup.sh cuda`, followed by `source .venv/bin/activate` and `python -m mstg --help`.

## Workstation

After authorized dataset preparation, review, setup, preflight and benchmark, the master command is

~~~powershell
.\.venv\Scripts\python.exe -m mstg run --root "D:\data\tilt_face"
~~~

Replace the example path. The same command resumes from the last saved update and skips completed training phases. Only launch full training with project approval. Use the GPU guide for the complete order, failure recovery and double-click wrappers.

## Repository map

| Location | Contents |
|---|---|
| [mstg](mstg) | Data validation, review, loaders, networks, losses, training, evaluation, inference and demo |
| [configs](configs) | Inherited YAML profiles, epoch budgets and optional ablations |
| [TRAINING_GUIDE.md](TRAINING_GUIDE.md) | Phase commands, transfers, validation and experiment protocol |
| [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) | Paper equations, engineering choices and differences |
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) | Milestones and open gates |
| [TEST_REPORT.md](TEST_REPORT.md) | Commands executed, results, failures and limits |
| [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) | Research scope, reliability and resources |

Keep weights, raw data, crops, manifests, event logs, checkpoints and visualizations private. Use only trusted local checkpoints. Predicted faces can contain invented detail. No external identification or forensic use.
