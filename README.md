# Degradation-Aware MSTG-GAN

Research code for supervised downward-pitch face frontalization on authorized paired TFD images. A shared generator predicts a sequence of 15° corrections. The proposed model estimates four added degradations once and modulates three decoder levels. It produces no separate restored image.

**Ready for transfer and FP32 qualification. Full training is on hold.** Use [the operator commands and approval gates](GPU_HANDOVER.md). The default remains `local_stats`. Test `qco_v1` as a separate candidate. Both use Eq. 5 FGDB and the same six DGG blocks. See [Stage 2 attribution](docs/pose_diagnostics.md) and the [workload and recovery guide](TRAINING_GUIDE.md). No CUDA fit, convergence or exact replication claim has been established.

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
& $py -m mstg evaluate --config configs/smoke.yaml --root dataset/temp_face --out outputs/quick
& $py -m mstg infer --checkpoint outputs/quick/checkpoints/landmark/best.pt --image outputs/quick/data/crops/1/75.png --prepared --angle 75 --out outputs/quick
~~~

The smoke profile uses 64² images, four base channels, the real DCN, analytical test features and pixel metrics. For the short real-feature experiment, install authorized weights with `& $py -m mstg weights`, then replace the profile with `configs/integration.yaml` and use an independent output directory. Both expect folders 1 through 8. All paths are relative to the current project directory. Linux setup is `bash setup.sh cpu` or `bash setup.sh cuda`, followed by `source .venv/bin/activate` and `python -m mstg --help`.

## Workstation

Use [GPU_HANDOVER.md](GPU_HANDOVER.md) from a fresh checkout. Select `original927`, provisional `available472` or qualification-only `fixture8`. A reviewed manifest SHA-256 accompanies prepared crops. The separate `pilot` command defaults to 100 attempts, writes only below `pilots/` and has no transition into production. Real production `run` needs the approved manifest digest and `--authorize-training`. It sequences eight phases. The held-out set is scored only by `evaluate`.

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
