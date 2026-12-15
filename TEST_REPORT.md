# Local verification record

Windows, 16 December 2026 local time. Intel Core 5 120U, 12 logical processors, about 32 GB RAM, Intel graphics. Python 3.11.18, PyTorch 2.7.1+cpu, torchvision 0.22.1+cpu, NumPy 2.2.6, OpenCV headless 4.12.0.88, Pillow 11.3.0, pytest 9.2.0. CUDA unavailable. The starting workspace had the two project instructions, dataset and references, no Python installation usable from the shell and no Git repository. A local Python environment and Git repository were initialized. Tests and artifacts stayed on this machine.

## Final pre-training audit

The [decision report](docs/pretraining_audit.md) describes the checks and limitations. The following audit runs supersede the original verification counts below. Hardware was unchanged. All successful commands exited 0. No full-scale training or CUDA execution took place.

| Check | Result |
|---|---|
| Fresh extraction and `powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 cpu` | Created a new Windows virtual environment from the incoming ZIP. Installed dependencies, pip check and DCN backward passed. Incoming suite 19 passed |
| `python -m pytest -q` and `ruff check mstg tests scripts` after fixes | **32 passed**, lint clean. Includes simulated AMP backoff on CPU, interrupted epoch-end writes, multi-epoch conditioned resume with recomputation and LR decay, invalid parents, cross-encoding duplicates and all-level conditioning hooks |
| Fresh weight installation | The original installer timed out on VGG19. Repeated installation in the new weights directory with the updated installer downloaded the remaining four files, reused the verified SphereFace file and matched all five digests plus LPIPS calibration. Simulated truncated, resumed, full-restart and corrupt responses were tested separately |
| `python -m scripts.probe --root dataset/temp_face` | Real FP32 256² five-stage update, D and G gradient norms 5.6649 and 12.1907. On a separate adjacent pair, raw term gradient norms at the generator output convolution were content .08414, identity .12620, pose .05673, adversarial .07519 and landmark .02961. Supervised severity MSE reached the estimator first convolution with norm .00380. No optimizer update for the individual gradient checks |
| `python -m mstg run --config configs/integration.yaml --root dataset/temp_face --out outputs/audit-real --approve-crops` | Used the previously reviewed eight-subject CSV. Eight real-feature phases and 120 rows. All reference coverages 1, generated and joint coverages 0. LMD unavailable. Training landmark skip flag 0 |
| `python -m mstg benchmark --config configs/integration.yaml --root dataset/temp_face --out outputs/audit-real --steps 3` | Reduced-width CPU windows included five stages, no skipped updates. A separate one-window CPU override of the qualification settings exercised full width, two Windows workers and five stages at 256² with warmup 0 and accumulation 1 |
| `python -m mstg run --config configs/smoke.yaml --root dataset/temp_face --out outputs/audit-smoke --approve-crops` and the same root/output with `configs/ablation_cpu.yaml` | Eight offline core phases, six matched ablation phases and 150 ablation rows. Rerunning ablation with --resume skipped all six training phases |
| Negative checks | Expected nonzero exits for CUDA env on this laptop (1), training with qualification.yaml (2) and production prepare on the 472-subject collection (1, before cropping) |
| Rebuilt transfer ZIP | 64 files. Verified SHA-256, ZIP integrity, file allowlist, source equality and local Markdown links. A separate extraction passed pip check and all 32 tests using the fresh Windows CPU environment |

## Original implementation record

Commands below ran from the repository root using the local environment. All listed successful runs exited 0. CPU tests use synthetic inputs unless explicitly listed as fixture runs. Inspect the separate limitations below before interpreting outputs.

| Command or check | Observed result |
|---|---|
| `powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 cpu` | Verified package consistency, CPU DCN forward/backward and 19 passing tests in the local environment |
| Second clean Python 3.11 venv with the official CPU wheel index and requirements.txt, then `python -m pip check` and `python -m pytest -q` | No broken requirements and 19 passed. Windows dependency snapshot in requirements-windows.lock |
| `ruff check scripts tests mstg` | Passed after import, formatting and lint fixes |
| Inventory via `mstg.data.inspect` on dataset/temp_face | 472 numeric folders, six views each, 2,832 decoded 640×480 RGB JPEGs, no duplicate byte hashes |
| `mstg.crops.prepare` and contact sheet inspection | Reviewed 48 images, corrected bad proposals, wrote 6/1/1 splits with seed 42. A hidden Tk editor test rendered a group and saved a review decision |
| `python -m mstg weights` and `python -m mstg check --config configs/integration.yaml` | Five model digests plus LPIPS calibration verified. Pretrained identity, pose and landmark gradients reached input. ArcFace and LPIPS returned finite outputs |
| `python -m mstg run --config configs/integration.yaml --root dataset/temp_face --approve-crops` using previously reviewed CSV | All eight phases, three training microbatches and two optimizer windows per phase, validation, best/latest and 120 test rows. Reduced 64² model, real pretrained features |
| Same command with `--resume` | Skipped all eight completed phases and regenerated evaluation outputs |
| `python -m mstg benchmark --config configs/integration.yaml --root dataset/temp_face --steps 3` | Three measured CPU optimizer windows after warmup, including five-stage recursion. No GPU extrapolation |
| `python -m scripts.probe --root dataset/temp_face` | One FP32, full-width, 256², batch-one, five-stage update using real features, recomputation and reviewed crops. D gradient norm 5.665 and G norm 12.191. Frozen networks unchanged |
| `python -m mstg evaluate --config configs/integration.yaml --root dataset/temp_face --checkpoint outputs/integration/checkpoints/landmark/best.pt` | 30 individual-checkpoint rows for one held-out subject, five angles and six cases |
| `python -m mstg run --config configs/smoke.yaml --root dataset/temp_face --out outputs/verified --approve-crops` with reviewed CSV | Offline analytical test profile completed all eight phases |
| `python -m mstg run --config configs/ablation_cpu.yaml --root dataset/temp_face --out outputs/verified` and repeat with `--resume` | Four additional matched branches completed then skipped. Five model variants produced 150 offline test rows |
| `python -m mstg infer --checkpoint outputs/integration/checkpoints/landmark/best.pt --image outputs/integration/data/crops/1/75.png --angle 75 --prepared --out outputs/integration` | Preview, five stages, final result and four estimated scores saved |
| Gradio `build(...).launch(prevent_thread_lock=True, server_name="127.0.0.1", share=False)` | Served locally on port 7860 and closed. Browser interaction and trained model quality remain unverified |
| `python -m mstg phase --config configs/smoke.yaml --root dataset/temp_face --out outputs/verified --name joint` | Optional supervised joint phase completed and a second call with --resume skipped it |
| TensorBoard EventAccumulator and local HTTP probe | 28 scalar series in the landmark phase and HTTP 200 from the localhost server |
| `python -m scripts.package`, SHA-256 and ZIP inspection, extracted `python -m pytest -q` in a separate directory | 60 source and documentation files, no model or data files. All 19 tests passed from the extracted project |

The offline suite covers metadata errors, official and independent splits, leakage, deterministic degradation, normalization, ordered target buckets, shapes, zero-offset DCN equivalence, gradients, shared recursion, conditioning transfer, estimator behavior, differentiable loss paths, zero-confidence masking, D/G isolation, ten-step content decrease, exact subsequent update after reload, mid-epoch interruption, phase transitions, evaluation and inference. Recovery compares all G and D tensors against an uninterrupted reference with an incomplete final accumulation window.

## Failures, fixes and interpretation

- Early detector proposals included clothing, background and missed extreme poses. Manual boxes were reviewed again before approval. No raw images were changed.
- An early VGG probe opened a partial download and failed with unexpected EOF. The complete SHA-256 verified file passed. Original downloads used the upstream URLs. A second installation test replayed the downloaded files through the installer using a local transport, validating archive selection, extraction and checksums.
- The initial unscaled pose denominator produced very large finite ratios on near-identical recurrent predictions. RMS normalization and epsilon .01 reduced the numerical issue. The full-size random-initialization probe still showed a raw pose term around 153. Monitor this on validation. A singular-input gradient regression test passes.
- LPIPS emits torchvision deprecation warnings during construction. The implementation loads the verified local AlexNet trunk before inference. In the full-size reference control, self-comparison yielded SSIM 1, LPIPS 0, ArcFace angle 0 and LMD 0, with full confidence coverage. An eight-pixel horizontal roll yielded nonzero distance.
- All 120 rows of the real-feature development evaluation had zero joint landmark coverage and unavailable LMD. The per-image file records NaN and aggregates count invalid rows. Seeds matched across variants. These few-update outputs and one-subject test split cannot establish research performance.
- No CUDA run, 100-step GPU benchmark, full TFD run, Linux setup, calibrated detector study or trained model demonstration was performed. The optional joint phase was implemented but not included in the eight-phase integration run.
