# RTX A4000 operator guide

The supplied code is CPU-tested. The first CUDA run is a hardware acceptance test. Do not start the full workflow until the project lead authorizes the dataset, crop review, benchmark and training. You do not need to edit Python.

## 1. Set up the workstation

1. Compare `(Get-FileHash .\MSTG-GAN-source.zip -Algorithm SHA256).Hash` with the value in the accompanying .sha256 file. Extract the code archive to a short writable local path. Keep data elsewhere. Avoid public or synced output folders. The archive excludes images, weights, checkpoints and Python environments. Confirm permissions and split policy with the project lead.
2. Install 64-bit Python 3.11 including the Python launcher and Tcl/Tk. Have the workstation administrator install the NVIDIA driver if needed. In PowerShell, run `nvidia-smi`. Confirm the GPU name and about 16 GB VRAM. Close other GPU jobs.
3. Plan for the raw data plus at least 25 GB free working space as a starting allowance. The environment, downloaded weights, crops, optimizer states and outputs use separate space. Additional experiments and long logs require more. No runtime or VRAM fit has been established.
4. Open PowerShell in the project folder. Double-click `setup.cmd` or run the setup command below. It creates a local environment, installs the [matched PyTorch 2.7.1 and torchvision 0.22.1 CUDA 12.6 wheels](https://pytorch.org/get-started/previous-versions/), checks dependencies and DCN backward, then runs offline tests. The NVIDIA driver must support this build. Setup does not install a driver.

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 cuda
$py = ".\.venv\Scripts\python.exe"
& $py -m mstg env
~~~

Recreate the PowerShell variables used in each new session. Expect a CUDA device and `DCN forward and backward OK`. Stop on errors. For Linux run `bash setup.sh cuda` and use `.venv/bin/python` instead of `& $py`. For the full dataset you can also double-click `operator.cmd` and type one action at a time. It prompts for a raw directory when needed. Keep the same output folder throughout.

## 2. Install authorized feature weights

After confirming usage rights, run the following once with internet access. The first command downloads approximately 1.4 GB from upstream sources. No faces are uploaded.

~~~powershell
& $py -m mstg weights
& $py -m mstg check
~~~

An authorized offline operator can instead place the five files listed in [docs/resources.md](docs/resources.md) directly under `weights` before the check. Expect three input-gradient confirmations, evaluation network checks and DCN success. A torchvision deprecation warning inside LPIPS is expected. A failed digest is a hard stop.

## Optional hardware check before the full collection arrives

Only use folders 1 through 8 if their use on this workstation is authorized. Use PowerShell for this smaller check. It keeps the full 256² architecture, real losses and FP32 settings. It cannot run a training phase. You may stop after step 2 if no data are approved.

~~~powershell
$sample = Read-Host "Folder containing the eight approved subject folders"
$cfg = "configs/qualification.yaml"
& $py -m mstg prepare --config $cfg --root $sample
& $py -m mstg review --config $cfg --root $sample
~~~

Follow the review procedure below for all eight groups. Only then run

~~~powershell
& $py -m mstg prepare --config $cfg --root $sample --approve-crops
& $py -m mstg benchmark --config $cfg --root $sample --steps 3
~~~

Keep `outputs/qualification/benchmark.json`. This smoke check cannot establish production throughput. Stop here until the lead supplies the authorized full root and split. The laptop inventory of 472 subjects is 455 short of the default requirement. Do not merge noisepic or replicate subjects.

### Mandatory recursive-gradient check for qco_v1

Use the current checkout and FP32. For the QCO pilot, set `$cfg = "configs/qco_qualification.yaml"` before the eight-group preparation, review, approval and three-window benchmark above. Its benchmark file is `outputs/qco_qualification/benchmark.json`. Keep that file. The following checks use the same approved fixture, both full-width models and frozen feature weights. They perform no optimizer updates. Stop on any error.

~~~powershell
$grad = "outputs/recursive-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $py -m scripts.recursive_gradients --device cuda --root $sample --data outputs/qco_qualification/data --out $grad
if ($LASTEXITCODE -ne 0) { throw "Gradient probe failed" }
& $py -m scripts.gradient_report $grad
if ($LASTEXITCODE -ne 0) { throw "Hold qualification and review gradient flags" }
~~~

Return the six aggregate JSON files and `summary.md` in `$grad`, plus the QCO benchmark JSON. Include the summary in the final hardware report. Send only redacted errors on failure. No faces or manifests. Check that metadata identifies the RTX A4000. Review all stages, coverage, nonfinite counts, saturation and parameter groups against the [CPU assessment](docs/recursive_qualification.md). Stop after this bounded pilot. Missing or ineffective gradients across a substantial part of the shared generator block training even if the program exits successfully. A later full-data benchmark requires its own approved QCO configuration and output directory.

## 3. Prepare and review the full dataset

~~~powershell
$root = Read-Host "Full path to the authorized tilt_face folder"
& $py -m mstg inspect --root $root
& $py -m mstg prepare --root $root
& $py -m mstg review --root $root
~~~

The expected full inventory is 927 subjects with six views each. Point directly to the parent of numeric folders. Supported views are 0, 15, 30, 45, 60 and 75. Examples include `1/image15.jpg`, `1/15.BMP` and `1/15/frame.png`. The default independent split requires 720/80/127 subjects. If counts differ or official IDs are available, get the approved YAML from the project lead before proceeding. Never rename an unrelated image to fill a missing view.

Each editor page shows one subject. Confirm that the intended face stays centered at comparable scale. Click its center in the top row and scroll over that image to change the square size. Inspect the lower row and choose **Accept six and next**. Back and Next discard unaccepted edits. Check extreme views, masks and bystanders carefully. Use **Exclude group** if a view cannot be resolved. A new window resumes at the first pending row. Close it after saving the final page.

Without Tcl/Tk, inspect every `outputs/a4000/data/review_*.png`. Correct `review.csv` using source-pixel left, top and side values in x, y, side. Mark corrections manual, or mark any unusable row exclude to quarantine all six. Keep hashes, order and paths unchanged. Run prepare with `--preview` to regenerate sheets. Review is required even for single detections. The approval command explicitly accepts every remaining pending box.

~~~powershell
& $py -m mstg prepare --root $root --approve-crops
~~~

Expect `Verified outputs\a4000\data\manifest.csv`. The tool checks raw hashes and approved PNGs on subsequent runs. After exclusions, a mismatched count stops processing until an approved split is supplied. Never modify approved data in place.

## 4. Establish GPU compatibility

~~~powershell
& $py -m mstg benchmark --root $root --steps 3
& $py -m mstg benchmark --root $root --steps 100
~~~

The wrapper calls these actions smoke and benchmark. Both use a fresh model and real alternating updates on reviewed batches, five unmeasured warmup steps and no saved training weights. The first measured window includes 75°. The longer run replaces the short summary. Check `outputs/a4000/benchmark.json` for the expected GPU, steps, the five stage counts, seconds per optimizer window, samples per second and peak allocated and reserved MiB. Require exit 0, finite losses and gradients, both skipped update counts zero, adequate free VRAM and all five stage counts positive in the 100-step run. Send the aggregate numbers to the lead before planning a schedule. Account separately for validation, saving and evaluation.

Keep FP32 unless the lead authorizes a separate AMP test. For that test use `--config configs/amp.yaml` on the full prepare, review, approval and benchmark commands with its own output folder. Check the same gates. Never use `run --steps` to limit training.

## 5. Train, monitor and resume

After authorization, run

~~~powershell
& $py -m mstg run --root $root
~~~

The master runs single, two, baseline, estimator, robust, warm, proposed and landmark. It loads best parent checkpoints and scores validation data each epoch. Optional matched ablations are separate. For a custom output path, append the same `--out "path"` to every data and training command starting at step 3.

Open a second PowerShell in the project directory for monitoring.

~~~powershell
.\.venv\Scripts\python.exe -m tensorboard.main --logdir outputs/a4000/checkpoints --host 127.0.0.1
~~~

Open the local URL it prints. Check loss values, gradients, batch progress, learning rate, elapsed time, estimated remaining training time and memory. Inspect each phase's samples folder. Strips run from input through predictions to the matched target. Early outputs may be poor. Report persistent collapse, extreme pose ratios or low landmark coverage.

For a planned interruption, wait for a checkpoint update, then press Ctrl+C. Repeat the master command after restarting. Add `--resume` to require existing progress. It checks configuration, parent hashes, manifest and weights. Each phase keeps `outputs/a4000/checkpoints/PHASE/latest.pt` and `best.pt`. The default save interval is 250 optimizer windows plus epoch end. Unsaved updates will be replayed. An interruption during evaluation can require reevaluation. Do not run two writers in the same output folder.

## 6. Evaluate and demonstrate

~~~powershell
& $py -m mstg evaluate --root $root
& $py -m mstg demo --baseline outputs/a4000/checkpoints/baseline/best.pt
~~~

The master already evaluates at completion. The first command regenerates the tables. See `outputs/a4000/metrics` for per_image.csv, aggregate.csv, paired.csv, run.json and comparison strips. Missing LMD means no reliable matched landmark, tracked in coverage and invalid counts. The demo runs on localhost with CPU by default. Upload an authorized image, preview and check the crop, specify downward pitch, then generate. The result has a download button. Close the terminal or press Ctrl+C when finished.

## Troubleshooting

- **CUDA missing or DCN failed** — verify the driver and rerun GPU setup from the project root. Never substitute a CPU wheel for the workstation run.
- **Out of memory** — stop other jobs, preserve the memory summary and retry the benchmark. Full recursion already starts at batch one with recomputation. Ask the lead to validate the optional AMP profile separately. Never detach stages or skip losses.
- **Review or hash mismatch** — restore the original files or select a fresh output directory. Never replace checkpoints with arbitrary downloads.
- **Missing parent** — run the normal master command from the same output directory. For a deliberate repeat, see [TRAINING_GUIDE.md](TRAINING_GUIDE.md).
- **Network interrupted** — rerun setup or weights. Check remaining disk space. Existing valid models are reused. Keep a mismatched file separate until its origin is resolved.
