# RTX A4000 operator guide

Start with FP32. Sections 1?6 stop at the qualification and pilot gates. Run each block in the same PowerShell session and check its output. Stop at the first exception, wrong GPU, mismatch, skipped update, nonfinite value, failed gradient screen or out-of-memory error. Preserve evidence and contact the lead. Use private local storage. Never upload subjects or weights to a public service.

## 1. Check and install

The source ZIP excludes environments, private data and model files. Use a short new folder. From the folder containing the ZIP and checksum, compare the digest with the one received privately from the lead. Install 64-bit Python 3.11 with launcher and Tcl/Tk. The workstation administrator must provide the NVIDIA driver. Confirm an RTX A4000 with about 16 GB free of competing jobs. Check available disk space for environments, weights, crops, checkpoints and backups.

~~~powershell
$ErrorActionPreference = 'Stop'
$hash = (Get-FileHash .\MSTG-GAN-source.zip -Algorithm SHA256).Hash
if ($hash -ne ((Get-Content .\MSTG-GAN-source.sha256 -Raw) -split '\s+')[0]) { throw 'Archive mismatch' }
Expand-Archive .\MSTG-GAN-source.zip -DestinationPath .\release
Set-Location .\release\MSTG-GAN
New-Item -ItemType Directory -Path outputs\qualification -Force | Out-Null
$q = 'outputs/qualification'
nvidia-smi | Tee-Object "$q/nvidia-smi.txt"
if ($LASTEXITCODE -ne 0) { throw 'Check NVIDIA driver' }
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 cuda
if ($LASTEXITCODE -ne 0) { throw 'Setup failed' }
~~~

Setup installs the pinned torch 2.7.1 and torchvision 0.22.1 cu126 pair, checks dependencies, runs the DCN preflight and offline tests. It does not install a driver. Confirm driver compatibility by executing the CUDA build and DCN tests. The CUDA version shown by `nvidia-smi` alone cannot confirm this. For Linux use `bash setup.sh cuda`, then `.venv/bin/python` with the same module arguments. Windows is the target.

In a new terminal start from the extracted project directory and repeat these variable definitions. The helper stops a block on native command failure. For failures also retain the console error locally and return a redacted copy at `outputs/qualification/failure.txt`.

~~~powershell
$ErrorActionPreference = 'Stop'
$py = '.\.venv\Scripts\python.exe'
$q = 'outputs/qualification'
function Invoke-MstgStep {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Project command failed with exit $LASTEXITCODE" }
}
Invoke-MstgStep -m pip check
Invoke-MstgStep -m mstg env --require-a4000 --out $q
~~~

After authorization to use all five model files, install and verify them. Allow about 1.4 GB of downloads. For offline copies see [sources and terms](docs/resources.md). The installer verifies archive and file digests and refuses a mismatched existing file. A separate check loads the frozen networks, tests gradients to the input and runs LPIPS and ArcFace. Expect three input-gradient confirmations and successful evaluation and DCN checks.

~~~powershell
Invoke-MstgStep -m mstg weights
Invoke-MstgStep -m mstg check --require-a4000 --out $q | Tee-Object "$q/check.txt"
~~~

## 2. Restricted eight-subject qualification

Use only authorized folders 1 through 8 with all six pitch views each. This is a hardware fixture. It cannot enter production. Leave the raw directory unchanged. The following variables also support the recursive and attribution scripts.

~~~powershell
$sample = (Read-Host 'Authorized parent of folders 1 through 8').Trim('"')
$fixture = @('--profile','fixture8','--root',$sample,'--out',$q)
Invoke-MstgStep -m mstg inspect @fixture
Invoke-MstgStep -m mstg prepare @fixture
Invoke-MstgStep -m mstg review @fixture
~~~

Inspect every person and all views. Click the source to move the square, use the wheel to resize, then **Accept six and next** to save. **Next** alone does not save. Check extreme pitch, partial faces, bystanders and occlusions. Exclude an uncertain group. Close the editor after review. In a headless environment review every sheet, edit only `x,y,side,action` in `data/review.csv`, use `accept`, `manual` or `exclude`, and repeat `prepare` with `--preview`. Approval attests that all six views of every retained subject were reviewed. Stop on exclusions and consult the lead.

~~~powershell
Invoke-MstgStep -m mstg prepare @fixture --approve-crops
Invoke-MstgStep -m scripts.probe_fstmm --device cuda --recursive | Tee-Object "$q/fstmm.txt"
foreach ($mode in 'local_stats','qco_v1') {
    Invoke-MstgStep -m mstg benchmark --profile fixture8 --texture $mode --fgdb equation5 --require-a4000 --data "$q/data" --approved-manifest (Get-Content "$q/data/manifest.sha256" -Raw).Trim() --out "$q/$mode" --steps 3
}
~~~

The local fixture digest above checks the just-reviewed hardware fixture only. The full dataset requires a digest from the lead. This synthetic FSTMM comparison includes forward/backward timing and five-stage checkpointed recursion. The fixture benchmark uses real feature losses and actual G and D updates.

### Mandatory recursive-gradient check for qco_v1

Run once on the actual GPU for both variants. These commands do no training. Use fresh directories on retries and record their names. Compare with [the existing CPU evidence](docs/recursive_qualification.md). Review every group, gradient direction, element coverage, nonfinites and output attenuation. A successful exit alone does not pass this gate.

~~~powershell
$grad = "$q/recursive"
Invoke-MstgStep -m scripts.recursive_gradients --device cuda --root $sample --data "$q/data" --out $grad
Invoke-MstgStep -m scripts.gradient_report $grad
Invoke-MstgStep -m scripts.pose_attribution --device cuda --root $sample --data "$q/data" --out "$q/pose"
~~~

## 3. Prepare the authorized study collection

The lead supplies `available472` (provisional 378/47/47) or `original927` (720/80/127), the authorized root and protocol. Do not combine collections or noisepic. A missing collection need not block hardware qualification. Keep the restricted fixture results separate. Confirm the [profile and exclusion rules](TRAINING_GUIDE.md#dataset-approval).

~~~powershell
$setName = Read-Host 'Lead-approved profile name'
if ($setName -notin 'available472','original927') { throw 'Study profile required' }
$raw = (Read-Host 'Authorized paired collection root').Trim('"')
$prep = "outputs/$setName"
$source = @('--profile',$setName,'--root',$raw,'--out',$prep)
Invoke-MstgStep -m mstg inspect @source
Invoke-MstgStep -m mstg prepare @source
Invoke-MstgStep -m mstg review @source
~~~

Follow the same human review procedure. Run the next command only after review. Send `data/summary.json` and `data/inventory_summary.json` to the lead. Stop for independent manifest approval.

~~~powershell
Invoke-MstgStep -m mstg prepare @source --approve-crops
~~~

For pre-approved portable crops, skip raw preparation and point `$dataDir` to the directory containing `manifest.csv` and `crops`. Set `$setName` as above. Obtain the digest separately, never from the transferred study tree itself. Recreate these variables on resume.

~~~powershell
$dataDir = (Read-Host 'Approved data folder, for example outputs/available472/data').Trim('"')
$sha = (Read-Host 'Manifest SHA-256 supplied by the lead').Trim()
$dataset = @('--profile',$setName,'--data',$dataDir,'--approved-manifest',$sha)
Invoke-MstgStep -m mstg verify-data @dataset
Invoke-MstgStep -m scripts.workload --profile $setName --out "$q/workload.json"
~~~

## 4. Production-size benchmarks

Use both variants with the same approved study data. Inspect the three-window results before continuing. On memory failure stop other jobs and preserve the error. Never detach stages, skip losses or change widths. The benchmark trains a disposable fresh landmark-phase model. It saves no pilot or production checkpoint. It performs five unmeasured warm-up attempts and then exactly 3 or 100 **measured attempted windows**, each of two microbatches at batch one. The first measured window contains a five-stage example. It cycles through the loader and can cross an epoch boundary. Both measured and warm-up skips fail qualification. `benchmark.json` is the latest copy. Retain both numbered files. A benchmark is not a time estimate for every phase.

~~~powershell
foreach ($mode in 'local_stats','qco_v1') {
    Invoke-MstgStep -m mstg benchmark @dataset --require-a4000 --texture $mode --fgdb equation5 --steps 3 --out "$q/study/$mode"
}
~~~

~~~powershell
foreach ($mode in 'local_stats','qco_v1') {
    Invoke-MstgStep -m mstg benchmark @dataset --require-a4000 --texture $mode --fgdb equation5 --steps 100 --out "$q/study/$mode"
}
~~~

AMP is optional and separately authorized after FP32. Use a fresh root, first `Invoke-MstgStep -m mstg check --config configs/amp.yaml --require-a4000 --out outputs/amp` and `Invoke-MstgStep -m scripts.probe_fstmm --device cuda --recursive --amp`. Repeat both benchmark blocks and selected pilots with `--config configs/amp.yaml` and fresh AMP output roots. Validation diagnostics continue in FP32. Never resume an FP32 optimizer in AMP.

## 5. Bounded matched pilots

Proceed only after the lead accepts the GPU checks and authorizes the pilot budget. The following **separate** blocks each authorize a maximum of 100 attempts per variant and phase. Execute only the requested blocks. The default seed is 42. One paired block uses up to 200 attempts. All three total up to 600. Use the same approved validation panel, seed and budget for each comparison. This short single-stage run stays within content-only warm-up on both study profiles.

~~~powershell
$trial = 'outputs/trial42'
$pilotArgs = $dataset + @('--require-a4000','--fgdb','equation5','--pilot-seed','42','--validation-subjects','3','--diagnostic-every','50','--out',$trial)
foreach ($mode in 'local_stats','qco_v1') {
    Invoke-MstgStep -m mstg pilot @pilotArgs --texture $mode --pilot-phase single --scratch --windows 100
}
~~~

Inspect the summaries and validation panels first. The next block transfers the last successful single-stage pilot weights and starts fresh optimizers.

~~~powershell
foreach ($mode in 'local_stats','qco_v1') {
    Invoke-MstgStep -m mstg pilot @pilotArgs --texture $mode --pilot-phase two --init-from "$trial/pilots/$mode/single/latest.pt" --windows 100
}
~~~

~~~powershell
foreach ($mode in 'local_stats','qco_v1') {
    Invoke-MstgStep -m mstg pilot @pilotArgs --texture $mode --pilot-phase baseline --init-from "$trial/pilots/$mode/two/latest.pt" --windows 100
}
~~~

For interrupted pilots, repeat only the affected command with `--resume` replacing `--scratch` or `--init-from PATH`, the same total budget and identical arguments. A reserved attempt counts even after a crash. A stopped, skipped or interrupted run requires review. Only with a new budget approval use `--resume --extend --windows 200` for 200 **total** attempts. Use a fresh trial directory to change seed or parent lineage. Pilots never enter the production schedule. Review [the validation criteria](docs/pose_diagnostics.md#validation-decision) with the lead.

## 6. Return before production approval

Send the following through the authorized private channel. Use relative paths under the project directory. Include run date, archive digest, selected precision, variant, command, exit code and any failure with personal paths and subject identifiers redacted. A failed step blocks the next gate. Preserve the unedited originals locally.

| Folder | Files |
|---|---|
| `outputs/qualification/` | `nvidia-smi.txt`, `env.json`, `check.json`, `check.txt`, `fstmm.txt`, `workload.json`, `failure.txt` if needed |
| `outputs/qualification/data/` and `outputs/<profile>/data/` | `inventory_summary.json`, `summary.json`, `remaining.json` if available. For exclusions return counts and redacted reason totals. Keep individual reviews private. |
| `outputs/qualification/<mode>/` | `benchmark-3.json` |
| `outputs/qualification/recursive/` | **All six** of `metadata.json`, `original_local_stats.json`, `original_qco_v1.json`, `aligned_qco_v1.json`, `paired_local_stats.json`, `paired_qco_v1.json`, plus `summary.md` |
| `outputs/qualification/pose/` | `local_stats.json`, `qco_v1.json`, `progress.jsonl` |
| `outputs/qualification/study/<mode>/` | `benchmark-3.json` and `benchmark-100.json` |
| `outputs/trial42/pilots/<mode>/<phase>/` | `summary.json`, `attempt.json`, `train.jsonl`, `diagnostics-000000.json`, `diagnostics-000050.json`, `diagnostics-000100.json`, `failure.json` if present. Each panel contains stage gradients, VGG distances, alignments, MSE, target/generated/joint coverage and nullable LMD. |

Keep pilot `latest.pt` locally for recovery. Review `strips/000000_000.png` and `strips/000100_000.png` locally. They include input and target faces. Return only explicitly authorized representative strips privately, otherwise supply the local review findings. Exclude raw images, crops, full manifests, credentials and pretrained model files. **Stop here for separate written training approval.**

## 7. Authorized production only

Require a signed-off profile and hash, guide-selected variant, FP32 results, adequate pilot evidence and budget. The lead supplies the mode. Never copy a pilot checkpoint into production. The following single launch automatically sequences single, two, baseline, estimator, robust, warm, proposed and landmark. It leaves the test set untouched.

~~~powershell
$chosen = Read-Host 'FSTMM variant named in the written training approval'
if ($chosen -notin 'local_stats','qco_v1') { throw 'Approved variant required' }
$trainDir = "outputs/production/$setName/$chosen"
$prod = $dataset + @('--require-a4000','--texture',$chosen,'--fgdb','equation5','--out',$trainDir)
$abl = $prod + @('--config','configs/ablation.yaml')
Invoke-MstgStep -m mstg run @prod --authorize-training
~~~

Monitor in a second terminal from the project directory. Recreate `$py` and `$trainDir` there. The dashboard is local only. For recovery restore the variables above without launching the first command again and run the resume command in the original terminal.

~~~powershell
& $py -m tensorboard.main --logdir "$trainDir/checkpoints" --host 127.0.0.1
~~~

~~~powershell
Invoke-MstgStep -m mstg run @prod --authorize-training --resume
~~~

Optional matched ablations require their own approval after core completion. Run `Invoke-MstgStep -m mstg run @abl --authorize-training` in the same experiment root. After validation decisions are locked, score the held-out set. Run `Invoke-MstgStep -m mstg evaluate @abl` only if those branches are complete. Use the local demo on authorized images. Inspect the crop before generation.

~~~powershell
Invoke-MstgStep -m mstg evaluate @prod
Invoke-MstgStep -m mstg demo --out $trainDir --baseline "$trainDir/checkpoints/baseline/best.pt"
~~~

## 8. Return after training

Under `$trainDir/checkpoints/<phase>/` retain `resolved.yaml`, `log.jsonl`, `events/`, `samples/`, `best.pt` and `latest.pt`. Return logs, configs and trusted best/latest checkpoints on private storage with SHA-256 digests. Include `metrics/run.json`, `metrics/per_image.csv`, `metrics/aggregate.csv` and `metrics/paired.csv` under `$trainDir`. For authorized optional runs include branch checkpoints and the same tables under `$trainDir/ablation/metrics/`. Per-image rows, `metrics/comparisons/` and sample strips require private handling. Provide only approved examples. Describe missing metrics, failures, changed budgets and validation decisions. Synthetic degradations do not establish performance on real surveillance imagery.
