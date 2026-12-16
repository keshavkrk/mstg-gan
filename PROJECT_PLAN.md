# Degradation-Aware MSTG-GAN — implementation specification

Status: engineering handover, not a trained or validated model. Primary deliverable is a reproducible PyTorch repository, then trained checkpoints, experimental evidence and a demonstration. Read AGENTS.md before editing.

## 1. Objectives and scope

Build an integrated system that maps a degraded downward-pitch face to an approximately frontal face, retaining identity, texture and facial geometry as far as observable evidence permits. Reproduce a defensible MSTG-GAN baseline, quantify its degradation sensitivity, add degradation-aware internal conditioning and reliability-weighted landmark supervision, and compare controlled variants. Preserve clean-input performance. Deliver dataset preparation, training, evaluation, inference, visual comparisons, Gradio demo, report-ready tables and reproducible configurations. CCTV is an optional extension after paired TFD experiments, not a prerequisite. Do not claim recovery of occluded true details or forensic identity verification.

## 2. Source hierarchy and decisions

Local references (copy into `references/` if authorized):
- `Multi-Stage_Statistical_Texture-Guided_GAN_for_Tilted_Face_Frontalization (1).pdf`: Zeng et al., IEEE TIP 34, 1726–1736 (2025), DOI 10.1109/TIP.2025.3548896. Sections III–IV, Figs. 2–5, Eqs. 1–10 govern baseline. Reference [26] governs statistical texture modeling; [33] DGG; [34] deformable convolution. Consult these before claiming fidelity.
- `Zeroth_V3_final(1).pptx`: objectives slide 4, proposed system slide 7, architecture slide 8, deliverables slide 12. Slide 7/12 describe external DAFRM restoration; this conflicts with latest diagram and discussion.
- `archi_check.drawio.webp`: latest proposed diagram, authoritative for novelty intent, subject to corrections below.
- `8.zip`: development fixture, 8 subjects, 48 JPEG images. `mstg_data.zip` is earlier partial metadata tooling, not full repository; inspect before reuse.

Decisions adopted for implementation (not claims from paper): internal FiLM-style feature conditioning instead of external DAFRM; four degradation labels rather than three in diagram; sequential encoder levels; three decoder levels, each FGDB with multiplicative gate and residual shortcut; one shared generator across all stages; estimator once on original input; final-stage landmark loss only; training-only discriminator and frozen feature networks. Update presentation to remove external restoration claims and separate restored-image deliverable. No independent restoration output is required. Baseline uses no degradation conditioning or landmarks. No claim of exact reproduction until referenced operations are verified. Paper uses six generator applications in Fig. 5 for 75 degrees; default engineering schedule is five 15-degree steps, optional sixth frontal refinement explicitly separate and validated. Paper says no pose/landmark priors needed; our dataset angle labels organize paired sequences and manual inference stage count, not generator input.

## 3. Dataset contract

Paper TFD: 927 subjects, six pitch views 0,15,30,45,60,75 degrees, 5562 images; 800 train/127 test. Paper also uses FFHQ-TF (500 subjects, 3000 images), outside initial scope. Proposed split 720/80/127, seed 42, subject-disjoint. Preserve official test IDs if available; otherwise label split as independent, not exact paper comparison. The separately selectable, provisional 472-subject profile uses 378/47/47 with seed 42 and requires guide approval. Keep the collections separate pending provenance review. For the eight-subject fixture use 6/1/1 only for hardware and integration tests. Never report fixture results as research evidence.

Observed sample archive: folders `1/` through `8/`, each `image0.jpg`, `image15.jpg`, `image30.jpg`, `image45.jpg`, `image60.jpg`, `image75.jpg`; earlier inspection reported 640x480 RGB JPEGs. Earlier full-dataset screenshot shows `tilt_face/`, `noisepic/` and numeric BMP names (`0.bmp` etc.). Full layout, provenance of fixture and relationship of noisepic to tilt_face remain unconfirmed. Only tilt_face required if complete paired views exist. Do not mix noisepic until its provenance, labels and overlap are understood. Never delete it. Support numeric and image-prefixed names, case-insensitive BMP/JPEG/PNG, explicit root argument, stable relative subject IDs, reject duplicate angle files and missing/corrupt images; no guessed pairing. Inventory full dataset before training. Archive extraction must reject traversal and avoid overwriting raw data.

Preprocessing: inspect contact sheets; images may contain upper body/background/other people, masks/glasses, extreme self-occlusion and varying lighting. Detect primary face, use consistent square crop with margin across poses (subject-level fallback from reliable views only after review), resize 256x256, RGB, lossless PNG. Do not blindly align extreme poses using landmarks, rotate away pitch, stretch full frames, silently select bystanders or drop failures. Record crop coordinates, detector confidence, fallback reason, source path, output path, manual override and failures. Review extreme views; if uncertain require manual crop or quarantine whole subject for paired training. Original JPEGs are reference images, not guaranteed pristine. Normalize tensors to [-1,1]; output tanh. Use aspect-preserving crop/pad. Keep preprocessing deterministic; split by subject before fitting any statistics or augmentation. Save manifests with hashes and split seed.

Metadata CSV: subject_id, angle, source_path, image_path, split, crop coordinates/status (or separate crop manifest). Validate every retained subject has all six angles. Paths relative to configured root. Report counts/exclusions and duplicate checks. Never commit face images or identifying metadata to public Git.

Dataset returns input [3,H,W], clean_input, targets [S,3,H,W], degradation [4], angle, subject_id; optional clean previous views, target landmarks and weights. Batch groups by sequence length S, no ragged default collate. Adjacent pairs 75→60,60→45,45→30,30→15,15→0 (3600 for 720 subjects). Optional 0→0 stability pair separately flagged; skip pose contrast there. Multi-stage sequences from each nonzero angle to zero; S=angle/15. Generator receives its own prior output, not teacher-forced targets during recursive training; no detach between stages. For curriculum shorter sequences use explicitly matched target subsequences, and landmark loss only if final target is 0. Validation/test fixed seeds derived from stable sample IDs, not Python hash; training randomness worker-safe and reproducible.

## 4. Degradation pipeline

Severity d=[b,n,r,c] in [0,1]^4, normalized added synthetic degradation, not universal quality. Apply to input only, targets untouched. On uint8 BGR or consistently RGB with explicit conversions: Gaussian blur sigma=3b (skip zero), downsample factor=1+7r using area then bilinear upsample, Gaussian noise std=25n pixel levels, clip, JPEG quality=int(95-75c) (skip zero). Document operation order blur→resolution→noise→JPEG. At 256 pixels resolution factor 8 gives 32 pixels. Clean vector zero must return exact copy. Training mix 25% clean, 40% single, 35% mixed (sample nonzero severities uniformly or configurable); mixed means at least two active. Fixed evaluation severities .25,.5,1; clean, each type, mixed; store seeds and actual parameters. No degradation of GT or recursive intermediate inputs. Estimator trained on all angles including frontal as appropriate. Real degradation may differ from synthetic; motion blur/low light optional separate tests.

## 5. Architecture and tensor contract

Input B×3×256×256; base width 32 configurable (small width for smoke tests). Stem conv3→32 at 256. Sequential encoder levels each three residual blocks at incoming width then stride-2 conv3+ReLU: F1 B×64×128×128, F2 B×128×64×64, F3 B×256×32×32. Residual block x+conv3(ReLU(conv3(x))), padding 1. These widths/stem are engineering defaults, not paper-verified. Input H,W divisible by 8. FSTMM and DGG parallel, FSTMM receives all three levels, DGG receives F3. FDMM comprises encoder, DGG and decoder.

FSTMM: resize F1,F2,F3 to F3 spatial size, concatenate 448 channels; statistical modeling per reference [26] must be researched. Explicit fallback `local_stats`: project 448→64 via 1x1, local 3x3 mean and variance E[x²]-E[x]² clamped nonnegative, concatenate x/mean/variance (192), conv3→64 ReLU conv3→64. Document border handling and float32 statistics under AMP. This is approximation, not paper exact. Resize texture to each decoder resolution. Record selected implementation in config and checkpoint.

DGG: six dilated gated blocks, feature conv and gate conv each 3x3 with same padding/dilation; ReLU(feature)*sigmoid(gate). Proposed dilation [1,2,4,8,4,2], verify against [33]. Preserve 256 channels and 32². No silent residual or normalization changes.

FGDB: decoder feature fd B×C×H×W and resized FST B×64×H×W. Conv3 texture→18 offsets for 3×3 kernel, zero initialize offset weights/bias. Conv3 texture→C sigmoid gate. torchvision.ops.DeformConv2d(C,C,3,padding=1) on fd with offsets. Eq.5: fd+gate*deformed. Fig.3 may include additional texture concatenation/convolution after fusion; reconcile and document or use explicit equation-only approximation. Test zero offsets equal ordinary convolution with same weights, offset gradients, gate shapes, CUDA/AMP support. Do not silently replace DCN with standard convolution.

Decoder: three levels (256→128 at 64², 128→64 at 128², 64→32 at 256²). Each FGDB at incoming resolution, three residual blocks, transposed conv4 stride2 pad1+ReLU. Final conv3→3+tanh. No unapproved skip connections. Single-stage STG returns image. MSTG wraps one STG instance, loops S times, returns list or structured outputs. Shared weights verified; support S=0 as explicit identity passthrough (not restoration). No pose embedding initially.

Discriminator: engineering fallback PatchGAN logits, conv4 strides 2,2,2,1,1; channels 3→64→128→256→512→1, LeakyReLU .2, instance norm after middle convs. BCEWithLogits, no final sigmoid. Paper adversarial Eq.9 appears ambiguous; standard real=1 fake=0 BCE is documented choice. Same discriminator across stages; optional pose-conditioned discriminator only as separate experiment. Validate minimum input size (64 for default PatchGAN).

Proposed estimator: CNN conv3 stride2 padding1 3→32→64→128, ReLU, global avg pool, flatten, FC128→64 ReLU→4 sigmoid. Supervised MSE against d, report per-component MAE/RMSE. Predict once on original input; reuse vector for all stages. Frozen by default during generator fine-tuning; optional joint training with supervised degradation loss and smaller LR. No oracle severity at inference. Oracle vector only diagnostic.

Conditioning: each decoder level own MLP 4→64 ReLU→2C, last layer zeros; split gamma,beta, broadcast B×C×1×1. fd_cond=(1+gamma)*fd+beta, before FGDB; conditioned fd used for DCN and residual path, texture offset/gate unchanged. MLP output widths 512,256,128. Shared across recursive stages. Baseline checkpoint transfer must check missing/unexpected keys (only expected estimator/conditioning additions). Zero-init equivalence test baseline vs conditioned with same weights/input. Conditioning disabled variant has no active MLP. Estimator is not image restoration.

## 6. Losses

Average across valid stages, log raw and weighted terms. Baseline weights from paper Eq.10: content 1, identity .5, pose .1, adversarial .001. Content multi-scale MSE at full, half, quarter resolution via average pooling; document sum vs mean and exact Eq.6 reconciliation. Identity cosine distance 1-cos between frozen pretrained SphereFace embeddings of prediction and matching target; ArcFace used for evaluation. If SphereFace unavailable, explicit alternative config (e.g. ArcFace) and label deviation; no random embeddings as real metric. Correct model-specific normalization, input size, color order and licensing; no external identity matching/database. Freeze parameters/eval mode but preserve gradient to generated image; target features can be cached with preprocessing/version keys.

Pose contrast Eq.8: for selected frozen VGG intermediate features, weighted ratio of L2 distance prediction→target over prediction→previous input plus epsilon; average stages. VGG19 is proposed choice; layer indices/weights and norm reduction must be configured/documented (initial candidate relu1_2, relu2_2, relu3_4, relu4_4 with equal weights, verify paper/reference). Use ImageNet preprocessing, float32 stable norms; skip stability pairs; monitor denominator and gradients. Previous generated image remains differentiable unless an explicitly documented alternative is tested. Standard BCE discriminator real targets vs detached fake, generator fake→real. D update then freeze D params for G update, recompute D logits; do not detach G outputs for G loss. No adversarial loss during content-only sanity run.

Landmark novelty: frozen pretrained FAN heatmap network (or validated equivalent), cache GT frontal landmarks/confidence, soft-argmax normalized coordinates on generated frontal output, weighted L1 sum over coordinates / max(sum weights,epsilon). Reliability based on target confidence/visibility, not freely learned predicted weights; detach weights, mask invalid landmarks, report coverage; zero valid points yields differentiable zero and logged skip. Confidence calibration and soft-argmax temperature unresolved; test with synthetic heatmaps and gradient checks. Do not use NumPy detector/hard argmax in gradient path. Initial lambda_lm=.1, tune on validation only. Apply final frontal target only. Joint estimator loss lambda_deg configurable (initial 1 if joint); omit from G objective when frozen. No fake pretrained weights or silently disabled required losses in full runs.

## 7. Technology and repository layout

Python 3.11, PyTorch and matching torchvision (CPU dev, CUDA build for A4000), OpenCV, NumPy, Pillow, pandas, PyYAML, tqdm, TensorBoard, matplotlib, scikit-image, scikit-learn, LPIPS, pretrained SphereFace/ArcFace/VGG/FAN adapters, Gradio, pytest. Albumentations optional. Pin tested versions after environment verification; record torch/vision/CUDA/driver versions, seed, git revision. No assumed CUDA version. Windows PowerShell venv or Linux equivalent; `python -m venv .venv`, activate, install matched torch/vision from official distribution then `pip install -r requirements.txt`. Separate optional research/demo dependencies; offline smoke tests without weight downloads. Verify torch.cuda.is_available and actual DCN forward/backward. Use `python -m` entrypoints and pathlib.

```text
MSTG-GAN/
  AGENTS.md PROJECT_PLAN.md README.md requirements.txt pyproject.toml .gitignore
  references/                 # local source documents, not redistributed
  data/raw/tilt_face/          # external configurable path
  data/processed/ metadata/ test_degraded/
  datasets/{tfd_dataset,degradation,transforms,sampler}.py
  models/{residual_block,encoder,fstmm,dgg,fgdb,decoder,generator,discriminator,degradation_estimator,conditioning,mstg_gan}.py
  losses/{content_loss,identity_loss,pose_contrastive_loss,adversarial_loss,landmark_loss,total_loss}.py
  scripts/{inspect_dataset,prepare_dataset,generate_splits,generate_test_degradations,test_modules,benchmark}.py
  training/{train_single_stage,train_baseline,train_estimator,train_proposed,engine}.py
  evaluation/{metrics,evaluate,compare_models}.py
  configs/{baseline,proposed,smoke,ablation}.yaml
  utils/{checkpoint,logger,visualization,seed}.py
  tests/ app/demo.py inference.py
  checkpoints/{baseline,estimator,proposed}/
  outputs/{samples,metrics,graphs}/
```

Use package init files; avoid import collision with external `datasets` package. Suggested CLI contract (implement and document, not existing commands): `python -m scripts.inspect_dataset --root PATH`; `python -m scripts.prepare_dataset --root PATH --out data/processed`; `python -m scripts.generate_splits --seed 42`; `pytest -q`; `python -m training.train_single_stage --config configs/smoke.yaml`; `python -m scripts.benchmark --config configs/baseline.yaml --steps 100`; analogous baseline/estimator/proposed commands with `--resume` and `--init-from`; `python -m evaluation.evaluate --config ... --checkpoint ...`; `python inference.py --image ... --angle 75 --checkpoint ...`; `python -m app.demo`. Provide exact working examples after implementation.

## 8. Training strategy and hardware

RTX A4000 desktop Ampere 16GB VRAM, laptop CPU development. Paper Tesla V100 16GB, batch10, Adam lr1e-4 betas .9,.999. Do not assume same speed or batch capacity. Start single-stage batch 2–4, full recursion 1–2, estimator 32–64; effective batch via accumulation (e.g. 2×4), correctly scale loss and step both optimizers at boundaries. FP32 smoke first; AMP with appropriate scaler, DCN/feature loss float32 fallback if needed; gradient checkpointing optional with correct recomputation; no stage detach as memory shortcut. 64² smoke, optional 128² curriculum then 256² final (report resolution changes). DataLoader workers 0 on Windows debug then 2–4, pin memory on CUDA. Benchmark 100 representative steps after warmup, synchronize CUDA, record peak allocated/reserved VRAM, throughput, stage distribution and actual epoch duration. Time = batches×seconds per batch×epochs plus validation. Prior 80–160 GPU-hour estimate is unmeasured and excludes potentially substantial ablation/retraining; at 6h/day ~14–27 days for that budget. Coding estimates 1–3 days with Codex are aspirational, not promises.

Training order: (1) tiny subset content-only overfit; (2) adjacent single-stage baseline 30–50 epochs starting budget; introduce full losses after stability; (3) two-stage then full recursive baseline 50–100 epochs; (4) evaluate clean and fixed degraded baseline; (5) estimator 20–40 epochs; (6) robust baseline on degraded mixture; (7) initialize proposed from common baseline, estimator frozen, zero-init conditioning; optional 5–10 epoch conditioning-only warmup then unfreeze generator, 30–60 epochs fine-tune; (8) landmark 10–20 epochs; (9) optional joint estimator fine-tune. Epoch budgets are not convergence guarantees. Match ablation initialization, training data, optimization budget and validation protocol; warmup differences disclose. For M4/M5 use matched landmark training budget. Use early stopping/best validation criterion predeclared (e.g. LPIPS with clean/identity guardrails), never test selection. Monitor per-stage outputs, loss magnitudes, NaN/Inf, D/G balance, LR, gradient norms and GPU memory. Save latest/best and periodic checkpoints atomically with G/D/estimator, optimizers, scaler, scheduler if used, epoch/step, RNG, config, manifest hash, metrics and code version. Resume test verifies continuity. Cache only deterministic GT features/landmarks. No full training automatically from agent.

## 9. Evaluation and ablations

M1 clean baseline; M2 same architecture degraded training; M3 M2 + conditioning; M4 M2 + landmark; M5 M2 + both. M2 vs M3 isolates main novelty, M2 vs M4 secondary, M3 vs M5 combined. Same held-out subjects, same crops, fixed degradations and seeds, matched budget. Evaluate each input angle 15–75, clean and each degradation severity/mixed. Optional 0° stability separately. Report per-image CSV and aggregate mean/std/count, subject-level paired bootstrap confidence intervals if feasible, failures and detector coverage. No cherry-picking. Metrics PSNR/SSIM on same RGB dimensions and range (uint8 data_range=255), LPIPS model-specific [-1,1], MI histogram bins/range and estimator documented, ArcFace angular distance degrees acos(clamped cosine), LMD normalized coordinate distance with normalization convention documented, optional pitch error using validated estimator, latency (warmup/sync, batch1, stages, device), parameter counts and peak VRAM. Identity evaluation only against paired GT with authorized dataset. No fabricated values. Report clean performance tradeoffs and null/negative results. Paper numbers not directly comparable if split/preprocessing/architecture differs.

## 10. Inference and application

Load trusted checkpoint and exact config, eval/inference_mode, same crop/resize/normalize. Manual angle selector 15–75 first, S=round(angle/15) clipped 0–5 only for supported downward pitch; 0 returns input unchanged, not restoration. Automatic pitch estimation optional after validation; reject unsupported yaw/upward pitch rather than assume abs(angle) works. Return final RGB image, intermediate stage images, predicted degradation vector. No D/VGG/identity/FAN needed at inference. Gradio upload, crop preview, angle selection, baseline vs proposed, degradation scores labeled estimates, stage gallery, save output; no GT metrics without reference. Local CPU inference possible but benchmark latency. CCTV optional: consented frames, crop, test domain shift, paired data needed for supervised fine-tune; no surveillance identification or claim of verified hidden details.

## 11. Milestones and acceptance gates

| Gate | Deliverable | Acceptance criteria |
|---|---|---|
| M0 environment | repo/config/deps | clean install, imports, CPU tests, CUDA/DCN probe on target when available; versions recorded |
| M1 data | inventory/crops/manifests | fixture 8×6 validated; full root verified before full training; no leakage/duplicate angles; reviewed extreme crops, exclusions logged; deterministic splits |
| M2 degradation/loader | reproducible batches | zero severity exact copy, ranges/labels correct, fixed eval reproducible, targets untouched, all sequence lengths collate correctly |
| M3 baseline modules | STG/MSTG/D | shape tests at 64 and 256, finite forward/backward, DCN equivalence/gradients, shared weights, 1–5 stages, parameter count, documented paper deviations |
| M4 losses/engine | training-ready baseline | each enabled loss finite and gradients to G, frozen networks unchanged, D/G update isolation, tiny CPU optimizer steps, checkpoint roundtrip/resume, no fake weights |
| M5 baseline training | checkpoint/results | target GPU smoke + benchmark, tiny overfit reduces reconstruction loss, visible adjacent correction, held-out metrics and recursive outputs; no promised quality threshold |
| M6 estimator/conditioning | proposed code/checkpoint | estimator per-type MAE/RMSE vs simple mean predictor, zero-init equivalence, nonzero MLP gradients, frozen estimator verified, checkpoint transfer checked |
| M7 landmark/proposed | full variant | differentiable soft-argmax, invalid/zero weights handled, frozen FAN, final-only loss, matched training and saved checkpoints |
| M8 evaluation | M1–M5 tables | identical test manifest and fixed degradations, per-angle/severity metrics, coverage, uncertainty and negative results; no test tuning |
| M9 demo/report | runnable application | checkpoint loads, stage count correct, consistent preprocessing, baseline/proposed display, unsupported input warning, reproducible commands, documented limitations |

Training-ready handoff means M0–M4 and proposed-module unit/integration tests pass (M6/M7 code tests), not that models have converged. Full GPU training requires user authorization and actual hardware. Suggested team allocation: data; baseline architecture; novelty/losses; training/evaluation/demo. Original 30-day planning target or accelerated 12–25 days depends on GPU access and failures; do not promise deadlines.

## 12. Open decisions and blockers

- Full dataset root/layout, whether fixture is tilt_face or noisepic, official split IDs, license/consent, noisepic meaning, actual retained subject count.
- Reliable extreme-pitch crop detector and manual fallback; review masks/background people and whether to exclude whole subjects by documented criteria.
- Exact FSTMM reference [26], DGG [33] dilation/activation, FGDB Fig.3 vs Eq.5, paper widths, discriminator Eq.9, VGG layers/weights and content reduction. Use named approximations until verified; never call them exact reproduction.
- Pretrained SphereFace, ArcFace, FAN weights and differentiable APIs, licensing, normalization, confidence calibration and missing-landmark policy. Full training blocked if required weights absent; smoke-only mode permitted and labeled.
- Five vs six passes, frontal stability/refinement, automatic pitch and unsupported poses; validate rather than silently change.
- Loss weights, severity distribution, crop size, training budget, actual A4000 throughput and convergence; validation determines choices. No measured benchmark or trained model currently.
- Whether project guide approves internal conditioning replacing external DAFRM; update PPT/report once approved. CCTV/FFHQ-TF optional, not required for initial TFD milestone.
