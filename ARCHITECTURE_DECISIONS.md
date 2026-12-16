# Architecture and source decisions

## Integration decisions

The default `local_stats` reproduces the legacy path. `qco_v1` is a separately qualified candidate from [the statistical texture study](docs/fstmm_implementation.md). Fig. 3 does not specify enough to add a second fusion path. In each of three decoder levels, the same conditioned tensor feeds DCN and the skip. The texture alone supplies 18 offsets and channelwise sigmoid gates. Independent conditioning MLPs start as identities and reuse one predicted vector for blur, noise, resolution loss and JPEG. Retain Eq. 5 and the assumed DGG dilation order 1, 2, 4, 8, 4, 2. No external restoration stage.

[Stage 2](docs/pose_diagnostics.md) is pose dominated at initialization under both variants. Preserve the live negative, RMS reduction, 0.01 stabilizer, loss weights, GroupNorm, five shared recursions and intermediate objectives. Keep frozen FAN supervision on the last frontal output only. Training weights come from detached target confidence. Joint reliability gates evaluation distance only. Confirm all choices with the guide before scientific claims.

Read the [pre-training audit](docs/pretraining_audit.md) for the expected effects of the approximations, gradient evidence, and the distinction between training and evaluation landmark masks.

## Baseline

Source of record is the supplied Zeng et al. [TIP 2025 paper](https://doi.org/10.1109/TIP.2025.3548896), sections III–IV, figures 2–5 and equations 1–10. Code is a documented reproduction attempt. The following mapping distinguishes explicit paper operations from engineering settings.

| Source | Implementation | Decision or uncertainty |
|---|---|---|
| Fig. 2, Eqs. 1–2 | One STG reused for every correction. Sequential encoder, parallel texture and deep branches. Three decoder levels | 3×3 stem and base width 32 chosen in plan. Encoder dimensions at 256 are 64×128², 128×64², 256×32² |
| III.B, [26], default | FSTMM local_stats resizes all levels bilinearly to 32², concatenates 448 channels, projects to 64, joins projected features with 3×3 means and clamped variances, refines to 64 channels | Frozen fallback contract. FP32 statistics exclude padding. Existing parameter names and initialization are preserved. |
| III.B, [26], opt-in | [qco_v1](docs/fstmm_implementation.md) uses area pooling, 128-level TEM and four 8-level regional QCO grids, then projects back to 64×32² | [Zhu et al.](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhu_Learning_Statistical_Texture_for_Semantic_Segmentation_CVPR_2021_paper.pdf) supply the texture method. Follow released midpoint support and printed horizontal pairs. Mask irregular tiles and use stateless GroupNorm for recursion. Zeng's exact transfer remains unknown. Use a separate checkpoint lineage. |
| Fig. 3, III.C, IV.A | Each encoder level has three residual blocks and stride-two convolution with ReLU. Six DGG blocks multiply ReLU features by sigmoid gates. Each decoder level has FGDB, three residual blocks, transposed convolution and ReLU | [Yu and Koltun](https://arxiv.org/abs/1511.07122) motivate dilations. Schedule 1/2/4/8/4/2 is an engineering choice. Final 3-channel output uses tanh |
| Eqs. 3–5, Fig. 3 | Texture predicts 18 zero-initialized offsets and C sigmoid gates. Real torchvision DeformConv2d samples the decoder feature. Output equals input plus gate times sampled feature | Follows Eq. 5. The extra texture convolution and concatenation suggested by Fig. 3 are omitted. See [Dai et al.](https://arxiv.org/abs/1703.06211) |
| Eq. 6 | Sum full, half and quarter scale MSE, then average stages | Average pooling. Per-scale element mean instead of unnormalized squared sum |
| Eq. 7 | One minus cosine similarity of frozen Sphere20 embeddings | BGR 112×96. Paired crop resize, no five-point warp |
| Eq. 8, Fig. 4, IV.D | VGG19 activations 3, 8, 17, 26 with equal weights. Prediction-to-target distance divided by prediction-to-previous distance plus 0.01 | RMS norms preserve L2 ratios up to the stabilizer. Epsilon chosen after near-identical recurrent outputs caused unstable ratios in training smoke tests. The previous prediction stays differentiable |
| Eqs. 9–10 | PatchGAN, strides 2/2/2/1/1. Real-positive and fake-negative BCE logits, generator targets positive. Content/identity/pose/adversarial weights 1/0.5/0.1/0.001 | Conventional labels resolve the ambiguous printed D expression. PatchGAN widths 64/128/256/512 and instance norm are engineering choices |
| IV.B, Fig. 5, IV.D | Five 15° corrections from 75° through 0° | Text mentions six rotations. Fig. 5 shows input and five predictions, and IV.D discusses five. No extra refinement in this release |

## Proposed method

The supplied Zeroth_V3_final.pptx slide 4 describes conditioning. Slides 7, 9 and 12 describe external DAFRM. The supplied archi.png and PROJECT_PLAN.md supersede that restoration proposal for implementation. Guide approval of this change remains open. The original presentation and references have been preserved.

The estimator is a stride-two CNN with widths 32, 64 and 128, global pooling and a 64-unit hidden layer. It outputs four sigmoid estimates in blur, noise, resolution-loss, compression order. Compression extends the three entries drawn. Predictions are made once from the original image and reused. They are synthetic severity estimates.

Every decoder level has its own 4→64→2C MLP. The last layer starts at zero. The affine transform (1+gamma) × feature + beta precedes both FGDB paths. Texture predicts offsets and gates independently. Conditioning is absent from baseline STG. The estimator is frozen after pretraining except in optional joint training.

Only a final frontal target receives landmark loss. Frozen 2D FAN heatmaps produce normalized soft-argmax coordinates at temperature .05. Detached target peaks below .2 or invalid targets contribute zero. Remaining peaks are clipped to one. Weighted coordinate L1 is divided by total weight with an epsilon guard. All-zero support gives differentiable zero and a logged skip. Landmark coefficient .1 and joint estimator coefficient 1 are initial settings. Confidence calibration and dose response need validation.

## Measurement conventions

PSNR and SSIM operate on rounded uint8 RGB, range 255. Mutual information uses a pooled RGB sample histogram with 64 bins per axis over [0,256) and base-two logs. LPIPS uses AlexNet v0.1. ArcFace distance uses the clamped cosine angle in degrees against only the subject's paired frontal target. LMD averages Euclidean distances on unit-square coordinates over jointly reliable points. No overlap yields an unavailable value. Aggregate tables report finite count, nonfinite count, mean and population standard deviation. Latency times a synchronized batch-one forward after one warmup per angle. It excludes decoding, crop, metric computation and file writes. Evaluation memory includes live metric models. Comparison strips use the first held-out subject in sorted order.
