# Stage 2 pose-gradient attribution

**Decision.** Keep the objective unchanged. The measured Stage 2 derivative is almost entirely the pose derivative. On the common parameters, the pose projection accounts for 99.982% of the local_stats total and 100.0005% for qco_v1. The latter exceeds 100% because the remaining vector has a small opposing projection. Combining content, identity and adversarial gradients without pose gives only 0.4383 and 0.4457 respectively. A single initialization does not establish instability after optimization.

The Stage 2 norm divided by the sum of the other four norms was 7.342 for local_stats and 6.779 for qco_v1. Over the five stages, weighted pose averaged 12.439 of 13.884 and 10.745 of 12.190 respectively.

## What was measured

The new measurement ran on CPU with FP32, seed 42, full width 32, texture width 64, Eq. 5, five recursive stages, the same first clean 75° training sequence from the approved eight-subject fixture, the same seeded discriminator and real frozen VGG19 and SphereFace. The matching routine copies all non-texture parameters from the legacy initialization. The two texture parameterizations retain their native initializers. The fixed subset comprises 15,032,953 shared STG parameters in the encoder, six DGG blocks, three decoders including FGDB, and RGB head. It excludes the FSTMM-specific tensors, conditioning, estimator, feature networks and D. No optimizer step was taken for this comparison. CPU used eager execution to reuse activations. The CUDA command requests non-reentrant recomputation.

For each output k the probe differentiates each weighted term through **all** earlier predictions. It uses the full graph for the live pose negative. Each row is the derivative of the individual supervised stage before division by five. A vector sum uses the Gram matrix of the four signed gradients, accumulated in FP64. Cosines measure direction. Pose share is the inner product of weighted pose and total gradients divided by the squared total norm. Individual shares need not lie between zero and one. All 40 gradient vectors were finite (15,032,953 finite components each, zero nonfinite). Each combined norm agrees at displayed precision with [the earlier recursive probe](recursive_gradient_results.md). The earlier mean-of-five gradient norms on the common set were 51.14 and 92.73. The earlier 15.31 weighted pose term in a 16.90 generator loss came from a different probe. We did not use that scalar to assign causality.

Command from the activated project environment, using a previously reviewed fixture and a **new** output location for any future run

~~~powershell
python -m scripts.pose_attribution --device cpu --root dataset/temp_face --data outputs/full-probe/data --out outputs/pose-stage
~~~

See [loss code](../mstg/losses.py), [preprocessing](../mstg/features.py), [gradient measurement](../mstg/attribution.py) and [pilot integration](../mstg/pilot.py). The final reporter additionally emits weighted scalar values, finite counts and prefix norms. Tables below use the raw recorded losses times their exact coefficients. The initial probe started before these extra reporting fields were added.

## Source and stability

[Zeng et al., TIP 2025](https://doi.org/10.1109/TIP.2025.3548896), Section III.D.3, Eq. 8, uses a stage average of weighted VGG feature distance ratios. Let A be the current predicted feature, T the matched clean target feature and B the preceding feature. The original input supplies B for stage 1.

- Paper form per stage is Σⱼ ξⱼ ‖Aⱼ − Tⱼ‖₂ / ‖Aⱼ − Bⱼ‖₂. The displayed expression provides no finite floor. The paper does not resolve the complete feature extraction and stabilization choices needed for an identical implementation.
- Current VGG19 takes RGB from [−1,1] to [0,1] and applies ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Indices 3, 8, 17, 26 select relu1_2, relu2_2, relu3_4 and relu4_4. Each layer contributes 0.25. Targets stay detached. Both predictions are live, including the previous one used in the denominator. The model takes a mean over samples and stages and multiplies the pose term by 0.1.
- For n feature elements per image, P = ‖A−T‖₂/√n and N = ‖A−B‖₂/√n. Thus P/(N+0.01) = ‖A−T‖₂/(‖A−B‖₂+0.01√n). Scaling cancels only without the additive floor. At 256² the effective L2 increments by layer are 20.48, 14.48155, 10.24 and 7.24077. This differs from adding 0.01 directly to L2. Both representations were checked on each layer below.
- The parameter derivative is ∇P/(N+0.01) − P∇N/(N+0.01)². Near equality can amplify the second term. At exact equality PyTorch uses the zero subgradient of the norm, so the negative term can vanish there. The positive path remains live. The finite stabilizer is a defensible departure from the singular expression. It does not guarantee stable optimization.
- At Stage 2 the legacy negative RMS ranges from 0.0000325 to 0.000308. All four distances are below the floor. QCO ranges from 0.00257 to 0.0332, with only one below it. Both are small relative to their positives. QCO has a **smaller** weighted pose scalar (5.260 versus 13.696) but a **larger** pose gradient (419.18 versus 259.24). Distance alone cannot explain the difference. The derivative also depends on both paths' feature Jacobians. These results isolate the objective, without identifying a specific VGG layer or Jacobian as the sole cause. No evidence here justifies changing epsilon, coefficients, normalization, recursion or the preceding output's gradient path.

## Matched measurements

L denotes local_stats and Q denotes qco_v1. The digit is the supervised stage. C, I, P and A denote content, identity, pose and adversarial respectively.

### Weighted gradient L2 norms

| Case | C | I | P | A | Without P | Total | P share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 1.00921 | 0.3657748 | 0.01514781 | 0.0006550491 | 1.000945 | 1.002606 | 0.001770288 |
| L2 | 0.4748008 | 0.2435834 | 259.2366 | 0.0006460359 | 0.438311 | 259.283 | 0.9998194 |
| L3 | 0.7195518 | 0.5997615 | 11.88793 | 0.0006461816 | 0.9021445 | 12.12625 | 0.977772 |
| L4 | 0.4819027 | 0.2539813 | 9.594769 | 0.0006460364 | 0.4731222 | 9.459379 | 1.013164 |
| L5 | 1.634042 | 0.3872132 | 12.53369 | 0.0006458081 | 1.676394 | 12.72495 | 0.9764051 |
| Q1 | 1.008733 | 0.3617567 | 0.01472297 | 0.000549197 | 1.002297 | 1.003515 | 0.001320307 |
| Q2 | 0.4746992 | 0.2580309 | 419.1793 | 0.0007060245 | 0.4456646 | 419.1768 | 1.000005 |
| Q3 | 0.7191307 | 0.5977177 | 38.74437 | 0.0007066542 | 0.8989185 | 38.95954 | 0.9942263 |
| Q4 | 0.4817834 | 0.2357722 | 9.311301 | 0.0007067262 | 0.4619936 | 9.197564 | 1.011181 |
| Q5 | 1.63332 | 0.4071157 | 12.43045 | 0.0007067343 | 1.683233 | 12.67579 | 0.9720152 |

### Weighted scalar losses

| Case | C | I | P | A | Total |
| --- | --- | --- | --- | --- | --- |
| L1 | 0.8634664 | 0.4889721 | 0.100756 | 0.0007226256 | 1.453917 |
| L2 | 0.6446871 | 0.5304582 | 13.6959 | 0.0007226295 | 14.87177 |
| L3 | 0.9350679 | 0.6001522 | 16.28007 | 0.0007226295 | 17.81601 |
| L4 | 1.080758 | 0.5851301 | 17.7863 | 0.0007226295 | 19.45291 |
| L5 | 0.9579518 | 0.5369894 | 14.33018 | 0.0007226295 | 15.82584 |
| Q1 | 0.863238 | 0.4888899 | 0.1007654 | 0.0007230315 | 1.453616 |
| Q2 | 0.6446554 | 0.5304934 | 5.259635 | 0.0007226104 | 6.435506 |
| Q3 | 0.9350108 | 0.6001987 | 16.23888 | 0.0007226104 | 17.77481 |
| Q4 | 1.080746 | 0.5853041 | 17.79 | 0.0007226104 | 19.45678 |
| Q5 | 0.9577881 | 0.5370687 | 14.33519 | 0.0007226104 | 15.83077 |

### Pairwise gradient cosines

| Case | C / I | C / P | C / A | I / P | I / A | P / A |
| --- | --- | --- | --- | --- | --- | --- |
| L1 | -0.2039596 | 0.0314657 | 0.05146197 | 0.1924017 | 0.2234534 | 0.3030993 |
| L2 | -0.4009498 | -0.03091108 | 0.3837329 | 0.24981 | -0.4618161 | -0.1392818 |
| L3 | -0.0732724 | 0.06702932 | 0.1549257 | 0.2636975 | -0.6522034 | 0.1524484 |
| L4 | -0.2982514 | 0.08169643 | 0.3825312 | -0.7308893 | -0.3721887 | 0.2514889 |
| L5 | -0.007511401 | 0.09164236 | 0.008829268 | -0.1788219 | -0.485547 | 0.1555825 |
| Q1 | -0.1969661 | 0.0344592 | -0.1686958 | 0.1123049 | 0.3212486 | 0.3604576 |
| Q2 | -0.3810721 | -0.02273449 | 0.2942069 | 0.03120285 | -0.4040131 | 0.03713302 |
| Q3 | -0.07663476 | 0.05217034 | 0.0883059 | 0.2806069 | -0.6751149 | 0.1291127 |
| Q4 | -0.3272523 | 0.08312652 | 0.2909555 | -0.6987448 | -0.3554512 | 0.2723377 |
| Q5 | 5.553205e-05 | 0.09447518 | -0.02293238 | -0.05065654 | -0.3956288 | 0.1635456 |

### VGG distances and stabilized ratios

| Case | Layer | P positive RMS | N negative RMS | N + 0.01 | Ratio |
| --- | --- | --- | --- | --- | --- |
| L1 | 3 | 0.6068069 | 0.6307249 | 0.6407249 | 0.947063 |
| L1 | 8 | 1.300216 | 1.298598 | 1.308598 | 0.9935942 |
| L1 | 17 | 2.572132 | 2.495422 | 2.505422 | 1.026626 |
| L1 | 26 | 1.257518 | 1.173039 | 1.183039 | 1.062956 |
| L2 | 3 | 0.5996943 | 3.251227e-05 | 0.01003251 | 59.77508 |
| L2 | 8 | 1.263679 | 0.0001872414 | 0.01018724 | 124.0453 |
| L2 | 17 | 2.462961 | 0.0003075593 | 0.01030756 | 238.9471 |
| L2 | 26 | 1.26261 | 9.534129e-05 | 0.01009534 | 125.0686 |
| L3 | 3 | 0.745048 | 2.099889e-07 | 0.01000021 | 74.50324 |
| L3 | 8 | 1.479511 | 5.458741e-07 | 0.01000055 | 147.9431 |
| L3 | 17 | 2.850896 | 9.04692e-07 | 0.0100009 | 285.0638 |
| L3 | 26 | 1.436954 | 1.866152e-07 | 0.01000019 | 143.6927 |
| L4 | 3 | 0.826962 | 2.100913e-07 | 0.01000021 | 82.69446 |
| L4 | 8 | 1.520584 | 5.40207e-07 | 0.01000054 | 152.0502 |
| L4 | 17 | 3.084554 | 8.890079e-07 | 0.01000089 | 308.4279 |
| L4 | 26 | 1.682824 | 1.782589e-07 | 0.01000018 | 168.2794 |
| L5 | 3 | 0.6245219 | 2.094322e-07 | 0.01000021 | 62.45088 |
| L5 | 8 | 1.199261 | 5.413023e-07 | 0.01000054 | 119.9196 |
| L5 | 17 | 2.480176 | 8.955773e-07 | 0.0100009 | 247.9954 |
| L5 | 26 | 1.428438 | 1.899146e-07 | 0.01000019 | 142.8411 |
| Q1 | 3 | 0.6068788 | 0.6307923 | 0.6407923 | 0.9470757 |
| Q1 | 8 | 1.301471 | 1.29942 | 1.30942 | 0.9939294 |
| Q1 | 17 | 2.572663 | 2.495965 | 2.505965 | 1.026615 |
| Q1 | 26 | 1.256853 | 1.172369 | 1.182369 | 1.062995 |
| Q2 | 3 | 0.5995009 | 0.00257431 | 0.01257431 | 47.67665 |
| Q2 | 8 | 1.265006 | 0.0165858 | 0.0265858 | 47.582 |
| Q2 | 17 | 2.463899 | 0.03320869 | 0.04320869 | 57.02323 |
| Q2 | 26 | 1.262081 | 0.01172124 | 0.02172124 | 58.10352 |
| Q3 | 3 | 0.7449902 | 3.41746e-06 | 0.01000342 | 74.47357 |
| Q3 | 8 | 1.480469 | 2.142947e-05 | 0.01002143 | 147.7303 |
| Q3 | 17 | 2.85197 | 4.426035e-05 | 0.01004426 | 283.9402 |
| Q3 | 26 | 1.436764 | 1.849049e-05 | 0.01001849 | 143.4112 |
| Q4 | 3 | 0.8267944 | 2.119159e-07 | 0.01000021 | 82.67769 |
| Q4 | 8 | 1.52124 | 5.31748e-07 | 0.01000053 | 152.1159 |
| Q4 | 17 | 3.085693 | 8.45332e-07 | 0.01000085 | 308.5432 |
| Q4 | 26 | 1.682664 | 1.809542e-07 | 0.01000018 | 168.2633 |
| Q5 | 3 | 0.6244515 | 2.106574e-07 | 0.01000021 | 62.44384 |
| Q5 | 8 | 1.200194 | 5.276514e-07 | 0.01000053 | 120.0131 |
| Q5 | 17 | 2.481484 | 8.421066e-07 | 0.01000084 | 248.1275 |
| Q5 | 26 | 1.428258 | 1.768638e-07 | 0.01000018 | 142.8233 |

## Validation decision

The pilot logs a fixed clean validation panel at 75° before the first update, every configured interval and at the end. The five-stage full baseline objective is a diagnostic even while optimizing a shorter phase. Use `phase_gradient` for the active content-only or supervised prefix and `train.jsonl` for actual training terms and gradient groups. The trial does not optimize FAN in these three baseline phases. It reports frontal target/generated/joint support and normalized LMD, returning null without joint support. For the real-weight 64² one-window CPU integration check the final panel had 100% target support and 0% generated and joint support. LMD was unavailable. This is consistent with retaining target-weighted supervision during later landmark training.

Provisional screening rule for guide approval

1. Compare the same validation subjects, objective, seeds, budget and ordering across both variants. Use at least three subjects and replicate across approved seeds before a research decision. Review the first and last panels and repeated intervals with the same 75° sequence, including the boundaries of genuinely completed single and two-stage phases. Do not tune on the held-out test set.
2. Flag persistent dominance if the median Stage 2 norm divided by the sum of the other four norms stays above 1 and its median pose share exceeds 0.9 at two consecutive intervals and across phase boundaries. Review negative distances against the floor, cosine conflicts, the magnitude of the actual group gradients and stagewise validation MSE. Equal norms are unnecessary. A flag requests inspection and does not establish failure on its own.
3. Hold full training for any nonfinite event, repeated skipped updates, missing or ineffective gradients across a substantial shared group, or recurring dominance accompanied by worsening validation, unstable updates or visibly degenerate strips. Investigate a zero group on multiple nontrivial windows and review coverage across layers and seeds. Record null landmark coverage separately. Never lower thresholds to manufacture a distance.
4. Only consider proceeding after useful gradients and stable improving or sustained validation trends are demonstrated, the hardware passes and the guide accepts residual risks. One hundred attempts test execution only. For stock study profiles this is less than one single-stage pilot epoch. Post-curriculum persistence remains unknown without the corresponding optimized checkpoints. A longer bounded continuation requires explicit approval. No full training or CUDA test ran locally.
