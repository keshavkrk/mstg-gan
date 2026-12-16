# Recursive-gradient qualification at initialization

The follow-up [per-objective measurements](pose_diagnostics.md) isolate Stage 2 on the same shared parameters. The pilot records fixed validation probes before optimization, at intervals and after the final attempt. The historical initialization evidence below stays unchanged.

[Complete CPU tables](recursive_gradient_results.md) · [Bounded workstation steps](../GPU_HANDOVER.md#mandatory-recursive-gradient-check-for-qco_v1)

**GO for a bounded FP32 GPU pilot. NO-GO for full training.** The monitored shared parameter groups receive usable numerical signals in this CPU fixture, including during the short curriculum. The remaining risks are extreme variation in stage contributions, weak long-range image gradients and insufficient evidence across inputs and training phases. Keep the architecture, loss weights, recursion and default mode unchanged.

## Paired findings

These norms use the clean 75° sequence. The tables linked below include the remaining loss-by-loss values, stage ratios, decoder levels and element counts.

| qco_v1 policy | Y1 | Encoder | FSTMM | FGDB | Decoder residuals + upsampling | Common |
|---|---:|---:|---:|---:|---:|---:|
| Single content warmup | 0.007248 | 0.009881 | 0.02247 | 0.04520 | 0.4376 | 1.009 |
| Single full loss | 0.2618 | 0.01394 | 0.03106 | 0.06285 | 0.5091 | 1.004 |
| Two-stage mean | 25.86 | 76.13 | 125.3 | 51.55 | 179.6 | 209.6 |
| Fifth loss alone | 1.731e−7 | 0.3417 | 0.4926 | 1.878 | 11.53 | 12.68 |
| Five-stage mean | 10.37 | 30.24 | 50.14 | 21.51 | 80.69 | 92.73 |

**Intermediate supervision matters.** Moving from the fifth loss alone to the five-loss mean raised the QCO Y1 gradient by 5.99 × 10⁷, the encoder by 88.49×, FSTMM by 101.8×, FGDB by 11.45× and common parameters by 7.316×. The legacy Y1 norm moved from 2.54e−13 to 95.88 and its common norm from 12.73 to 51.14. These are changes in signal magnitude, not quality gains. The paired fifth-only Y4 and Y5 norms are both around 397 for QCO because the previous prediction also enters the pose objective. They cannot be interpreted as an isolated one-step recurrence test.

**Coverage.** For every reported five-step QCO case, all 1,179,648 input/output gradient elements and 16,504,633 core parameter gradient elements were finite, with zero nonfinite elements. None of 189 core tensors was entirely zero. Legacy likewise had zero nonfinite elements and zero entirely silent tensors out of 136. All shorter cases passed the same checks. Single warmup, single full, two-mean and five-mean QCO common groups respectively had 35.37%, 39.32%, 50.41% and 48.88% of elements above Adam epsilon. The five-stage mean had 93.91% for encoder, 85.06% for FSTMM, 74.43% for FGDB and 63.94% for decoder residuals and upsamplers. DGG was weaker at 4.52% for warmup and 23.83% for the five-stage mean. The legacy equivalents were 4.59% and 28.68%. A nonzero tensor does not establish that every channel learns. Recheck DGG coverage across different training examples and after curriculum transitions.

**Imbalance warrants a hold.** QCO common gradient norms from individual losses 1–5 were 1.004, 419.2, 38.96, 9.198 and 12.68. The second alone exceeded the sum of the other four norms. The same pattern appeared in legacy. Its second-stage common norm was about 259. A large two-stage signal may give an abrupt transition, and this untrained probe cannot predict whether that persists after single-stage learning. The live pose denominator is a plausible contributor when successive predictions are similar. This probe did not separately attribute that spike to a loss term. During the bounded pilot compare the diagnostic summary with the real three-window benchmark. Before lifting the hold, confirm stability over multiple examples and seeds, including actual single-to-two and two-to-five transitions in separately authorized work. Require finite updates, useful coverage across the backbone and no persistent severe stage imbalance. No changes to improve the numbers were made.

**PASS.** Production FP32 CPU replay, aligned control, real-feature paired comparison and report screen exited 0. The regression suite passed 61 tests in 231.64 seconds, including five diagnostic tests. No CUDA result or training-quality claim is implied.

## Reproduction and controls

**CPU replay passed.** For the previous [five-stage test](../scripts/probe_fstmm.py#L89-L132), use seed 42 for a single standard-normal RGB input, reset seed 42 before each generator, width 32, texture width 64, 256², batch one, four CPU threads, FP32 and non-reentrant recomputation. Use one conditioned, shared STG five times and differentiate $\mathrm{mean}(Y_5^2)$ once. No intermediate loss enters this control. Norms are L2, accumulated in FP64 after FP32 differentiation to avoid underflow when squaring. Both modes reproduced the recorded norms.

| Synthetic replay | Input | Y1 | Y2 | Y3 | Y4 | Y5 | Common parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| local_stats | 3.195e−30 | 3.948e−25 | 8.390e−20 | 1.542e−14 | 2.935e−9 | 1.745e−4 | 0.05007 |
| qco_v1 | 4.132e−20 | 1.239e−16 | 1.771e−13 | 2.047e−10 | 2.515e−7 | 1.049e−4 | 0.02914 |
| qco_v1 with aligned weights | 3.504e−20 | 8.104e−17 | 1.197e−13 | 1.250e−10 | 2.784e−7 | 1.744e−4 | 0.05012 |

**Initialization control.** The branches consume different numbers of random draws. The third row keeps QCO's own initialization but copies every other parameter, including the estimator and conditioning, from the seed-42 legacy generator. Matching weights changes the numbers and leaves the phenomenon intact. These runs cover one initialization and cannot show what trained Jacobians will do.

**Where the signal goes.** For the squared-output probe let $a_i=\partial L/\partial Y_i$ and $J_i=\partial Y_i/\partial Y_{i-1}$, holding the condition fixed. For the four image links after $Y_1$, $a_{i-1}=J_i^\top a_i$. The QCO ratios from Y5 back to Y1 are 0.002398, 0.0008136, 0.0008651 and 0.0006997. Their product is $1.181\times10^{-12}$. Legacy yields $2.262\times10^{-21}$. These ratios describe this loss direction, not Jacobian spectral norms. At initialization the zero-final-layer conditioners give zero derivative through the separate estimator-to-input route.

- **Depth is a measured mechanism.** Multiplying several small one-step sensitivities explains the tiny early-image norms. For a shared weight, $\nabla_\theta L=\sum_i(\partial Y_i/\partial\theta)^\top a_i$ with each partial evaluated at fixed stage input. The last call contributes without crossing four earlier image links. A tiny Y1 derivative alone says little about the total parameter update.
- **Output saturation is unsupported here.** No replay output reached absolute value 0.99. Minimum tanh derivatives exceeded 0.996 in both original replays.
- **No evidence of systematic GroupNorm damping in this direction.** At 13 QCO normalization sites over five calls, backward input/output norm ratios ranged from 1.704 to 53.18. The aligned control ranged from 1.727 to 48.49. These local ratios cannot be multiplied through the branched graph. They do not exclude attenuation in particular directions or other normalization effects.
- **No demonstrated detach or broken shared path.** Both original replays have all core tensor gradients nonzero. The first linear weight and bias of each conditioner have zero gradients in this initial backward because its final linear layer starts at zero. The three final projections receive signal. Conditioning is separate from the shared backbone counts. This is a deterministic initialization effect.

## Paired comparison and curriculum method

The second experiment uses the first clean five-step training example in the approved eight-group fixture, fixed across modes. The targets are the real 60°, 45°, 30°, 15° and 0° views for one 75° input. No validation or test sample was selected. The script verifies the manifest, approved crops and weight hashes. The **unconditioned** single, two and baseline phases share one initialization per mode, with exactly matched non-texture tensors across modes. One common freshly initialized discriminator is frozen for G gradients. SphereFace and VGG19 use installed frozen weights. No D update, G update, phase transition or trained parent is simulated. The comparisons isolate supervision at initialization.

For stage $i$, evaluate the existing [objective](../mstg/losses.py#L40-L85) with one prediction and matching target, retaining the previous generated image as the differentiable pose negative. Use content + 0.5 identity + 0.1 pose + 0.001 adversarial, the existing layer weights and pose stabilizer. A stage loss thus directly reaches both $Y_i$ and $Y_{i-1}$. The paired final-only row includes this negative. Only the synthetic replay isolates pure image-chain transmission. For the paired input gradient, the first pose term can also differentiate its original input negative.

Use each prefix of the same clean forward trajectory. Single warmup is the existing multi-scale content loss alone. Single after warmup uses the first full objective. Two and five average the first two or all five objectives. Per-output and per-parameter gradients of these means are computed by summing signed gradient **vectors** and dividing by the prefix length before taking norms. Later losses do not enter shorter prefixes. A direct batched-objective comparison on small smoke inputs checks both modes at depths 1, 2 and 5, including the pose-negative connection. This avoids treating a mean of norms as a gradient norm.

The [measurement script](../scripts/recursive_gradients.py) records every supervised output's contribution to the shared parameters, with all earlier uses attached. These are total derivatives for each loss, not fictitious independent stage copies of the weights. The [report generator](../scripts/gradient_report.py) separates the three FGDBs from the remaining three decoder groups and RGB head. Common covers 15,032,953 parameters in 130 tensors outside FSTMM and conditioning. Branch sizes differ, so cross-mode FSTMM norms need element coverage alongside them.

**Usefulness screen.** Inspect finite counts, entire zero tensors, gradient distribution across groups and the fraction of elements above $10^{-8}$ in absolute value before accumulation. This is the configured Adam default epsilon. On a first idealized unscaled single-gradient step, $|g|/(|g|+\epsilon)$ exceeds 0.5 above this scale. That is an optimizer-scale reference only. Accumulation, moment history, opposing examples and clipping can change the actual step. Treat absent signals, nonfinite values, zero core tensors or whole paired groups without any above-epsilon signal as hold flags. Even with no automatic flags, concentrated updates or weak coverage across a substantial subnetwork require human review and can block full training.

## Reproducibility and next gate

Windows CPU, Python 3.11.18, torch 2.7.1+cpu, torchvision 0.22.1+cpu, model revision b65846b. No model, recursion, curriculum, normalization or loss changes. The diagnostic uses no optimizer. The CPU comparison and additional aligned control ran in separate processes and the final CLI includes both in one invocation. The report contains aggregate values only.

~~~powershell
$grad = "outputs/recursive-$(Get-Date -Format yyyyMMdd-HHmmss)"
python -m scripts.recursive_gradients --device cpu --root dataset/temp_face --data outputs/full-probe/data --out $grad
python -m scripts.gradient_report $grad
~~~

Use the path to the approved eight-group, 256² fixture. Run from a source checkout with verified feature weights. The probe is bounded to three synthetic five-stage replay trajectories plus two matched paired trajectories. Each paired trajectory backpropagates content once and five supervised terms separately. Recomputed STG calls during backward are expected. The original [replay and normalization instrumentation](../scripts/recursive_gradients.py#L98-L137), [loss decomposition and averaging](../scripts/recursive_gradients.py#L140-L187), [weight alignment and input selection](../scripts/recursive_gradients.py#L190-L247) and [regression checks](../tests/test_recursive_gradients.py) define the protocol.

**NOT RUN on CUDA.** The workstation operator must include the [recursive gradient summary](../GPU_HANDOVER.md#mandatory-recursive-gradient-check-for-qco_v1) and underlying six aggregate JSON files alongside the separate QCO three-window benchmark. Use FP32, the same reviewed fixture and actual RTX A4000 metadata. Record peak memory/headroom and skipped updates from the benchmark separately. Do not extrapolate the backward-only probe to training throughput. Retain the later representative full-data gate. An empty flag list alone never authorizes full training. If an important group lacks useful gradients, report NO-GO and investigate before proceeding. No AMP or post-curriculum qualification is implied.
