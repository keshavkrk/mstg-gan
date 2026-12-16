# Statistical texture guidance for MSTG-GAN

Both modes are selectable via `--texture`. GPU qualification compares matched common initial weights, splits, diagnostics and budgets. See [the operator procedure](../GPU_HANDOVER.md) and [the loss decomposition](pose_diagnostics.md). Selection still requires validation evidence.

## Evidence and design decision

**A** means explicit in [Zeng et al., TIP 2025](https://doi.org/10.1109/TIP.2025.3548896). **B** means explicit in Zhu's paper or release, identified separately when they conflict. **C** is an inference about transferring the method. **D** is our engineering choice. Neither C nor D establishes what Zeng trained.

**A.** Zeng §III.B, p. 1729, Figs. 2–3, pp. 1728–29 samples all three encoder levels to one grid, concatenates them, applies statistical modeling referencing [26], then resizes its spatial result to guide each decoder. Section III.C uses it for both displacements and sigmoid modulation. No numbered equation defines FSTMM internals. **C.** Retain both serial texture modules of [26] and a local feature path. This covers the cited distribution, graph and neighborhood operations while retaining spatial correspondence. The exact subset, widths, normalization, sampling lattice, weights and implementation in the face experiments remain unknown.

**B.** Reviewed all ten pages of [Zhu et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhu_Learning_Statistical_Texture_for_Semantic_Segmentation_CVPR_2021_paper.pdf) and the complete [author model file at 9812870](https://github.com/lanyunzhu99/Learning-Statistical-Texture-for-Semantic-Segmentation/blob/98128700142c267db5a744248bf8f9aac5c348b2/STLNet.py). The [CVF entry](https://openaccess.thecvf.com/content/CVPR2021/html/Zhu_Learning_Statistical_Texture_for_Semantic_Segmentation_CVPR_2021_paper.html) links the paper, with no separate supplement identified. The [release tree](https://github.com/lanyunzhu99/Learning-Statistical-Texture-for-Semantic-Segmentation/tree/98128700142c267db5a744248bf8f9aac5c348b2) has model code, README and .DS_Store. GitHub reported no license, and neither file includes a reuse grant. The code here is an independent implementation of the mathematics. No upstream source, weights or training code are distributed. The [author's issue response](https://github.com/lanyunzhu99/Learning-Statistical-Texture-for-Semantic-Segmentation/issues/2#issuecomment-877731919) announces a revision for NaNs. It does not resolve all zero-range cases.

### Reconstruction before adaptation

Use one sample or one region with $P=HW$ sites, $c$ channels and $N$ levels. Below, columns of $E$ are sites. Costs omit batch and constants. Figure 2, §3.1 p. 12539 shows the two shallow features reduced to the backbone output grid, concatenation, Texture Enhancement Module (TEM) then Pyramid Texture Feature Extraction Module (PTFEM). ResNet, ASPP, segmentation predictions, auxiliary supervision and Eq. 14 (§3.5 p. 12542) are outside the texture branch.

1. **B.** §3.2.1 p. 12540, Fig. 3, Eqs. 1–3. $g=P^{-1}\sum_i A_i$ and $S_i=g^T A_i/(\|g\|_2\|A_i\|_2)$ reduce the feature vectors to angular similarity. Write $a=\min S$, $d=(\max S-a)/N$. The paper prints $L_n=a+nd$ for $n=1,\ldots,N$ and $E_{ni}=(1-|L_n-S_i|)\mathbf1[-0.5/N\le L_n-S_i<0.5/N]$. This is a gated distance weight, with no argmax, learned codebook or softmax over levels. A fixed support may miss sites, including the minimum. With $S=(-1,1)$ and $N=2$ only the upper endpoint is represented.
2. **B.** Eqs. 4–5, same page. $C_n=[L_n,\sum_i E_{ni}/\sum_{mi}E_{mi}]$, $D_n=[\mathrm{MLP}(C_n),g]$. Two learned layers with a LeakyReLU after the first encode relative mass and location. The region mean restores absolute context. The paper's Fig. 3 sketches a mean, Eq. 4 specifies normalization across all mass.
3. **B.** §3.3 p. 12541, Fig. 2. Eq. 9 motivates TEM via cumulative histogram equalization. It is an analogy. Eqs. 10–12 actually learn a graph on level descriptors. $X=\mathrm{softmax}_{\rm column}(\phi_1(D)^T\phi_2(D))$ normalizes **down** each column, $L'=\phi_3(D)X$ and $R=L'E$. Each $\phi$ is a distinct pointwise linear map. The unnormalized encoding returns level information to its originating pixels. Fig. 4, Fig. 5 and Table 2 p. 12543 study the enhancement, level count and graph in segmentation.
4. **B.** §3.2.2 pp. 12540–41, Eqs. 6–8. Recompute QCO within each region. For valid horizontal neighbors, $\widehat E_{ij}=E_{ij} E_{i,j+1}^T$, $M=\sum_{ij}\widehat E_{ij}$. Encode $C_{mn}=[L_m,L_n,M_{mn}/\sum_{uv}M_{uv}]$, $D_{mn}=[\mathrm{MLP}(C_{mn}),g]$. The pair is ordered. The prose around Eq. 8 abbreviates dimensions, but Eq. 13 explicitly retains two level axes.
5. **B.** §3.4 pp. 12541–42, Fig. 2, Eq. 13. Each region contributes $T=N^{-2}\sum_{mn}\mathrm{MLP}(D_{mn})$. Use independent grids of side 1, 2, 3 and 6, nearest upsampling and concatenation. Section 4.2 p. 12542 specifies 128 global and 8 regional levels and output stride 8. Table 3 p. 12543 evaluates scales. None of these ablations measures frontalization.

### Where the authors' code changes the reading

| Release lines in STLNet.py | Observation and decision |
|---|---|
| 42–81, 109–121 | **B release.** Both QCOs use midpoint levels $L_n=a+(n-1/2)d$ and a strict test on the weight, equivalent in real arithmetic to $\lvert L_n-S_i\rvert<d$. Use this executable convention to cover the observed range including endpoints. It permits overlapping memberships. It differs from printed Eqs. 2–3. |
| 69–80, 130–145 | **B release.** Global normalization divides by total mass without a guard, regional normalization adds $10^{-6}$. Learned descriptor projections go beyond the printed concatenations. The pair code stacks column level before row level. Use Eq. 7 order and explicit zero-mass handling below. |
| 93–108, 122–131 | **B release.** Reshapes into equal tiles after pooling based on level count. A 32 grid still fails equal 3 and 6 splits. The shifted slice increments both coordinates. Follow horizontal Eq. 6 for a defined, testable direction. |
| 151–176 | **B release.** Row softmax on transposed scores with swapped projection names implements Eq. 10 in row-token convention. It further projects graph values before reassignment. Keep that projection. |
| 180–223 | **B release.** TEM and the shallow embedding jointly feed PTFEM. The release upsamples bilinearly with aligned corners. Use nearest per §3.4 to avoid blending adjacent region descriptors. Keep the release's channel fusion, including its shallow skip, then project to the FGDB interface. |

## Implemented architecture and tensor trace

Activate only through `model.mode: qco_v1`. The name fixes the conventions below, including level counts and pyramid scales. [configs/qco_qualification.yaml lines 1–2](../configs/qco_qualification.yaml#L1-L2) inherits the existing benchmark-only fixture profile. [mstg/models.py lines 129–156](../mstg/models.py#L129-L156) selects one branch at construction. The [original local_stats class, lines 52–71](../mstg/models.py#L52-L71) and [default configuration, line 11](../configs/base.yaml#L11) remain intact.

The following is the forward pass at $w=32,t=64$. Omit the batch axis unless stated. $P=1024$, $N=128$, $K=8$, $r=s^2$ regions per scale $s$, $p$ storage slots per region. Each learned convolution or linear map has independent weights unless specified. All are bias-free except the final output. GN denotes one-group affine GroupNorm. No change to the downstream decoder is required.

| Operation, origin and implementation | Input → output and learned operations | Work per sample and purpose |
|---|---|---|
| **A/D** [Fusion, texture.py 156–188](../mstg/texture.py#L156-L188) | $64\times128^2$, $128\times64^2$, $256\times32^2$ → average pool by 4, 2, identity → concatenate $448\times32^2$. Pointwise 448→256, GN, ReLU give $U$. | Linear input scan plus $P(448)(256)$ MACs for common features. |
| **B release/D** [TEM features, 107–131](../mstg/texture.py#L107-L131) | $U$ → padded 3×3 256→256, GN, LeakyReLU, pointwise 256→128 → $A$ of shape $128\times P$. | $P(9\cdot256^2+256\cdot128)$ for the angular embedding. |
| **B/D** [QCO, 10–44](../mstg/texture.py#L10-L44) | $A$ → $g$ of length 128, $S$ of length $P$, $L$ of length $N$, $E$ of shape $N\times P$, $C$ of shape $2\times N$. | $O(cP+NP)$, parameter-free angular distribution. |
| **B release/D** [Descriptors, 80–99](../mstg/texture.py#L80-L99) | For $u$ tokens, 2 global or 3 regional coordinates → 64, LeakyReLU, 128, ReLU. Project to 128, add a separate $c\to128$ projection of $g$, GN, ReLU. Output $128\times u$. | $O(u t^2+ct)$ per region. Retains count, position and absolute context. |
| **B release/D** [Graph and reassignment, 101–131](../mstg/texture.py#L101-L131) | $u=N$. One 128→384 map groups three independent 128-wide projections. $128\times128$ graph, mixed values → 128→256, GN, ReLU → multiply by $E$ → $R$ of shape $256\times32^2$. | $O(Nt^2+tN^2+tNP)$, connects levels then redistributes them to sites. |
| **B release/C** [Pyramid input, 180–188](../mstg/texture.py#L180-L188) | $[U,R]$ → pointwise 512→256 → $V$. | $P(512)(256)$ for a shared regional input. Swapping release concatenation order is a channel permutation with new weights. |
| **B/D** [Regional QCO, 46–77](../mstg/texture.py#L46-L77) and [133–154](../mstg/texture.py#L133-L154) | $V$ → $r\times256\times p$. Repeat Eqs. 1–3 regionally with $K=8$. $r\times K\times p$ → $r\times K\times K$ ordered probabilities → $r\times3\times64$ coordinates and masses. | $O(rp(c+K+K^2))$. No learned quantizer. Padded $p$ is 1024, 256, 121, 36 respectively. |
| **B/D** [Regional codes, 133–154](../mstg/texture.py#L133-L154) | Each scale has its own descriptor above, $c=256,u=64$. Apply 128→128, GN, then mean over 64 level pairs → $128\times s\times s$ → nearest to $32^2$. | $O(rK^2 t^2+rct+Pt)$ for regional context. |
| **B release/D** [Output, 156–188](../mstg/texture.py#L156-L188) | Concatenate four maps → 512→256, GN, ReLU giving $J$. Learned pointwise $[U,R,J]$ → 768→64, with bias and no final nonlinearity. | $P(512\cdot256+768\cdot64)$. Preserve local detail, enhanced features and regional context in the existing interface. |
| **A/D** [FGDB, models.py 84–99, 116–126](../mstg/models.py#L84-L99) | $64\times32^2$ → bilinear at 32², 64², 128². Each unchanged FGDB predicts 18 offsets and a sigmoid gate with 256, 128 or 64 channels. | Resizing is linear in output size. Decoder parameters and work are excluded from the branch benchmark. |

### Adaptations and differentiability

- **D, sampling.** Zhu §3.1 downsamples before concatenation and §4.2 uses stride 8. This makes 32² defensible for 256². Zeng gives no specific filter. For aligned blocks of side $k$, $U_k(i,j)=k^{-2}\sum_{a,b=0}^{k-1}F_k(ki+a,kj+b)$. A 4×4 to 1×1 bilinear sample sees only the middle four positions. At the top-left of a block, a single value 16 surrounded by zeros contributes 0 bilinearly and 1 with area pooling. Every site now receives $1/k^2$ of the upstream block derivative. Pooling still destroys within-block location and can cancel fine detail. A 64² or 128² working grid would multiply $P$-dependent work and encoding storage by 4 or 16. The 128-level FP32 encoding alone would rise from 0.5 to 2 or 8 MiB per image per pass. Keeping 32² and averaging is a coverage and cost choice. Its quality benefit is unknown.
- **B release/D, angular scores.** Divide each vector by $\max(\|x\|_2,10^{-6})$ for Eq. 1. A zero vector gives zero score. This caps inverse norms near zero. Pooling through projection and output stays FP32 inside disabled autocast, including for lower-precision encoder features. The expected AMP setup uses FP32 model parameters. Direct conversion of all weights to half is outside this contract.
- **B release/D, encoding.** Compute $d$ from the range directly and use $E_{ni}=(1-\lvert S_i-L_n\rvert)\mathbf1[\lvert S_i-L_n\rvert<d]$. Comparing distances directly avoids subtracting two nearly equal numbers from one. The release derives width by subtracting rounded adjacent midpoints, so boundary decisions can differ at machine precision. For $d\le\epsilon_{\rm dtype}$ use $E_{ni}=1/N$ on valid sites, retaining the levels. All tied levels share one unit, avoiding an arbitrary winning bin or the release's all-zero denominator. This is a chosen extension to unresolved ranges. Membership gradients there are zero, with separate live level, mean and shallow paths.
- **B/D, derivatives.** Away from cutoffs, active weights have direct slope $\mathrm{sign}(L_n-S_i)$ in $S_i$, plus derivatives through the extrema forming $L_n$. PyTorch amin/amax split tied-extremum gradients. At the distance cusp the absolute-value subgradient is zero. At the strict support boundary the weight jumps to zero and the mask has no derivative. The inactive branch contributes zero. No straight-through estimator or detach is used. Normalize counts by $\max(\sum C,10^{-6})$ where $C$ here denotes raw counts. This preserves unit total for ordinary positive mass and zero for missing pairs. It differs from the release's additive epsilon. No pixel-wise normalization precedes Eq. 12.
- **D, regions.** A site $(i,j)$ belongs to $(\lfloor si/H\rfloor,\lfloor sj/W\rfloor)$. Use padded, masked tiles with boundaries $\lceil kH/s\rceil,\lceil kW/s\rceil$. Ignore padding in means, extrema and assignments. Masks depend only on geometry. This matches nearest reconstruction, keeps every site and excludes cross-region and row-wrap pairs. A one-column region has no horizontal pair and retains only the level and mean information. For Eq. 6 compute $M=E_{\rm left}E_{\rm right}^{T}$ on matched columns directly. This reduces pair storage from $O(rpK^2)$ to $O(rpK+rK^2)$ without changing the sum. Its backward pass differentiates both operands.
- **B release/D, learned features.** With $h$ the two-layer descriptor MLP, compute $W_h h(C)+W_g g=[W_h,W_g][h(C),g]^T$ in column notation. This avoids an expanded mean tensor. Both parameter blocks receive the same gradients as explicit concatenation. At each release normalization point, one-group GN uses per-image or per-tile channel and site statistics, avoiding running-buffer changes on checkpoint replay, warm phases and batch-one updates. This changes the statistics from the release's BatchNorm and the paper's Sync-BN. GN has learned scale and bias, epsilon $10^{-5}$. LeakyReLU uses slope 0.01. The QCO graph has no transformer scaling. ReLU can suppress individual paths. All pointwise maps, GN, softmax, averaging, interpolation and concatenation have ordinary autograd paths. Widths scale with $t$ for smoke tests while the bin counts stay fixed.

### Versioning and fallback

The resolved `config.model.mode` is stored in the training signature and checkpoint, with `width` and `texture`. [training.py 103–112, 135–152](../mstg/training.py#L103-L112) checks parent architecture and resume signature. [engine.py 21–25, 75–103](../mstg/engine.py#L21-L25) rejects unaccounted keys on transfer and requires strict generator restore. [inference.py 34–44](../mstg/inference.py#L34-L44) rebuilds from that configuration. Distinct parameter names also reject bare cross-mode state dictionaries. Use a fresh output directory and a single mode across the entire generator lineage. The existing default, initialization order and checkpoint keys for `local_stats` remain identical. Future incompatible QCO conventions require a different mode identifier.

## Verification record

Windows CPU, Intel Core 5 120U, Python 3.11.18, torch 2.7.1+cpu. The numerical tests use hand solutions, scalar sums, explicit concatenation and finite differences. Synthetic inputs and the repository's smoke-only feature substitutes validate code paths only.

| Test and lines in [tests/test_texture.py](../tests/test_texture.py) | Expected result and observed check | Status |
|---|---|---|
| 23–35, Eq. 1 and release levels, Eq. 4 | Columns (2,0), (0,1), (0,−1) give scores 1,0,0. Midpoints 0.25,0.75, weights 0.75 on the respective bins and normalized masses 2/3,1/3. | PASS |
| 36–46, boundary | At score 0.5 both weights equal 0.75. At 0.749 the first is 0.501. At 0.75 it switches off. Interior and masked partial derivatives are −1 and 0 with fixed extrema. | PASS |
| 47–74, Eqs. 4, 6–7 | Equal-moment windows give different normalized masses (1,7,7,1)/16 and (4,1,1,4)/10. Repeated 01 rows have all pair mass at (0,1), while rows 00 and 11 split the diagonal equally. Soft pair probabilities match a scalar outer-product loop. | PASS |
| 76–102, Eqs. 10–12 | Receiving columns (1/2,1/2) and (1/4,3/4) mix values 2 and 6 to 4 and 5. Injected level values 0…127 yield 63.5 at every tied site. With scores 1,0,0 only the first site gets $127(255/256)$. | PASS |
| 104–140, Eq. 13 | Four scales on two 8×11 maps match explicit coordinate enumeration. A sentinel in masked slots leaves the mean intact. Injected codes 0…63 plus region index reconstruct 31.5 plus that index. | PASS |
| 141–165, degeneracy and derivatives | Constant and near-flat scores distribute 1/128 to every bin. Double-precision gradcheck agrees for levels, mass, horizontal pairs, reassignment and graph propagation away from cutoffs. | PASS |
| 167–201, robustness and gradients | Zero, one and ±1,000,000 constants produce finite maps and gradients. Mixed-sign inputs scaled by $10^6$ plus the sampling impulse give finite nonzero gradients to each input and every trainable tensor. CPU BF16 autocast returns FP32 guidance. | PASS |
| 204–222, Eqs. 5 and 8 | Explicit concatenation and split linear projections match in forward values, both input gradients and all descriptor parameter gradients for one and two axes. | PASS |
| 223 onward, Eq. 7 | Constant smoke tiles with horizontal pairs give mass 1/64 per pair. Single-column tiles have zero pair evidence. | PASS |

[Integration tests](../tests/test_fstmm_integration.py) cover the following additional gates.

| Gate | Result | Status |
|---|---|---|
| Lines 23–52, legacy | Default and explicit legacy initialization, state reload, old moment formula and five-stage outputs match bit for bit. A separate snapshot from commit d504c66 before editing, seed 17, width 4, texture 8, conditioned 64², had identical initialization and five maximum absolute output errors of 0 after reload. | PASS |
| Lines 55–86, actual decoder | All 15 calls match independent convolution of the resized texture to 18 offsets and C gates, with nonzero test offsets and a forced affine perturbation. The same texture reaches all levels in a stage. | PASS |
| Lines 89–120, shared generator | Five calls to the same FSTMM, ten including replay. Checkpointed and eager outputs and tested gradients match with zero tolerance. The final loss reaches stage one, input, statistical parameters, three conditioners and offset and gate weights. | PASS |
| Lines 123 onward, updates and recovery | Two synthetic microbatches update the graph projection. After save/reload the next generator state is identical. Conditioning transfer succeeds. Parent mismatch, strict cross-mode loads in both directions, transfer mismatch and missing output weights are rejected. | PASS |


**PASS, exit 0.** The focused development runs `python -m pytest -q tests/test_texture.py --tb=short` and `python -m pytest -q tests/test_fstmm_integration.py --tb=short` passed 17 and 4 cases respectively. After adding the two projection equivalence cases and empty-pair case, `python -m pytest -q --tb=short` passed **56 tests in 224.20 s** (20 mathematical, 4 integration, 32 existing). No failures or skips. `python -m scripts.probe_fstmm --recursive` also exited 0. All measurements below use the final matched-input run.

## Production cost and gradient measurements

Run `python -m scripts.probe_fstmm --recursive` from the project root. [scripts/probe_fstmm.py lines 28–86](../scripts/probe_fstmm.py#L28-L86) uses seed 42, four CPU threads, FP32, batch one, three warmups and ten timed repetitions per branch with the **same** three uniform feature tensors and normal upstream derivative. Medians exclude gradient resets and validation checks. No GAN losses, optimizer or image loading enter these timings.

| Branch measure | local_stats | qco_v1 |
|---|---:|---:|
| Parameters counted | 176,320 | 1,471,680 |
| Main intermediate channels at 32² | 448 → 64 → 192 → 64 | 448 → 256, TEM 256, pyramid 512 → 256, fusion 768 → 64 |
| Forward MACs, calculated | 180.36 M | 1,258.74 M |
| Median CPU forward | 41.10 ms | 187.45 ms |
| Median CPU backward | 42.29 ms | 289.31 ms |
| Unique saved storage per standalone forward | 3.75 MiB | 35.85 MiB |
| E1, E2, E3 gradient norms | 4.273, 6.139, 17.298 | 10.813, 30.453, 85.886 |
| All standalone outputs finite, each input and parameter tensor with finite nonzero gradient | PASS | PASS |

**Calculation.** Count one multiply-accumulate per dot-product term for convolutions, linear layers and matrix products. Omit interpolation, pooling, activations, bias, normalization, similarity and scalar operations. Legacy uses $1024(448\cdot64+9\cdot192\cdot64+9\cdot64^2)$. QCO uses 117.44 M embedding, 637.53 M TEM feature preparation, 3.18 M global descriptor, 48.23 M graph and reconstruction, 134.22 M pyramid input, 0.26 M pair contractions, 133.32 M regional codes and 184.55 M fusion. The full-width 3×3 convolution dominates the additional arithmetic. This is a capacity change as well as a statistical one.

**Memory.** The 192-channel legacy tensor is 0.75 MiB and the 768-channel QCO fusion is 3 MiB. The global encoding and graph are 0.5 and 0.0625 MiB. The saved-storage estimate uses autograd hooks and sums distinct backing storage bytes excluding parameters and inputs. Five independent retained sets would total approximately 18.75 and 179.25 MiB. The real generator recomputes activations. Neither the hook estimate nor its linear extrapolation measures peak working memory, CUDA allocator behavior, optimizer state or total GAN cost. GPU fit remains unverified.

### Full generator check

**PASS, CPU only.** [Probe lines 89–132](../scripts/probe_fstmm.py#L89-L132) runs a new conditioned generator for each mode at production width with checkpoint recomputation, identical seeded 1×3×256×256 input, five shared stages and only $\mathrm{mean}(Y_5^2)$ as the scalar for backward. The same seed does not make the two different architectures' random weights equivalent. Both return five finite RGB maps. Every FSTMM parameter tensor had a finite, nonzero derivative. The norms below use double accumulation to avoid underflow in the norm calculation itself.

| Single execution | local_stats | qco_v1 |
|---|---:|---:|
| Forward and backward, seconds | 95.21 | 88.64 |
| Scalar diagnostic | 0.00149658 | 0.00054095 |
| Stage-one output gradient L2 | 3.948 × 10⁻²⁵ | 1.239 × 10⁻¹⁶ |
| Input gradient L2 | 3.195 × 10⁻³⁰ | 4.132 × 10⁻²⁰ |

These single executions overlapped regression testing. They establish execution and connectivity only. Use the repeated isolated measurements above for the branch comparison. **The long gradient path is extremely weak at initialization.** This probe purposely omits intermediate supervision to detect detachment. The actual objective also supplies shorter paths. Preserve FP32 first and inspect gradient norms per stage before accepting lower precision. No evidence here establishes convergence or improved frontalization.

## Qualification and decision

The [recursive-gradient assessment](recursive_qualification.md) adds a mandatory step to the bounded QCO pilot. After the FP32 fixture benchmark below, run the [paired and synthetic GPU gradient checks](../GPU_HANDOVER.md#mandatory-recursive-gradient-check-for-qco_v1) on the same reviewed data. Include the resulting tables and coverage decision in the final GPU report.

**GO for opt-in integration and GPU qualification. Hold default replacement and full training.** The two statistical pathways are supported by the citation. The precise FSTMM transfer is indeterminate. Seek Zeng's operator, sampling settings, branch inclusion, widths, normalization and bin conventions. Until then describe this as a Zhu-based adaptation. Any subsequent quality comparison should hold the subject split, inputs, supervision and training budget fixed across variants. Changed pooling, parameter capacity and normalization limit attribution of a gain to counting alone.

**NOT RUN** on RTX A4000, including memory, CUDA backward, AMP, full-loss hardware smoke and 100-window performance. **NOT RUN** for full-scale training or quality comparisons. Use the committed source checkout, since the prior ZIP predates this mode. From the project root in Windows PowerShell with the project CUDA environment and authorized weights installed, stop on each failure.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$cfg = "configs/qco_qualification.yaml"
& $py -m mstg check --config $cfg
& $py -m scripts.probe_fstmm --device cuda --recursive
~~~

The synthetic probe needs no images. For the real-loss smoke only, use the same already authorized eight groups as the prior fixture, in a separate output directory.

~~~powershell
$sample = Read-Host "Approved parent of folders 1 through 8"
& $py -m mstg prepare --config $cfg --root $sample
& $py -m mstg review --config $cfg --root $sample
~~~

Review and save every group. Only after all 48 views are correct, execute

~~~powershell
& $py -m mstg prepare --config $cfg --root $sample --approve-crops
& $py -m mstg benchmark --config $cfg --root $sample --steps 3
~~~

Return the redacted probe console output and `outputs/qco_qualification/benchmark.json`. Check mode, CUDA device, positive five-stage coverage, no nonfinite results, zero skipped G/D updates and memory headroom. Before training, repeat the existing representative 100-window FP32 benchmark with the same mode in a separate approved full-data configuration. The fixture cannot establish that result. After FP32 only, `python -m scripts.probe_fstmm --device cuda --recursive --amp` is a separate optional synthetic check. It uses five supervised outputs and a fixed loss scale of 1024, reports unscaled input and first-output norms and keeps isolated timing in FP32. It cannot establish that the much smaller final-only gradient survives FP16 or that dynamic scaling succeeds in the full engine.
