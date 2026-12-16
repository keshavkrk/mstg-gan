# MSTG-GAN architecture fidelity and qualification decisions

**Integration update.** The original comparison below predates [the opt-in QCO implementation](fstmm_implementation.md). Keep both variants. Fig. 3 leaves the additional projection, concatenation widths and post-fusion convolution underspecified. We retained Eq. 5 alone. See [pose attribution](pose_diagnostics.md) and use the [current GPU handover](../GPU_HANDOVER.md) for every command and dataset decision.

**Historical recommendation.** Qualify the current FP32 build on the RTX A4000 using approved data. Keep full training on hold. For an independent study, name the baseline **MSTG-GAN with local texture moments and Eq. 5 fusion**. For a reproduction study, resolve FSTMM first. No measured accuracy or GPU performance is inferred here.

| Decision | Paper evidence | Current build | Recommendation before committing GPU time |
|---|---|---|---|
| FSTMM | Multi-level fusion and statistical modeling via [26] | Local mean and variance on a projected map | Highest risk. Confirm the authors' statistical operator or explicitly approve an adapted baseline. |
| DGG | Six two-branch dilated gates | Same topology with a chosen dilation schedule | Retain and disclose rates unless author settings become available. |
| FGDB | Eqs. 3–5 plus an extra path in Fig. 3 | Core equations with no post-fusion branch | Keep Eq. 5 as the declared baseline. A figure-based variant is feasible. |
| TFD | 927 people in the paper | 472 complete folder groups | Verify which release was supplied before assigning splits. |

## Reading the comparison

The primary source is [Zeng et al., IEEE TIP 34 (2025), pp. 1726–1736](https://doi.org/10.1109/TIP.2025.3548896), checked against the supplied PDF in `references/`, especially Figs. 2–3 and pp. 1729–1731. Only numbered equations below are from that paper. Other formulas express its diagrams or the executable code. The local `references/archi.png` describes the proposed extension. [PROJECT_PLAN.md lines 12–17, 37–45 and 51](../PROJECT_PLAN.md#L12-L17) resolve its simplifications. The portable ZIP excludes the source PDF and diagram.

**Common data flow.** Eq. (1) is $f_e=\mathrm{Encoder}(Y_s)$ with $Y_s$ the stage input in that sentence. The text gives $f_m=\mathrm{DGG}(f_e^3)$. Eq. (2) prints

$$
f_d^i=\begin{cases}
\mathrm{Decoder}(\mathrm{FGDB}(f_m,f_{ST}^i)) & i=1\\
\mathrm{Decoder}(\mathrm{FGDB}(f_d^i,f_{ST}^i)) & i=2,3.
\end{cases}
$$

The second line uses the same index on both sides. Section III.C explicitly gives the previous decoder feature as input. The implementation therefore sets $x_1=f_m$ and $x_{i+1}=\mathrm{Up}_i(\mathrm{ResGroup}_i(\mathrm{FGDB}_i(x_i,T_i)))$. Each group has three residual blocks. Each upsampler is a 4×4 stride-2, padding-1 transposed convolution followed by ReLU. A 3×3 RGB head and tanh finish the stage. One STG instance is reused across stages. See [mstg/models.py lines 10–47](../mstg/models.py#L10-L47), [114–154](../mstg/models.py#L114-L154) and [175–193](../mstg/models.py#L175-L193). Widths and kernel choices below are implementation defaults where unspecified by the paper.

## 1. FSTMM — what the statistical operator actually computes

Section III.B gives the order of operations and cites [26]. It supplies **no numbered internal equation, layer list or definitive mapping from [26]**. The most specific transcription justified by the text is

$$
U=\mathrm{Cat}_{c}(S(F_1),S(F_2),S(F_3)),\quad T=\mathcal{S}_{[26]}(U),\quad f_{ST}^i=R_i(T).
$$

$S$ samples to a common size and $R_i$ matches the decoder. The unresolved part is $\mathcal{S}_{[26]}$. [Zhu et al., CVPR 2021, §§3.1–3.4](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhu_Learning_Statistical_Texture_for_Semantic_Segmentation_CVPR_2021_paper.pdf#page=3) describe a quantization and counting operator (QCO). Its 1-D form computes cosine similarity to the global mean feature, assigns values to levels and normalizes counts. The 2-D form counts neighboring level pairs. Their segmentation network uses a texture enhancement module followed by pyramid texture feature extraction. Zeng does not say which of these stages were transferred, their settings or how they return a dense face feature map.

| Operation | Zeng et al. | Repository at 256×256 | Why this choice matters |
|---|---|---|---|
| Inputs | Sample all encoder levels and concatenate | 64×128², 128×64², 256×32² → 448×32² by bilinear interpolation with `align_corners=False` | The deepest grid limits cost and aligns with the bottleneck. Fine edges can be lost before statistics are computed. |
| Channel mixing | Unspecified | Biased 1×1 projection from 448 to 64 channels | Bounds the cost of the next layers. Discarded information cannot be recovered by later resizing. |
| Statistical representation | Cites [26] | Per-channel 3×3 mean and population variance plus the original projected value | Simple differentiable fallback selected in [the plan, line 39](../PROJECT_PLAN.md#L39). No quantized histogram, co-occurrence counts or pyramid. |
| Refinement | Unspecified statistical refinement | Concatenate 192 channels, padded 3×3 convolution to 64, ReLU, padded 3×3 convolution to 64 | Learns spatial mixing while retaining one feature interface for all levels. |
| Guidance | Match each decoder level | Same map resized inside each FGDB to 32², 64², 128² | Satisfies the scale contract. Upsampling supplies no new independent fine-scale observations. |

[**mstg/models.py lines 46–69**](../mstg/models.py#L46-L69) implement `local_stats`, the only accepted mode. See also [lines 93–97](../mstg/models.py#L93-L97), [140–154](../mstg/models.py#L140-L154) and [configs/base.yaml lines 6–14](../configs/base.yaml#L6-L14). With $Z=C_{1\times1}(U)$, let $N_p$ be the valid positions in a 3×3 window centered at $p$. For each channel,

$$
\mu_p=\frac{\sum_{q\in N_p}Z_q}{|N_p|},\qquad
v_p=\max\left(0,\frac{\sum_{q\in N_p} Z_q^2}{|N_p|}-\mu_p^2\right).
$$

$$
T=C_{3\times3}^{64\to64}\left(\mathrm{ReLU}\left(C_{3\times3}^{192\to64}([Z,\mu,v])\right)\right),\qquad T_i=R_i(T).
$$

Valid counts are 4 at corners, 6 at edges and 9 inside. Excluding padding avoids treating the image boundary as observed zeros. FP32 moments and the clamp limit cancellation and negative roundoff.

**Why this gap is substantive.** Compare windows with center zero. One has a +1, a −1 and seven zeros. Another has four +0.5, four −0.5 and one zero. Both give the same center tuple $(0,0,2/9)$, yet their histograms differ. Rearranging neighbors can also change co-occurrences without changing moments. The convolutions can still use neighboring $Z$ values. They have no explicit count representation. Texture drives both deformation and gating at all three scales, so weaker cues could affect eye edges, mouth shape and identity at steep pitch, or accumulate across stages. Local moments could also prove adequate. The direction and magnitude require paired evaluation.

**Decision and cost.** The paper alone cannot settle the operator. Ask for the authors' FSTMM definition, input scale, QCO variant, bin count, region sizes, channel widths and output projection. Using [26] to build a QCO variant is more faithful to the citation and remains an adaptation. It is a substantial change inside FSTMM, with no required change to the generator interface if the output stays 64×32×32. For batch one the present 192×32×32 FP32 refinement input is 0.75 MiB. A dense $L$-level encoding uses $HWL$ entries and a pair table uses $L^2$ per region, before gradients and intermediate tensors. Extra compute is likely. Peak memory and the need for a larger GPU are unknown. Requalify a changed model.

For an independent comparison, keep this operator identical in baseline and proposed models. If testing the citation-based variant, vary only FSTMM first, hold split, seed, schedule and losses fixed, and compare validation results by pitch before locking the protocol. A gain on the current baseline supports a claim about that baseline only.

## 2. DGG — verified topology, unknown rates

The unnumbered relation $f_m=\mathrm{DGG}(f_e^3)$ appears after Eq. (1). Fig. 3 shows two dilated convolutions from the same input, with sigmoid and ReLU outputs multiplied elementwise. Section IV.A.2 specifies six blocks. Expressed as a recurrence for both the figure and code,

$$
h_0=F_3,\quad h_j=\mathrm{ReLU}(D_j^f(h_{j-1}))\odot\sigma(D_j^g(h_{j-1})),\quad j=1,\ldots,6,\quad f_m=h_6.
$$

| Operation | Paper | Implementation |
|---|---|---|
| Bridge | Six successive gated blocks | Six independent pairs of convolutions operating on 256×32×32 |
| Branches | DConv → ReLU and DConv → sigmoid, multiply | Two separate biased 3×3 convolutions, stride 1, both with dilation and padding $d_j$, same activations and product |
| Context | No per-block rates, kernel sizes or widths given for this stack | $d=(1,2,4,8,4,2)$, fixed width, no normalization or residual branch |

See [mstg/models.py lines 10–11](../mstg/models.py#L10-L11), [72–79](../mstg/models.py#L72-L79), [127–153](../mstg/models.py#L127-L153) and [configs/base.yaml line 11](../configs/base.yaml#L11). [Yu and Koltun, ref. 33](https://arxiv.org/abs/1511.07122) motivate context aggregation with dilation. Their work does not establish the rates of this six-gate face network.

**Decision and cost.** Equal padding preserves alignment for multiplication. Expanding then contracting dilation mixes wider context and finer neighborhoods without resizing. The maximum theoretical span through this stack is $1+2\sum d_j=43$ bottleneck positions per axis, including padding on a 32-wide map. Other schedules can change boundary effects, sampling gaps and long-range facial geometry. The figure supports the implemented nonlinearities. There is no evidence for a better specific schedule. Retain and disclose it. Author-confirmed rates would be a YAML edit with unchanged parameter count and activation shapes. Runtime or workspace can still vary. No larger GPU is implied.

## 3. FGDB — equation and figure differ

Section III.C.1, pp. 1729–1730, defines a 3×3 grid $R=\{-1,0,1\}^2$, $K=9$, stride 1 and two offsets for each point. The published equations, with $\odot$ denoting elementwise multiplication, are

$$
f_{\mathrm{DCN}}(p_0^i)=\sum_{k=1}^{K}\omega(p_k^i) f_d(p_0^i+p_k^i+\Delta p_k^i). \tag{3}
$$

$$
f_d(p)=\sum_q G(q,p)f_d(q)=\sum_q g(q_x,p_x)g(q_y,p_y)f_d(q),\quad g(a,b)=\max(0,1-|a-b|). \tag{4}
$$

$$
f_{\mathrm{FGDB}}=f_d+\sigma(\mathrm{Conv}(f_{ST}))\odot f_{\mathrm{DCN}}. \tag{5}
$$

| Operation | Paper | Implementation |
|---|---|---|
| Displacements | Texture convolution supplies $2K=18$ offsets per position | $\Delta=C^{64\to18}_{3\times3}(T_i)$ with zero-initialized weights and bias |
| Warp | Eqs. 3–4, fractional sampling | $V=\mathrm{DeformConv2d}_{C\to C}(x,\Delta)$ via torchvision, 3×3, padding 1, stride 1, no modulation mask |
| Gate and bypass | Eq. 5 gates only the warped term | $A=\sigma(C^{64\to C}_{3\times3}(T_i))$, $r=x+A\odot V$ |
| Output | Eq. 5 ends at $r$. Fig. 3 also draws a third texture convolution into Cat + Conv after addition | Returns $r$ directly to the residual group. No direct post-addition texture path. |

See [mstg/models.py lines 82–97](../mstg/models.py#L82-L97) and [100–124](../mstg/models.py#L100-L124). Convolution heads use shape-preserving 3×3 kernels to exploit local context. Biases use library defaults, including a DCN bias absent from the written sum. Zero offsets start on the ordinary convolution grid. This does not make the entire FGDB an identity. FP32 sampling and gating reduce precision risk. In the baseline $x=f_d$. Only the proposed conditioned model substitutes $x=(1+\gamma_i)f_d+\beta_i$ on both paths. Each level has its own zero-final-layer 4→64→2C MLP. The estimator runs once on the original input. The simplified project diagram does not override Eq. 5 or the plan's four inputs.

**Decision and cost.** The explicit equation provides a complete output and avoids inventing the extra branch's channel counts and kernels. Its omission could reduce texture detail transfer or prevent unwanted copying of tilted features. Eq. 5 fidelity is strong for the core operation. Figure-level equivalence remains unresolved. A closer reading of the drawing would implement $y=C_{\mathrm{merge}}([r,C_{\mathrm{tex}}(T_i)])$. Ask the authors whether it was active and for its dimensions. This is a local architecture change at each level, requiring new weights and qualification. For illustration only, biased 3×3 maps $64\to C$ and $2C\to C$ for $C=256,128,64$ add 1,807,232 parameters shared across stages. Concatenations total 14 MiB of FP32 tensor data per single-image stage across levels. This is neither peak memory nor a prediction of A4000 fit.

## 4. Which TFD data do we have?

| Evidence | What it establishes |
|---|---|
| [Zeng et al., §IV.A.1, p. 1731](https://doi.org/10.1109/TIP.2025.3548896) | 927 people × six angles = 5,562 views. Random split of 800 train and 127 test. |
| [TFD project README, Data Statistics](https://github.com/huang1204510135/DFD/blob/master/README.md#data-statistics-continually-updated) | The publisher lists **927 + 472** identities and **5,562 + 2,832** images. The second pair matches both local counts. |
| [Wang et al., IEEE ICIP 2021 abstract](https://resourcecenter.ieee.org/conferences/icip-2021/spsicip21vid585) | Reports 11,124 images for 927 subjects. The different image count makes release identification important. The MSTG experiment specifically uses six views per person. |
| Local recheck | `.venv\Scripts\python.exe -m mstg inspect --root dataset/temp_face --out .local/fidelity-check` exited 0. All 2,832 images were 640×480 RGB. Independent directory enumeration found exactly 472 consecutive numeric folders, each with one JPEG at 0°, 15°, 30°, 45°, 60° and 75°. |

[Inventory and split code, mstg/data.py lines 37–178](../mstg/data.py#L37-L178) limits folders only in fixture mode. This check used the default non-fixture mode. The [prior hash check](pretraining_audit.md#L41) found no repeated files or decoded images. Folder uniqueness cannot establish unique people. Only `temp_face` is present under `dataset`. No original 927-person root, release manifest, official test list, `8.zip` or `mstg_data.zip` was found in the supplied workspace.

**Most plausible explanation.** The supplied data may be the additional 472-person collection. The public counts alone cannot tie that collection to this directory or prove disjoint identities. The arithmetic difference of 455 people and 2,730 views is a size difference. It does **not** establish that 455 specific folders were lost. If this is a separate collection, the entire original cohort may be absent.

**Resolution.** Obtain the authorized original release inventory, archive checksums or custodian mapping, identity correspondence across releases and any published split IDs. Compare locally before combining or splitting. Do not fill gaps with unrelated images, duplicate folders or synthetic FFHQ-TF. [configs/base.yaml lines 4–8](../configs/base.yaml#L4-L8) specifies independent 720/80/127 at seed 42, holding out 80 for validation. Even at 927, this cannot establish the paper's exact split. If only 472 are authorized, approve a separate subject-disjoint protocol and report it as a different cohort. Keep the existing count check.

## 5. RTX A4000 operator card — qualification only

Use Windows PowerShell, Python 3.11 x64 with the launcher and Tcl/Tk, a compatible NVIDIA driver, and a private writable directory. Keep one session open. Execute the blocks separately and **stop after any error**. Only use approved weights and data. These FP32 benchmarks perform real temporary optimizer updates without saving training checkpoints. Do not launch a research phase.

### A. Verify and set up

Start in a fresh directory containing the supplied ZIP and checksum. The setup installs torch 2.7.1+cu126 and torchvision 0.22.1+cu126, checks dependencies, runs CUDA DCN backward and executes pytest. The weights command needs internet on a fresh machine.

~~~powershell
$zip = ".\MSTG-GAN-source.zip"
$expected = ((Get-Content .\MSTG-GAN-source.sha256 -Raw) -split '\s+')[0]
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected) { throw "ZIP checksum mismatch" }
Expand-Archive -LiteralPath $zip -DestinationPath .
Set-Location .\MSTG-GAN
$ret = "outputs\qualification-return-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Path $ret -Force -ErrorAction Stop | Out-Null
$expected | Set-Content "$ret\source-sha256.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv | Tee-Object "$ret\gpu.txt"
if ($LASTEXITCODE -ne 0) { throw "GPU query failed" }
~~~

Confirm the RTX A4000 with about 16 GB and sufficient free memory. Close competing GPU jobs. If several GPUs are visible, ensure the selected CUDA device is the A4000 before continuing.

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 cuda
if ($LASTEXITCODE -ne 0) { throw "Setup or tests failed" }
"CUDA setup and pytest exited 0" | Set-Content "$ret\setup-status.txt"
$py = ".\.venv\Scripts\python.exe"
& $py -m mstg env | Tee-Object "$ret\env.txt"
if ($LASTEXITCODE -ne 0) { throw "CUDA or DCN failed" }
& $py -m mstg weights
if ($LASTEXITCODE -ne 0) { throw "Weight installation failed" }
& $py -m mstg check | Tee-Object "$ret\check.txt"
if ($LASTEXITCODE -ne 0) { throw "Preflight failed" }
~~~

Verify the selected device, DCN forward/backward, identity, pose and heat input gradients, and evaluation networks. Stop here if no data are approved.

### B. Available now if eight groups are authorized

[configs/qualification.yaml lines 1–6](../configs/qualification.yaml#L1-L6) selects folders 1 through 8, uses 6/1/1 and blocks research phases. Use the approved parent of those folders. This checks the full-width model with real weights.

~~~powershell
$sample = Read-Host "Approved parent of subject folders 1 through 8"
$cfg = "configs/qualification.yaml"
& $py -m mstg prepare --config $cfg --root $sample
if ($LASTEXITCODE -ne 0) { throw "Sample preparation failed" }
& $py -m mstg review --config $cfg --root $sample
if ($LASTEXITCODE -ne 0) { throw "Sample review failed" }
~~~

Review all six views per group. Correct the center and size, click **Accept six and next** for every usable group, then close the editor. Stop if any group is unresolved. Approval accepts all pending boxes.

~~~powershell
& $py -m mstg prepare --config $cfg --root $sample --approve-crops
if ($LASTEXITCODE -ne 0) { throw "Sample approval failed" }
& $py -m mstg benchmark --config $cfg --root $sample --steps 3
if ($LASTEXITCODE -ne 0) { throw "Sample benchmark failed" }
Copy-Item outputs\qualification\benchmark.json "$ret\fixture-3.json" -ErrorAction Stop
~~~

**Stop here with the current collection.** This smoke test alone cannot qualify production throughput.

### C. Only after the authorized 927-person root and default independent split are approved

If the official IDs or a different split are required, obtain the approved configuration first. The commands below assume the unchanged default `configs/a4000.yaml` and a fresh output directory.

~~~powershell
$root = Read-Host "Authorized full tilt_face parent directory"
& $py -m mstg inspect --root $root | Tee-Object "$ret\inventory-summary.txt"
if ($LASTEXITCODE -ne 0) { throw "Inventory failed" }
$inv = Get-Content "$ret\inventory-summary.txt" -Raw | ConvertFrom-Json
if ($inv.subjects -ne 927 -or $inv.images -ne 5562) { throw "Wrong collection" }
& $py -m mstg prepare --root $root
if ($LASTEXITCODE -ne 0) { throw "Preparation failed" }
& $py -m mstg review --root $root
if ($LASTEXITCODE -ne 0) { throw "Review failed" }
~~~

Review and save every group as in B. Stop for unresolved crops, exclusions affecting counts or a split mismatch. Only after completing the review, run the following.

~~~powershell
& $py -m mstg prepare --root $root --approve-crops
if ($LASTEXITCODE -ne 0) { throw "Approval failed" }
& $py -m mstg benchmark --root $root --steps 3
if ($LASTEXITCODE -ne 0) { throw "Full-data smoke failed" }
Copy-Item outputs\a4000\benchmark.json "$ret\full-3.json" -ErrorAction Stop
~~~

Check the short run for five-stage coverage, zero skipped updates and memory headroom before proceeding.

~~~powershell
& $py -m mstg benchmark --root $root --steps 100
if ($LASTEXITCODE -ne 0) { throw "Qualification failed" }
Copy-Item outputs\a4000\benchmark.json "$ret\full-100.json" -ErrorAction Stop
Get-ChildItem -LiteralPath $ret -Name
~~~

[**mstg/training.py lines 257–311**](../mstg/training.py#L257-L311) saves one `benchmark.json` per profile. The copies preserve both measured windows. Each run has five additional warmup windows. [configs/base.yaml lines 13–15, 44 and 49–50](../configs/base.yaml#L13-L15) use FP32, recomputation, batch one and accumulation of two. [mstg/__main__.py lines 22–59 and 92–105](../mstg/__main__.py#L22-L59) define the checks and CLI safeguards.

### Return only the following files from the timestamped folder

| Completed step | Files to return |
|---|---|
| A | `source-sha256.txt`, `gpu.txt`, `setup-status.txt`, `env.txt`, `check.txt` |
| B, if run | `fixture-3.json` |
| C, when authorized | `inventory-summary.txt`, `full-3.json`, `full-100.json` |
| Failure | Available files above plus `failure.txt` with the failed command, exit status and redacted error or OOM summary. Never pass off a previous JSON as a fresh result. |

Confirm exit 0, correct GPU and FP32, no nonfinite errors, `skipped_updates.G` and `.D` both zero, positive five-stage count in smoke, all five `stage_counts` positive over 100 windows and adequate memory headroom. Compare manifest digests between the two full runs. Preserve `mean_s`, `samples_s`, `peak_mb` and `reserved_mb` in the JSON. These are performance and execution checks. The JSON contains no per-loss gradient history or accuracy evidence. Review files for local paths and identifiers before sending. Keep faces, review sheets, manifests, weights and checkpoints private. Stop after qualification.
