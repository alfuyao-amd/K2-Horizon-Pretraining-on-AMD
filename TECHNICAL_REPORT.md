# K2 Horizon pretraining on AMD Instinct GPUs · Engineering report

**Measurements from 14–18 December 2026, independent checks on 21 December and 36B queue experiments on 23 December**

Six K2 Horizon checkpoints completed training updates in Primus. The native xLLM loop also ran on ROCm for 7B, 36B and 375B. Two additional 7B integrations let a user keep one framework's entry point while selecting the other for execution. The [Level 1 runbook](REPRODUCE.md) supplies the pinned Git bases, package verification, staging, launch commands, output locations and checks.

[Choose a run](README.md#recipes) · [Independent checks](#repeat) · [Metrics](#metrics) · [Find the code](#source-map) · [Dense](#dense) · [36B](#mova) · [375B](#pipeline) · [xLLM](#native) · [Integrations](#bridges) · [MI325X and MI300X](#gfx942)

The tables give the measured configurations. The accompanying implementation notes explain which data transfers, kernel launches or repeated computations changed. Paths refer to the restored repositories unless marked as kit files. Measurement labels identify historical tests. Where only a final implementation is supplied, the earlier values are comparison points, not separately selectable recipes.

## 1. What an engineer can demonstrate

| Question | Evidence | Limit |
|---|---|---|
| Does the native loop update real model weights? | The 7B xLLM check completed three optimizer updates on one MI355X. | The check uses one fixed passage. See [the numerical results](#native-smoke). |
| How far did one GPU go? | Primus 7B at 8,192 tokens went from 10,561 to **20,287 tokens/s**. | Repeated text, short windows, several changes and device allocations. |
| Can 36B reproduce the original 9,985.90 tokens/s/GPU? | A [dedicated compute stream](#mova-isolation) yielded **10,019.96 and 10,025.68 tokens/s/GPU** on two hosts, each with eight GPUs. | Two launches per host, synthetic ordinary-token inputs. The small margin above the reference does not establish a new performance ceiling. |
| Does distributed training work? | Primus 375B at 512 tokens went from 32,967 to **92,773 targets/s** across 32 GPUs, **2.81×** the initial rate. At 8,192 tokens the measured rate was **74,517.99 targets/s** (2,328.69 per GPU, 15.66% MFU). | Two independent windows per endpoint. Sequence length, batch and recomputation differ between the two workloads. |
| Can either framework call the other? | Both 7B prototypes performed updates on one GPU and crossed 40% model FLOP utilization on eight. | Their batches, execution paths and checks differ. Neither adapter exposes all options of both frameworks. |

### Provenance and scope

Sections 1–7 cover measured MI355X runs. [Single-GPU 7B instructions](REPRODUCE.md#gfx942) also cover MI325X and MI300X. The kit restores selected measured recipes from incremental Git bundles. Its source, CPU and record checks can catch staging errors. The 21 December checks covered selected one-, four- and eight-GPU paths. Four-node training results remain historical. Historical ablations are documented here even when the kit ships only the selected endpoint. See the [source identities](PORTING.md#identity) for the exact delivered revisions.

All runs start from published model weights and create optimizer state. They do not restore a pretraining optimizer or prove loss convergence, quality on unseen data, production scaling, or performance on another GPU generation. Most inputs deliberately trade diversity for repeatability. The documented branch tips include the selected training configurations. Prior experiments are identified by their measurement labels, which are distinct from Git revisions.

<a id="repeat"></a>
### Independent MI355X checks · 21 December 2026

The repeat tests used an earlier package with the same training code and pinned public checkpoints. The 32B results distinguish rescoring saved logs from a new run with the revised scorer. The queue diagnostic below used a separate launcher setting. These runs test the selected workloads. They do not repeat the development experiments below. Compare like sequence lengths, batch sizes and device counts. The rates are observations on a separate system. The [runbook](REPRODUCE.md#containers) identifies the public images and the [dense setup](REPRODUCE.md#dense-storage) specifies local scratch storage.

| Workload | Repeat result | Interpretation |
|---|---|---|
| Primus dense, 8K, one GPU | 0.9B **88,102.75**, 3.7B **29,641.96**, 7B **20,177.81** tokens/s | +1.35%, +2.00% and −0.54% versus the earlier measurements. The first windows overlapped on separate GPUs of one host. 0.9B and 7B each had a second window. |
| Primus 32B, 8K, four GPUs | Two 15-step training runs completed. Rescoring their saved logs gave **3,534.78** and **3,548.50** tokens/s/GPU. A fresh 15-step run with the corrected scorer gave **3,545.48** tokens/s/GPU. | The original scoring command failed in both runs. The [revised scorer](REPRODUCE.md#dense-variants) read completion from rank 0 and timing from rank 3. The new run passed the launcher and scorer with 327,680 timed targets in 23.1055 s across four GPUs. |
| Primus 36B, 8K, eight GPUs | **8,705.13 → 8,863.22 tokens/s/GPU**, +1.82% for R143 | Control drift was 0.345%. The paired gain exceeded 1%, while the candidate ran 11.24% below the earlier 9,985.90. The [queue experiment](#queues) narrows the gap. |
| Native xLLM, 512 | 7B passed three updates on one GPU. Two eight-GPU timing windows yielded **173,522.59 targets/s** across the node, 41.62% MFU. 36B passed three updates on eight GPUs. | 7B timed 7,864,320 targets in 45.321593 seconds. The 36B check establishes function only. |
| 7B integrations, 512, eight GPUs | B went from 131,546.5 to 172,112.2 targets/s per node. C at batch 48 per rank gave 173,898.7 and 173,950.1 across the node. | B improved 30.84% on the same devices. C used the PyTorch 2.15 image and varied 0.03% on restart. |
| 375B | The single-GPU prefix matched in both frameworks. Primus reproduced the exact 8K reference file on eight GPUs with PyTorch 2.15. | The PyTorch 2.16 image failed the 8K digest twice. The full 32-GPU training experiment was outside the repeat allocation. |

For R143, the control–candidate–candidate–control windows took 301.657561, 295.817289, 295.715145 and 300.617090 seconds. Each contained 40 timed updates after two warmups. Pool both windows of each configuration by dividing 41,943,040 targets by their combined time and by eight GPUs. The independent reference matched 31/32 top predictions. The control and candidate passed the numerical and communication checks. The [earlier tuning results](#mova) use their own contemporaneous controls.

<a id="source-map"></a>
### Where to find the implementation

After [setup](REPRODUCE.md#setup), look under `work/Primus/` or `work/xllm/` from the repository root. Paths below are relative to these restored roots. See [the pinned revisions](PORTING.md#identity) and [runtime requirements](REPRODUCE.md#runtime).

| Target and run guide | Entry point | Implementation or verifier |
|---|---|---|
| xLLM [7B check](REPRODUCE.md#native) · [eight-GPU performance](REPRODUCE.md#native-perf) | `rocm/k2/replay.py` | `rocm/k2/score.py` and `rocm/k2/variants/7b-tuned/case.sh` |
| xLLM [36B and 375B](REPRODUCE.md#native-sparse) | `rocm/k2/run.sh` | `rocm/k2/variants/36b/load_hf.py` and `rocm/k2/variants/375b-pp/train.py` |
| Primus [dense models](REPRODUCE.md#primus-dense) | `examples/megatron/k2_horizon/train.sh` | `examples/megatron/k2_horizon/measure.py` |
| Primus [36B MoVA](REPRODUCE.md#mova) | `examples/mova_fsdp/train.sh` | `examples/mova_fsdp/measure.py` |
| Primus [36B dedicated compute stream](REPRODUCE.md#mova-isolation) | [Kit runner](mova36-isolation/run.py) | [Staged changes](mova36-isolation/isolation.patch) and [queue and timing checks](mova36-isolation/check.py) |
| Primus [375B pipeline](REPRODUCE.md#pipeline) | `examples/k2_pipeline/train.sh` | `examples/k2_pipeline/measure.py` and `examples/k2_pipeline/k2_identity.py` |
| Primus [7B integrations](REPRODUCE.md#bridges) | `examples/k2_bridges/run.py` | `examples/k2_bridges/verify.py` |

The [MI325X and MI300X adapter](REPRODUCE.md#gfx942) is in the pretraining kit at [gfx942/train_7b.sh](gfx942/train_7b.sh).

<a id="metrics"></a>
### How to read the results

- **Function.** Verify the complete weight mapping, finite forward loss and gradients, actual optimizer updates and completion on every expected rank. Check each recipe's own verifier and exclusions. A successful process alone is insufficient.
- **Numerics.** Prefix checks compare pre-update logits or loss with a reference on the same input. Matching top-1 token IDs can coexist with materially different logits, gradients or later updates. Test the proposed input and optimizer before extending a short run.
- **Rate.** Divide total valid predicted positions by synchronized timed seconds. Pool repeats by summing positions and time separately. Divide by the number of GPUs only for per-device rates. Count one logical batch per optimizer update, once across replicas and pipeline stages. Timing excludes preparation and warmups. A 4+10 window means four warmups followed by ten timed updates.
- **Gains.** Calculate `100 × (candidate / control − 1)`. A same-node pair reruns the control on the candidate hardware. A stage-to-stage gain may also reflect placement, recomputation, batch shape or several kernels. Do not add percentages or attribute a combined change to a single operation.
- **MFU.** Model FLOP utilization is `100 × targets/s × useful FLOPs per target / (GPU count × peak FLOPs/s)`. The MI355X 7B and 375B summaries use nominal BF16 peak of 2,516.6 TFLOP/s per MI355X. The 7B calculation uses 48,292,041,216 useful FLOPs per target at S=512. The 375B calculation uses 151,935,115,776 at S=512 and 169,205,162,496 at S=8,192. This excludes redundant compute from the numerator. MFU depends on the formula, precision and workload.

**Notation.** S denotes sequence length, GBS global batch in sequences per update, and MBS microbatch per data-parallel rank. PP and EP count pipeline and expert partitions. FSDP2 shards model state among data-parallel workers. In the backward pass dX, dY and dW denote input, output and weight gradients. CE denotes cross-entropy.

## 2. How to reproduce a measurement

Use [Level 1](REPRODUCE.md) to replay the selected implementation. For each result, save the repository and framework revisions, GPU count and model, container digest, input checks, configuration and logs from every rank. Verify the number of optimizer updates first. Compare rates only after the reference, finite-gradient and timing checks for that workload pass.

For a controlled change, keep the checkpoint, sequence length, global batch, device assignment and measurement window fixed. Rerun both variants on the same devices. For the 36B test, distinguish the within-launch implementation comparison from a change to the queue limit across launches. For 375B, report each cold start before pooling the two windows. [Level 2](PORTING.md) reconstructs the code one patch at a time.

<a id="dense"></a>
## 3. Primus dense training at 8,192 tokens

[Run dense training](REPRODUCE.md#primus-dense) · [Other sizes](REPRODUCE.md#dense-variants)

### Mapping and correctness

The Megatron builder maps released attention and feed-forward weights, applies four-group RMS normalization, respects the checkpoint's rotary embedding settings and keeps the input and output vocabulary tables separate. For 7B this means 36 transformer blocks, 32 query heads, eight KV heads, a hidden dimension of 4,096 and rotary base 10,000,000. The two 250,624-row vocabulary matrices account for the difference between the 7B backbone label and 8,999,178,240 total parameters. The 0.9B variant has 64-wide heads and a distinct rotary scaling recipe. The 32B configuration needs four-way FSDP2 with resharding.

All four dense models used official BF16 weights, a fixed sequence of repeated text shifted for next-token prediction, and Adam updates. Separate early short-input checks found 128/128 and 126/128 matching top-1 positions for 7B and 32B. These checks do not certify later optimized kernels. The 8K run requires 15 updates, no skipped steps or non-finite values and a complete timing window after five warmups.

### What changed

The first fused group combines RMSNorm, SwiGLU and tiled full-vocabulary CE, reducing memory traffic and intermediate storage. Packed QKV and rotary kernels avoid extra tensor rearrangements. Attention backward benefits depend on head width. The final 0.9B path computes dK/dV with FlyDSL and dQ with Triton. The other endpoints use AITER grouped attention. Each rate below is **per GPU**, with the named control. “Paired” means the allocation was fixed.

| Model | GPUs | GBS | Start to end | Change | Start tokens/s/GPU | End tokens/s/GPU | Delta |
|---|---:|---:|---|---|---:|---:|---:|
| 7B | 1 | 8 | p002 to t001 | Fused group, disable full recomputation | 10,560.66 | 14,966.21 | +41.72% |
| 7B | 1 | 8 | t001 to r002 | Fuse QKV split and RoPE on Q/K | 14,966.21 | 15,395.24 | +2.87% |
| 7B | 1 | 8 | r002 to c010+c012 | AITER FAV3 grouped forward/backward | 15,395.24 | 20,286.61 | +31.77% |
| 3.7B | 1 | 8 | p004 to t004 | Fused group | 17,122.49 | 19,247.61 | +12.41% |
| 3.7B | 1 | 8 | t004 to r003 | Microbatch 1 to 2 | 19,247.61 | 20,102.57 | +4.44% |
| 3.7B | 1 | 8 | r003 to r010 | Packed RoPE | 20,102.57 | 21,182.74 | +5.37% |
| 3.7B | 1 | 8 | r010 to c014 | AITER FAV3 grouped forward/backward | 21,182.74 | 29,061.63 | +37.19% |
| 32B | 4 | 4 | p005 to t002 | Fused group and recompute first 24 layers, paired | 2,256.66 | 2,980.83 | +32.09% |
| 32B | 4 | 4 | t002 to c015 | AITER FAV3 grouped forward/backward | 2,980.83 | 3,513.68 | +17.88% |
| 0.9B | 1 | 32 | p001 to t003 | Fused group and microbatch 2 to 4 | 61,132.62 | 79,133.27 | +29.45% |
| 0.9B | 1 | 32 | t003 to r011 | Packed RoPE | 79,133.27 | 82,560.62 | +4.33% |
| 0.9B | 1 | 32 | r011 to d64005 | Native head width 64, Triton forward and FAV3 backward | 82,560.62 | 85,093.45 | +3.07% |
| 0.9B | 1 | 32 | fly010+013 to fly011+012 | FlyDSL f128p8 dK/dV and Triton dQ, paired | 83,576.51 | 86,287.21 | +3.24% |
| 0.9B | 1 | 32 | jg010+015 | Repeat of split backward with default GEMM on another allocation | - | 86,931.61 | - |

### How the dense kernels changed

**Normalization, gating and loss.** The baseline executes separate tensor operations for grouped normalization, the SiLU gate and the vocabulary loss. In `k2_fused.py`, `GroupNormFn` computes a reciprocal RMS per group and keeps it for backward. `SwiGLUFn` evaluates SiLU and the product together and computes both input gradients in its backward kernel. In `k2_ce.py`, each tile computes its maximum and exponential sum in FP32. A second reduction combines the tiles, subtracts the target logit and saves row statistics. Backward reconstructs the probability gradient from those statistics. This avoids retaining a separate full-size probability tensor while keeping every vocabulary class in the loss. The first four model comparisons below measure the combination.

| Model and step | Additional change and trade-off | Observed increase per GPU |
|---|---|---:|
| 7B · p002 → t001 | Removed full-layer recomputation. Retaining activations uses more memory but eliminates replay of the forward path during backward. Microbatch 1, eight accumulation steps. | +4,405.55 tokens/s (+41.72%) |
| 3.7B · p004 → t004 | Applied the fused operations at microbatch 1. This is the closest comparison for the group alone. Individual kernel contributions were not timed separately. | +2,125.12 (+12.41%) |
| 32B · p005 → t002 | On four sharded ranks, kept checkpointing for the first 24 layers and retained later activations. This reduces repeated work within the memory available after parameter all-gathers. The comparison used a fixed allocation. | +724.17 (+32.09%) |
| 0.9B · p001 → t003 | Increased local batch 2 → 4, reducing microbatches per update from 16 to 8. Each launch processes more rows with fewer launches per update. | +18,000.65 (+29.45%) |

**Batch shape at fixed work.** For 3.7B, t004 → r003 increased the local microbatch from one to two sequences. Four accumulated microbatches replaced eight, keeping 65,536 targets per update. Larger matrices and fewer invocations raised throughput by **854.96 tokens/s/GPU (+4.44%)**. Check the model-specific settings in `examples/megatron/k2_horizon/train.sh`. A larger microbatch also increases the live activation footprint.

**Packed rotary embedding.** Previously the attention path separated projected queries, keys and values and rotated Q and K in additional operations. `k2_rope.py` uses `_SplitRoPE` to read the packed projection once, rotate Q/K pairs and write V without rotation. Backward handles the inverse rotation as it assembles the packed gradient. This removes separate layout and elementwise passes. At fixed global batch the observed increases were **429.03 tokens/s/GPU** on 7B (+2.87%), **1,080.17** on 3.7B (+5.37%) and **3,427.35** on 0.9B (+4.33%). The 0.9B implementation has its own rotary tables in `variants/0.9B/k2_rope.py`. The 32B route keeps the earlier implementation because this change slowed that model.

**128-wide attention heads.** The next comparison replaces the earlier attention dispatch with AITER's grouped causal BF16 training path. `k2_aiter_group.py` presents 7B tensors in token, head, dimension order with separate Q, K and V buffers. The launch passes sequence offsets and retains FP32 log-sum-exp statistics for backward. `variants/shared/k2_family_group.py` preserves the boundary of every independent sequence in the other configurations. These specialized forward and backward kernels increased the 7B rate by **4,891.37 tokens/s/GPU (+31.77%)**, 3.7B by **7,878.89 (+37.19%)** and 32B by **532.85 (+17.88%)**. Check the actual grouped backward dispatch with the supplied probes. A working fallback may execute different kernels.

**64-wide attention heads.** The 0.9B path kept the original width. `variants/0.9B/k2_group64.py` paired an AITER Triton forward pass with grouped FAV3 backward. This avoided the extra lanes of a padded width-128 operation and gained **2,532.83 tokens/s/GPU (+3.07%)** over the packed-rotary stage. The next experiment used its own same-allocation control. In `variants/0.9B/custom_bwd.py`, Triton computes row statistics and dQ while FlyDSL computes dK and dV for the shared key/value heads. The split lets the query and key/value kernels use different work assignments. The paired result gained **2,710.70 (+3.24%)**. The later **86,931.61** result used the same split with default matrix multiplication. Placement changed, so the difference from 86,287.21 is a repeat observation.

Paths beginning with `variants/` in this section are relative to `examples/megatron/k2_horizon/`. Other kernel filenames refer to `primus/backends/megatron/k2_horizon/`.

Across the original and final windows, 0.9B gained **42.20%**, 3.7B **69.73%**, 7B **92.10%** and 32B **55.70%**. For example, 7B pooled 1,310,720 targets in 64.6101 seconds. The 3.7B and 32B final rates each come from one ten-step window. The 0.9B remeasurement on a different allocation is a repeat of the final recipe. Padding 64-wide heads to 128 lost 11.29%, a combined dQ/dKV alternative lost 9.73% and 32B packed rotary lost 6.48%. These variants were excluded.

**Inspect in Primus.** Start with `examples/megatron/k2_horizon/train.sh` and `measure.py` there. Under `primus/backends/megatron/k2_horizon/` inspect `builder.py`, `k2_hf.py` and `k2_norm.py` for model mapping, then `k2_ce.py`, `k2_rope.py`, `k2_aiter_group.py` and `k2_fsdp.py` for the execution changes.

<a id="mova"></a>
## 4. Primus MoVA-36B-A4B at 8,192 tokens

[Run the 36B comparison](REPRODUCE.md#mova) · [Two-host queue isolation results](#mova-isolation)

### From a working route to a controlled comparison

In this model the first three layers are dense. The remaining 45 layers route the attention value projection to four of 64 experts and the feed-forward network to eight of 100. A generic MoE feed-forward implementation misses the value path. The Primus backend loads the 48-layer BF16 checkpoint, keeps router bias separate, shards shared and expert parameters, and schedules the two exchanges independently. The mapping covers 37,444,784,640 trainable parameters plus 7,380 router-bias values.



For the subsequent tests, run all eight MI355X devices on one node, GBS 64, with synthetic BPE token IDs. The selected layout uses MBS 8, EP 2, eight-way sharding for shared parameters and four-way sharding within each expert group. Use two warmups per window. The control and candidate each run twice. Read every row against its own control. Reproduce R143 when validating the shipped backend. The earlier rows describe how it was selected. Different allocations, caches and prior selections move the baseline.

| Experiment | Change | Steps/window | Control tokens/s/GPU | Candidate tokens/s/GPU | Paired change |
|---|---|---:|---:|---:|---:|
| R06 | Remap the attention grid, tile the loss, change recomputation and overlap communication | 80 | 6,574.37 | 7,408.70 | +12.69% |
| R11 | All-gather relay | 40 | 7,408.78 | 7,656.78 | +3.35% |
| R34 | Earlier Q, K and gate backward | 40 | 7,663.40 | 7,868.03 | +2.67% |
| R43 | Earlier FFN score reduction | 80 | 7,856.93 | 8,063.12 | +2.62% |
| R44 | Gate-up dX and attention dK/dV kernels | 80 | 7,951.28 | 8,160.14 | +2.63% |
| R49 | FFN weight-gradient layout | 40 | 8,246.41 | 8,468.47 | +2.69% |
| R63 | Prefetch and selective gate caching | 40 | 8,514.70 | 8,736.64 | +2.61% |
| R84 | Shared RoPE, earlier V score reduction, down dX and attention caching | 40 | 8,887.77 | 9,057.29 | +1.91% |
| R94 | Reschedule V backward communication | 40 | 9,001.46 | 9,242.67 | +2.68% |
| R99 | Fuse attention delta, compute V input gradients at the source and prefetch next-layer V | 40 | 8,932.47 | 9,285.44 | +3.95% |
| R114 | Pack the 768-wide down-projection weight gradient, 128 x 256 x 64 GEMM | 40 | 9,402.86 | 9,646.35 | +2.59% |
| R123 | Two-hop reduction of feed-forward input gradients | 40 | 9,624.65 | 9,795.11 | +1.77% |
| R143 | Segmented forward execution and joint gate and down-projection weight gradients | 40 | 9,766.21 | 9,985.90 | +2.25% |

In R11 the relay redistributes the all-gather work for value and feed-forward inputs. R34 and R43 move gradient or score operations earlier so independent work can overlap communication. R44 and R49 change the kernels and memory layout for reading gradient tiles. R63 caches selected gate results to avoid regenerating them, trading device memory for time. R84 shares rotary values and keeps more attention outputs available through backward.

### Why each change helped

The following code references are relative to `primus/backends/mova_fsdp/`. They locate the corresponding operations in the delivered trainer. The historical comparisons used earlier revisions. Only the selected R143 comparison has a complete replay entry point here. Each throughput pair below is in tokens/s/GPU. A measured difference belongs to the entire change tested against its own control.

**Early 8K experiments.** At TP2 and EP2, the implementation split the hidden dimension, dispatched work asynchronously and recomputed full layers. Increasing GBS from 4 to 64 changed the microbatch from 1 to 16 and raised the observed rate from 873 to 1,045. These short trials used different windows. The subsequent TP1 experiments removed the tensor split and kept two expert partitions. Within this layout, the team tested the following changes with two warmups and four timed updates per window. Treat these as screening evidence.

| Bottleneck and implementation | What the comparison measured |
|---|---|
| Attention backward dominated the 8K step. Keep the CK forward pass and split the backward pass into Triton query-gradient and key/value-gradient work (`fast_attn.py`). | 1,194 → 4,360 (+265.1%) against CK under TP1. The separate 512-token full-gradient relative L2 difference was 0.532%. This comparison does not isolate the earlier topology change. |
| The expert exchange blocked local work. Sort and count routes and build the inverse permutation before waiting for gathered inputs. Move FFN output reduction past the recalculation boundary, avoiding 45 redundant reduce-scatter operations per replay. | 4,360 → 4,544 (+4.22%) together. Deferring the wait alone gave +0.39% and rescheduling the reduction alone gave +3.71%. |
| Repeated parameter gathering and input regeneration consumed bandwidth. Retain sharded-model parameters after the forward pass and cache the inputs for reuse. | 4,570 → 4,789 (+4.80%). Peak allocation rose from 105.76 to 193.12 GiB, an important limit when trying the same approach on a smaller device. |
| Attention gradient blocks had avoidable masking and scheduling overhead. Use two warps for dQ and simplify masking for complete blocks. In a later test change dK/dV to two warps and 32-row tiles and reuse the V output. | The dQ comparison moved 4,785 → 5,043 (+5.38%). The second comparison already included the tuned dQ and moved 5,024 → 5,530 (+10.07%). |
| Overlap the down-projection weight gradient with the input-gradient exchange, retain attention outputs across 48 layers, fuse grouped RMSNorm pointwise operations and reduce expert slots in contiguous token blocks. | With ordinary synthetic BPE IDs and two 40-update windows per arm, this combined change moved 6,063 → 6,545 (+7.95%). |

**R06 · Remove redundant work during backward.** The configuration remapped the dQ and dK/dV grids, fused pointwise work into tiled cross-entropy and used two-hop output reduce-scatter. Activation recomputation omitted the V and FFN weighted merges whose outputs had no backward consumer. Rank-local tables supplied BF16 Softplus and SiLU values (`luts.py`), while the V output-gradient gather ran alongside dQ. Jointly these changes raised 6,574.37 to 7,408.70 (+12.69%) over two 80-update windows per arm. The earlier RMSNorm fusion was already present.

**R11 · Distribute input traffic.** V and FFN experts need activations from their paired GPU. Instead of a direct pairwise all-gather, `relay.py` stages those inputs over two hops using all eight GPUs while preserving the logical expert pairs. The R06 control and relay candidate measured 7,408.78 and 7,656.78 (+3.35%). The average update shortened by 286.52 ms with 0.031% control drift.

**R34 · Start projection gradients before V communication finishes.** After the V expert weight gradient, move the existing Q, K and gate projection dW and dX matrix multiplies into the wait for the V input-gradient sum (`qkg_overlap.py`). They use the existing stream and reduction formula. The full-model comparison rose from 7,663.40 to 7,868.03 (+2.67%), saving 222.40 ms/update. Control drift was 0.245%. A separate synthetic kernel test failed after the full-model windows were complete and supplies no performance evidence here.

**R43 · Queue router gradients sooner.** The FFN score-gradient reduction previously waited behind weight-gradient work. Queue it immediately after the activation-gradient reduction on the same expert-pair stream, overlapping it with the independent matrix multiplies (`score_pair.py`). This required no extra gate activation cache. The two 80-update windows per arm gave 7,856.93 → 8,063.12 (+2.62%), saving 213.30 ms/update.

**R44 · Retile two backward kernels.** Change the partitioning of gate/up input-gradient work (`gate_dx.py`) and the causal grouped-query key/value backward kernel (`kfkv_kernel.py`). In a separate 40-step screen, dX alone delivered +0.84%, below the selection threshold, dK/dV alone +1.63% and both together +2.52%. The longer comparison confirmed the combination at 7,951.28 → 8,160.14 (+2.63%), saving 210.96 ms/update with 0.126% control drift.

**R49 · Pack the gate/up weight-gradient tiles.** The grouped FFN weight-gradient multiply must read irregular expert row ranges. Reorder and tile these operands in the packed dW path (`gate_dw.py`, variant 16). With the R44 kernels in both arms the rate rose from 8,246.41 to 8,468.47 (+2.69%), saving 208.40 ms/update. The slower candidate exceeded the faster control by 2.53%.

**R63 · Move gathering earlier and retain selected results.** Waiting for FFN parameters after the attention path left the device idle. Issue the FSDP2 forward prefetch earlier (`lookahead.py`) and keep selected gate projection results under a 40 GiB cap to avoid recomputation. The pair moved 8,514.70 → 8,736.64 (+2.61%), saving 195.52 ms/update. The comparison tested both changes together.

**R84 · Reuse position data and reduce backward work.** Build one rotary position table per rank and sequence window (`rope80.py`), submit V score reduction earlier, retile the down-projection activation gradient (`down_mm.py`) and extend attention-output retention to 48 layers. This reduced repeated table construction and exposed communication while using more cache space. Throughput rose from 8,887.77 to 9,057.29 (+1.91%), saving 138.01 ms/update.

**R94 · Form the V input gradient where the tokens originated.** The original path returned a large input-gradient buffer to the peer. Fetch the peer expert weights, exchange only the actual BF16 output-gradient rows and form the input gradient in stable order on the originating GPU. Expert weight gradients stay local (`route90.py` and `shift90.py`). Both arms kept 32 attention layers and a 40 GiB gate budget. Throughput rose from 9,001.46 to 9,242.67 (+2.68%), saving 190.00 ms/update. Seventy-seven of 80 corresponding steps improved.

**R99 · Combine V communication with attention and prefetch changes.** Against a fresh 36 GiB gate-cache control, apply the source-side V backward path, fuse the rowwise attention derivative Δ = sum(output × output gradient) in `delta_fused.py`, and prefetch next-layer V weights before the current FFN executes (`lookahead.py`). The combined rate rose from 8,932.47 to 9,285.44 (+3.95%), saving 278.89 ms/update. All 80 corresponding steps improved. Different cache limits and controls prevent subtracting R94's percentage to estimate the effects of fusion and prefetch.

**R114 · Change the down-projection dW layout.** With the K15 attention path fixed, pack the 768-wide operand into contiguous blocks, use a 128 × 256 × 64 multiply and transpose only the final small gradient tile (`down_dw.py`). This moves layout conversion away from repeated large operand reads. The matched result was 9,402.86 → 9,646.35 (+2.59%).

**Audit the R114 result.** The A–B–B–A schedule times 40 updates in each window. Each configuration therefore accounts for `2 × 40 × 64 × 8,192 = 41,943,040` positions. The summed A time of 557.5834 seconds and B time of 543.5091 seconds yield 9,402.86 and 9,646.35 per GPU. B sustains about 77,171 tokens/s on the node. Control drift was 0.037%. Even the slower B exceeded the faster A by about 2.57%.

**Earlier R123 comparison.** Keep the K15 attention path, the packed down-projection weight-gradient kernel and a 28 GiB gate-cache limit in both variants. The control directly reduces feed-forward input gradients within the expert pair. The candidate redistributes this reduction in two hops across all eight GPUs. See `ffn_lane.py` and `transport.py` for the work assignment and exchange. The original A, B, B, A windows took 272.3630, 267.6354, 267.6193 and 272.3715 seconds for the same work. The rates were 76,997.22 → 78,360.89 tokens/s on the node, a **1.77%** gain from this reduction change. Candidate windows include all five allocation retries. Control drift was 0.00313% and the slowest candidate beat the fastest control by 1.7664%. The earlier R114 run provides historical context. Its rate is a different denominator.

**R143 matched comparison.** Both arms retain the R123 two-hop gradient reduction. The candidate sends remote rows first and overlaps local computation with that transfer. A single kernel dispatch computes gate and down-projection weight gradients. Each workgroup writes one projection and accumulates in the original 64-row order. See `tier107.py`, `joint_dispatch.py` and `gl_joint0.py`. Both changes contribute to the same test. Across 80 timed updates per arm the node delivered **78,129.70 → 79,887.22 tokens/s**. The measured gain of **2.25%** uses the new matched control. All six control and four candidate allocation retries remain in the timings. Mean time fell by 147.63 ms per update. The control drifted 0.103%, the slower candidate beat the faster control by 2.12%, and 77 of 80 corresponding updates improved.

**What counts as a pass.** Require complete timed windows, valid state and collective checks, finite loss and gradients, and a separate 32-position natural-text forward comparison before updates. Check at least 25 matching top-1 positions, loss difference at most 0.12, maximum absolute logit difference at most 4 and CE cross-check difference at most 0.001. The recorded R123 runs matched 31/32 top-1 positions with a loss difference of −0.02416. For the paired speed claim, require at most 0.5% control drift, a pooled gain above 1%, separation of both candidates from the controls, and review the actual timing and transport evidence. A clean scalar summary alone cannot exclude synchronization mistakes. Preserve failed attempts. For example, R111 failed timing review.

<a id="queues"></a>
### Why the 36B rate can change after a restart

During backpropagation, the expert-parallel group exchanges V gradients while the GPU computes other gradients. Each exchange can overlap with independent computation if the runtime schedules the work on separate queues. Operations on the same hardware queue can serialize. A late rank can then delay all peers at the next reduction.

| HIP queue limit | A control, tokens/s/GPU | B candidate, tokens/s/GPU | B versus A |
|---|---:|---:|---:|
| 2, first launch | 8,705.13 | 8,863.22 | +1.82% |
| 2, independent restart | 8,722.62 | 8,870.48 | +1.70% |
| 3, diagnostic | 9,362.97 | 9,553.18 | +2.03% |

All three launches used the same eight GPUs. With the limit at two, one rank shared a hardware queue between the V-gradient exchange and the main computation. In the samples taken after the first A and B windows on each launch, that rank showed overlap in **0 of 45** routed layers. With the limit at three, the sampled exchange overlapped computation in **360 of 360** rank-layer pairs per sample. Expert-gradient reduce-scatter still shared the compute queue on two ranks.

The candidate gained **7.70%** across the last two launches and remained **4.33%** below the historical 9,985.90 tokens/s/GPU. Inputs, reported losses, gradient norms, bias and routing counts agreed across the two runs. A separate four-queue trial stopped at the memory check before either candidate window. These observations identify a scheduling effect on one host. They do not establish a physical GPU fault or explain why the runtime assigned those queues. Use [three queues](REPRODUCE.md#queue-check) only as a diagnostic until independent repeats confirm the effect on your setup.

**Inspect in Primus.** See `examples/mova_fsdp/hf_reference.py`, `train.sh` and `measure.py`. The backend in `primus/backends/mova_fsdp/` contains `trainer.py`, `relay.py`, `gate_dw.py`, `delta_fused.py`, `lookahead.py` and `down_dw.py`. The current comparison pairs the R123 implementation with the R143 candidate. Earlier R99 and R114 code is in Git history.

<a id="mova-isolation"></a>
### Dedicated compute stream on two eight-GPU hosts · 23 December 2026

**Both hosts reproduced the historical R143 rate of 9,985.90 target tokens/s/GPU after a fresh restart.** Each host ran two separately launched trials, each using the same eight MI355X GPUs on that host. The sequence length was 8,192, the global batch 64 and the microbatch eight. The two hosts ran independently.

**Why changing the queue limit alone was unreliable.** On host 1 the original R123 control and R143 candidate measured 9,431.13 and 9,343.29 tokens/s/GPU (−0.93%). Raising the queue limit from two to three changed these to 8,674.19 and 8,694.60 (+0.24%). Both launches passed training and numerical checks but missed the required gain above 1%. Comparing R143 across those launches, throughput fell 6.94%. On host 2, the [earlier diagnostic](#queues) improved R143 by 7.70% but still missed the historical rate.

With the original limit of two on host 1, the two-hop feed-forward transfer shared a queue with main computation on one rank. In the first candidate profile, that rank could overlap neither the first return transfer with local forward work nor the input-gradient relay with weight-gradient computation in any of 45 routed layers. Other ranks waited for it at the next reduction. At a limit of three, the conflict moved to direct expert communication and expert-gradient reduce-scatter on other ranks. A queue limit alone cannot specify where each stream submits work.

**What changed.** The [optional patch](PORTING.md#mova-isolation) makes three changes together. The tests measure their combined effect.

1. Each rank creates a dedicated HIP stream for the main model computation. It passes through the inherited compute-unit mask and verifies all 256 compute units and normal priority. The stream waits for prior work on the default stream before setup. The worker restores the original stream on exit.
2. The launcher limits the regular queue pool to one slot for communication and supporting operations. The dedicated stream is separate. The pool setting does not count all active hardware queues.
3. Five all-reduce call sites submit work asynchronously and immediately wait on the consumer stream before the result is used. They cover gradient norms, loss and validity checks, bias updates and the extra profiling comparison. This preserves the data dependencies while allowing the collective to execute on its own queue.

**Within each launch**, both arms use the new stream arrangement. A is R123 and B is R143. Each A–B–B–A window has two warmups and 40 timed updates. Each rate pools the two windows for that arm, with allocation retries included. All rates below are target tokens/s/GPU.

| Host and launch | A control | B candidate | B vs. A | A drift |
|---|---:|---:|---:|---:|
| 1, first | 9,795.07 | 10,024.26 | +2.34% | 0.067% |
| 1, restart | 9,800.08 | 10,015.66 | +2.20% | 0.040% |
| 2, first | 9,799.76 | 10,025.73 | +2.31% | 0.032% |
| 2, restart | 9,792.92 | 10,025.62 | +2.38% | 0.003% |

**Across launches**, compare the same R143 candidate with its earlier two-queue measurement on the same host. The new rate pools 160 timed candidate updates per host. This comparison includes process restart and environment variation.

| Host | Original R143 | Dedicated stream, pooled R143 | Change vs. original |
|---|---:|---:|---:|
| 1 | 9,343.29 | **10,019.96** | +7.24% |
| 2 | 8,870.48 | **10,025.68** | +13.02% |

All eight B windows fell between 10,011.76 and 10,030.45. The four trials passed the original numerical and memory checks and matched 31 of 32 top predictions before the first update. The experiments kept the drivers and clock settings unchanged.

**What the profiles show.** After the first A and first B windows, each rank recorded an extra step outside the timed interval. Across 64 captures, all 75,776 collective kernels submitted to a different HSA queue from the main computation. Another 57,568 auxiliary kernels, including packing and movement, used the communication queue. In every B capture set, the forward return transfer, input-gradient relay and V-gradient exchange each overlapped the corresponding computation in 360 of 360 rank-layer pairs. Mean communication time without concurrent computation in the sampled B steps was 545.69 ms on host 1 and 547.34 ms on host 2, close to the original reference of 552.72 ms.

The profiles establish separation in the sampled steps. They cannot show permanent ownership of physical scheduling slots or guarantee the same placement on other HIP releases. The measured trials used the four source files and probe supplied here. The packaging wrapper was checked separately for staging and reversal. Use the [run and verification instructions](REPRODUCE.md#mova-isolation) to test the complete path on your own system.

<a id="pipeline"></a>
## 5. Primus K2 Horizon 375B-A23B on four nodes

[Prepare the Primus pipeline](REPRODUCE.md#pipeline) · [Verify repeat measurements](REPRODUCE.md#launch)

### Why the partition matters

The 61-layer model applies dense computation in the first three blocks, then routes to eight of 192 experts while keeping a shared expert. Only 64 of 128 channels rotate in each attention head. The loader partitions the official weight tensors, keeps the routing bias separate and checks the mapping. The model has 379,167,148,032 trainable parameters plus 11,136 router-bias values. Four pipeline stages distribute the layers across nodes. The eight devices on each node partition expert work.

The optimizer must see a complete logical update despite microbatching. The implementation schedules expert exchange and the backward pass independently where allowed, retains selected activations to reduce recomputation, and postpones some weight-gradient work until communication can overlap it. Later revisions reduce output-head traffic, fuse construction of routing indices and avoid repacking received gradients until a consuming operation needs the new layout.

<a id="s512"></a>
### Repeated 512-token measurements

The runs used 32 MI355X GPUs, official BF16 weights, a deterministic stream from 272 public IFM source and documentation files, S=512, GBS 512 and MBS 4. Some text windows overlap. Each row pools **two launches** with four warmups and ten timed updates including AdamW on each launch. The total per row is `2 × 10 × 512 × 512 = 5,242,880` target positions. The increment compares consecutive repeated configurations. Several changes can enter together. Small gains near launch-to-launch variation need additional alternated trials for causal attribution.

| Runs | Changes since prior repeated configuration | Total seconds | Targets/s | Targets/s/GPU | MFU | Increment |
|---|---|---:|---:|---:|---:|---:|
| V4/6 | Initial four-stage pipeline | 159.0324 | 32,967.38 | 1,030.23 | 6.2198% | - |
| V9/10 | Retain activations, rebalance experts and split attention | 94.4355 | 55,518.11 | 1,734.94 | 10.4744% | +68.40% |
| V20/22 | Overlap gate and dispatch, tile gradients, reuse shared output and recompute GLU | 81.0403 | 64,694.73 | 2,021.71 | 12.2057% | +16.53% |
| V24/25 | Fuse RMSNorm, defer down dW, two virtual stages per stage and row embedding | 72.3917 | 72,423.74 | 2,263.24 | 13.6639% | +11.95% |
| V26/27 | Gate dX, rotary handling and earlier shared work | 68.7013 | 76,314.08 | 2,384.81 | 14.3979% | +5.37% |
| V28/29 | Four virtual stages per physical stage | 66.9032 | 78,365.17 | 2,448.91 | 14.7849% | +2.69% |
| V30/31 | Gate weight-gradient kernel 16 | 64.8255 | 80,876.79 | 2,527.40 | 15.2587% | +3.21% |
| V32/33 | Down weight-gradient kernel 17 and tail overlap | 63.4020 | 82,692.71 | 2,584.15 | 15.6013% | +2.25% |
| V35/36 | Retain three dense layers | 62.8854 | 83,371.97 | 2,605.37 | 15.7295% | +0.82% |
| V37/38 | Gate input-gradient kernel 10 | 62.6100 | 83,738.69 | 2,616.83 | 15.7987% | +0.44% |
| V39/40 | Paired gate computation | 61.8799 | 84,726.65 | 2,647.71 | 15.9851% | +1.18% |
| V42/43 | LM head cross-entropy version 2 | 61.4142 | 85,369.21 | 2,667.79 | 16.1063% | +0.76% |
| V46/47 | Head packing and active embedding rows | 60.9620 | 86,002.42 | 2,687.58 | 16.2257% | +0.74% |
| V48/49 | All-gather metadata preparation | 59.9135 | 87,507.47 | 2,734.61 | 16.5097% | +1.75% |
| V50/51 | Direct first write to the gradient buffer | 59.6416 | 87,906.42 | 2,747.08 | 16.5850% | +0.46% |
| V52/53 | QKV all-gather scheduling | 58.9414 | 88,950.73 | 2,779.71 | 16.7820% | +1.19% |
| V54/55 | Fuse variable-length expert index construction | 58.6405 | 89,407.17 | 2,793.97 | 16.8681% | +0.51% |
| V56/57 | Parallelize route metadata preparation before all-gather | 58.3466 | 89,857.46 | 2,808.05 | 16.9531% | +0.50% |
| V58/59 | Move independent work before waits | 57.7629 | 90,765.59 | 2,836.42 | 17.1244% | +1.01% |
| V60/61 | BF16 SiLU forward lookup, retain the native derivative | 56.8490 | 92,224.70 | 2,882.02 | 17.3997% | +1.61% |
| V62/63 | Use received dY layout for dX and delay K64 rearrangement to dW | 56.5133 | 92,772.55 | 2,899.14 | 17.5030% | +0.59% |

### What changed between repeated S512 recipes

Read each line against the preceding repeated recipe. The table reports the net change in cluster targets/s. The timing table above supplies each pair’s total seconds. Several stages changed more than one operation. A small point-estimate gain does not establish statistical significance. File names below are relative to `primus/backends/k2_pipeline/`. Switches are in `examples/k2_pipeline/512/recipe.sh`. Here dX is the input gradient and dW the weight gradient.

| Pair | Change and reason | Added targets/s |
|---|---|---:|
| V9/10 | Keep selected activations across backward instead of replaying every block. Redistribute experts to spread routed work and split attention backward into separate gradient paths. See `placement.py` and `split_attention.py`. | +22,550.73 (+68.40%) |
| V20/22 | Start routing while other gate work proceeds. Tile expert gradients to avoid materializing full intermediates, reuse the shared output and rebuild GLU values on demand. See `gate.py`, `tile_dw.py` and `shared_return.py`. | +9,176.62 (+16.53%) |
| V24/25 | Replace separate normalization operations with fused RMSNorm, defer down-projection dW until after dX, interleave two chunks per stage and fetch embeddings by row. See `rms_fused.py`, `vpp.py` and `embedding_rows.py`. | +7,729.01 (+11.95%) |
| V26/27 | Retile gate input gradients, specialize rotary processing and issue the independent shared feed-forward work earlier. This changes both local compute and its order relative to transfers. See `tile.py` and `model.py`. | +3,890.34 (+5.37%) |
| V28/29 | Split two chunks per stage into four. This gives the scheduler more forward and backward work to alternate while a neighboring stage is busy. See `vpp.py` and `K2_VPP`. | +2,051.09 (+2.69%) |
| V30/31 | Select gate weight-gradient variant 16 for the routed matrix shapes. It changes how the tiled reduction accumulates gate dW, leaving the down projection separate. See `tile_dw.py` and `K2_DW_GATE`. | +2,511.62 (+3.21%) |
| V32/33 | Select down-projection dW variant 17 and issue independent work alongside the remaining gradient computation. See `K2_DW_DOWN` and `overlap_tail.py`. The two changes share one timing. | +1,815.92 (+2.25%) |
| V35/36 | Keep activations for all three leading dense blocks instead of replaying their forward computation in backward. Additional activation memory buys less repeated compute. See `K2_DENSE_KEEP`. | +679.26 (+0.82%) |
| V37/38 | Change the gate dX path to variant 10. It forms the input gradient needed by the preceding block before finishing all parameter gradients. Inspect `K2_DX_GATE` and `tile_dx_layout.py`. | +366.72 (+0.44%) |
| V39/40 | Compute paired gate projections together instead of scheduling each projection independently. Shared input tiles can serve both projections. See `K2_PAIR_GATE` and `tile_dw_pair.py`. | +987.96 (+1.18%) |
| V42/43 | Use the second vocabulary cross-entropy implementation to reduce intermediate handling at the final pipeline stage while still evaluating the full vocabulary. See `head_ce.py`. | +642.56 (+0.76%) |
| V46/47 | Pack the output-head work and restrict embedding-gradient work to rows touched by this batch. Unused rows no longer require the same work as active ones. See `head_pack.py` and `active_embed.py`. | +633.21 (+0.74%) |
| V48/49 | Gather routing metadata and build the expert dispatch indices together instead of serializing a separate preparation pass. See `K2_AG_DISPATCH` and `dispatch_index.py`. | +1,505.05 (+1.75%) |
| V50/51 | Write the first partial gradient directly into its destination. Later microbatches still accumulate, avoiding an initial read and addition against a zero buffer. See `K2_DW_FIRST` and `optimizer.py`. | +398.95 (+0.46%) |
| V52/53 | Move QKV all-gather to a point where other attention work is available before the first consumer waits. See `qkv_ag.py`. | +1,044.31 (+1.19%) |
| V54/55 | Build expert row indices from received variable lengths in one operation rather than a sequence of intermediate mappings. See `ragged_maps.py`. | +456.44 (+0.51%) |
| V56/57 | Pack the fields for all-gather into a shared packet, reducing separate message handling. The receiver restores their logical layout. See `ag_packet.py`. | +450.29 (+0.50%) |
| V58/59 | Run ready independent operations before waiting for the communication result. The consumer still synchronizes at the dependency. See `pre_wait.py`. | +908.13 (+1.01%) |
| V60/61 | Use BF16 bit patterns to look up SiLU values in the forward pass. Keep the native SiLU derivative in the backward pass. See `glu_lookup.py` and `K2_GLU_LOOKUP`. | +1,459.11 (+1.61%) |
| V62/63 | Consume received output gradients directly for dX. Delay the K64 rearrangement until dW requires it, taking the conversion off the earlier dependency. See `wire_down.py`. | +547.85 (+0.59%) |

The final configuration reduced the time for the same amount of measured work from 159.0324 to 56.5133 seconds. This is **2.814× throughput**, with MFU rising from 6.22% to 17.50%. V64's single higher window was excluded because a second independent launch was unavailable.

<a id="s8192"></a>
### Numerical scope and independent 8K repeats

**S512 prefix check.** The first 32 positions of the first sample were checked against an independent PyTorch reference before the first update. The paired endpoint agreed on 32 of 32 top-1 choices with logit cosine 0.9998617. The short-prefix checks include cosine at least 0.99, relative error at most 0.14, at least 28 matching positions, loss difference at most 0.10 and mean absolute per-position negative log-likelihood gap at most 0.20. Retain all 32 rank reports and check the separate CE computation. The pre-update check cannot prove backward parity.

**8K long-context check.** Both selected launches matched **63/64** sampled positions before the first update. The three sample windows are detailed below. [Prepare the pipeline](REPRODUCE.md#pipeline) · [Verify the two launches](REPRODUCE.md#launch).

The long-context path uses PP4 and EP8 with MBS 1, six accumulation steps and GBS 48. Each update predicts 393,216 positions. The input has length 8,192 and reuses public code and documentation across updates. The longer sequence changes the matrix shapes, expert traffic and activation footprint. Holding all sparse activations would exceed the intended memory budget. The earlier recipe #21 retains the first three dense layers and four sparse layers, selectively recomputes the other 54 sparse layers, uses a single pending down-projection weight-gradient slot and schedules attention output projection work separately.

| 8K configuration | MFU | Evidence |
|---|---:|---|
| Initial batch-48 recipe | 9.6331% | Single exploratory window |
| Intermediate recipe (#14) | 12.6996% | One 4+10 run, intermediate functional checkpoint |
| Earlier recipe (#21) | 13.1365% | Two independent cold starts, +0.4370 percentage points relative to the preceding single window |
| Selected recipe | 15.6571% | Two independent cold starts at global batch 48 |

The earlier rows describe the search. They do not control for placement or isolate a single change. For **recipe #21**, the two measurements repeat the same recipe. The warmup and measurement counters restart for each launch. Across 32 ranks the jobs completed all 14 AdamW updates, with finite gradients, weight changes and no skipped steps. Each timed window contained 3,932,160 valid targets. The windows took 62.869114 and 62.916022 seconds and delivered 62,545.18 and 62,498.55 targets/s. Pooling 7,864,320 targets over 125.785135645 seconds gives **62,521.855 targets/s**, **1,953.81/GPU**, **13.14% MFU**. That is a repeatability observation, not a speedup relative to the first launch.

**December 17 pair.** The two launches trained all 61 layers with official BF16 weights on four eight-GPU nodes. All 896 rank updates showed finite losses and norms, advancing Adam steps, master and BF16 weight changes and no skips. Use the maximum complete timed-window duration among ranks for each launch. The two windows took 52.749968427 and 52.785890285 seconds. Pooling 7,864,320 supervised targets over 105.535858712 seconds gives **74,517.99 targets/s**, **2,328.69 per GPU** and **15.66% MFU**. Input rows overlap and repeat between launches. This measures throughput on fixed inputs.

Both selected 8K runs matched the long-sequence reference on 63 of 64 sampled positions in the first sequence before the first update. Top-1 agreement was 31/32 for positions 0–31, 16/16 for 4,088–4,103 and 16/16 for 8,176–8,191. The separate short-prefix reference cannot substitute for this test. A 512-token training result at GBS 512 is not a matched control for the 8K configuration.

#### 8K development measurements and the final repeat

The rows below show selected **single development windows**, ordered by recipe. After #4 each window counts 3,932,160 targets across 32 GPUs after four warmups and ten timed updates at GBS 48. Changes compare the displayed rates with the previous row. Skipped branches, coupled changes and runtime variation limit attribution. These are observations across recipes, not isolated kernel benchmarks or a claim that every small gain will repeat. File names refer to the long-context overlay under `examples/k2_pipeline/long/primus/backends/k2_pipeline/` or the common backend. Only the selected endpoint is a complete replay target.

| Run | Implementation change | Timed seconds | Targets/s | Change in targets/s |
|---|---|---:|---:|---:|
| #4 | Start at GBS 32 with vocabulary loss variant 2 and one chunk per stage. This window counts 2,621,440 targets. | 66.6219 | 39,348.04 | Baseline |
| #5 | Increase GBS to 48 and change the vocabulary loss to variant 4. More microbatches share pipeline startup cost. The rate includes both changes. | 85.7661 | 45,847.49 | +6,499 (+16.52%) |
| #9 | Use four virtual chunks per physical stage, retain one selected sparse layer per stage and start shared feed-forward work earlier. See `full_interleave.py`. | 74.6438 | 52,678.99 | +6,831 (+14.90%) |
| #11 | Delay 36 preposted gradient receives past independent work. Preserve the same producer and consumer order in `packet_schedule.py`. | 73.7251 | 53,335.42 | +656 (+1.25%) |
| #12 | Replace asynchronous dispatch with gathered routing metadata and variable-row maps. The long-sequence path prepares the expert layout from received lengths. | 71.4825 | 55,008.69 | +1,673 (+3.14%) |
| #13 | Save selected output work for reuse during replay rather than repeating every return exchange. See `replay_plan.py` and `replay_return.py`. | 67.6894 | 58,091.23 | +3,083 (+5.60%) |
| #14 | Borrow temporarily idle storage for gate intermediates. Release each region before its gradient owner needs it. See `gate_arena.py` and `stage_lease.py`. | 65.0567 | 60,442.05 | +2,351 (+4.05%) |
| #15 | Retain two dense layers to skip their forward replay, trading memory for computation. | 64.1577 | 61,288.97 | +847 (+1.40%) |
| #16 | Change the output-head loss from variant 4 to 5. This chiefly reduced peak allocation on the final stage by about 3.82 GiB. The rate difference is small. | 64.0612 | 61,381.35 | +92 (+0.15%) |
| #17 | Limit deferred down-projection gradients to one pending slot. Reuse it after the prior gradient completes. See `single_slot.py`. | 63.4128 | 62,008.97 | +628 (+1.02%) |
| #19 | Schedule attention output-projection weight gradients during replay instead of leaving them on the later backward path. See `stage_attention.py`. | 63.1203 | 62,296.29 | +287 (+0.46%) |
| #21 | Compact dense activation storage and raise retention from two to three dense layers. See `dense_storage.py`. | 62.8192 | 62,594.84 | +299 (+0.48%) |
| #25 | Save attention output and log-sum-exp slices before the first dense FP32 gradient write reclaims their storage. See `saved_ck.py`. | 62.6115 | 62,802.48 | +208 (+0.33%) |
| #29 | Retile key and value gradients by width in `split_attention.py`. This changes the long-sequence backward grid while preserving the reduction targets. | 60.4865 | 65,008.86 | +2,206 (+3.51%) |
| #32 | Write the initial dW contribution into its destination directly. Later contributions still accumulate in FP32. See `optimizer.py`. | 60.1437 | 65,379.47 | +371 (+0.57%) |
| #33 | Move one sparse layer from the first virtual chunk to the thirteenth, changing their sizes from 2 and 4 to 1 and 5. This shifts work off the initial stage. | 58.1556 | 67,614.43 | +2,235 (+3.42%) |
| #37 | Move 36 forward and 36 backward receives past independent local operations in the 180-edge pipeline schedule. Compare with #33. A separate retention trial, #35, was off this path. | 57.2723 | 68,657.25 | +1,043 (+1.54%) |
| #38 | Separate selected sends and receives to opposite peers and defer 105 receives while preserving message order. See `packet_schedule.py`. | 57.0545 | 68,919.38 | +262 (+0.38%) |
| #39 | Group query-gradient tiles in `split_attention.py` and return to the 72-receive schedule. The two changes share this measurement. | 56.6942 | 69,357.35 | +438 (+0.64%) |
| #40 | Restore the 105-receive schedule with grouped query gradients, testing the message split again on the changed attention path. | 56.5246 | 69,565.43 | +208 (+0.30%) |
| #41 | Specialize the expert input-gradient projection, selecting the routed dX kernel in `dx155.py` from `gate.py`. | 56.0526 | 70,151.28 | +586 (+0.84%) |
| #42 | Change how the grouped query-gradient tiles write their outputs in `_store_query`. This targets dQ stores independently of the earlier key and value tiling. | 55.0181 | 71,470.35 | +1,319 (+1.88%) |
| #43 | Permute physical expert ownership for balance and temporarily restore gradient order before norm computation. Keep optimizer state in place. See `slot_swap.py` and `norm167.py`. | 54.1715 | 72,587.19 | +1,117 (+1.56%) |
| #44 | Send repeated source rows once where possible and restore each expert slot with its own score on receipt. See `relay.py`. | 53.7793 | 73,116.58 | +529 (+0.73%) |
| #48 | Use specialized packed expert dW kernels for up to 86,016 routed rows and fall back above that limit. See `dw224.py` and `optimizer.py`. | 53.3415 | 73,716.76 | +600 (+0.82%) |
| #52 | Apply a fixed layer-by-microbatch schedule for checkpoint-forward matrix products. Use the alternate scheduling path only at selected positions within the row limit. See `pending268.py`. | 53.1351 | 74,003.10 | +286 (+0.39%) |
| #53 | Fuse both RMS normalizations in eligible checkpoint forwards. Verify BF16 values and FP32 scales against the original operations before using the path. See `checkpoint_rms273` in `model.py`. | 52.7592 | 74,530.35 | +527 (+0.71%) |

**Independent repeats.** The #21 development window and its separate confirmation pair are distinct. Confirmation yielded 62,521.855 targets/s. The final two cold starts (#101 and #102) reused the selected #53 implementation with only the rendezvous port changed. They yielded 74,543.36 and 74,492.63 targets/s. Comparing the two **pooled pairs**, the same 7,864,320 targets took 125.785136 seconds before and 105.535859 seconds after, saving 20.249277 seconds. Throughput rose by 11,996.13 targets/s (+19.19%) and MFU rose by 2.52 percentage points. The gain belongs to the combined changes.

**Inspect in Primus.** `examples/k2_pipeline/` contains the pinned asset and text builders, `prepare_reference.py`, `reference_stream.py`, the launch scripts for 512 and 8,192 tokens and `measure.py`. Under `primus/backends/k2_pipeline/` inspect `loader.py`, `model.py`, `trainer.py`, `optimizer.py`, `vpp.py`, `head_ce.py`, `route_packet.py`, `qkv_ag.py` and `wire_down.py`. On these nodes a direct all-gather path could compromise correctness. Keep the wrapper's RCCL safeguard and verify collectives before timing.

<a id="native"></a>
## 6. Native IFM xLLM on ROCm (A)

[Single-GPU 7B](REPRODUCE.md#native) · [Eight-GPU 7B](REPRODUCE.md#native-perf) · [36B and 375B](REPRODUCE.md#native-sparse)

The single-GPU 7B smoke test uses the original xLLM training loop. The 375B PP4 variant uses a dedicated pipeline training loop with xLLM model blocks and AdamW. See `rocm/k2/variants/375b-pp/train.py`. The ROCm port guards optional CUDA-only imports, uses PyTorch implementations for unsupported attention and grouped normalization operations, disables unrelated tracking and evaluation, and loads official BF16 shards without executing downloaded model code. The preparation utility pins each variant. The same recipe name selects the staged source and its runtime options.

<a id="native-smoke"></a>
### 7B on one GPU and eight GPUs

In `load_hf.py`, permute 72 Q/K matrices from split halves to adjacent rotary pairs. Store 73 normalization scales as gain minus one in FP32 because the IFM path adds one at execution. Check all 327 tensors. The CPU test constructs the complete architecture on a meta device, then exercises a reduced model through three updates and a state round trip.

On one MI355X the three 512-target AdamW updates reused a fixed passage. Loss was 0.466187, 0.382784 and 0.227510. Before the first update, the reference agreed on 511 of 512 top-1 choices with logit cosine 0.99657 and a loss gap of 0.001007. The maximum absolute logit difference was 8.265625. The first query projection changed in 22,960 of 262,144 sampled BF16 entries. Repeated-passage loss is a check that gradients affect the model.

<a id="native-perf"></a>
The eight-GPU FSDP2 runs used BF16 compute, FP32 master parameters and reductions, AdamW at 1e−5, zero weight decay, clipping at 1, S=512 and deterministic windows of public text. Time steps 5–24 with synchronized durations. Retaining weights through backward avoids a second gather at the cost of memory. Larger batches amortize communication. Only the last two configurations and their repeat share the same batch and inputs.

| Replay case | Main change from preceding row | Global batch | Node targets/s | MFU | Rate change |
|---|---|---:|---:|---:|---:|
| 7b-base1 | One sequence per rank. Reshard after forward. | 8 | 16,206.77 | 3.8875% | Baseline |
| 7b-keep8 | Eight sequences per rank. Keep weights resident for backward. | 64 | 87,244.68 | 20.9272% | +438.32% |
| 7b-eager24 | 24 sequences per rank. Triton norm and CE, fused AdamW, eager attention. | 192 | 131,455.63 | 31.5319% | +50.67% |
| 7b-gate48 | 48 sequences per rank. Add prefetch, clipping optimizations, selective attention, SwiGLU and rotary fusion. | 384 | 170,185.22 | 40.8219% | +29.46% |
| 7b-tuned | Extend SwiGLU and rotary fusion to all layers at unchanged batch size. | 384 | 171,947.82 | 41.2447% | +1.04% |
| 7b-tuned, fresh process | Same recipe, same eight devices and 9,216 input digests. | 384 | 172,133.87 | 41.2893% | +0.11% repeat variation |

### Where the native 7B gains came from

Use `rocm/k2/recipes.json` to map each staged filename to its source. Compare the final `run` argument list in each `rocm/k2/variants/<case>/case.sh` before interpreting the timing. Several cases share a kernel file but enable different paths.

1. **Reduce repeated parameter transfers.** In `7b-base1`, FSDP2 reshards weights after forward and gathers them again for backward. `7b-keep8` sets `reshard_after_forward=false`, keeping the weights live across that boundary. The local batch simultaneously increased from 1 to 8, so each gather supported more work. The additional memory bought **71,037.91 more targets/s on the node (+438.32%)** for both changes together.
2. **Reduce memory traffic and optimizer launches.** `7b-eager24` increased the local batch from 8 to 24 while retaining eager attention. The staged `k2kernels.py` replaces chains of reductions and elementwise operations with Triton RMS and full-vocabulary loss kernels. The loss path keeps row log-sum-exp statistics and constructs gradients from them. Fused AdamW combines parameter and moment updates. This stage gained **44,210.95 targets/s (+50.67%)**, including the larger batch.
3. **Prefetch weights and reduce clipping overhead.** At 48 sequences per rank, `multi_train.py` schedules forward prefetch for up to two following modules. The `local_clip` path sums squared norms over local gradient shards and all-reduces a scalar before scaling those shards. It checks that each parameter contributes exactly once and compares against the distributed norm. Prefetch consumes additional memory and depends on the sharding layout.
4. **Specialize by layer.** The same `7b-gate48` step uses `xllm/modules/causal_attention.py` to select `k2attention.eager` for the first 12 layers and causal PyTorch scaled dot-product attention with grouped queries for the remaining 24. It enables the optimized rotary and SwiGLU kernels from layer index 12. This change, prefetch, clipping and the batch increase **together** added **38,729.59 targets/s (+29.46%)**. The experiment cannot separate their contributions.
5. **Extend two kernels without changing batch.** `7b-tuned` moves `K2P_GATE_FROM` from 12 to 0, leaving the attention boundary at 12. The fused product and rotary paths in `k2pointwise.py` now cover all 36 layers. This is the tightest control in the series. With the same 384 sequences and input digests, it added **1,762.60 targets/s (+1.04%)**. The independent restart added 186.05 targets/s (+0.11%) of run-to-run variation.

<a id="native-checks"></a>
**Acceptance.** Require eight devices, finite updates, sampled BF16 changes and independent sampled query-gradient reduction relative L2 at most 0.001. Compare with the same full first batch. The maximum rank loss gap must be at most 0.025 and relative gradient-norm error at most 0.10. For the query and final normalization samples, require gradient cosine at least 0.96 and relative L2 at most 0.30. Both accepted `7b-tuned` (whole48) runs measured 0.04698 norm error, 0.13534 query L2 and 0.99091 cosine.

**Excluded experiment.** A separate `gate64` trial reached 41.84% MFU but failed the gradient-norm check (0.11654 versus a maximum of 0.10). It is excluded from the accepted results above. The selected `7b-tuned` runs reached 41.2447% and 41.2893% MFU.

**Coverage limit.** A separate layer-12 diagnostic for `7b-gate48` found 0.492 relative output-gradient L2, beyond the limited first-layer checks. Longer training and deeper gradient checks are required before drawing conclusions about model quality. [Run and score the eight-GPU test](REPRODUCE.md#native-perf).

### Native sparse paths

<a id="native-36b"></a>
**36B.** The loader packs contiguous expert rows and keeps router biases replicated. All 48 shards and 16,998 keys map into 708 trainable objects. Each of eight devices processed one 512-target sequence per update. Loss was 1.265621, 1.663262 and 1.637533. AdamW advanced and sampled attention, routing, expert, shared and value-projection weights changed. On the 32-position prefix, top-1 agreement was 32/32, cosine 0.9993775, relative L2 0.037932 and loss gap 0.021688. This route uses stricter top-1 and cosine checks than the separate Primus MoVA run. The functional child exited successfully. Three unrelated performance cases in that original suite failed a startup assertion. The shipped native case reproduces the functional child only.

<a id="native-pp4"></a>
**375B.** The initial 32-way FSDP2 run used 96 synthetic rows of 513 IDs. Three losses of 13.75594, 13.38901 and 13.04825, alongside route and parameter changes, established an update path. The subsequent timing work used public text and different layouts.

The final pipeline variant splits the 61 layers at boundaries 0, 17, 32, 47 and 61 and assigns 24 of the 192 experts per device. The fixed permutation preserves expert identities. Only the three-step FSDP2 check and the final PP4 × EP8 recipe are included as 375B launch targets.

| Stage | Global batch | Cluster targets/s | MFU | What the comparison measures |
|---|---:|---:|---:|---|
| FSDP2 with fixed expert reduction order | 512 | 20,153.99 | 3.8024% | Two windows with corrected communication settings |
| Vocabulary-row gradient partition | 512 | About 24,578 | 4.6370% | About +22% vs the preceding FSDP2 result |
| Full recomputation with PP4 × EP8 | 512 | 36,754.9 | 6.9344% | +49.55% vs the same-batch vocabulary-partitioned baseline |
| Keep 8, 10, 14, 14 layers of activations | 512 | 42,733.5 | 8.0624% | +16.27% vs full recomputation |
| Longer pipeline, communication overlap and memory changes | 1,024 | 55,338.72 | 10.4405% | Combined settings and batch change, two windows |
| Fuse RMS operations and overlap the prior microbatch's W2 gradient | 1,024 | 57,455.2 | 10.8399% | +3.82% at the same batch, single diagnostic window |
| Accumulate rounded W1 and W3 gradients directly in FP32 | 1,024 | 59,406.54 | 11.2080% | +3.40% vs the prior measurement, two windows |
| 375b-pp, 64 accumulation steps and two more recomputed layers on stage zero | 2,048 | 60,304.12 | 11.3773% | +1.51% vs the previous pair with a changed batch |

#### Native 375B changes behind the measurements

The first FSDP2 test verifies parameter updates. The performance campaign then used fixed public-text targets. Correcting the network topology to use eight rails instead of one at GBS 32 gave **14.554×** in that environment. This fixed restricted communication bandwidth before any pipeline comparisons. The table below explains the changes behind the rates above. Only the final pipeline source and the separate smoke test are packaged. Use `rocm/k2/variants/375b-pp/xllm_pp.py` to inspect the retained mechanisms.

| Stage | What changed and why | Change in cluster targets/s |
|---|---|---:|
| GBS 512 FSDP2 | Increase work per update from 32 to 512 sequences so more useful computation shares the cost of synchronization. Fix the order of summing expert contributions to stabilize repeated comparisons. Batch and reduction changes are coupled. | 20,153.99, about 11.89× the corrected GBS 32 rate |
| Vocabulary partition | Split the vocabulary gradient by row. Each device handles its slice of a wide embedding or output tensor instead of processing the whole gradient identically. This comparison still uses FSDP2. | About +4,424 (+22%) |
| PP4 × EP8 | Replace model-wide sharding with four contiguous layer ranges. Keep 24 local experts per sparse layer per GPU, permute their physical placement and exchange routed activations. Recompute all blocks to fit. Inspect `prepare`, `_schedule` and `_ep_forward`. | About +12,177 (+49.55%) |
| Selective replay | Retain activations for 8, 10, 14 and 14 layers on the four stages. Unequal budgets avoid replay work where each stage can afford the memory. | +5,978.6 (+16.27%) |
| GBS 1,024 | Double the number of microbatches, reducing the fraction spent filling and draining the pipeline. Overlap shared expert computation with routed exchanges and compact saved tensors. See `overlap`, `_CombineOverlap` and `_RetainedNorm`. | +12,605.22 (+29.50%), including the batch change |
| Normalization and delayed W2 | Fuse RMS operations while preserving FP32 reductions. Schedule an earlier retained layer’s down-projection gradient during the current return transfer. Keep the original accumulation hook as owner. See `_DelayedDown` and `_finish_delayed`. | +2,116.48 (+3.82%), one diagnostic window |
| Direct W1/W3 accumulation | After the first backward has initialized the buffer, round each gate and up gradient increment to BF16 as before, then add directly to FP32 storage. This avoids a separate hook conversion pass. See `_FuseGate` and `_begin_w13`. | +1,951.34 (+3.40%), two windows versus one |
| GBS 2,048 | Increase accumulation from 32 to 64 microbatches. The first attempt exhausted memory. Recomputing two more layers on stage zero made it fit, with a peak allocation of 259.558 GiB. | +897.58 (+1.51%), including the batch change |

The final windows delivered 60,188.73 and 60,419.94 targets/s. With 20,971,520 total targets over 347.7627 seconds, this is 60,304.12 targets/s. Each update still took longer because it contained twice as many sequences.

The native 375B first-prefix result was 32/32 with cosine 0.99983567. The two GBS 2,048 runs agreed on reported scalar and boundary samples. Equal expert histograms cannot prove the same route for every token. At GBS 1,024 the comparison against FSDP2 found norm ratios of 0.593 to 2.266 and clipping changed on two steps. The native result at GBS 2,048 and the Primus result at GBS 512 cannot establish a framework speed ratio.

**Inspect in xLLM.** Start with `train.py`, `load_hf.py` and `rocm/k2/{prepare.py,recipes.json,run.sh}`. In `rocm/k2/variants/` see `36b/load_hf.py`, `375b/load_hf.py`, `375b-pp/xllm_pp.py` and `375b-pp/pp_validation.py`. For the prefix, see `rocm/k2/reference_375.py`. Preserve the required reference digest, inputs and RCCL controls.

<a id="bridges"></a>
## 7. Two directions of 7B integration

[Run either integration](REPRODUCE.md#bridges)

The bridge variants in Primus `examples/k2_bridges/` use their own pinned source snapshots. Verify the dispatched implementation as well as the frontend. Each path trains all 36 layers and maps the same official 327 tensors. The controls, token streams and optimizer settings differ.

<a id="route-b"></a>
### B · xLLM configuration, Primus training

The IFM parser and model registration remain available through `b/common/src/vendor_frontend.py`. The restricted translation in `b/single/src/bridge.py` validates 7B dimensions and maps supported options to a Primus experiment. Primus selects its Megatron adapter and `b/single/src/xllmtrainer.py`. The single-device check uses the same passage for three AdamW updates, learning rate 1e−5, weight decay zero, clipping at 1 and seed 42. Loss was 0.464481, 0.380457 and 0.227442. The first comparison matched 511/512 positions with cosine 0.995457 and loss gap 0.000699.

The eight-GPU path keeps a replica on each rank and reduces gradients in FP32, dividing by rank count and accumulation before clipping. The tuned sweep combines grouped normalization, SwiGLU, packed rotary and CE kernels. The verifier checks the replica at initialization, after one update and at step 15. The final ten updates are timed. Each case had **one** window. The matched comparisons hold sequence, batch, accumulation and input fixed across separate node allocations.

| B cases | Sequence | GBS | Node tokens/s | Gain | Interpretation |
|---|---:|---:|---:|---:|---|
| f0 → f10 | 512 | 8 | 11,232 → 11,855 | +5.54% | Small local work limits benefit |
| f2 → f5 | 512 | 1,024 | 131,295 → 172,636 | +31.49% | Average step fell from 3,993 to 3,037 ms without reduction overlap |
| f3 → f6 | 8,192 | 64 | 98,213 → 118,291 | +20.44% | Timing only, larger gradient and update differences |
| f5 → f9 | 512 | 1,024 → 3,072 | 172,636 → 191,694 | +11.04% | Larger batch and overlap together, 45.98% MFU |

#### Separate kernel effects from batch effects

All paths below are relative to `examples/k2_bridges/`. Read `b/dp/cases.tsv` and `b/tuned/cases.tsv` as sequence length, local microbatch, accumulation count, fused optimizer switch and, in the tuned file, reduction overlap. The product of eight ranks, local batch and accumulation gives the global batch.

**Before kernel tuning.** At 512 tokens, f0 → f1 changed the local batch and accumulation from 1 × 1 to 8 × 8. The workers processed more rows per launch and accumulated more work before synchronizing. Fused AdamW also switched off. Node throughput increased from **11,232 to 112,842 tokens/s** (+101,610, 10.05×). With fusion still off, doubling accumulation to 16 in f4 raised the rate to **121,388** (+8,546, +7.57%). At the same global batch of 1,024, f2 instead used 16 × 8 and fused AdamW. That reduced the number of microbatches and combined optimizer operations, reaching **131,295** (+9,907, +8.16% versus f4). These comparisons explain why global batch alone cannot predict throughput.

**Matched kernel comparisons.** `b/tuned/src/k2_install.py` installs grouped RMSNorm, fused SwiGLU, packed rotary and tiled cross-entropy. The implementation removes intermediate writes and separate passes over the vocabulary and projected activations. Causal flash attention and the FP32 replica reduction remain in place. With one short sequence per GPU, f0 → f10 added **623 tokens/s**. With 16 sequences and eight accumulated microbatches, f2 → f5 added **41,341**. The latter saved about 982 ms in forward, loss and backward together while reduction took about 24 ms longer. At 8K, f3 → f6 added **20,078**, with the numerical limitations below. None of these three gains includes reduction overlap.

**Overlap and larger batches.** In `b/tuned/src/xllmtrainer.py`, the default path waits until backward completes before reducing each gradient. `Overlap` registers post-accumulation hooks on the last microbatch, starts asynchronous FP32 all-reduces in a consistent order and waits before normalization and clipping. Use f5 (16 × 8, **172,636 tokens/s**) as the common control. Each row changes batch shape. The measurements do not isolate overlap.

| Case | Local batch × accumulation | Overlap | Node tokens/s | Increase over f5 |
|---|---:|---|---:|---:|
| f7 | 24 × 8 | Off | 181,599 | +8,963 (+5.19%) |
| f8 | 16 × 16 | On | 183,450 | +10,814 (+6.26%) |
| f9 | 32 × 12 | On | 191,694 | +19,058 (+11.04%) |

The f2/f5 sampled first-step gradient and FP32 update relative differences were 0.52% and 2.12%. For f3/f6 they were 10.76% and 21.23%. Reassess numerical behavior before adopting the 8K kernels.

<a id="route-c"></a>
### C · Primus launch, IFM training

The adapter in `c/single/Primus/primus/backends/xllm/adapter.py` dispatches a checked argument vector into IFM's trainer inside each existing worker. `hf7b.py` converts the same Q/K and normalization conventions as route A. The single-GPU check advances a seeded synthetic token stream using IFM AdamW, learning rate 3e−4, weight decay 0.06 and clipping at 1. Loss was 13.520221, 12.830647 and 14.031667. The model sees a different batch on each update.

The distributed variant in `c/tuned/xllm/k2fast.py` retains weights across forward and backward, uses FP32 reduce-scatter, fuses pointwise and loss work and applies fused AdamW. The selected cases use BF16 softmax attention in the first twelve layers. With eight GPUs at S=512, the historical rates were as follows.

| C case | GBS | Node tokens/s | MFU | Comparison |
|---|---:|---:|---:|---|
| c-base | 8 | 15,694 | 3.76% | Earlier implementation, 30 timed updates |
| c-b1 | 8 | 19,859 | 4.76% | +26.54%, runtime, placement and window changed |
| c-b16 | 128 | 142,845 | 34.26% | First measured result past both 20% and 30% |
| c-b48 | 384 | 173,561 | 41.63% | 8.74× c-b1 from larger local batches |
| c-b48r | 384 | 173,442 | 41.60% | Independent restart within 0.07% |
| c-b64 | 512 | 178,531 | 42.82% | +2.86% vs c-b48, memory 240.53 vs 187.73 GiB |

#### What changes inside the IFM worker

**Execution at fixed batch.** Compare `c/tuned/xllm/k2fast.py` with the earlier sharded run. The tuned worker retains weights through backward, prefetches up to two subsequent modules, reduces gradient shards in FP32 and scales them before fused AdamW. `k2kernels.py` computes RMS and the vocabulary loss from row statistics, and `k2pointwise.py` combines gate and rotary operations. `attention` in `k2fast.py` routes layers 0–11 to the BF16 softmax path and 12–35 to grouped-query SDPA. The combined change added **4,165 tokens/s per node** at one sequence per GPU. Different placement, runtime and timing windows prevent attribution to any single change.

**Increasing the local batch.** With the same 12-layer boundary, `c/tuned/cases.tsv` changes the local batch without gradient accumulation. Larger batches distribute each weight transfer and optimizer step over more tokens. Moving from 1 to 16 sequences per rank added **122,986 tokens/s (+619.30%)**. From 16 to 48 the gain was **30,716 (+21.50%)**. The restart at 48 differed by only 119 tokens/s. Raising the local batch from 48 to 64 added **4,970 (+2.86%)** but consumed an additional **52.80 GiB per GPU** at peak. Batch 48 has the stronger repeatability evidence. Batch 64 maximizes the measured rate within this sweep.

Require same-worker dispatch and return, three control updates, three warmups, then ten timed updates for the tuned paths. Against the smoke case, require control loss difference below 0.02 and relative gradient-norm error below 2%. The tuned preflight further limits loss gap to 0.025, gradient-norm error to 10%, and query-gradient relative L2 to 0.30 with cosine at least 0.96. Moving the fused attention boundary to 24 layers or using all SDPA changed throughput by −2.28% or +1.60% but produced timed loss differences above 4.1. Retain both as diagnostics only.

Use `run.py` and `verify.py` in the bridge directory and review `MEASUREMENTS.md` for the complete cases. None of the highest rates from A, B and C shares all workload, timing and accuracy settings with the others.

<a id="gfx942"></a>
## 8. Dense attention and activation memory on gfx942

[Run 7B on MI325X or MI300X](REPRODUCE.md#gfx942)

The kit's [single-GPU examples](REPRODUCE.md#gfx942) select grouped AITER attention in `gfx942/overlay/k2_cdna3.py`. The launcher builds a scratch copy of the model with the chosen activation policy. Both 7B cases use microbatch one, eight accumulation steps, full BF16 weights and the same repeated-text workload. Their different software stacks and memory budgets preclude a hardware-only comparison.

- **MI325X 7B.** With room to retain all activations, the 128-wide grouped forward and backward path delivered **9,970.24** versus **8,307.09** initially, an increase of **1,663.15 tokens/s (+20.02%)**. The result covers the complete recipe change. The attention probe compares outputs and gradients against AOTriton before training.
- **MI300X 7B, additional reproduction case.** Reducing the number of fully recomputed blocks from 16 to 12 saved four forward block executions per microbatch. Throughput rose from **7,389.13 to 7,575.74 tokens/s** (+186.61, +2.53%). The mean update fell from 8,869.24 to 8,650.77 ms. Device usage reached 190.34 of 191.98 GiB. Some reported losses and gradient norms differed. Treat this as a timing comparison, without assuming identical training trajectories.

### Next validation steps

Start with a replay of the selected branch on the target runtime. Compare one alternative at fixed batch, input, accuracy gates and placement. For native 7B, include deeper layer gradients. For both 375B implementations, align data order, clipping and global batch before performance comparisons. Use both cold starts of the selected Primus 8K recipe to check repeatability on the target fabric. Long-horizon quality, recovery from a saved optimizer and representative training data are open validation tasks.
