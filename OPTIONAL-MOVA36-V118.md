# Optional MoVA 36B experiment on MI355X · V118lb

The two candidate windows averaged **12,876.34 target tokens/s/GPU**, 9.06% above the optimized control on the same host. A separate numerical comparison passed. **The original four-window command exited 1** because the GPU trace failed the timing audit. The [standard R143 recipe](REPRODUCE.md#mova-isolation) and [V9 experiment](OPTIONAL-MOVA36.md) remain available separately.

Use this replay to compare two training configurations on a single host with eight dedicated MI355X GPUs. The candidate combines several optimizations. In particular, it sorts expert IDs and computes routing counts on a separate HIP stream in layers 4–47. The measurement covers the whole configuration and cannot isolate the contribution of any one change.

## 1. Restore and check the code

Use a Linux checkout on a path without spaces. Start at the repository root with Bash, Git, Python 3.12 and GNU coreutils. Follow the [setup instructions](REPRODUCE.md#setup) for network access.

If Primus is already installed, replace the last command below with `python3 setup_repro.py --target primus --verify-only`. Confirm that the output verifies both Primus and its Megatron-LM submodule. If it says “Bundle only verified”, the checkout is absent. Run the restore command even if you already have xLLM. For a [custom workspace](REPRODUCE.md#reuse), set `WORK` to its absolute path and add `--work-dir "$WORK"` to either command.

```bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
sha256sum --check --strict SHA256SUMS
(cd mova36-isolation && sha256sum --check --strict SHA256SUMS)
(cd mova36-v118 && sha256sum --check --strict SHA256SUMS)
python3 setup_repro.py --target primus
```

To check the source without GPUs or weights, use a new trial directory. The examples assume the default workspace. Adjust `P` if you restored it elsewhere.

```bash
set -euo pipefail
umask 077
P="$PWD/work/Primus"
RUNS="$HOME/mova-runs"
mkdir -p "$RUNS"
TRIAL="$RUNS/v118-stage-01"
python3 -IB mova36-v118/replay.py mova36-isolation "$P" "$TRIAL"
git -C "$TRIAL/Primus" write-tree
```

Keep the restored Primus and Megatron-LM Git metadata. The [launcher](mova36-v118/replay.py) creates a separate copy, applies the [compute-stream patch](mova36-isolation/isolation.patch) and then applies the [V118lb patch](mova36-v118/fixed.patch) directly. Skip the V9 patch.

| Checkpoint | Expected Git ID |
|---|---|
| Restored Primus commit | `6521e96eab0207db9a7e87b3bb2f34c81096ef9a` |
| Megatron-LM commit | `4b4acac9a1d28ea6829c8d4f566d75698a21249d` |
| Intermediate tree | `7abb6ca8bbed41756dce0b1f82f08e468ad66fa3` |
| Final tree used for the reported run | `e05de30c0f8d14a85f1f8bed66112d53a2648371` |

Inspect `$TRIAL/study.json` for the file digests. The portable launcher uses local trial directories in place of the original scheduler integration. The GPU results below came from the original launcher. The portable launcher has not been rerun on GPUs.

## 2. Prepare the model and runtime

1. Follow [section 6, steps 1 and 2](REPRODUCE.md#mova) to fetch and verify the 48 weight shards of `IFM/K2-Horizon-MoVA-36B-A4B` and build the 32-position reference. Allow more than 100 GB for staging. Check model terms and access, review the downloaded code and build the reference with Transformers 5.13.0 on one MI355X. Training uses the real weights and deterministic synthetic token IDs.
2. Start a fresh [v26.10 training container](REPRODUCE.md#containers) on the eight-GPU allocation using the [step 3A mounts](REPRODUCE.md#mova-isolation). Mount the kit and verified inputs read-only at `/kit` and executable local scratch at `/scratch`. The user inside the container must own the module files and the new trial. Preserve the assigned device mask, default HIP queue policy and all 256 compute units per GPU. Run the [device check](REPRODUCE.md#preflight) with `EXPECTED=8`.
3. Use the pinned `rocm/primus:v26.10` image from the guide. The measured environment used PyTorch `2.16.0a0+rocm10.3.0a20261111`, HIP `7.18.26451` and Triton `3.9.0` with Gluon CDNA4 direct-to-LDS support. Keep the matching Primus Turbo, AITER and flash-attn libraries. The run checks the grouped GEMM implementation. Provide readable Linux memory and cgroup statistics and space for a source copy, compiler caches, logs and traces.

## 3. Run the four windows

Run this block in the training container instead of the R143 training command. Use a fresh trial name for each launch. The launcher creates a directory with mode `0700`. Keep that directory and the console log even on failure.

```bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
cd /kit
P="$PWD/work/Primus"
MV="$PWD/work/mova36"
RUNS=/scratch/runs
mkdir -p "$RUNS"
TRIAL="$RUNS/v118-run-01"
test ! -e "$TRIAL" && test ! -L "$TRIAL" || exit 1
test ! -e "$TRIAL.log" && test ! -L "$TRIAL.log" || exit 1
sha256sum --check --strict SHA256SUMS
test -s "$MV/weights/verified.json"
test -s "$MV/hfref/tokens.json"
test -s "$MV/hfref/hf_logits.safetensors"
python -IB mova36-v118/replay.py mova36-isolation "$P" "$TRIAL" --train "$MV" 2>&1 | tee "$TRIAL.log"
```

Keep the original exit code. Review `probe.log`, `result/summary.json` and `result/source118l-physical.json` under the trial directory when present. The `BCCB_NUMERIC_ONLY` line reports the four window times in seconds. A training summary alone does not establish a pass. Retain the first error and any partial results. Review logs for local paths and device IDs before sharing them.

For a complete trial with a physical report, repeat the checks without training. Use the same kit, trial owner and writable scratch directory. The verifier checks the saved files and reruns the audit in a temporary directory. Reproducing a failed report still returns a nonzero status.

```bash
set -euo pipefail
cd /kit
P="$PWD/work/Primus"
TRIAL=/scratch/runs/v118-run-01
python -IB mova36-v118/replay.py mova36-isolation "$P" "$TRIAL" --verify
```

## 4. Interpret the measured result

One launch ran control, candidate, candidate, control on the same eight GPUs with BF16, sequence length 8,192, global batch 64, microbatch 8 and expert parallelism 2. Both control windows used the same optimized baseline. Neither R143 nor V9 was timed in this comparison.

| Window | Configuration | Seconds for 40 updates | Target tokens/s/GPU | Updates at or above 12,692 |
|---|---|---:|---:|---:|
| B1 | Control | 221.916306 | 11,812.742 | 0/40 |
| Cfirst | Candidate | 203.687325 | 12,869.922 | 38/40 |
| Crepeat | Candidate | 203.484343 | 12,882.760 | 39/40 |
| B2 | Control | 222.151507 | 11,800.235 | 0/40 |

Each window started with two warmups. Updates 3–42 each counted 65,536 target tokens per GPU. The time for each update was the slowest of eight ranks. All timed steps and the cost of 13 allocation retries were retained. The separate 512-token checks and step 43 traces were outside these windows.

- **Warm throughput.** Divide 5,242,880 target tokens per GPU by the total seconds for each pair of windows. The candidate reached 12,876.338 versus 11,806.485 for the control, a gain of 9.06157%. Control drift was 0.10587%. Combined throughput across eight GPUs was 103,010.70 target tokens/s for the candidate.
- **Warmup cost.** Including the two warmups per window, the candidate took 748.598 seconds versus 671.162 for the control. The candidate took 77.436 seconds longer on this basis. Neither total includes all setup and audit time.
- **Cross-scale reference.** The [September 2026 xLLM benchmark](https://github.com/ifm-ai/xllm/blob/743479eb753b3af14bf5561cd960469c9f796836/examples/benchmark_k2-horizon_h200_20260925.md) reports 6,346 tokens/s/GPU on 128 H200 GPUs with FSDP 64, TP 2 and CP 1. Twice that rate is 12,692. Both candidate window averages and 77 of 80 individual updates reached it. The pooled ratio was 2.029×. Hardware count, software and parallelism differed. This ratio cannot establish a same-scale hardware speedup.

### Why the timing audit failed

Only B1 and Cfirst collected a GPU trace at step 43. The [audit](mova36-v118/audit.py) requires zero negative timing intervals. It found **70 negative intervals among 131,492** in the main dependency checks and stopped with `ValueError: Physical ordering`. The command returned 1. Independent review of the recorded data also checked the conditions after that stopping point.

| Timing check | B1 negative | Cfirst negative | Combined negative / checked |
|---|---:|---:|---:|
| Main dependencies | 64 | 6 | 70 / 131,492 |
| Expert correction | 0 | 0 | 0 / 3,328 |
| Rotary position encoding | 5 | 1 | 6 / 3,220 |
| Routing across streams | 7 | 1 | 8 / 16,896 |

Read each row separately. The cause of the negative intervals remains unknown. The throughput checks require a gain strictly above 1%, control drift at most 0.5% and at least 9,985.90 target tokens/s/GPU for the candidate. These checks passed on independent review. The 12,692 comparison is separate. None of these results clears a failed timing check.

### Separate functional comparison

A separate instrumented run compared the control and both candidate windows with saved R123 reference digests. All three copied full tensors and recorded their digests at the comparison points below. Only the control and first candidate recorded a GPU trace at step 43. The repeated candidate performed the same updates without that trace.

- At step 42 and after each update from 43 through 46, corresponding parameter shards, both AdamW moments, step counters and routing biases matched by SHA-256 across all eight ranks.
- A step 43 probe left the model state unchanged. The gradient digests before and after clipping matched the reference for the probe and all four consecutive updates, covering 519 named parameter shards per rank. The test did not capture complete gradients for every earlier update.

The functional test also recorded negative trace intervals. Its timings are excluded from the throughput results. The instrumentation and archived reference digests are not included here. This replay runs the four-window procedure. It does not establish long-run convergence or performance on a production corpus.

Keep the [Primus MIT notice](mova36-v118/Primus-MIT.txt) and [third-party notices](THIRD_PARTY.md). For the TorchTitan project listed in the parent Primus notice, use the [current PyTorch repository](https://github.com/pytorch/torchtitan). Weights and runtime libraries remain separate downloads. The word `private` in source names and diagnostic output is a historical implementation label. No private source repository is required.
