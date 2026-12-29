# Reproduce the MoVA 36B fixed attention comparison (V9)

Run this optional comparison on **one node with eight dedicated AMD Instinct MI355X GPUs**. It compares two training recipes under the same compute-stream isolation policy. The candidate uses P1 scheduling, four query heads per dQ group and a fixed dKV kernel (8330). The control is R123 W1/K15. The comparison measures the combined change. It does not isolate one kernel or measure a gain over the public R143 recipe.

## 1. Assemble and check the sources

Start with a clean Linux checkout of [K2 Horizon Pretraining on AMD at 61145ef](https://github.com/alfuyao-amd/K2-Horizon-Pretraining-on-AMD/tree/61145ef578fea7e70d1e17eab79f2c286e69f01b). Place this directory beside `mova36-isolation` at the repository root. Preserve file bytes and LF line endings. Leave all existing files and checksums intact. Run the following commands from that root in Bash.

```bash
set -euo pipefail
umask 077
sha256sum --check --strict SHA256SUMS
(cd mova36-isolation && sha256sum --check --strict SHA256SUMS)
(cd mova36-fixed-quad8330 && sha256sum --check --strict SHA256SUMS)
python3 setup_repro.py --target primus
```

Use Python 3.12, Git and GNU coreutils. The [public setup guide](../REPRODUCE.md#setup) covers network access, an existing workspace and environment checks. Retain both Git repositories and their metadata. The pinned Primus checkout is `6521e96eab0207db9a7e87b3bb2f34c81096ef9a` and Megatron-LM is `4b4acac9a1d28ea6829c8d4f566d75698a21249d`.

### Optional CPU-only reconstruction

Use an existing writable parent directory for new trials, separate from the sources and model inputs. The example below uses the default restored checkout. The runner rejects an existing trial path.

```bash
set -euo pipefail
P="$PWD/work/Primus"
RUNS="$HOME/mova-runs"
mkdir -p "$RUNS"
TRIAL="$RUNS/v9-stage-01"
python3 -IB mova36-fixed-quad8330/replay.py mova36-isolation "$P" "$TRIAL"
git -C "$TRIAL/Primus" write-tree
```

The public runner applies its isolation patch to a fresh checkout. V9 then applies [fixed.patch](fixed.patch) to ten files. Expect the first Git tree to be `7abb6ca8bbed41756dce0b1f82f08e468ad66fa3` and the final tree to be `ab4f98f6e30ab03e5873f7f11fcd33c214cc22dc`. Inspect `$TRIAL/study.json` for the file hashes. This command stages source only. It does not test GPU compilation, model correctness or speed.

## 2. Prepare the model and reference

Complete **steps 1 and 2 of [§6 in the public guide](../REPRODUCE.md#mova)**. The supplement supplies no weights, input corpus, reference logits or container.

* Use a connected Linux staging host with curl and more than 100 GB free. The public downloader fetches 48 weight shards and metadata for `IFM/K2-Horizon-MoVA-36B-A4B` at `3fb5edfa484350459fb6b7461f80b5701b7dd6b4`. Confirm your access and applicable terms first.
* Review the downloaded model code before importing it. Build the separate 32-position Hugging Face reference on one MI355X with Transformers 5.13.0 as described in the guide. Keep the complete verified weights and reference directories together.
* The training recipe generates deterministic synthetic token IDs for the 512-token checks and 8,192-token updates. It uses real model weights. No customer dataset is required.

## 3. Run one complete comparison

Start a fresh [v26.10 training container](../REPRODUCE.md#containers) as in [§6 step 3A](../REPRODUCE.md#mova-isolation), with the source and Git metadata mounted read-only at `/kit` and executable local scratch at `/scratch`. Run the [device check](../REPRODUCE.md#preflight) with `EXPECTED=8`. The reference training environment used Python 3.12, PyTorch `2.16.0a0+rocm10.3.0a20261111`, HIP `7.18.26451` and `rocm/primus:v26.10`. The recorded image digest was `sha256:74f3095af3b6c6f0268c16e2d939a692499b00c136cd7dd94eb7847a7427cdcf`. Confirm access to that runtime, including Primus Turbo, AITER and Triton Gluon CDNA4 support. Preserve the assigned GPU mask and use default HIP queue and compute-unit policies.

Inside the training container use the command below in place of the public step 3A training command. Set `MV` to your own read-only mount if it differs. Use absolute paths without whitespace and a fresh destination for every run.

```bash
set -euo pipefail
umask 077
cd /kit
P="$PWD/work/Primus"
MV="$PWD/work/mova36"
RUNS=/scratch/runs
mkdir -p "$RUNS"
TRIAL="$RUNS/v9-run-01"
test ! -e "$TRIAL" && test ! -e "$TRIAL.log" || exit 1
sha256sum --check --strict SHA256SUMS
(cd mova36-fixed-quad8330 && sha256sum --check --strict SHA256SUMS)
test -s "$MV/weights/verified.json"
test -s "$MV/hfref/tokens.json"
test -s "$MV/hfref/hf_logits.safetensors"
python -IB mova36-fixed-quad8330/replay.py mova36-isolation "$P" "$TRIAL" --train "$MV" 2>&1 | tee "$TRIAL.log"
```

The command runs the eight-GPU probe, training, the [public checks](../mova36-isolation/check.py) and the [additional V9 audit](audit.py). Keep the complete trial and console output, including any failures. Use the same environment and paths to repeat both checks offline after a completed run.

```bash
set -euo pipefail
python -B mova36-isolation/check.py "$TRIAL"
python -IB mova36-fixed-quad8330/audit.py "$TRIAL/result"
```

Require a zero exit from the training command and both checks. Look for `PROBE_CHECK_PASS`, `PASS MoVA training and rank timing`, both queue checks, `R143 target reached for this run` and `PASS fixed quad/8330 dispatch`. The R143 message names the inherited speed threshold. Use `study.json` for the expected tree and arms, and the V9 audit for the actual dispatch from `peer_hits`, `tile_hits` and the traces. The legacy `summary.json` fields `selected` and `variant` can retain template values such as `w2`, `w2m32` and `turbo`. An audit can run after a prior failure when a summary exists. Its success alone is insufficient. On failure retain `probe.log`, `study.json`, raw rank logs and traces where available, diagnose the first error and use a new trial directory. Review logs before sharing because they can include host paths and device identifiers.

## 4. Read the results

All four windows use BF16, sequence length 8,192, global batch 64, microbatch 8, EP2 and DP8. Each starts from reset state with two warmup updates followed by 40 timed updates. Use the slowest of eight ranks per update, including synchronization, slow steps and retry costs. The additional A1 and B1 profile steps are outside the score.

| Window | Recipe | Example seconds for 40 steps | Target tokens/s/GPU |
|---|---|---:|---:|
| A1 | R123 W1/K15 | 269.937097 | 9,711.30 |
| B1 | P1 quad/8330 | 250.129304 | 10,480.34 |
| B2 | P1 quad/8330 | 250.351820 | 10,471.02 |
| A2 | R123 W1/K15 | 269.759280 | 9,717.70 |

These figures are from **one process on one node**. Pool elapsed time before computing rates. For the candidate, divide 5,242,880 target tokens per GPU by the combined B1 and B2 seconds. The example gave **10,475.68** versus **9,714.50** for the control, a **7.84%** gain. Two windows in one process are not independent replications. Repeat with fresh processes and report all attempts.

* Require absolute A1–A2 time difference divided by the longer control time ≤0.5%, pooled control seconds divided by pooled candidate seconds minus one >1%, and pooled candidate throughput ≥9,985.90 target tokens/s/GPU.
* Retain the [public numerical and queue gates](../mova36-isolation/README.md), including the short reference, full gradient controls at 512 tokens, trajectory checks and separation of all 1,184 collective kernels from main compute per GPU in each extra capture. The additional audit checks dispatch, W1/K5 raw-bit comparisons at validation points and the recorded B1 five-marker FFN chain. These checks do not establish bitwise equality of every long-sequence gradient or convergence on a corpus.
* The example had zero negative gaps across 1,792 B1 intervals in the prescribed five-marker test. A separate retrospective seven-marker check on A1 found 12 negative gaps among 2,160 intervals, as low as −292 ns. That diagnostic is outside the original V9 gate. Do not infer universal timestamp ordering or queue placement on every timed step.

## Provenance and notices

The measured patch SHA-256 is `8a3b5af57bf4b038cf28c4e6ab8aa0b773bfc2b06f66392efee638f019fd4423`. The launcher, patch and additional audit retain their measured bytes. This edition updates documentation and includes the [Primus MIT notice](Primus-MIT.txt), so the supplement manifest digest recorded as `source_sha256` changes. The public isolation manifest remains `2aa30cb8660fc6802463791a866e3a1ac820f6d461f4dfaeb9ed8a5107a0f8c6`. Existing launcher filenames and diagnostic labels are preserved for reproducibility. See the parent [third-party notices](../THIRD_PARTY.md) and retain applicable license terms.
