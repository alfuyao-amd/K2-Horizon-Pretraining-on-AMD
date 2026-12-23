# K2 Horizon 36B MoVA — isolated compute queue

This review patch targets one dedicated node with **8 × MI355X**. It gives the main model stream its own HIP submission queue and leaves one regular queue for communication and supporting work. Each GPU retains its inherited 256 compute units and normal stream priority. Auxiliary packing and movement kernels may still share the communication queue. The patch makes no driver, firmware or system-wide changes.

## 1. Prepare the public inputs

Follow [the pinned public guide](https://github.com/alfuyao-amd/K2-Horizon-Pretraining-on-AMD/blob/bc4c794943447765ee8e11c8446ab9c63b4e28fc/REPRODUCE.md#mova) through section 1 and steps 1–2 of section 6. Use the Primus target. Keep the section 1 variables in your shell and set `MV="$WORK/mova36"`. The input directory must contain the verified 48 shards and reference logits. Keep it read-only during training. This archive contains no weights or customer data.

Use Linux, Python 3.12, Git, Bash and GNU coreutils. Run on a path without spaces, with writable local scratch for a clean trial, compiler caches, profiler traces and logs. Use the tested ROCm Primus image with access to eight MI355X devices.

| Component | Revision |
|---|---|
| Public pretraining package | `bc4c794943447765ee8e11c8446ab9c63b4e28fc` |
| Restored Primus | `6521e96eab0207db9a7e87b3bb2f34c81096ef9a` |
| Megatron-LM | `4b4acac9a1d28ea6829c8d4f566d75698a21249d` |
| Container | `docker.io/rocm/primus@sha256:74f3095af3b6c6f0268c16e2d939a692499b00c136cd7dd94eb7847a7427cdcf` |
| PyTorch / HIP | `2.16.0a0+rocm10.3.0a20261111` / `7.18.26451` |
| Patched Primus tree | `7abb6ca8bbed41756dce0b1f82f08e468ad66fa3` |

## 2. Run a fresh trial

Enter this extracted folder. Verify its files. Use a new destination under an existing directory for each trial. The runner reads the two pinned Git commits locally. Uncommitted changes in your source checkout are excluded.

```bash
set -euo pipefail
sha256sum --check --strict SHA256SUMS
export MV="$WORK/mova36"
python -IB run.py "$P" "$RUNS/mova-private-01" --train "$MV"
```

The runner stages an independent Primus copy, applies [the four-file patch](isolation.patch), verifies the resulting Git tree, and runs a bounded eight-rank probe. The probe checks nested FSDP2 gradients, full-size direct and relayed transfers, gradient reductions, mask readback, stream restoration and disjoint HSA queues. It stops on a mismatch or timeout. The full launch uses `examples/mova_fsdp/train-private1.sh` with one shared pool slot. Only the separate launcher accepts that setting. It verifies seven file hashes and runs the original training and scoring sequence.

For a **CPU-only** source check, omit `--train` and choose a different new directory. Expect `STAGED Primus tree 7abb6c…`. This tests reconstruction only. The original Primus checkout remains unchanged. To return to the baseline, run the public guide from that checkout. To reverse the staged patch itself, run this from the extracted folder, using your trial path.

```bash
git -C "$RUNS/mova-private-01/Primus" apply --reverse --index "$PWD/isolation.patch"
```

## 3. Check the evidence

Retain `probe.log` and the complete `result/` directory. Recheck a completed trial offline, keeping the staged scorer and the original compressed Kineto traces.

```bash
python -B check.py "$RUNS/mova-private-01"
```

- The stock scorer must report `PASS MoVA training and rank timing`. It checks the eight rank logs, reference logits, gradient controls, inputs, optimizer samples and per-step timing maxima. Require at least 25/32 matching top-1 predictions, absolute loss difference ≤0.12, maximum logit error ≤4 and cross-entropy difference ≤0.001.
- The trailing comparison uses BF16, sequence length 8,192, global batch 64, EP2 and DP8. Each window has two warmups and 40 timed steps. Pool A1+A2 and B1+B2 independently, including retries. Require control drift ≤0.5% and candidate gain >1%. The historical R143 target is **9,985.90 target tokens/s/GPU** across B1+B2. The checker reports a missed target separately.
- The queue check matches each raw capture to its compressed timeline. Expect one main compute queue separate from all 1,184 collective kernels per rank in each A1 and B1 profile. The checker counts auxiliary kernels sharing the communication queue. Inspect actual overlap in the captured step. HSA queue identifiers describe the observed submissions. They cannot establish permanent hardware-slot ownership or placement throughout every timed step.
- Repeat with a fresh process and destination on each node. Keep all valid trials. A single successful run does not establish repeatability.

The four patched source files and probe match the evaluated configuration. This local staging wrapper packages those steps for review. The model, workload, stock measurement script, memory admission checks and timing windows are unchanged. Five all-reduce sites use asynchronous submission followed immediately by a consumer wait. Other HIP builds can change queue behavior. A shared pool can serialize independent transfers or stall. Preserve any failure logs and check the runtime before retrying. Raw traces can contain local paths and device identifiers, so review them before sharing.

[Primus MIT notice](Primus-MIT.txt)
