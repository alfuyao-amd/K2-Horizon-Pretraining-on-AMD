# Optional MoVA 36B experiment on MI355X

**The numerical comparison passed. The timing audit still fails.** Use [R143](REPRODUCE.md#mova-isolation) for the standard 36B recipe. Choose this experiment to examine the fixed attention kernels and reproduce the four-window comparison. It is opt-in and has no effect on the standard launcher.

## Run the comparison

Use a Linux host with eight dedicated MI355X GPUs. Start at the root of this checkout and preserve the original line endings.

1. Run the command block in section 1 of the [experiment guide](mova36-fixed-quad8330/README.md) **from this checkout** to check the manifests and restore Primus. Skip the instruction to fetch the earlier baseline and copy the experiment directory. Both directories are already present here. CPU-only staging is available before you reserve GPUs.
2. Complete [§6, steps 1–2](REPRODUCE.md#mova) to verify the model weights and prepare the reference. Training uses the real MoVA 36B-A4B weights and deterministic synthetic token IDs.
3. Run the eight-GPU command in section 3 of the experiment guide. Preserve the original exit code, log and trial directory. If the trial completes, run the [public checker](mova36-isolation/check.py) and [additional audit](mova36-fixed-quad8330/audit.py) separately and record both results. A successful trial requires the command and both checks to exit with zero.

The word `private` in filenames and diagnostics is a historical implementation label. The experiment needs no private source repository. Model weights and the ROCm environment are separate prerequisites. Retain the [Primus notice](mova36-fixed-quad8330/Primus-MIT.txt) and the [parent notices](THIRD_PARTY.md).

## Four-window replay results

Both tests used BF16, sequence length 8,192 and global batch 64. Each launch ran A–B–B–A with the same queue isolation policy throughout. A used R123 W1/K15. B combined P1 scheduling, four query heads per dQ group and the fixed dKV kernel 8330. The gain is for the combination relative to R123. Neither test measured the gain over R143 or isolated any single change.

Each window had two warmups and 40 timed updates. Rates below are target tokens/s/GPU, calculated from total tokens and total elapsed time across the two windows for each recipe. The extra profiling step was outside the timed windows.

| Launch | R123 | Fixed candidate | Gain | Negative B1 intervals | Command exit |
|---|---:|---:|---:|---:|---:|
| Original example | 9,714.50 | 10,475.68 | +7.84% | 0 of 1,792 | 0 |
| Independent repeat | 9,765.70 | 10,507.51 | +7.60% | 44 of 1,792 | 1 |

The repeat passed training and the public numerical, throughput and queue checks. Its additional audit found 44 negative intervals in the first candidate window’s extra profiling step. The shortest was −130 ns. The audit requires zero negative intervals. The repeat therefore failed overall. The rates are observations from these two launches and do not establish a reproducible performance target.

## Separate functional diagnostic

A separate three-arm test compared R123 with profiling, the fixed candidate with profiling and the same candidate without profiling. Each arm used the same inputs and initial weights. All three copied the full tensors at the comparison points below. Only the first two recorded a GPU trace at step 43. At step 43, each arm first ran a probe without updating the model, then performed the update and continued through step 46.

- At the end of step 42 and after updates 43–46, the SHA-256 digests matched across arms for corresponding parameter shards, both AdamW moments, optimizer step counters and routing biases.
- For the step 43 probe and each update from 43 through 46, gradient digests matched both before and after clipping. The checks covered all 519 trainable parameter tensors on each of eight ranks. They do not establish full gradient equality at every earlier step or long-run convergence.
- The profiled candidate still had 10 negative intervals out of 1,792, with a minimum of −34 ns. The numerical result leaves the timing failure unresolved. Its cause is unknown.

This diagnostic used additional instrumentation and omitted the final control window. It produced no paired performance score. The instrumentation is not included here. The supplied launcher reproduces the four-window procedure above and does not run the three-arm diagnostic.
