# Level 1 · Run a finished K2 Horizon training recipe

Start at the [repository root](README.md). This is the **kit root** for every section below. It contains `setup_repro.py`, `SHA256SUMS` and both bundles in a clone or an extracted GitHub ZIP. [Choose a goal](README.md#recipes), check the [historical results](TECHNICAL_REPORT.md#metrics) or [rebuild the port](PORTING.md#identity). If you ran the README example, skip to [your saved 7B log](#native).

**For MI325X or MI300X**, go directly to [7B setup and validation on gfx942](#gfx942). The table below and numbered training sections cover MI355X.

**Choose one MI355X row.** Follow [setup](#setup) once for the target in that row, then use the linked run instructions. A successful training update proves that a specific workload can update weights from a gradient. A rate comparison also requires the same setup, valid timed windows and the associated numerical checks. The original rates come from 14–18 December 2026. Use the numerical and timing checks in each section to judge your run. See [independent repeats on 21 December](TECHNICAL_REPORT.md#repeat) for observed variation and coverage.

| Goal | Setup target | Visible MI355X devices | Go directly to |
|---|---|---|---|
| Exercise the native xLLM 7B training loop | `xllm` | 1 | [Three updates, 512 tokens](#native) |
| Measure 7B at 8K, or another dense model | `primus` | 1 for 0.9B, 3.7B or 7B, 4 for 32B | [Dense runs](#primus-dense) |
| Measure native 7B at 512 tokens | `xllm` | 8 | [Native performance](#native-perf) |
| Compare 36B MoVA R143 with its control | `primus` | 1 for reference, then 8 for training | [Stage 36B](#mova) · [Dedicated compute stream](#mova-isolation) · [Original launcher](#mova-original) |
| Measure 375B at 512 or 8,192 tokens | `both` | 4 nodes of 8 plus reference preparation | [Primus pipeline](#pipeline) |
| Test a 7B entry point in the other framework | `both` | 1 or 8 | [Two integrations](#bridges) |
| Test native xLLM 36B or 375B | `xllm` | 8 or 4 nodes of 8 | [Other native cases](#native-sparse) |

<a id="gfx942"></a>
## Single-GPU 7B at 8K on MI325X or MI300X

Use this section on its own. Skip the MI355X device check in §1. These commands run the full 36-layer Primus model using one full-memory gfx942 device. The MI355X native xLLM, bridge and distributed scripts require their own hardware. A different card name in a configuration file cannot make those scripts portable. See [memory use and measurements](TECHNICAL_REPORT.md#gfx942).

### Choose a runtime and reserve memory

Use Linux, Bash, Git, GNU tar and coreutils, Python 3.12, ROCm PyTorch with BF16, the Primus dependencies, Triton, AOTriton, AITER with CK enabled and a writable JIT compiler cache. Staging also needs `huggingface_hub`, `tokenizers` and `safetensors`. Provide a Primus environment matching the selected row. Versions below identify the measured software, including development builds. They are distinct from the MI355X setup.

| GPU | Full device | PyTorch build | HIP | amd-aiter | Full blocks recomputed |
|---|---|---|---|---|---:|
| MI325X | 256 GiB | `2.15.0+rocm10.3.0rc0` | 7.18.26481 | 0.1.31.post1 | 0 |
| MI300X | 192 GiB | `2.16.0a0+rocm10.3.0a20261111` | 7.18.26451 | 0.1.29 | First 12 |

Use a provisioned ROCm Primus container or matching host environment. The kit supplies source and launchers. It does not include PyTorch, AITER, a GPU driver or container images. The exact development builds may be unavailable on another system. When using a container, expose the allocated GPU and mount the kit, weights and writable output tree inside the same environment. All commands below run inside that environment.

MI300X used approximately 190.34 GiB of the 191.98 GiB visible on the measured system. Start with an idle allocation. Keep the allocator and attention settings fixed. If memory runs out, check competing processes and runtime versions before changing recomputation. Such a change creates a separate experiment.

### Verify the environment

Use an existing Primus environment with its matching ROCm packages. If the checkpoint tools are missing, install them in that environment before staging. Keep the PyTorch, AITER and Triton combination supplied by your ROCm distribution.

```bash
python -m pip install 'huggingface_hub>=0.34,<2' 'tokenizers==0.22.2' 'safetensors==0.8.0'
python -m pip check
python -c 'import torch, triton, aiter, tokenizers, safetensors, huggingface_hub; from aiter.ops import mha; assert callable(mha.flash_attn_varlen_func)'
```

If the exact software build is unavailable, record the substitute versions. Only proceed when the device, tensor and kernel checks pass. A successful run on another stack is a separate functional validation. Keep its rate separate from the original measurement. If the grouped attention probe fails, stop before training. Selecting a generic attention backend would change the experiment.

### Restore and stage the official weights

Start in the folder containing `setup_repro.py` and keep the same shell. Change the first line to `GPU=MI300X` for a 192 GiB device. The hardware check validates the gfx942 architecture and full memory class because some ROCm builds display a generic device name. Check the allocation's GPU model independently.

```bash
GPU=MI325X
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE HSA_OVERRIDE_GFX_VERSION
sha256sum -c SHA256SUMS
export WORK="$PWD/work"
export PRIMUS_ROOT="$WORK/Primus"
D="$PRIMUS_ROOT/examples/megatron/k2_horizon"
DENSE="$WORK/dense"
RUNS="$WORK/runs"
mkdir -p "$RUNS"
python - "$GPU" <<'PY'
import sys, torch
from importlib.metadata import version
assert torch.version.hip and torch.cuda.device_count() == 1
p = torch.cuda.get_device_properties(0)
gib = p.total_memory / 2**30
print(p.name, p.gcnArchName, gib, torch.__version__, torch.version.hip, version("amd-aiter"))
assert p.gcnArchName.split(":")[0] == "gfx942"
assert abs(gib - {"MI325X": 256, "MI300X": 192}[sys.argv[1]]) < 4
PY
```

For a new workspace, restore the bundle and its pinned Megatron-LM submodule, then download about 18 GB of weights. For an existing checkout, replace the setup command with `python setup_repro.py --target primus --work-dir "$WORK" --verify-only` and check that `$D` exists. Skip the fetch only if the same complete, verified 7B model is already staged. The launcher checks its files again.

```bash
python setup_repro.py --target primus --work-dir "$WORK"
python "$D/fetch_dense.py" "$DENSE" 7B
```

The downloader pins `IFM/K2-Horizon-7B` at `d6a80e21f447768a61f1c976aa8e7d8e82a20d57`. Leave `verified_files.json`, `pinned_revision.txt`, tokenizer and weight shards together under `$DENSE/7B`. The trainer tokenizes a fixed included passage, repeats it and shifts labels by one token. Neither a data download nor a saved optimizer is required.

### Run, then verify the result

Run from the kit root. Choose a new output directory for every attempt. The launcher copies committed Primus and Megatron-LM sources into the fresh run tree, applies the supplied `gfx942/overlay/` there and leaves the checkout intact. It selects grouped AITER attention with `GPU_ARCHS=gfx942`, `ENABLE_CK=1`, microbatch one and eight accumulated sequences per update. The MI300X path replays 12 layers during backward to fit memory. Both paths keep the same global batch of eight and sequence length of 8,192.

```bash
OUT="$RUNS/7B-$GPU"
bash gfx942/train_7b.sh "$GPU" "$DENSE" "$OUT"
grep -F 'K2_EXIT 7B 0' "$OUT/session.log"
python "$D/measure.py" 7B "$OUT"/output/training/trainer/*/logs/pre_trainer/rank-0/debug.log
```

The wrapper runs the scorer automatically. The last line reruns it from the saved log. Inspect `session.log` for asset and GPU checks and `7B.direct.log` for the training process. Require `K2_CDNA3_DISPATCH_OK 7B group` in the session log. Check the rank log for `K2_LIVE_OK 1 36`, the visit record below and `Training completed.`. All 15 updates must finish in order with finite nonnegative loss, positive finite gradient norms and no skipped or NaN steps. The first five updates warm up the model. Divide **655,360 targets** by the sum of the ten measured update times in seconds.

| Device | Required visit record | Observed ms/update | Historical tokens/s/GPU |
|---|---|---:|---:|
| MI325X | `K2_CDNA3_VISITS 0 group 4320 4320` | 6,573.16 | 9,970.24 |
| MI300X | `K2_CDNA3_VISITS 0 group 5760 4320` | 8,650.77 | 7,575.74 |

The extra 1,440 MI300X visits come from 12 recomputed layers × 8 microbatches × 15 updates. The measurements each cover one window. They describe the recorded workloads and carry no minimum speed requirement. For a repeat, change `OUT`, rerun the launch and checks, and pass both debug logs together to `measure.py 7B`. Report pooled target count divided by pooled time. If a kernel or asset check fails, preserve the logs and correct the dependency or data issue before timing again.

<a id="setup"></a>
## 1. Prepare once for the selected MI355X run

Use Bash on Linux, Git, Python 3.12, GNU tar and coreutils, a working directory without spaces and an existing ROCm PyTorch environment. Use an allocation with the requested GPUs. The kit does not allocate devices, configure a cluster, install GPU drivers or distribute checkpoints. The initial setup needs access to the public upstream repositories. Fetches need access to the pinned IFM model repositories. Respect model terms and run only reviewed code.

Choose **one** block for a fresh workspace. Start in the folder containing `setup_repro.py` and `SHA256SUMS`. If `work/` already contains the selected source, [reuse it](#reuse). Setup fetches public upstream Git objects, applies the included bundles and verifies the revisions. A successful source check does not download weights or start training.

**xLLM only** for native 7B, 36B and 375B

```bash
sha256sum -c SHA256SUMS && python setup_repro.py --target xllm
```

**Primus only** for dense models and 36B MoVA

```bash
sha256sum -c SHA256SUMS && python setup_repro.py --target primus
```

**Both** for the 375B Primus pipeline or the two 7B integrations

```bash
sha256sum -c SHA256SUMS && python setup_repro.py --target both
```

The default workspace is `work/`, next to the setup script. If you specify `--work-dir`, a relative path starts at your current working directory. After setup, choose a [runtime](#runtime) and [start a container](#containers) if needed. Then set [the path variables](#paths) in the shell you will use to run the model.

<a id="reuse"></a>
### Reuse an existing checkout

From the kit root, check the xLLM checkout created by the README with `python setup_repro.py --target xllm --verify-only`. For a custom workspace, set `WORK` to its absolute path and add `--work-dir "$WORK"` to each setup or verification command. Look for a verified checkout at `work/xllm`. A message saying “Bundle only verified” means the checkout is absent. This local check needs no network or GPU.

If you need both frameworks and already have one, restore only the missing target with the setup command above. For an older version, modified tree or interrupted restore, choose a fresh directory and preserve the old one.

<a id="paths"></a>
### Set path variables for new and existing workspaces

Run this block in the kit root. For a custom workspace, replace the `WORK` path with its absolute location. Only the selected checkouts have to exist. Restore these variables when entering another shell. Choose a fresh directory for each run.

```bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
export WORK="$PWD/work"
export P="$WORK/Primus" X="$WORK/xllm" RUNS="$WORK/runs"
export D="$P/examples/megatron/k2_horizon" M="$P/examples/mova_fsdp"
export L="$P/examples/k2_pipeline" B="$P/examples/k2_bridges"
export MC="$P/third_party/Megatron-LM" T="$X/rocm/k2"
export XBASE=743479eb753b3af14bf5561cd960469c9f796836
mkdir -p "$RUNS"
```

<a id="runtime"></a>
### Software and storage requirements

| Selected route | Requirements in addition to the host tools |
|---|---|
| All training | ROCm PyTorch with HIP and BF16, RCCL for multiple devices, Python dependencies for the selected model. Staging uses safetensors, tokenizers, huggingface_hub and Hugging Face access. The MoVA downloader also uses curl. Keep compiler caches writable. |
| Native xLLM | `python -m pip install -r "$T/requirements.txt"` adds the companion packages. The file pins einops 0.8.2, safetensors 0.8.0 and tokenizers 0.22.2. It allows NumPy >=1.26 and huggingface_hub >=0.34,<2. Keep the Triton build supplied with your ROCm PyTorch stack and use FSDP2 for distributed runs. Check that the active PyTorch build still exposes HIP. |
| Dense Primus | Primus v26.10-compatible stack, the checkout's pinned Megatron-LM submodule, AOTriton, AITER 0.1.29 with FAV3, tokenizers 0.22.2, safetensors 0.8.0, Triton, a working ROCm compiler and JIT toolchain. FlyDSL is required for 0.9B. |
| Primus MoVA | Primus Turbo grouped GEMM, AITER, Triton Gluon CDNA4 MFMA and direct-to-LDS interfaces. For the reference use Transformers 5.13.0 and the pinned IFM model files. |
| Primus 375B | Primus Turbo grouped GEMM, ROCm flash-attn, Triton and a validated multi-rail RCCL fabric on all four hosts. |
| 7B integrations | Both Git histories, the framework-specific installed dependencies and typeguard 4.5.0 for B. |

<a id="containers"></a>
### Choose a tested MI355X image

The following public images were used for the [independent repeat runs](TECHNICAL_REPORT.md#repeat). Choose by workload. Source setup does not install the runtime. If you use an equivalent preconfigured environment, compare its PyTorch and HIP versions and rerun the numerical checks.

| Workload | Docker Hub image | PyTorch | HIP |
|---|---|---|---|
| Native xLLM, Primus dense, 36B MoVA, route B, route C smoke | `rocm/primus:v26.10` | `2.16.0a0+rocm10.3.0a20261111` | `7.18.26451` |
| Primus 375B, including its 8K reference, and route C eight-GPU benchmark | `rocm/primus:v26.11-pytorch2.15-te2.21` | `2.15.0+rocm10.3.0rc0` | `7.18.26481` |

For Primus 375B the repeat covered preparation and reference generation only. See [§7](#pipeline) for the four-host training requirements. For native 375B the repeat covered staging and the PP prefix. For route C, both images ran the eight-GPU cases. Use v26.11 for comparison with the original timings.

**Example for a single-host run.** On an allocated Linux host with rootless Podman, start in the folder containing `setup_repro.py` after restoring the selected source. Set `LOCAL_SCRATCH` to a private, writable node-local directory with space for the run and an executable filesystem. Keep the device mask assigned to this job and check the visible device count inside the container. For a scheduler that does not export `ROCR_VISIBLE_DEVICES`, use its supported GPU allocation mechanism. Replace the image selection with `IMG="$IMG11"` for the second row.

```bash
set -euo pipefail
umask 077
: "${LOCAL_SCRATCH:?Set a private absolute path on node-local storage}"
: "${ROCR_VISIBLE_DEVICES:?Use the device mask for this allocation}"
mkdir -p "$LOCAL_SCRATCH/home"
IMG10=docker.io/rocm/primus@sha256:74f3095af3b6c6f0268c16e2d939a692499b00c136cd7dd94eb7847a7427cdcf
IMG11=docker.io/rocm/primus@sha256:28014c0cd15f5a481a8332fd842c2100ca4c87de69d207e743b4d31017c6dc1f
IMG="$IMG10"
podman pull "$IMG"
podman run --rm -it --pull=never --group-add keep-groups \
  --device /dev/kfd --device /dev/dri --shm-size=64g \
  -e ROCR_VISIBLE_DEVICES -e HOME=/scratch/home -e LOCAL_SCRATCH=/scratch \
  -v "$PWD:/kit" -v "$LOCAL_SCRATCH:/scratch" -w /kit \
  --entrypoint /bin/bash "$IMG"
```

Inside the container, [set the paths](#paths) and [check the devices](#preflight). To resume the README smoke test, run its step 3 here. The host's `$LOCAL_SCRATCH/home` holds its weights and logs. Save results before releasing local storage. For the distributed native and 375B recipes, add the case-specific mounts in [§4](#native-perf) or [§7](#pipeline) to the training container. Install any extra packages in the container where you will use them.

Allow about 18 GB of weight storage for 7B, 75 GB for 36B or 759 GB for 375B, with additional space for caches, reference files and staging. For the large Primus fetchers allow more than 100 GB for 36B or 800 GB for 375B. Keep the native and Primus 7B downloads in separate directories. They use different file lists and `verified_files.json` formats. When staging on a connected host, transfer the entire verified directory, including receipts, inputs and references, to the training environment.

<a id="models"></a>
### Identify the model before downloading

The Primus launchers select the following Hugging Face checkpoints. Confirm access to the model files from the staging host. Keep the full revision recorded by the downloader. If you need access or a different license, resolve that before staging. A model name alone can select a later revision.

| Model | Repository | Revision prefix |
|---|---|---|
| 0.9B | `IFM/K2-Horizon-0.9B` | `6b4f28e8` |
| 3.7B | `IFM/K2-Horizon-3.7B` | `364e884e` |
| 7B | `IFM/K2-Horizon-7B` | `d6a80e21` |
| 32B | `IFM/K2-Horizon-32B` | `ddf8fe2b` |
| 36B | `IFM/K2-Horizon-MoVA-36B-A4B` | `3fb5edfa` |
| 375B | `IFM/K2-Horizon-375B-A23B` | `7a17b47a` |

<a id="preflight"></a>
### Check the selected allocation

For a one-GPU run, check visibility before staging any weights. Change `EXPECTED` to 4 or 8 for the selected per-node case. On multiple nodes check each host.

```bash
EXPECTED=1 python - <<'PY'
import os, sys, torch
n = torch.cuda.device_count()
print(sys.version, torch.__version__, torch.version.hip, n)
assert __debug__ and torch.version.hip and n == int(os.environ["EXPECTED"])
for i in range(n):
    name = torch.cuda.get_device_name(i)
    print(i, name)
    assert "MI355X" in name.upper()
PY
```

ROCm uses PyTorch's `torch.cuda` device API. Run the preflight again after changing allocations. Keep the scheduler's device mask intact. The optional xLLM CPU check below needs no model data. First [set the path variables](#paths) and [install the xLLM dependencies](#runtime).

```bash
# Only for a restored native xLLM tree, after installing its companion packages
(cd "$X" && python -B rocm/k2/prepare.py verify && python -B rocm/k2/cpu_test.py)
```

Expect `CPU state roundtrip OK` after meta construction and three reduced-model updates. This checks the software path only.

<a id="native"></a>
## 2. First functional result · native xLLM 7B

For a fresh run, follow [xLLM setup](#setup) including the [path variables](#paths), [dependencies](#runtime) and [device check](#preflight). If you finished the README example, [set the path variables](#paths) and inspect the existing log below. [Weight mapping and reference results](TECHNICAL_REPORT.md#native-smoke).

```bash
python -B "$T/replay.py" 7b --weights "$HOME/k2-7b-weights" \
  --work "$HOME/k2-smoke" --fetch
```

The command fetches and checks 39 pinned IFM/K2-Horizon-7B files, stages the measured xLLM variant and runs three AdamW updates. Omit `--fetch` if you already have the exact local files. The 36-layer BF16 model sees the same 512 prediction targets at every step. It starts with new optimizer state.

**Inspect `$HOME/k2-smoke/output/hf.log`.** Replay calls the scorer automatically. To check the saved log again run `python -B "$T/score.py" 7b "$HOME/k2-smoke/output/hf.log"` and look for `PASS LOG_CHECK 7b`. Require a successful exit, three updates covering 1,536 targets, finite loss, gradient coverage, advancing optimizer counters and nonzero parameter movement. The recorded run had losses 0.466187, 0.382784 and 0.227510. On the first pre-update comparison, 511 of 512 top-1 predictions matched. Exact loss values are illustrative. This check cannot establish convergence, generalization or throughput. Stop here if the goal is one functioning native training loop.

<a id="primus-dense"></a>
## 3. Single-GPU 7B performance · Primus at 8K

Follow [setup](#setup) with `primus`, including the [path variables](#paths). [Dense results and kernel changes](TECHNICAL_REPORT.md#dense). You do not need an xLLM run. Start with 7B on one MI355X. The fetcher takes a **parent directory** and creates a model directory beneath it. The launch script takes that same parent. It checks device visibility, AOTriton selection, file hashes, model revision, Megatron commit and operator probes before starting the Primus CLI.

<a id="dense-storage"></a>
### Prepare the output directory for all dense sizes

The dense launcher sets `TMPDIR` to `<output>/tmp`. Put the **output directory itself** on a node-local filesystem that permits loading compiled kernels. Setting `TMPDIR` before launch is insufficient. Network storage caused HIP code-object loading and temporary-file cleanup errors in the repeat runs. Local XFS worked with the same training code. Weights can remain on shared storage.

For every dense size, run this block **after** setting the §1 paths. If you used the [Podman example](#containers), `LOCAL_SCRATCH` is already set. Otherwise set it to a private node-local directory first. Record the printed path to rescore or copy the logs later.

```bash
: "${LOCAL_SCRATCH:?Choose an existing executable node-local directory}"
RUNS="$(mktemp -d "$LOCAL_SCRATCH/k2-dense.XXXXXXXX")"
export RUNS
printf 'Dense runs in %s\n' "$RUNS"
```

### Run 7B on one MI355X

```bash
export DENSE="$WORK/dense"
python "$D/fetch_dense.py" "$DENSE" 7B
bash "$D/train.sh" 7B "$DENSE" "$RUNS/dense-7B"
```

Expect `K2_EXIT 7B 0` and `tokens/s/GPU=` in the terminal and `$RUNS/dense-7B/session.log`. Keep the rank-zero `debug.log` and `7B.direct.log`. The data loader tokenizes and repeats an included passage, then shifts the labels by one. No separate corpus is needed. The selected recipe uses 36 layers, BF16, microbatch 1, accumulation 8 and sequence length 8,192.

**Check the result.** Require 15 ordered steps, the expected batch, finite nonnegative loss, positive finite gradient norm, no skipped or NaN iterations and a final training-completion record. For 0.9B also check the live-layer and kernel-visit markers. Run each repeat in a fresh directory. To pool two 7B windows by token count and time, run the following after the first run passes.

```bash
bash "$D/train.sh" 7B "$DENSE" "$RUNS/dense-7B-repeat"
python "$D/measure.py" 7B \
  "$RUNS"/dense-7B/output/training/trainer/*/logs/pre_trainer/rank-0/debug.log \
  "$RUNS"/dense-7B-repeat/output/training/trainer/*/logs/pre_trainer/rank-0/debug.log
```

<a id="dense-variants"></a>
### Optional dense variants
Follow [setup](#setup) with `primus`, including the [path variables](#paths). Run the [dense output setup](#dense-storage) even if you skip 7B. See [model mapping and data types](TECHNICAL_REPORT.md#dense).
For another dense model set `SIZE` to exactly `0.9B`, `3.7B` or `32B`. Only 32B needs four visible GPUs. Use a new output name if you repeat the command.

```bash
export DENSE="$WORK/dense"
SIZE=3.7B
python "$D/fetch_dense.py" "$DENSE" "$SIZE"
bash "$D/train.sh" "$SIZE" "$DENSE" "$RUNS/dense-$SIZE"
```

| IFM model | GPUs | Global batch | Historical tokens/s/GPU | Measurement |
|---|---:|---:|---:|---|
| 7B | 1 | 8 | 20,286.61 | Two 5+10 windows, 1,310,720 targets in 64.6101 seconds |
| 0.9B | 1 | 32 | 86,931.61 | Two 5+10 windows |
| 3.7B | 1 | 8 | 29,061.63 | One 5+10 window |
| 32B | 4 | 4 | 3,513.68 | One 5+10 window, four-way FSDP2 |

**Rescore a four-GPU 32B run.** Expect `K2_EXIT 32B 0` after the automatic check. Keep all four original `rank-*/debug.log` files together. Pass just the `rank-0` path for each independent launch. The scorer checks model and input records on every rank, takes completion from rank 0 and reads all 15 updates from rank 3. Each global step counts once. Do not concatenate the logs or supply four paths for one launch.

```bash
python "$D/measure.py" 32B \
  "$RUNS"/dense-32B/output/training/trainer/*/logs/pre_trainer/rank-0/debug.log
```

The last ten updates contain 4 × 8,192 × 10 = 327,680 targets. Divide by their total seconds and by four for tokens/s/GPU.

Each 5+10 run has five warmups followed by ten timed optimizer updates. A repeat uses the same weight revision and inputs but a separate process and output tree. Do not pass the same log twice. A rate close to the historical reference alone does not establish a pass.

<a id="native-perf"></a>
## 4. Native xLLM performance and sparse cases

### 7B performance · eight GPUs, S=512

Follow [setup](#setup) with `xllm`, set the [path variables](#paths) and install the [companion packages](#runtime). See [performance results and numerical checks](TECHNICAL_REPORT.md#native-perf). This experiment can start independently of the single-GPU test. `--prepare-only` performs CPU staging. `--fetch` downloads the official files if needed. Omit `--fetch` for a pre-staged directory.

```bash
export NW="$WORK/native-weights/7b"
mkdir -p "$WORK/native-weights"
python -B "$T/replay.py" 7b-tuned --weights "$NW" \
  --work "$RUNS/whole-a" --prepare-only --fetch
```

Use these bindings inside the eight-GPU training environment. Use a fresh `--work` directory for each independent launch and bind its corresponding directories. The wrapper uses fixed mount points. Mount or stage them through your existing Linux allocation.

| Host path | Training path | Access |
|---|---|---|
| `$T` | `/tools` | Read-only |
| `$NW` | `/weights` | Read-only |
| `$RUNS/whole-a/src` | `/src` | Read-only |
| `$RUNS/whole-a/output` | `/output` | Writable, empty |

```bash
# Inside the allocation, with the mounts above
bash /tools/run.sh 7b-tuned
```

On the host, check the saved log.

```bash
python -B "$T/score.py" 7b-tuned "$RUNS/whole-a/output/whole48.log"
```

Require `K2M_MATCH`, `K2M_PERF` and `K2M_FINISH`, eight ranks, 24 complete updates and a passing numerical comparison. The recorded run used fixed windows of public code and documentation, BF16 compute, FP32 master weights, GBS 384, 48 sequences per rank and AdamW. The first four updates include checks. Time steps 5–24. Two independent trials observed **171,947.82 and 172,133.87 targets/s across the node** (41.24% and 41.29% MFU). To repeat, stage again with `--work "$RUNS/whole-b"` and rebind both `/src` and `/output`. Check the second log separately.

The checks include maximum loss gap 0.025, relative gradient-norm error 0.10, sampled gradient cosine at least 0.96 and relative L2 no more than 0.30. A separate diagnostic at a deeper layer found a larger error. The accepted short-window checks establish a limited result. Review [the acceptance checks and exclusions](TECHNICAL_REPORT.md#native-checks) before extending the run.

### Earlier 7B performance cases · eight GPUs, S=512

Choose one row. Keep its case name and log together. The tuned recipe above uses `whole48.log`.

| Case | Sequences per GPU | Global batch | Log under `output/` |
|---|---:|---:|---|
| `7b-base1` | 1 | 8 | `base1.log` |
| `7b-keep8` | 8 | 64 | `keep8.log` |
| `7b-eager24` | 24 | 192 | `eager24.log` |
| `7b-gate48` | 48 | 384 | `gate48.log` |

On the staging host, set `CASE` and prepare a fresh run directory. Omit `--fetch` if the checkpoint is already staged.

```bash
CASE=7b-base1
NW="$WORK/native-weights/7b"
RUN="$RUNS/$CASE-a"
mkdir -p "$WORK/native-weights"
python -B "$T/replay.py" "$CASE" --weights "$NW" --work "$RUN" --prepare-only --fetch
```

Use the same eight-GPU mount table as above, with `$RUN/src` at `/src` and `$RUN/output` at `/output`. Inside the allocation, set `CASE` to the same name you staged.

```bash
CASE=7b-base1
bash /tools/run.sh "$CASE"
```

Back in the staging shell, check the matching log. Require exit zero and `PASS LOG_CHECK` for that case. Each run has four warmup updates and 20 timed updates. Compare the reported throughput with the corresponding row of the [7B results](TECHNICAL_REPORT.md#native-perf) and retain the numerical checks.

```bash
python -B "$T/score.py" "$CASE" "$RUN/output/${CASE#7b-}.log"
```

<a id="native-sparse"></a>
### Alternative native cases · 36B and 375B

Follow [setup](#setup) with `xllm`, including the [path variables](#paths) and [dependencies](#runtime). Compare [36B](TECHNICAL_REPORT.md#native-36b) and [375B PP4](TECHNICAL_REPORT.md#native-pp4). Pick exactly one case in the staging block. Set `CASE=36b`, `CASE=375b` or `CASE=375b-pp`. Replace the first line only. Each size has its own pinned checkpoint directory.

```bash
CASE=36b
NW="$WORK/native-weights/${CASE%%-*}"
mkdir -p "$WORK/native-weights"
python -B "$T/replay.py" "$CASE" --weights "$NW" \
  --work "$RUNS/$CASE-a" --prepare-only --fetch
```

Use the preceding mount table with `$RUNS/$CASE-a` in place of `$RUNS/whole-a`. All 375B runs use the four-node settings in [the launch section](#launch), with separate writable output directories per host.

| Case | Additional bindings and command | Check |
|---|---|---|
| `36b` | Eight GPUs. Also bind `$T/hfref` at `/hfref` read-only. Run `bash /tools/run.sh 36b`. | `smoke1.log` must show `K2M_HF_COMPARE` passing, three 512-target updates per worker and `K2M_FINISH`. This checks function only. |
| `375b` | Four nodes. Run `bash /tools/run.sh 375b` once per host. | Three seeded synthetic updates, 32-rank coverage, complete optimizer state and rank-zero finish. No timed window. |
| `375b-pp` | Four nodes. First prepare the reference below. Bind it at `/prior` read-only, then run `bash /tools/run.sh 375b-pp` once per host. | Inspect `pp-rank0.jsonl`, sampled reference and boundaries, 14 updates and two independent 4+10 windows. The recorded rates were 60,188.73 and 60,419.94 targets/s across 32 GPUs at S=512 and GBS 2,048. |

For `375b-pp`, first mount the staged PP case, tools and weights on a **single GPU** with an empty writable `/output`. Run `python /tools/reference_375.py`. Require `PASS reference.f32` and SHA-256 `85690246baada05b812cc90f729891b39f0e8c8ca11ac09eab3265d0042b0874`. Use that output as the reference mount for training. The single-GPU helper reproduced this 61-layer prefix on MI355X. The full PP4 timing check requires the separate four-node launches.

After training, require zero exit status on every host and `PASS LOG_CHECK` for the selected case. On the staging host use the rank-zero output directory.

```bash
case "$CASE" in
  36b) LOG=smoke1.log ;;
  375b) LOG=moe375-hf-node-0.log ;;
  375b-pp) LOG=pp-rank0.jsonl ;;
  *) exit 2 ;;
esac
python -B "$T/score.py" "$CASE" "$RUNS/$CASE-a/output/$LOG"
```

<a id="bridges"></a>
## 5. Run the two 7B integrations

Route B starts with IFM configuration parsing and executes a dedicated Primus/Megatron trainer. Route C starts with the Primus CLI and dispatches to the IFM native loop. Follow [setup](#setup) with `both`, including the [path variables](#paths). See [route B](TECHNICAL_REPORT.md#route-b) and [route C](TECHNICAL_REPORT.md#route-c). Choose just the route you need. Both export the pinned upstream revisions into a new directory. Do not apply their changes over the native ROCm branch manually. Confirm both Git histories are present. The CPU checks can run before any download.

**Before route B**, use a fresh shell in the v26.10 environment with the §1 variables set. The container can preselect an attention backend that conflicts with Megatron's automatic selection. Clear the three overrides for this route only, including when starting a new shell for the eight-GPU run. Route C imports Primus, including `loguru`, even for the tiny CPU check.

```bash
python -m pip install typeguard==4.5.0
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN
```

**Route B CPU check** verifies IFM configuration parsing and the Primus plan.

```bash
cd "$P"
python "$B/run.py" b-smoke --xllm "$X" --output "$RUNS/b-plan" --cpu-test
```

**Route C CPU check** verifies three tiny updates with Gloo.

```bash
python "$B/run.py" c-smoke --xllm "$X" --output "$RUNS/c-tiny" --cpu-test
```

For either GPU route, obtain `$WORK/dense/7B` using the §3 fetcher. Keep both `verified_files.json` and `pinned_revision.txt`. If needed, fetch with `python "$D/fetch_dense.py" "$WORK/dense" 7B`. Use one visible GPU for the selected smoke test.

**Route B on one GPU**

```bash
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN
python "$B/run.py" b-smoke --xllm "$X" --output "$RUNS/b-one" \
  --weights "$WORK/dense/7B" --megatron "$MC" --execute
```

**Route C on one GPU**

```bash
python "$B/run.py" c-smoke --xllm "$X" --output "$RUNS/c-one" \
  --weights "$WORK/dense/7B" --execute
```

Read `output/worker.log` inside each run. Require exit zero, `PASS B` or `PASS C`, three finite losses, nonzero sampled changes and an advancing optimizer. The two cases process different inputs. Do not compare their loss values directly.

Choose one route on an eight-GPU allocation. The runner verifies each case automatically.

**Route B on eight GPUs**

```bash
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN
for c in b-f2 b-f5; do
  python "$B/run.py" "$c" --xllm "$X" --output "$RUNS/$c" \
    --weights "$WORK/dense/7B" --megatron "$MC" --execute
done
```

To recheck the saved B candidate without training again, run the following command.

```bash
python "$B/verify.py" b-f5 "$RUNS/b-f5/output"
```

**Route C on eight GPUs**

Use [v26.11 with PyTorch 2.15](#containers) for the original stack. Restore the §1 paths in the new shell and mount the previously verified Primus 7B weights.

```bash
for c in c-b16 c-b48 c-b48r; do
  python "$B/run.py" "$c" --xllm "$X" --output "$RUNS/$c" \
    --weights "$WORK/dense/7B" --execute
done
```

To recheck the saved C batch-48 run without training again, run the following command.

```bash
python "$B/verify.py" c-b48 "$RUNS/c-b48/output"
```

B at GBS 1,024 and S=512 observed 131,295 → 172,636 tokens/s across eight GPUs, +31.49% on separate node allocations with five warmups and ten timed updates. C at GBS 384 and S=512 observed 173,561 and 173,442 tokens/s over two launches, each with three control steps, three warmups and ten timed updates. Compare C's first batch-48 run with its restart. The bridge verifier checks the recorded steps and timing. Review the numerical controls in `examples/k2_bridges/MEASUREMENTS.md` before interpreting a speed change.

<a id="mova"></a>
## 6. Primus 36B MoVA at 8K

To reproduce the [two-host results](TECHNICAL_REPORT.md#mova-isolation), complete steps 1 and 2 once, then run [step 3A](#mova-isolation) twice in separate processes on each host. For the original comparison, choose [step 3B](#mova-original) instead. Each trial compares R123 (A) with R143 (B) on the same eight GPUs. Both use expert parallelism of two and deterministic synthetic token IDs. The separate 32-position reference uses fixed natural language.

### 1. Stage the weights on a connected Linux host

Start at the kit root. Run [setup](#setup) with `primus` and [set the paths](#paths). Use a path without spaces, Python 3.12, **curl** and **more than 100 GB free**. Run this in the host shell before opening the container. The tested v26.10 image lacks curl. The downloader verifies all 48 shards and the metadata against the pinned revision.

```bash
command -v curl
export MV="$WORK/mova36"
mkdir -p "$MV/weights"
(cd "$MV/weights" && python3 "$M/download.py")
test -s "$MV/weights/verified.json"
```

### 2. Build the reference on one MI355X

Review the downloaded `configuration_k2_horizon.py` and `modeling_k2_horizon.py`. The reference builder imports these local files after verifying their hashes. Use the [v26.10 container command](#containers) with the entire kit mounted writable at `/kit` and private local storage at `/scratch`. Inside the container, start in `/kit`, [restore the paths](#paths) and [check for one visible GPU](#preflight). These examples use the default `/kit/work`. If staging elsewhere, transfer the complete verified directory, including receipts.

```bash
export MV="$WORK/mova36"
python -m pip install transformers==5.13.0
python "$M/hf_reference.py" --weights "$MV/weights" --work "$MV/hfref" --meta-only
python "$M/hf_reference.py" --weights "$MV/weights" --work "$MV/hfref"
```

Exit the reference container. Keep `work/mova36/weights` and `work/mova36/hfref` together. Both training paths use the same verified inputs.

<a id="mova-isolation"></a>
### 3A. Train with a dedicated compute stream

Use a dedicated Linux node with eight MI355X GPUs. Start a **fresh [v26.10 container](#containers)** on that allocation. Use the same command with `-v "$PWD:/kit:ro"` for the kit and `-v "$LOCAL_SCRATCH:/scratch"` for writable node-local storage. Keep the restored Git repositories and their metadata under `/kit/work`. The scratch filesystem must allow execution and have room for another source tree, compiler caches, logs and raw traces. Keep the scheduler's device mask intact. The probe requires HIP `7.18.26451`, Python 3.12, all 256 compute units per GPU, normal priority and the default HIP queue policy. Use the image's Git, Bash, GNU coreutils and `torchrun`.

Inside the container, run the [device check](#preflight) with `EXPECTED=8`. Then run the following from the kit root. Choose an unused trial name. The runner rejects an existing destination.

```bash
set -euo pipefail
umask 077
cd /kit
export WORK="$PWD/work" RUNS=/scratch/runs
export P="$WORK/Primus" MV="$WORK/mova36"
mkdir -p "$RUNS"
TRIAL="$RUNS/mova-private-01"
sha256sum -c SHA256SUMS
test -s "$MV/weights/verified.json"
test -s "$MV/hfref/tokens.json"
test -s "$MV/hfref/hf_logits.safetensors"
python -IB mova36-isolation/run.py "$P" "$TRIAL" --train "$MV"
```

The [runner](mova36-isolation/run.py) copies the pinned Git revisions, applies the four-file patch in the trial directory and checks the [staged tree](PORTING.md#mova-isolation). It creates a dedicated HIP stream for main computation and sets the regular queue pool limit to one. Use this entry point for the isolated run. The original `train.sh` only accepts limits of 2 or 3.

1. Expect `PROBE_CHECK_PASS` after the eight-rank test of gradients, transfers, device masks and queue separation. If it stops, inspect `$TRIAL/probe.log` before retrying. Use an allocation with `HSA_CU_MASK`, `ROC_GLOBAL_CU_MASK`, `DEBUG_HIP_DYNAMIC_QUEUES` and `DEBUG_HIP_IGNORE_STREAM_PRIORITY` unset.
2. Expect `PASS MoVA training and rank timing` and both `base` and `winner` queue checks. Each capture must show 1,184 collective kernels on a queue separate from the main compute queue. The checker also reports auxiliary operations that still use the communication queue.
3. Require exit code zero and `R143 target reached for this run`. The checker tests the [paired speed criteria](#mova-checks) and separately requires at least **9,985.90 target tokens/s/GPU** pooled over B1 and B2. A numerical or timing pass alone is insufficient. Review the [overlap evidence and limits](TECHNICAL_REPORT.md#mova-isolation).

Keep the complete trial directory, including `probe.log`, the staged Primus tree, `result/summary.json`, eight rank logs and the raw and compressed traces in `result/base-trace` and `result/winner-trace`. Recheck the saved run without launching training from `/kit` with the same `TRIAL` path.

```bash
python -B mova36-isolation/check.py "$TRIAL"
```

Repeat step 3A in a new process on the same eight GPUs with `mova-private-02`. Use separate destinations on each host. Save all valid and failed attempts before releasing scratch space. Review logs and traces for local paths and device identifiers before sharing. To return to the original implementation, use the unchanged checkout in step 3B.

<a id="mova-original"></a>
### 3B. Run the original launcher

On a dedicated eight-GPU node, use the [v26.10 container](#containers) with a writable run directory. Restore the [§1 variables](#paths) and [check eight devices](#preflight). Keep the same inputs from steps 1 and 2. The launcher checks the device type, Gluon operations and reference bytes, starts training and runs the measurement check.

```bash
export MV="$WORK/mova36"
unset MOVA_HW_QUEUES PYTORCH_CUDA_ALLOC_CONF PYTORCH_HIP_ALLOC_CONF PYTORCH_ALLOC_CONF
bash "$M/train.sh" "$MV" "$RUNS/mova-8k"
```

To recheck a completed run without launching training, keep the eight rank logs beside the summary and run the following command.

```bash
python "$M/measure.py" "$RUNS/mova-8k/summary.json"
```

<a id="mova-checks"></a>
### Check either training path

Expect `MOVA_GLUON76`, a successful Primus exit and an `ABBA control=... candidate=...` line. Retain `console.log`, `primus.log`, `summary.json` and all per-rank evidence. After the diagnostic, the order must be **base, winner, confirm, repeat**. Each arm warms up twice and times 40 updates, each with 64 × 8,192 targets. Pool the first and last arms as A, the middle two as B. The scorer compares R143 against R123 within the same launch. To compare the two launchers, compare B with B on the same devices.

**R143 reference.** Keep BF16, eight sequences per GPU, global batch 64 and synthetic token IDs. Both arms use the two-hop feed-forward input-gradient reduction. The candidate computes remote rows first to overlap transfers with local work and combines two weight gradients in one kernel. Count every timed update, including allocation retries. In A–B–B–A order, the measured windows took 268.2816, 262.7171, 262.3110 and 268.5570 seconds. Divide 41,943,040 positions per arm by the sum of its two windows in seconds and by eight GPUs. The measured rates were **9,766.21 → 9,985.90 tokens/s/GPU (+2.25%)**.

**Check the result.** For the independent 32-token input, require at least 25 matching top-1 choices, absolute loss difference at most 0.12, maximum logit error at most 4 and CE difference at most 0.001. The summary checker validates window order, lengths, status, finite times and target counts. A speed claim additionally requires the numerical checks, two complete candidate windows, control drift at most 0.5%, candidate gain strictly above 1%, and a review of the communication traces. A successful summary alone does not establish all of those conditions.

<a id="queue-check"></a>
### Optional diagnostic for the original launcher

For this diagnostic, start with [step 3B](#mova-original). Its `queue-limit.txt` should record `GPU_MAX_HW_QUEUES=2`. If throughput varies across hosts or restarts, keep the allocation, container, model files and input fixed. Repeat in a new process with the same eight GPUs and a fresh output directory.

```bash
export MV="$WORK/mova36"
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_HIP_ALLOC_CONF PYTORCH_ALLOC_CONF
MOVA_HW_QUEUES=3 bash "$M/train.sh" "$MV" "$RUNS/mova-8k-q3"
cat "$RUNS/mova-8k-q3/queue-limit.txt"
python "$M/measure.py" "$RUNS/mova-8k-q3/summary.json"
```

The original `train.sh` accepts 2 or 3 for `MOVA_HW_QUEUES`. The launcher sets the HIP queue limit before starting any workers. Check for `GPU_MAX_HW_QUEUES=3` in the second run. Compare control with control and candidate with candidate across the two launches. The gain printed by each scorer compares the two implementations **within** that launch. Keep the memory checks enabled. If either candidate window is missing, report the stop condition and exclude that launch from rate comparisons.

For an overlap diagnosis, inspect the communication and compute intervals in the per-rank profiles. Compare the hardware queue IDs and time ranges of expert-parallel V-gradient exchange and expert-gradient reduce-scatter with the main compute kernels. A limit alone does not establish queue placement. See [the measured queue experiment](TECHNICAL_REPORT.md#queues).

<a id="pipeline"></a>
## 7. Four-node Primus 375B training

### Stage inputs for the Primus pipeline

Follow [setup](#setup) with `both` and set the [path variables](#paths). This restores Primus and the public IFM code used as text. Only Primus runs the training job. For native xLLM, use [§4](#native-sparse) instead. See [Primus S512 timings](TECHNICAL_REPORT.md#s512) and [8K repeat checks](TECHNICAL_REPORT.md#s8192). Provision enough space for the 61 verified shards, temporary cache and working files. The text builder reads exactly 272 public source and documentation files from an unprefixed archive of the upstream IFM commit. It tokenizes them with the pinned tokenizer and builds compressed 512-target, 8,192-target and reference fixtures. Preserve the source archive commit, file order and line endings.

```bash
export BIG="$WORK/pipeline375"
mkdir -p "$BIG/weights" "$BIG/prior"
python "$L/fetch.py" "$BIG/weights"
git -C "$X" archive --format=tar "$XBASE" > "$BIG/ifm.tar"
python "$L/build_inputs.py" "$BIG/ifm.tar" "$BIG/weights/tokenizer.json" "$BIG/inputs"
```

Use `python "$L/fetch.py" "$BIG/weights" --offline` to recheck an already staged model. The builder requires a new input directory and checks the decoded token bytes. The input digests start with `e16b32b4` (512), `1acd5161` (8K) and `f2c803a3` (reference). Repeated or overlapping windows are intentional.

### Create the Primus reference files

Mount `$BIG/weights` at `/weights` and `$BIG/inputs` at `/inputs` read-only. Mount `$BIG/prior` at `/prior` writable for the one-GPU prefix generator. Keep the Primus checkout visible with `$L` pointing to its `examples/k2_pipeline` directory.

On **one GPU**, generate the 32-position prefix. Require `K2_PREFIX_OK` and the full SHA-256 specified for the native PP reference in §4.

```bash
python "$L/prepare_reference.py"
```

For **8K only**, use [v26.11 with PyTorch 2.15 and HIP 7.18.26481](#containers). In repeat testing, v26.10 twice produced an identical file with the wrong digest despite 32/32 matching prefix predictions. The exact 64-position file digest below is required even when the prefix check passes.

Run the next block on **eight GPUs on one node** with a fresh writable `/output` and `/prior` read-only. The reference reader expects its own `tokens.xz` next to its Python source. Keep these reference logs separate from the training logs. Copy only the two long-reference files to the prior directory.

```bash
export RCCL_DIRECT_ALLGATHER_DISABLE=1
mkdir /output/ref-build
cp "$L/reference_stream.py" /inputs/reference/tokens.xz /output/ref-build/
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  /output/ref-build/reference_stream.py
echo 'ea5d7639b8d88a734a96d2a96b48a3a871c04a665a1eb460464c90326c766423  /output/long.f32' | sha256sum -c -
```

On the staging host copy `long.json` and `long.f32` from that output directory into `$BIG/prior` beside `reference.f32` before remounting it for training.

The 8K reference checks positions 0–31, 4,088–4,103 and 8,176–8,191 of the first sample. A hash mismatch is an investigation point. Check the input hashes and numerical stack before proceeding. Never replace expected hashes to bypass this check.

<a id="launch"></a>
### Launch and verify

Arrange **one shell per host on four hosts**, each exposing exactly eight MI355X GPUs. Use the facility's validated multi-rail setup, a shared reachable `MASTER_ADDR`, a common unused `MASTER_PORT` and a unique `NODE_RANK` (0, 1, 2 or 3). Test the fabric for correct small-message collectives before training. Use identical source and weights on all hosts. Use separate initially empty writable output paths on each host, mounted at `/output`.

Set the following variables in every host shell before launching the selected route.

```bash
: "${MASTER_ADDR:?set a common rendezvous address}"
: "${MASTER_PORT:?set a common free port}"
: "${NODE_RANK:?set a distinct rank from 0 to 3}"
export MASTER_ADDR MASTER_PORT NODE_RANK RCCL_DIRECT_ALLGATHER_DISABLE=1
```

**Native xLLM** uses the [§4 mounts and commands](#native-sparse). Run only the selected case once per host. Only `375b-pp` needs the native reference at `/prior`. The wrappers start the local workers. Continue with the §4 log checks and skip the Primus commands below.

**Primus** requires a full Primus Git checkout, including `.git`, on each host. Bind the same Primus reference files at `/prior` read-only on every host. Select `SEQ=512` or `SEQ=8192` consistently. The longer run requires the long reference. Start the wrapper **once per node, concurrently**. It starts eight local workers. Launch a second time with the same recipe, fresh processes and new output directories.

```bash
SEQ=8192
bash "$L/train.sh" "$SEQ"
```

For Primus, collect each host's output under its own subdirectory of one run directory. For example, place the first 512 run under `$RUNS/pp512-a/node0` through `node3` and the second under `$RUNS/pp512-b`. Each run must contain exactly 32 distinct `measure-*.jsonl` files. Use the following check **only for the length you selected**.

**S512 only**

```bash
python "$L/measure.py" 512 "$RUNS/pp512-a" "$RUNS/pp512-b"
```

**S8192 only**

```bash
python "$L/measure.py" 8192 "$RUNS/pp8192-a" "$RUNS/pp8192-b"
```

Verify all four process exits, 32 unique ranks, all 14 unskipped steps, passing pre-update comparisons, optimizer counters, finite positive gradient norms, changes in both master and BF16 weights and a final completion event. Time steps 5–14 using the slowest synchronized rank. Keep the two sequence lengths separate. For a rate comparison, require two independent complete windows of the **same** recipe. A single window supports only a functional claim in this comparison.

Each rank records a recipe identity in its first-step `begin` event. It covers the staged Primus source and configuration (including the selected overlay), measurement code, training arguments, K2 switches, BLAS preferences, RCCL direct-all-gather setting and CPU thread limits. Every rank and launch must agree on these fingerprints and on PyTorch and HIP versions. Hardware assignments, rendezvous ports and output paths may change. Disclose any allocation changes and check the rest of your software and network environment independently.

A mismatch or missing identity stops pooling with a nonzero exit and no combined score. Keep each launch in a fresh directory. For logs that predate the recipe identity check, pass **one directory at a time** for a functional check. For example, run `python "$L/measure.py" 512 "$RUNS/pp512-a"`. To report a new paired result, use the same kit version and recipe for both launches. The table below contains historical measurements collected before this check was added.

| Sequence | Global / microbatch | Timed targets per launch | Recorded pool on 32 GPUs | Pre-update reference |
|---|---:|---:|---|---|
| 512 | 512 / 4 | 2,621,440 | 92,772.55 targets/s, 17.50% MFU | 32/32 prefix top-1 matches |
| 8,192 | 48 / 1 | 3,932,160 | 74,517.99 targets/s, 15.66% MFU | 63/64 across the three sampled windows |

The two 8K runs took 52.749968427 and 52.785890285 seconds on their respective slowest ranks. Divide 7,864,320 supervised targets by 105.535858712 seconds and then by 32 for **2,328.69 targets/s/GPU**. On both runs the long-input comparison matched 31/32, 16/16 and 16/16 positions respectively. Do not substitute the short-prefix check for the long-input comparison. The sequence length, batch and activation policy all changed. These are two distinct results.

<a id="troubleshooting"></a>
## 8. Diagnose a failed run

| Symptom | First check |
|---|---|
| HIP code-object or temporary-file error on a dense run | Place the [entire run directory on local storage](#dense-storage) and retry with a new output name. |
| 32B finished but the scorer sees zero steps | Verify the [current Primus revision](PORTING.md#identity). Keep all four rank logs in their original directories and supply the rank-0 path once. |
| Route B reports conflicting attention settings | [Clear all three NVTE overrides](#bridges) in the training shell. |
| 8K reference passes its prefix check but the hash differs | Recheck the [v26.11 image digest](#containers) and all input pins before regenerating `long.f32`. |
| Bundle lists missing prerequisites | Check network access to the upstream Git repositories and the pinned base commits. Both the clone and the GitHub source archive include the bundles. A ZIP of upstream Primus or xLLM cannot replace the Git history that setup fetches. |
| Revision, hash or source-set mismatch | Use a new directory. Check the pinned commit, LF line endings, full tokenizer and manifest files, and the selected case's receipt format. The pipeline needs the upstream IFM archive, without a prefix. |
| GPU count or device check fails | Check the allocation and the HIP version in §1. Do not override a scheduler's mask to use another user's GPU. |
| AITER, FlyDSL, Gluon or fused kernel probe fails | Record the first error, compiler and package versions. Restore the compatible operator stack. A fallback kernel changes the experiment. |
| Out of memory | Use idle devices and the exact case, microbatch and recomputation settings. A smaller batch is a new case. Keep its result separate. |
| A node hangs or returns inconsistent data | Check all four nodes' launch times, address, port, fabric interfaces and collective integrity. Verify the RCCL workaround is active. Isolate failed ranks before retrying. |
| Non-finite value, reference failure, skipped step or missing log | Discard the window. Inspect the earliest failing rank, reference generation, tensor layout and route checks. Preserve the failed output for diagnosis. |

## 9. Record what passed

Retain the branch and submodule commits, runtime versions, device count, checkpoint and input digests, recipe, global batch, sequence length, optimizer settings, launch status, all-rank coverage and validation summary. Report the number of warmups and measured steps, aggregate or per-GPU units, and every independent repeat. Use total valid target positions divided by total synchronized seconds, then divide by GPU count only for a per-GPU figure. The [technical report](TECHNICAL_REPORT.md) gives the reference values, including failures and comparisons that cannot be interpreted as isolated speedups.
