# K2 Horizon pretraining on AMD Instinct GPUs

[Run guide](REPRODUCE.md) · [Technical report](TECHNICAL_REPORT.md) · [Porting guide](PORTING.md) · [Third-party notices](THIRD_PARTY.md)

Use the public K2 Horizon checkpoints to run short, reproducible pretraining tests on AMD Instinct GPUs. Each recipe specifies the input, batch size, numerical checks and timing window. The checkpoints download separately. The repository includes incremental Git bundles for Primus and native xLLM. The optional [36B compute-stream patch](REPRODUCE.md#mova-isolation) applies to a separate copy of the restored Primus source.

| Start here | Hardware | What you can verify |
|---|---|---|
| [Native xLLM 7B](#native-start) | 1 MI355X | Check the source on CPU, then run three optimizer updates on one GPU. |
| [Primus 7B at 8K](REPRODUCE.md#primus-dense) | 1 MI355X | Measure ten timed updates after five warmups. |
| [Primus 7B on gfx942](REPRODUCE.md#gfx942) | 1 MI325X or 1 MI300X | Choose the attention and memory settings for your GPU. |
| [Primus 36B at 8K](REPRODUCE.md#mova) | 1 MI355X for the reference, then 8 on one host | Run R143 with a dedicated compute stream and check that collective operations use a separate queue. |
| [All recipes](#recipes) | 1–32 GPUs | Find dense, expert-parallel and pipeline runs by model. |

## 1. Get the files

Use Linux, Bash, Git, Python 3.12 and GNU coreutils. Choose a new directory on a path without spaces. No GitHub sign-in is required.

```bash
git clone --depth 1 https://github.com/alfuyao-amd/K2-Horizon-Pretraining-on-AMD.git
cd K2-Horizon-Pretraining-on-AMD
```

For **Code → Download ZIP**, extract the archive and enter the folder containing `setup_repro.py` and `SHA256SUMS`. All instructions start at this repository root. To record the code version after cloning, run `git rev-parse HEAD`.

<a id="native-start"></a>
## 2. Prepare the 7B check without a GPU

For **MI325X or MI300X**, go straight to [Primus on your GPU](REPRODUCE.md#gfx942). For another workload, [choose its setup](#recipes) and skip steps 2 and 3.

This step fetches the public xLLM base from GitHub, applies the pinned changes and checks the nine source variants. No weights are downloaded. If `work/xllm` already exists, [verify and reuse it](REPRODUCE.md#reuse) instead.

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
python setup_repro.py --target xllm
python -B work/xllm/rocm/k2/prepare.py verify
```

Expect `OK` for each listed file and nine `PASS` lines. These checks cover the source files only.

## 3. Train for three steps on one MI355X

Before fetching weights, [check that one MI355X is visible](REPRODUCE.md#preflight). Use an active ROCm PyTorch environment with RCCL and FSDP2. The [tested container instructions](REPRODUCE.md#containers) use `rocm/primus:v26.10` for this check. If you start a container, keep `$HOME` on a writable mount so the download and log survive exit. Allow **about 18 GB** for the official 7B weights plus space for caches and scratch. This step needs access to Python packages and Hugging Face.

```bash
set -euo pipefail
unset PYTHONOPTIMIZE
python -m pip install -r work/xllm/rocm/k2/requirements.txt
python -B work/xllm/rocm/k2/replay.py 7b --weights "$HOME/k2-7b-weights" \
  --work "$HOME/k2-smoke" --fetch
```

**Look for `PASS LOG_CHECK 7b`.** The [training log](REPRODUCE.md#native) at `$HOME/k2-smoke/output/hf.log` records three AdamW updates. This checks updates on fixed text. Throughput and convergence require separate tests. For a repeat, choose a new `--work` path and omit `--fetch` if the weights are already verified. [Troubleshooting](REPRODUCE.md#troubleshooting)

<a id="recipes"></a>
## Find a recipe or result

Choose one row. Each run guide links to its setup. For Primus dense jobs, place the run directory on [node-local storage](REPRODUCE.md#dense-storage) so compiled kernels can load. The report describes historical measurements and points to files in the [restored source trees](TECHNICAL_REPORT.md#source-map).

| Workload | GPUs | Run and verify | Technical details |
|---|---|---|---|
| 7B xLLM · three updates | 1 MI355X | [Functional check](#native-start) | [Weight mapping and logit checks](TECHNICAL_REPORT.md#native-smoke) |
| 7B xLLM · 512 tokens | 8 MI355X | [Measure throughput](REPRODUCE.md#native-perf) | [Five recipes](TECHNICAL_REPORT.md#native-perf) · [Numerical checks](TECHNICAL_REPORT.md#native-checks) |
| 7B Primus · 8K tokens | 1 MI355X | [Measure throughput](REPRODUCE.md#primus-dense) | [Dense kernels](TECHNICAL_REPORT.md#dense) |
| 7B Primus · 8K tokens | 1 MI325X or MI300X | [Run on gfx942](REPRODUCE.md#gfx942) | [Attention and memory](TECHNICAL_REPORT.md#gfx942) |
| 0.9B, 3.7B or 32B Primus · 8K | 1, 1 or 4 MI355X | [Dense variants](REPRODUCE.md#dense-variants) | [Mapping and tuning](TECHNICAL_REPORT.md#dense) |
| 36B MoVA Primus · 8K | 8 MI355X | [Stage inputs](REPRODUCE.md#mova) · [Dedicated compute stream](REPRODUCE.md#mova-isolation) · [Original launcher](REPRODUCE.md#mova-original) | [Two-host results](TECHNICAL_REPORT.md#mova-isolation) · [R143](TECHNICAL_REPORT.md#mova) |
| Optional 36B MoVA experiment · 8K | 8 MI355X | [Fixed dQ and dKV kernels](OPTIONAL-MOVA36.md) | A separate numerical test passed. The repeat failed the additional timing audit. |
| Optional 36B MoVA V118lb · 8K | 8 MI355X | [Replay four training windows](OPTIONAL-MOVA36-V118.md) | Both candidate windows exceeded 12,692 target tokens/s/GPU. The timing audit failed. |
| 375B Primus PP4 · 512 or 8K | 32 MI355X | [Stage and run two windows](REPRODUCE.md#pipeline) | [512 timing](TECHNICAL_REPORT.md#s512) · [8K checks](TECHNICAL_REPORT.md#s8192) |
| 36B or 375B xLLM · 512 | 8 or 32 MI355X | [Native checks and PP4](REPRODUCE.md#native-sparse) | [36B](TECHNICAL_REPORT.md#native-36b) · [375B PP4](TECHNICAL_REPORT.md#native-pp4) |
| 7B xLLM ↔ Primus | 1 or 8 MI355X | [Integration tests](REPRODUCE.md#bridges) | [Route B](TECHNICAL_REPORT.md#route-b) · [Route C](TECHNICAL_REPORT.md#route-c) |

[Independent repeat measurements](TECHNICAL_REPORT.md#repeat) · [Models](REPRODUCE.md#models) · [Runtime](REPRODUCE.md#runtime) · [Throughput and MFU formulas](TECHNICAL_REPORT.md#metrics) · [Rebuild from upstream](PORTING.md#identity)
