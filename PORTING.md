# Level 2 · Reconstruct the port from upstream

Use this guide to **audit the patch set, maintain the port or prepare a rebase**. To run a finished trainer or check its speed, use [Level 1](REPRODUCE.md) directly. No step here is a prerequisite for a Level 1 run.

There are two kinds of history. The delivered Git commits group changes by implementation. The [technical report](TECHNICAL_REPORT.md) describes the original experiments, including unsuccessful variants and performance changes. Many experiments share one commit. The initial native xLLM port is one consolidated commit. An exact chronological replay of every experiment is unavailable. This procedure instead reconstructs each delivered source tree from its **clean upstream parent**, verifies its Git tree ID and checks the route at the points where its dependencies are present.

<a id="identity"></a>
## 1. Select a clean baseline

| Tree | Public source and base commit | Local review branch and bundle |
|---|---|---|
| Primus | AMD-AGI/Primus at `f7f931485151b1b86fc7322f74f4c69934dec09a` | `k2-horizon/ifm-repro` in `primus-k2-mi355x.bundle` |
| xLLM | ifm-ai/xllm at `743479eb753b3af14bf5561cd960469c9f796836` | `rocm/k2-horizon-native` in `xllm-native.bundle` |

The [kit](README.md) includes both incremental bundles, whether cloned or downloaded as a GitHub archive. Each bundle requires its public upstream base objects. Use full-history upstream clones for this audit. An upstream source ZIP lacks those objects.

Use Bash on Linux with Git, Python 3.12 and sufficient space for a second source checkout. Start at the repository root containing `setup_repro.py` and `SHA256SUMS`. Use a **new scratch directory**. The following commands fetch the review commits as local references. They do not publish or push anything.

```bash
set -euo pipefail
umask 077
export KIT="$PWD"
sha256sum -c SHA256SUMS
export AUDIT="$(mktemp -d "$HOME/k2-port.XXXXXXXX")"

# Choose xllm or primus. To inspect the other stack, repeat in a new AUDIT directory.
STACK=xllm
case "$STACK" in
  xllm)
    EXPECTED=ea6c0b295ee98d352331a004d6da45a805118886
    TREE=ec5d9fec9f1c8fb33e4be74436ae161f29677af7
    URL=https://github.com/ifm-ai/xllm.git
    BASE=743479eb753b3af14bf5561cd960469c9f796836
    BRANCH=rocm/k2-horizon-native
    BUNDLE="$KIT/xllm-native.bundle"
    ;;
  primus)
    EXPECTED=6521e96eab0207db9a7e87b3bb2f34c81096ef9a
    TREE=7fdd0ac65e1b8744b2710b5ee998e9c45c0bb427
    URL=https://github.com/AMD-AGI/Primus.git
    BASE=f7f931485151b1b86fc7322f74f4c69934dec09a
    BRANCH=k2-horizon/ifm-repro
    BUNDLE="$KIT/primus-k2-mi355x.bundle"
    ;;
  *) exit 2 ;;
esac
git clone --no-checkout -c core.autocrlf=false "$URL" "$AUDIT/source"
cd "$AUDIT/source"
git switch --detach "$BASE"
git bundle verify "$BUNDLE"
git fetch "$BUNDLE" "refs/heads/$BRANCH:refs/review/k2"
TIP=$(git rev-parse refs/review/k2)
test "$TIP" = "$EXPECTED"
test "$(git rev-parse HEAD)" = "$BASE"
git merge-base --is-ancestor "$BASE" "$TIP"
git log --reverse --format='%H %s' "$BASE..$TIP"
```

The two base revisions above are the compatibility points. To record the exact two tips without cloning the second stack, use the local bundle headers.

```bash
git bundle list-heads "$KIT/primus-k2-mi355x.bundle" refs/heads/k2-horizon/ifm-repro
git bundle list-heads "$KIT/xllm-native.bundle" refs/heads/rocm/k2-horizon-native
```

## 2. Locate the initial gaps

Run only the checks for your chosen tree. A clean upstream checkout lacks the added K2 replay code. The commands below inspect the selected baseline before any model download or GPU allocation. Keep any existing error output for comparison. Do not install CUDA-only dependencies to silence a missing import in a ROCm environment.

```bash
if [[ "$STACK" == xllm ]]; then
  git grep -n -E 'flash_attn|fused_ops|cuda' "$BASE" -- train.py xllm/modules | sed -n '1,25p'
  git diff --stat "$BASE" 885984d -- train.py load_hf.py xllm/modules xllm/models
  git diff "$BASE" 885984d -- xllm/modules/rms_norm.py xllm/modules/causal_attention.py
else
  git ls-tree "$BASE" third_party/Megatron-LM
  git diff --stat "$BASE" a45fed9 -- examples/megatron/k2_horizon primus/backends/megatron/k2_horizon
  git diff --name-status "$BASE" "$TIP" -- examples/mova_fsdp examples/k2_pipeline
fi
```

For xLLM, locate optional runtime imports before looking at throughput. Then trace tensor layout through the rotary and normalization code. In Primus, first inspect how the adapter selects a model builder and where full-vocabulary loss and fixed text enter the training loop. For 36B identify both the routed value projection and routed feed-forward computation. For 375B follow a sample through pipeline stages and expert groups, including routing bias and the final loss.

## 3. Apply and verify each actual change

This script produces one binary-capable patch per delivered commit. It applies each patch to a **temporary Git index** that holds the reconstructed parent. After every step, the reconstructed tree must equal the expected commit tree. The script then checks out that verified revision in the scratch clone. This matters because several launchers export committed source at `HEAD` and would ignore uncommitted files.

```bash
mkdir "$AUDIT/patches"
git rev-list --reverse --first-parent "$BASE..$TIP" > "$AUDIT/commits"
test -s "$AUDIT/commits"
INDEX="$AUDIT/index"
GIT_INDEX_FILE="$INDEX" git read-tree "$BASE"
previous="$BASE"
while IFS= read -r next; do
    test "$(git rev-parse "$next^")" = "$previous"
    patch="$AUDIT/patches/$next.patch"
    git diff --no-textconv --no-ext-diff --binary --full-index "$previous" "$next" > "$patch"
    if [[ -s "$patch" ]]; then
        GIT_INDEX_FILE="$INDEX" git apply --cached --check "$patch"
        GIT_INDEX_FILE="$INDEX" git apply --cached "$patch"
    fi
    test "$(GIT_INDEX_FILE="$INDEX" git write-tree)" = "$(git rev-parse "$next^{tree}")"
    git switch --detach "$next"
    git log -1 --format='PASS %h %s'
    previous="$next"
done < "$AUDIT/commits"
test "$previous" = "$TIP"
test "$(GIT_INDEX_FILE="$INDEX" git write-tree)" = "$TREE"
test -z "$(git status --porcelain)"
```

Expect 15 verified commits for Primus or 4 for xLLM. A failed patch or tree comparison stops the reconstruction. Recheck the base, bundle digest, completeness of Git history and line-ending settings. Keep the patch and expected commit ID. Do not skip a failing change. A successful tree comparison establishes exact source content and modes, without claiming that every GPU kernel will work in the local runtime.

To inspect one milestone, use `git show --stat REV` or `git diff REV^ REV -- PATH` with a revision and source path from the relevant section. For an executable intermediate state, make a separate detached worktree, for example `git worktree add --detach "$AUDIT/r114" 92b2bac` in the Primus clone. Use its own launcher and guards. The earlier measurements use different controls.

## 4. Inspect and test the xLLM port

Use the `xllm` scratch clone at the verified tip. Start with the one-GPU 7B case. It separates compatibility and checkpoint issues from distributed execution. The implementation commit is `885984dd5f00b11d6b8956760bf13b43046b8698`. Its tree includes the measured case-specific source variants. Later helper changes simplify setup and check the recorded events.

| Problem to investigate | Inspect at the implementation commit | Check before proceeding |
|---|---|---|
| Import or initialization stops before model creation | `train.py`, `xllm/modules/fused_ops/__init__.py`, `xllm/modules/causal_attention.py` and `xllm/modules/rms_norm.py` | Optional dependencies are guarded. PyTorch attention and grouped normalization are selected on the supported path. The tiny CPU case completes forward, backward, AdamW and state restoration. |
| The checkpoint loads but logits differ | `load_hf.py`, `k2_hf.py` and `k2_reference.py` | Check 327 source keys, 72 Q/K split-half-to-adjacent permutations and 73 gain-minus-one normalization conversions. Keep independent input and output vocabulary tensors. Compare logits before any update. |
| A model runs forward but weights stay unchanged | `train.py`, `rocm_smoke.py` and `check_log.py` | On one GPU, use the same 512-target passage. Verify three real updates, gradient coverage, advancing optimizer state and a changed BF16 sample. |
| Communication or memory dominates | `rocm/k2/recipes.json` and `rocm/k2/variants/` | Compare resharding with retaining weights, then use the batch-48 comparison below. Verify gradient and loss checks before accepting the faster result. |
| Routed models require different ownership | `rocm/k2/variants/36b/load_hf.py`, `375b/load_hf.py` and `375b-pp/xllm_pp.py` under the same variants directory | Check expert row packing, routing bias and layer ownership. Keep 32-rank FSDP2 function and PP4 × EP8 timing separate. |

Inspect the port by concern and compare the two 7B timing source trees without downloading a model. This uses the delivered staging logic so the selected variants match the original file manifests.

```bash
cd "$AUDIT/source"
test "$STACK" = xllm
git diff "$BASE" 885984d -- load_hf.py xllm/modules/rms_norm.py
git diff --stat 885984d "$TIP"
python -m pip install -r rocm/k2/requirements.txt
python -B rocm/k2/prepare.py verify
python -B rocm/k2/cpu_test.py
python -B rocm/k2/prepare.py stage 7b-gate48 "$AUDIT/gate48"
python -B rocm/k2/prepare.py stage 7b-tuned "$AUDIT/whole48"
git diff --no-index --stat "$AUDIT/gate48" "$AUDIT/whole48" || test "$?" = 1
```

The last command expects a difference. Git returns 1 for a valid diff. A staging hash error instead indicates a source, fixture or line-ending problem. Fix that before proceeding.

For hardware validation in [Level 1](REPRODUCE.md#native), set `X="$AUDIT/source"` and `T="$X/rocm/k2"` in a shell with the §1 path variables, then use a fresh external weights and work location. The initial 7B check exercises IFM's own loop. Only after it passes, use eight devices for [the native sweep](REPRODUCE.md#native-perf). Hold GBS 384, S=512, input and placement fixed for `7b-gate48` versus `7b-tuned`. Their historical +1.04% is a combined all-layer rotary and SwiGLU change. A separate 7B stage moved from 24 to 48 sequences per device and changed several kernels. Its +29.46% cannot be assigned to one kernel.

## 5. Inspect and test the Primus port

Use the `primus` scratch clone at the verified tip. The following implementation commits separate model support from later performance changes. The exact order, full IDs, documentation commits and later checks are printed by the history command in §1.

| Commit | Concern and action | How to check it |
|---|---|---|
| `a45fed9` | Register the four dense checkpoints. Trace grouped RMSNorm, rotary settings, the HF importer and fixed repeated text from `examples/megatron/k2_horizon/train.sh` into `primus/backends/megatron/k2_horizon/`. | Check the Megatron revision, kernel probes and all 15 ordered updates. On 32B use four GPUs and verify FSDP2. |
| `76026d1` | Implement MoVA routing and the R99 measurement. Follow both the value projection and feed-forward expert dispatch. Inspect `delta_fused.py` and `lookahead.py` under `primus/backends/mova_fsdp/`. | Rebuild the independent 32-token text reference first. The timed workload uses synthetic ordinary BPE IDs. R99 combined three changes and used its own in-run control. |
| `2d78602` | Add `examples/k2_pipeline/` and the 375B backend. Confirm partial rotary handling, 61-layer ownership, expert placement, reference reconstruction and PP4 scheduling. | Use 512 tokens first when investigating the short-context port. For the earlier 8K implementation this commit has a single historical window. |
| `92b2bac` | Introduce R114. Trace packing of the feed-forward down-projection weight gradient in `down_dw.py`. | Both arms keep the K15 attention path. Compare only the matched A and B measurements in that run. |
| `b6a0880` | Add the two 7B adapters in `examples/k2_bridges/`. Trace which process owns the training loop, not just the configuration parser. | Run the B and C CPU tests with both Git histories present. Verify the same-worker return for C. Use separate B and C input checks. |
| `69dc132` | Introduce R123. Inspect `ffn_lane.py`, `mesh.py`, `trainer.py` and `transport.py` under the MoVA backend. The only benchmark change is the two-hop feed-forward input-gradient reduction. | Verify paired controls on the same eight GPUs. Keep K15 attention, the down16 kernel and gate cache budget fixed. All four arms must pass. |
| `27fb1d1` | Select 8K recipe 21. Compare `examples/k2_pipeline/8192/recipe.sh` and the long-context overlay under `examples/k2_pipeline/long/`. | Check compact dense storage, one pending down-projection slot and staged attention work. Validate all three sampled windows and both cold starts. |
| `11acee4` | Score each 32B run from rank-zero completion and last-rank timings. Inspect `examples/megatron/k2_horizon/measure.py`. | Preserve all four sibling rank logs. Check weight and input records, rank IDs and the launch interval. Count the 15 updates from rank 3 once. [Rescore a run](REPRODUCE.md#dense-variants). |
| `6521e96` | Record the MoVA queue limit. The default remains two. | Use the [three-queue diagnostic](REPRODUCE.md#queue-check) in a separate process. Training code, memory limits and scoring rules are unchanged. |

The earlier commits `2d1e697` and `33db22d` tightened validation and recorded the December 16 recipes. Compare the subsequent changes through the verified tip before reproducing the December 18 results. For MoVA, identify segmented forward execution and the joint gate and down-projection weight-gradient kernel. For the 8K pipeline, check the selected launch parameters against the two 4+10 windows in the report. Check the build inputs and changed scripts before allocating GPUs.

```bash
cd "$AUDIT/source"
test "$STACK" = primus
git submodule update --init third_party/Megatron-LM
test "$(git -C third_party/Megatron-LM rev-parse HEAD)" = 4b4acac9a1d28ea6829c8d4f566d75698a21249d
for entry in examples/megatron/k2_horizon/train.sh examples/mova_fsdp/train.sh \
             examples/k2_pipeline/train.sh examples/k2_pipeline/8192/recipe.sh; do
    bash -n "$entry"
done
git diff 69dc132^ 69dc132 -- primus/backends/mova_fsdp/ffn_lane.py
git diff 27fb1d1^ 27fb1d1 -- examples/k2_pipeline/8192/recipe.sh
git diff --stat 27fb1d1 "$TIP"
```

To exercise the reconstructed clone, set `P="$AUDIT/source"` and update `D`, `M`, `L`, `B` and `MC` as in [Level 1](REPRODUCE.md). When both repositories are required, retain a separately restored xLLM history for `X`. The 375B text builder uses the exact public upstream commit and its file ordering. Use the supplied launchers. They include checks, fixed inputs and kernel selection that a generic YAML launch omits.

A useful port review starts with the [7B dense case](REPRODUCE.md#primus-dense). Choose the [36B paired experiment](REPRODUCE.md#mova), [375B pipeline](REPRODUCE.md#pipeline) or [integration route](REPRODUCE.md#bridges) according to the change you need to validate. The report separates the baseline for each intervention. The 375B second cold start tests repeatability, while the MoVA A–B–B–A experiment measures the impact of a change.

<a id="mova-isolation"></a>
### Audit the optional 36B compute-stream patch

The [four-file patch](mova36-isolation/isolation.patch) applies **after** the 15 Primus commits. The bundle tip and original launcher remain unchanged. Use the verified Primus clone and pinned Megatron-LM submodule from §5. Choose a new path. The [runner](mova36-isolation/run.py) without `--train` needs no model weights or GPUs.

```bash
cd "$KIT"
test "$STACK" = primus
export TRIAL="$AUDIT/mova-source"
python -IB mova36-isolation/run.py "$AUDIT/source" "$TRIAL"
git -C "$TRIAL/Primus" diff --cached --stat
test "$(git -C "$TRIAL/Primus" write-tree)" = 7abb6ca8bbed41756dce0b1f82f08e468ad66fa3
```

The staged index contains the changes. `HEAD` remains at `6521e96`. Compare `examples/mova_fsdp/train-private1.sh` with the stock launcher. In `primus/backends/mova_fsdp/`, inspect `private_compute.py` for stream creation and compute-unit mask verification, then `trainer.py` and `network.py` for stream lifetime and the ordered reductions. Use a different new directory to [run the probe and training](REPRODUCE.md#mova-isolation). The [measured results](TECHNICAL_REPORT.md#mova-isolation) apply to the combined change.

To verify reversal in the unmodified audit copy, run the following after inspecting the staged files.

```bash
git -C "$TRIAL/Primus" apply --reverse --index "$KIT/mova36-isolation/isolation.patch"
test "$(git -C "$TRIAL/Primus" write-tree)" = 7fdd0ac65e1b8744b2710b5ee998e9c45c0bb427
```

## 6. Carry a change to a different upstream revision

Start only after the exact-base reconstruction and relevant correctness checks pass. Use a separate clean test clone of your chosen upstream revision. Record its commit and submodule revisions. Compare the changed interfaces with the patches in `$AUDIT/patches`. For a selected patch, first run `git apply --check /path/to/selected.patch` in the test clone. If it applies, inspect it and run `git apply --index /path/to/selected.patch`. Follow the proven commit order and inspect `git diff --cached`. On conflicts, reconcile the affected tensor and runtime contracts explicitly. Avoid applying generated blobs to a changed manifest without checking its hashes.

Keep a local commit of reviewed source before using a launcher that archives `HEAD`. A port onto a new base requires fresh validation even if every patch applies. Repeat the numerical checks and measurements at fixed placement, batch and input, record any missing coverage and keep the new result separate from this kit's historical numbers.
