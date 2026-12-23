#!/usr/bin/env bash
# Rebuild the 7B gfx942 variant inside a fresh scratch tree.
set -euo pipefail
umask 077
[[ $# == 3 ]] || { echo 'Usage: bash gfx942/train_7b.sh MI300X|MI325X WEIGHTS_ROOT NEW_OUTPUT' >&2; exit 2; }
case "$1" in
  MI300X) layers=12; visits=5760 ;;
  MI325X) layers=0; visits=4320 ;;
  *) echo 'Expected MI300X or MI325X' >&2; exit 2 ;;
esac
unset HSA_OVERRIDE_GFX_VERSION
export K2_DEVICE="$1" K2_ATTN=group K2_ITERS=15 K2_MICRO_BATCH=1 K2_RECOMPUTE_LAYERS="$layers"
here=$(cd "$(dirname "$0")" && pwd -P)
checkout=$(realpath -e "${PRIMUS_ROOT:-$here/../work/Primus}")
pkg="$checkout/examples/megatron/k2_horizon"
size=7B
devices=1
weights=$(realpath -e "$2")
work=$(realpath -m "$3")
test ! -e "$work"
test -f "$weights/$size/verified_files.json"
[[ -z "${PYTHONOPTIMIZE:-}" ]] || { echo "Run without PYTHONOPTIMIZE" >&2; exit 2; }
mcore="$checkout/third_party/Megatron-LM"
primus_pin=f7f931485151b1b86fc7322f74f4c69934dec09a
mcore_pin=4b4acac9a1d28ea6829c8d4f566d75698a21249d
git -C "$checkout" merge-base --is-ancestor "$primus_pin" HEAD
test "$(git -C "$mcore" rev-parse HEAD)" = "$mcore_pin"
mkdir "$work"
exec > >(tee -a "$work/session.log") 2>&1
mkdir "$work/Primus"
git -C "$checkout" archive HEAD primus runner primus-cli primus_cli.py pyproject.toml requirements.txt examples/megatron/configs examples/megatron/k2_horizon tools LICENSE | tar -xf - -C "$work/Primus"
mkdir -p "$work/Primus/third_party/Megatron-LM"
git -C "$mcore" archive "$mcore_pin" megatron gpt_builders.py hybrid_builders.py model_provider.py pretrain_gpt.py pyproject.toml LICENSE | tar -xf - -C "$work/Primus/third_party/Megatron-LM"
cd "$work/Primus"

cp "$here"/overlay/*.py primus/backends/megatron/k2_horizon/
config="examples/megatron/configs/$K2_DEVICE/k2_horizon_7B-BF16-pretrain.yaml"
mkdir -p "$(dirname "$config")"
cp examples/megatron/configs/MI355X/k2_horizon_7B-BF16-pretrain.yaml "$config"
if [[ "$layers" != 0 ]]; then
    printf '\n      recompute_granularity: full\n      recompute_method: block\n      recompute_num_layers: %s\n' "$layers" >> "$config"
fi
mkdir "$work/tmp"
export TMPDIR="$work/tmp"
export HOME="$work/home" XDG_CACHE_HOME="$work/home/.cache" PYTHONPATH="$PWD:$PWD/third_party/Megatron-LM"
export BACKEND_PATH="$PWD/third_party/Megatron-LM" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PRIMUS_AUTO_DEPS_SYNC=0 PRIMUS_SKIP_PIP=1 PRIMUS_USER=trainer PRIMUS_TEAM=training
export PRIMUS_WORKSPACE="$work/output" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export GPUS_PER_NODE="$devices" NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1

export DATA_PATH="$work/data" K2_IFM_CHECKPOINT="$weights/$size"
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN K2_IFM_CHECK_LOGITS
mkdir -p "$DATA_PATH" "$HOME" "$PRIMUS_WORKSPACE"
K2_IFM_REVISION=$(cat "$K2_IFM_CHECKPOINT/pinned_revision.txt")
export K2_IFM_REVISION

export AITER_JIT_DIR="$work/aiter" MAX_JOBS=4 GPU_ARCHS=gfx942 ENABLE_CK=1
mkdir -p "$AITER_JIT_DIR"
python -B "$here/check_assets.py" "$size"
python -B "$here/probe942.py" "$size"
bash primus-cli direct --log_file "$work/7B.direct.log" -- train pretrain \
    --data_path "$DATA_PATH" --config "$config"
log=("$PRIMUS_WORKSPACE"/training/trainer/*/logs/pre_trainer/rank-0/debug.log)
[[ ${#log[@]} == 1 && -s "${log[0]}" ]]
grep -qF 'Training completed.' "$log"
grep -qF 'K2_LIVE_OK 1 36 ' "$log"
grep -qF "K2_CDNA3_VISITS 0 group $visits 4320" "$log"
python -B "$pkg/measure.py" "$size" "$log"
echo "K2_EXIT 7B 0"
