"""Stage a pinned local MoVA Q1 experiment. Training requires explicit --train INPUT."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

KIT = Path(__file__).resolve().parent
PRIMUS = "6521e96eab0207db9a7e87b3bb2f34c81096ef9a"
MEGATRON = "4b4acac9a1d28ea6829c8d4f566d75698a21249d"
SUB = Path("third_party/Megatron-LM")
TREE = "7abb6ca8bbed41756dce0b1f82f08e468ad66fa3"
PATCH = "90b52286cf6ee2cfde9cb6ee76c69edc34f2ab6fad2fb9cf5a0fe4bb25dd2acc"
M = Path("examples/mova_fsdp")
B = Path("primus/backends/mova_fsdp")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def git(path, *args):
    env = dict(os.environ, GIT_ALLOW_PROTOCOL="file", GIT_NO_REPLACE_OBJECTS="1",
               GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")
    cmd = ["git", "--no-optional-locks", "-c", "core.autocrlf=false",
           "-c", "core.longpaths=true", "-C", str(path), *map(str, args)]
    return subprocess.check_output(cmd, env=env, text=True).strip()


def stage(src, root):
    patch = KIT / "isolation.patch"
    require(hashlib.sha256(patch.read_bytes()).hexdigest() == PATCH, "Patch SHA-256 mismatch")
    for orig, pin in ((src, PRIMUS), (src / SUB, MEGATRON)):
        require(git(orig, "rev-parse", "HEAD") == pin, f"Wrong HEAD in {orig}, expected {pin}")
    root.mkdir(mode=0o700, exist_ok=False)
    target = root / "Primus"
    for orig, dest, pin in ((src, target, PRIMUS), (src / SUB, target / SUB, MEGATRON)):
        git(root, "init", "-q", dest)
        git(dest, "fetch", "-q", "--no-tags", "--depth=1", orig, pin)
        git(dest, "checkout", "-q", "--detach", pin)
        require(git(dest, "rev-parse", "HEAD") == pin, "Staged revision mismatch")
    git(target, "apply", "--check", "--index", patch)
    git(target, "apply", "--index", patch)
    require(git(target, "write-tree") == TREE, "Unexpected staged tree")
    git(target, "diff", "--quiet", "--ignore-submodules=all")
    subprocess.run([shutil.which("bash") or "bash", "-n", (target/M/"train-private1.sh").as_posix()], check=True)
    print(f"STAGED Primus tree {TREE} in {target}", flush=True)
    return target


def train(root, checkout, inputs):
    require(sys.platform == "linux" and sys.version_info[:2] == (3, 12), "Use the pinned Linux image with Python 3.12")
    require(not any(os.getenv(k) for k in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK",
            "DEBUG_HIP_DYNAMIC_QUEUES", "DEBUG_HIP_IGNORE_STREAM_PRIORITY", "PYTHONOPTIMIZE")),
            "Expected default queue and CU policies with assertions enabled")
    for name in ("weights/verified.json", "hfref/tokens.json", "hfref/hf_logits.safetensors"):
        require((inputs/name).is_file() and (inputs/name).stat().st_size > 0, f"Missing {name}")
    env = os.environ.copy()
    for key in ("PYTORCH_CUDA_ALLOC_CONF","PYTORCH_HIP_ALLOC_CONF","PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    env.update(MOVA_HW_QUEUES="1", GPU_MAX_HW_QUEUES="1", TORCH_NCCL_HIGH_PRIORITY="1",
               CUDA_DEVICE_MAX_CONNECTIONS="1", HSA_ENABLE_SDMA="1", OMP_NUM_THREADS="4",
               NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo", PYTHONDONTWRITEBYTECODE="1")
    log = root/"probe.log"
    print(f"Validating eight GPUs. Probe output in {log}", flush=True)
    probe = root / "probe"
    probe.mkdir()
    shutil.copyfile(checkout/B/"private_compute.py", probe/"private_compute.py")
    shutil.copyfile(KIT/"private_probe.py", probe/"private_probe.py")
    with log.open("xb") as f:
        subprocess.run(["timeout", "--signal=TERM", "--kill-after=10s", "130s", "torchrun",
                        "--standalone", "--nproc-per-node=8", str(probe/"private_probe.py"), str(checkout)],
                       cwd=root, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
    subprocess.run([sys.executable, "-IB", str(KIT/"probe_review.py"), str(log), "1"], env=env, check=True)
    subprocess.run(["bash", str(checkout/M/"train-private1.sh"), str(inputs), str(root/"result")],
                   cwd=checkout, env=env, check=True)
    subprocess.run([sys.executable, "-B", str(KIT/"check.py"), str(root)], env=env, check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("primus", type=Path, help="Primus checkout restored by the pinned public package")
    cli.add_argument("trial", type=Path, help="New directory under an existing local scratch parent")
    cli.add_argument("--train", type=Path, metavar="INPUT", help="Run the probe and full ABBA using prepared weights and reference")
    args = cli.parse_args()
    os.umask(0o077)
    require(not any(os.getenv(k) for k in ("GIT_DIR","GIT_INDEX_FILE","GIT_WORK_TREE",
            "GIT_COMMON_DIR","GIT_OBJECT_DIRECTORY")), "Run outside a Git hook")
    require(not args.trial.is_symlink() and not args.trial.exists(), "Use a new trial directory")
    root, src = args.trial.resolve(), args.primus.resolve(strict=True)
    inputs = args.train.resolve(strict=True) if args.train else None
    require(not any(root.is_relative_to(p) for p in (src, KIT, inputs) if p), "Keep the trial outside source, kit and input")
    if inputs:
        require(not any(c.isspace() for c in str(root)+str(inputs)), "Training paths must not contain whitespace")
    checkout = stage(src, root)
    if inputs:
        train(root, checkout, inputs)


if __name__ == "__main__":
    main()
