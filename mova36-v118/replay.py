"""Rebuild the optional V118 experiment, or run its complete numerical and timing checks."""
import argparse
from hashlib import sha256
from pathlib import Path
import importlib.util
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PUBLIC = "2aa30cb8660fc6802463791a866e3a1ac820f6d461f4dfaeb9ed8a5107a0f8c6"
P1 = "7abb6ca8bbed41756dce0b1f82f08e468ad66fa3"
TREE = "e05de30c0f8d14a85f1f8bed66112d53a2648371"
VARIANT = "source118l"
PINS = {
    "audit.py": "f8c3328f3bb8ef557ef63006fdd902c6a6620a2a29309a3473efddec46cd4bb1",
    "fixed.patch": "92bd6c606d87cd2897040b1dcd8f391699d551bebe1cd2bc2181b7453a83f298",
    "ledger76.py": "e67d5eaaff6d49650581b185c281ed36e258a282d0853eb343ba5287c94b0d4f",
    "physical43.py": "74d3d1318d34242e678643913f671f31aad151bd505826ee74c4d31d36d3357c",
    "physical66.py": "7d7623770dc16d177f1e1b37fe528af04e6d09a8ce70dd81ec51fa8d7139a00e",
    "preaudit118.py": "b1e5fa8ef6338b7470c2a1a3cfbebfbe4ee5d121be13617c85268a4cc9c87556",
    "Primus-MIT.txt": "de3b127c65cabd8381a861627eda2fd0a6e929dc9eef6f07fa6f8666ae20883b",
    "whitelist118.txt": "51ca7d49c097f5fa15800a9470c297abf6559328a288a3d1bc49017d2791ad91"
}

def require(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(folder, pin=None):
    manifest = folder / "SHA256SUMS"
    require(not manifest.is_symlink() and (not pin or digest(manifest) == pin),
            f"Unexpected manifest in {folder}")
    found = {}
    for line in manifest.read_text("ascii").splitlines():
        h, name = line.split("  ")
        path = folder / name
        require(name == Path(name).name and name not in found and not path.is_symlink() and
                path.is_file() and digest(path) == h, f"Bad digest for {name}")
        found[name] = h
    if not pin:
        require(found == dict(PINS, **{"replay.py": digest(HERE / "replay.py")}),
                "Unexpected V118 file list or unpinned component")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def inventory(p1, checkout):
    tree = p1.git(checkout, "write-tree")
    require(tree == TREE, "Wrong V118 tree")
    p1.git(checkout, "diff", "--quiet", "--ignore-submodules=all")
    paths = p1.git(checkout, "diff", "--no-renames", "--name-only", P1, tree).splitlines()
    require(len(set(paths)) == len(paths) == 160, "Unexpected change set")
    files = {}
    for name in paths:
        f = checkout / name
        require(not f.is_symlink() and f.is_file(), f"Unexpected file {name}")
        if name.endswith(".py"):
            compile(f.read_bytes(), name, "exec")
        files[name] = digest(f)
    script = checkout / p1.M / "train-private1.sh"
    subprocess.run(["bash", "-n", script.as_posix()], check=True)
    return dict(variant=VARIANT, public_sha256=PUBLIC, protocol="V118l-S512A-BCCB-2+40",
                p1=P1, tree=tree, files=files, source_sha256=digest(HERE / "SHA256SUMS"),
                arms=["witness", "A-S512-only-V50B", "B1-Winner", "Cfirst-Route116",
                      "Crepeat-Route116", "B2-Winner"])


def install(p1, checkout):
    require(p1.TREE == P1 == p1.git(checkout, "write-tree"), "Unexpected P1 checkout")
    patch = HERE / "fixed.patch"
    p1.git(checkout, "apply", "--check", "--index", "--whitespace=nowarn", patch)
    p1.git(checkout, "apply", "--index", "--whitespace=nowarn", patch)
    record = inventory(p1, checkout)
    print("STAGED V118", record["tree"], flush=True)
    return record


def job_binding(root):
    path = root / "run-id"
    require(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1, "Missing run ID")
    value = path.read_bytes()
    require(len(value) == 20 and value[-1:] == b"\n" and value[:19].isdigit()
            and value[0] != 48, "Malformed run ID")
    return value[:19].decode("ascii")


def preflight(root):
    require(sys.platform == "linux", "Use Linux")
    for q in (root, HERE, *[HERE / n for n in (*PINS, "replay.py", "SHA256SUMS")]):
        require(q.stat().st_uid == os.getuid(), f"Run as the owner of {q}")
    require(root.stat().st_mode & 0o777 == 0o700, "Trial directory must have mode 0700")
    helper = HERE / "preaudit118.py"
    os.environ.update(MOVA_PRE118=str(helper), MOVA_PRE118_SHA=digest(helper),
                      MOVA_PRE118_ROOT=str(root), MOVA_PRE118_JOB=job_binding(root))


def verify_snapshot(root):
    require((root / "preaudit").is_dir() and (root / "result/ledger76").is_dir(),
            "Training did not commit a complete evidence snapshot")
    subprocess.run([sys.executable, "-IBS", str(HERE / "preaudit118.py"), "verify",
                    str(root / "result")], check=True)


def train(root, checkout, inputs, p1):
    KIT, B, M = p1.KIT, p1.B, p1.M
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
    require(digest(checkout/B/"relay.py")=="ab6492b2b5851bf39a30ed550f2c8f2b75e7bdc15e12248e47f878161a7edc67", "Unexpected relay")
    require(digest(probe/"private_compute.py")=="03842aca2416dafdff57b7f4fb3b7b41a7b1ac5dcc2a31dadf96fa9d9209cf51", "Unexpected private compute")
    require(digest(probe/"private_probe.py")=="c02c27b22bb17c2058c56762632a51a95f8ccb07410b27f685caa64cd34706e3", "Unexpected copied probe")
    with log.open("xb") as f:
        subprocess.run(["timeout", "--signal=TERM", "--kill-after=10s", "130s", "torchrun",
                        "--standalone", "--nproc-per-node=8", str(probe/"private_probe.py"), str(checkout)],
                       cwd=root, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
    subprocess.run([sys.executable, "-IB", str(KIT/"probe_review.py"), str(log), "1"], env=env, check=True)
    subprocess.run(["bash", str(checkout/M/"train-private1.sh"), str(inputs), str(root/"result")],
                   cwd=checkout, env=env, check=True)


def run(root, checkout, inputs, kit, p1):
    require(not (root / "preaudit").exists(), "Use a new trial directory")
    with (root / "run-id").open("x", encoding="ascii") as f:
        print(10**18 + secrets.randbelow(9 * 10**18), file=f)
    preflight(root)
    try:
        train(root, checkout, inputs, p1)
    except BaseException as err:
        if (root / "result").is_dir() and not (root / "result/ledger76").exists():
            try:
                assert "ledger76" not in sys.modules
                sys.modules["ledger76"] = module("ledger76", HERE / "ledger76.py")
                try:
                    sys.modules["ledger76"].failed118(root, err)
                finally:
                    del sys.modules["ledger76"]
            except BaseException as recovery:
                print("Prefix preservation failed", type(recovery).__name__, file=sys.stderr)
        raise
    try:
        require((root / "result/summary.json").is_file(), "Missing training summary")
        module("study_audit", HERE / "audit.py").check(root, kit, VARIANT)
    finally:
        verify_snapshot(root)


def recheck(root, kit, p1):
    preflight(root)
    study = json.loads((root / "study.json").read_bytes())
    require(study == inventory(p1, root / "Primus"), "Trial source mismatch")
    verify_snapshot(root)
    name = "source118l-physical.json"
    report = root / "result" / name
    require(report.is_file() and not report.is_symlink(), "Missing physical report")
    with tempfile.TemporaryDirectory(dir=root) as folder:
        output = Path(folder)
        try:
            module("study_audit", HERE / "audit.py").check(root, kit, VARIANT, output=output)
        finally:
            if (output / name).is_file():
                require(digest(report) == digest(output / name), "Physical report mismatch")
                print("Reproduced physical report", digest(report), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kit", type=Path, help="Unmodified mova36-isolation directory")
    cli.add_argument("primus", type=Path, help="Primus checkout from setup_repro.py")
    cli.add_argument("trial", type=Path, help="New trial directory or a complete trial for --verify")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--train", type=Path, metavar="INPUT", help="Run the eight-GPU experiment")
    action.add_argument("--verify", action="store_true", help="Repeat both audits without training")
    args = cli.parse_args()
    os.umask(0o077)
    require(__debug__ and sys.flags.isolated and sys.dont_write_bytecode, "Run with python -IB")
    require(not any(os.getenv(k) for k in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE",
            "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "PYTHONOPTIMIZE")), "Use normal Git and Python settings")
    require(not args.trial.is_symlink() and (args.trial.is_dir() if args.verify else not os.path.lexists(args.trial)),
            "Use a new trial directory, or --verify with a complete trial")
    root, src = args.trial.resolve(), args.primus.resolve(strict=True)
    kit = args.kit.resolve(strict=True)
    inputs = args.train.resolve(strict=True) if args.train else None
    require(not any(root.is_relative_to(p) for p in (src, kit, HERE, inputs) if p), "Keep the trial separate")
    if inputs:
        require(not any(c.isspace() for c in str(root)+str(inputs)), "Use whitespace-free training paths")
    verify(kit, PUBLIC)
    verify(HERE)
    p1 = module("stock_p1", kit / "run.py")
    if args.verify:
        recheck(root, kit, p1)
        return
    checkout = p1.stage(src, root)
    record = install(p1, checkout)
    with (root / "study.json").open("x") as f:
        json.dump(record, f, indent=2)
    if inputs:
        run(root, checkout, inputs, kit, p1)


if __name__ == "__main__":
    main()
