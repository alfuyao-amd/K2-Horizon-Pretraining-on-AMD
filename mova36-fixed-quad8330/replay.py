"""Private fixed quad + 8330 replay. Stage a fresh worktree by default."""
import argparse
from hashlib import sha256
from pathlib import Path
import importlib.util
import json
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PUBLIC = "2aa30cb8660fc6802463791a866e3a1ac820f6d461f4dfaeb9ed8a5107a0f8c6"
P1 = "7abb6ca8bbed41756dce0b1f82f08e468ad66fa3"
EXPECTED = "ab4f98f6e30ab03e5873f7f11fcd33c214cc22dc"
PATCH = "8a3b5af57bf4b038cf28c4e6ab8aa0b773bfc2b06f66392efee638f019fd4423"
AUDIT = "f452783a751eace27b41100f663b0e11a5d1bb5e25a2db4c86da26ae9f3d7fe3"


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(folder, pin=None):
    manifest = folder / "SHA256SUMS"
    require(not pin or digest(manifest) == pin, f"Unexpected manifest in {folder}")
    for line in manifest.read_text("ascii").splitlines():
        h, name = line.split("  ")
        require(name == Path(name).name and digest(folder / name) == h, f"Bad digest for {name}")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def install(p1, checkout):
    require(P1 == p1.TREE == p1.git(checkout,"write-tree"),"Unexpected P1 tree")
    patch = HERE/"fixed.patch"
    require(digest(patch)==PATCH and digest(HERE/"audit.py")==AUDIT,"Replay content mismatch")
    p1.git(checkout,"apply","--check","--index",patch)
    p1.git(checkout,"apply","--index",patch)
    tree = p1.git(checkout,"write-tree")
    require(tree==EXPECTED,"Wrong fixed replay tree")
    p1.git(checkout,"diff","--quiet","--ignore-submodules=all")
    changed = p1.git(checkout,"diff","--name-only",P1,tree).splitlines()
    for name in changed:
        if name.endswith(".py"):
            compile((checkout/name).read_bytes(),name,"exec")
    subprocess.run([shutil.which("bash") or "bash","-n",(checkout/p1.M/"train-private1.sh").as_posix()],check=True)
    print(f"STAGED fixed quad+8330, tree {tree}",flush=True)
    return dict(variant="fixed",p1=P1,tree=tree,public_sha256=PUBLIC,patch_sha256=PATCH,
                source_sha256=digest(HERE/"SHA256SUMS"),files={n:digest(checkout/n) for n in changed},
                arms=["R123 W1 K15","P1 quad 8330","P1 quad 8330","R123 W1 K15"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kit", type=Path, help="Public mova36-isolation folder")
    cli.add_argument("primus", type=Path)
    cli.add_argument("trial", type=Path)
    cli.add_argument("--train", type=Path, metavar="INPUT")
    args = cli.parse_args()
    os.umask(0o077)
    require(__debug__ and not any(os.getenv(k) for k in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE",
            "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "PYTHONOPTIMIZE")), "Run with normal settings")
    require(not args.trial.is_symlink() and not args.trial.exists(), "Use a new trial directory")
    root, src = args.trial.resolve(), args.primus.resolve(strict=True)
    kit = args.kit.resolve(strict=True)
    inputs = args.train.resolve(strict=True) if args.train else None
    require(not any(root.is_relative_to(p) for p in (src, kit, HERE, inputs) if p), "Keep the trial separate")
    if inputs:
        require(not any(c.isspace() for c in str(root)+str(inputs)), "Use whitespace-free training paths")
    verify(kit, PUBLIC)
    verify(HERE)
    p1 = module("stock_p1", kit / "run.py")
    checkout = p1.stage(src, root)
    record = install(p1, checkout)
    with (root / "study.json").open("x") as f:
        json.dump(record, f, indent=2)
    if inputs:
        try:
            p1.train(root, checkout, inputs)
        finally:
            if (root / "result/summary.json").is_file():
                audit = module("study_audit", HERE / "audit.py")
                audit.check(root / "result")


if __name__ == "__main__":
    main()
