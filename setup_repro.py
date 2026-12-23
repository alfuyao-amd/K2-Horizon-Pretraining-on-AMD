#!/usr/bin/env python3
"""Restore the K2 Horizon pretraining source trees. No dependency installation or training."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple


class Source(NamedTuple):
    name: str
    origin: str
    base: str
    branch: str
    tip: str
    tree: str
    bundle: str
    sha256: str


SOURCES = {
    "primus": Source(
        "Primus", "https://github.com/AMD-AGI/Primus.git",
        "f7f931485151b1b86fc7322f74f4c69934dec09a",
        "k2-horizon/ifm-repro",
        "6521e96eab0207db9a7e87b3bb2f34c81096ef9a",
        "7fdd0ac65e1b8744b2710b5ee998e9c45c0bb427",
        "primus-k2-mi355x.bundle",
        "8fb8ef131435ab0c46e09ceaf845bb23aa70e3753eccec635be1cf62a6f98d3e",
    ),
    "xllm": Source(
        "xllm", "https://github.com/ifm-ai/xllm.git",
        "743479eb753b3af14bf5561cd960469c9f796836",
        "rocm/k2-horizon-native",
        "ea6c0b295ee98d352331a004d6da45a805118886",
        "ec5d9fec9f1c8fb33e4be74436ae161f29677af7",
        "xllm-native.bundle",
        "ac1f5891e0d8abaecd1403d022e9748df8757fe360ec764c423d02e5d554a3f5",
    ),
}
KIT = Path(__file__).resolve().parent
MEGATRON = "third_party/Megatron-LM"
MEGATRON_ID = "4b4acac9a1d28ea6829c8d4f566d75698a21249d"


def git(directory, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-c", "core.autocrlf=false", *args],
        cwd=directory, text=True, encoding="utf-8", errors="replace",
    ).strip()


def expect(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def check_bundle(src):
    bundle = KIT / src.bundle
    with bundle.open("rb") as stream:
        expect(hashlib.file_digest(stream, "sha256").hexdigest(), src.sha256, src.bundle)
    expect(git(KIT, "bundle", "list-heads", str(bundle)),
           f"{src.tip} refs/heads/{src.branch}", src.bundle)
    print(f"Verified {src.bundle} SHA-256 and branch", flush=True)


def check_repo(path, tip):
    if path.is_symlink() or not (path / ".git").exists():
        raise ValueError(f"Expected a Git checkout at {path}")
    expect(git(path, "rev-parse", "HEAD"), tip, str(path))
    expect(git(path, "status", "--porcelain", "--untracked-files=no",
               "--ignore-submodules=untracked"), "", f"{path} tracked changes")


def check_checkout(src, path):
    check_repo(path, src.tip)
    expect(git(path, "symbolic-ref", "--short", "HEAD"), src.branch, src.name)
    expect(git(path, "rev-parse", "HEAD^{tree}"), src.tree, src.name)
    git(path, "merge-base", "--is-ancestor", src.base, src.tip)
    if src.name == "Primus":
        check_repo(path / MEGATRON, MEGATRON_ID)
        print(f"Verified {MEGATRON} {MEGATRON_ID}")
    print(f"Verified {path} at {src.tip} (tree {src.tree})")


def restore(src, path):
    print(f"Restoring {path}", flush=True)
    path.mkdir(parents=True, exist_ok=False)
    bundle = str(KIT / src.bundle)
    git(path, "init", "--quiet")
    git(path, "config", "core.autocrlf", "false")
    git(path, "remote", "add", "origin", src.origin)
    git(path, "fetch", "--no-tags", "origin", src.base)
    expect(git(path, "rev-parse", "FETCH_HEAD"), src.base, src.name)
    git(path, "bundle", "verify", bundle)
    git(path, "fetch", "--no-tags", bundle, "refs/heads/" + src.branch)
    expect(git(path, "rev-parse", "FETCH_HEAD"), src.tip, src.name)
    git(path, "checkout", "--quiet", "-b", src.branch, src.tip)
    if src.name == "Primus":
        expect(git(path, "rev-parse", "HEAD:" + MEGATRON), MEGATRON_ID, MEGATRON)
        git(path, "submodule", "update", "--init", "--depth", "1", "--", MEGATRON)
    check_checkout(src, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=[*SOURCES, "both"])
    parser.add_argument("--work-dir", type=Path, default=KIT / "work",
                        help="Default: work/ beside setup_repro.py. Relative overrides use the current directory.")
    parser.add_argument("--verify-only", action="store_true",
                        help="Check local bundles and any existing selected checkouts offline.")
    args = parser.parse_args()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR",
                "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES"):
        if key in os.environ:
            raise ValueError(f"Unset {key} before running setup")
    work = args.work_dir.expanduser()
    if os.path.lexists(work) and (work.is_symlink() or not work.is_dir()):
        raise ValueError(f"Expected a regular work directory: {work}")
    targets = SOURCES.values() if args.target == "both" else [SOURCES[args.target]]
    for src in targets:
        path = work / src.name
        if not args.verify_only and os.path.lexists(path):
            raise FileExistsError(f"Refusing to overwrite {path}. Use a fresh --work-dir.")
        check_bundle(src)
    for src in targets:
        path = work / src.name
        if not args.verify_only:
            restore(src, path)
        elif os.path.lexists(path):
            check_checkout(src, path)
        else:
            print(f"{path} absent. Bundle only verified.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Setup failed: {exc}")
