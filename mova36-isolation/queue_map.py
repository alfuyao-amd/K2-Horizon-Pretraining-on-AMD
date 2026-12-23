"""Read one stock trace directory, emit rank-local HSA labels for every kernel.

python3 -B queue_map.py path/to/base-trace [0 1 ...] > base-queues.jsonl
Reads at most one rank at a time. No raw handles, addresses or CPU events emitted.
"""
import gc
import gzip
import hashlib
import json
from pathlib import Path
import sys


def require(test, message):
    if not test:
        raise ValueError(message)


def load(folder, spec, name):
    require(spec["file"] == name, "trace name")
    path = folder / name
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    require(digest.hexdigest() == spec["sha256"] and path.stat().st_size == spec["bytes"], "trace digest")
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        return json.load(handle, strict=False)


def extract(folder, rank):
    report = json.loads((folder / f"report-{rank}.json").read_bytes())
    require(report["rank"] == rank, "report rank")
    timeline = load(folder, report["timeline"], f"timeline-{rank}.json.gz")
    require(timeline["rank"] == rank, "timeline rank")
    kineto = load(folder, report["raw"], f"kineto-{rank}.json.gz")
    categories = {"kernel", "gpu_kernel", "gpu_user_kernel", "gpu_memcpy", "gpu_memset"}
    device = [e for e in kineto["traceEvents"] if e.get("ph") == "X" and "ts" in e
              and e.get("dur", 0) > 0 and e.get("cat", "").lower() in categories]
    del kineto
    device.sort(key=lambda e: e["ts"])
    require(len(device) == len(timeline["events"]) == report["gpu_events"], "event count")
    known = dict(timeline["reverse_queues"])
    # Extend the stock anonymization in two passes, preserving its label IDs.
    mapping = {}
    for i, label in sorted(known.items()):
        raw = device[i].get("args", {}).get("hsa_queue")
        actual = None if raw is None else mapping.setdefault(str(raw), len(mapping))
        require(label == actual, "condensed HSA mismatch")
    labels = []
    missing = 0
    for e, t in zip(device, timeline["events"]):
        args = e.get("args", {})
        require([e["ts"], e["dur"], args.get("stream", e.get("tid"))] == t[:3]
                and e.get("name", "") == t[4], "rank event mismatch")
        if t[3] != "kernel":
            continue
        require(e["cat"].lower() in {"kernel", "gpu_kernel", "gpu_user_kernel"}, "kernel kind")
        q = args.get("hsa_queue")
        missing += q is None
        labels.append(None if q is None else mapping.setdefault(str(q), len(mapping)))
    require(len(labels) == report["kernel_events"] > 0, "kernel count")
    return dict(rank=rank, raw=report["raw"]["sha256"], timeline=report["timeline"]["sha256"],
                kernels=len(labels), missing=missing, queues=len(mapping), labels=labels)


if __name__ == "__main__":
    for r in map(int, sys.argv[2:] or range(8)):
        require(0 <= r < 8, "rank number")
        print(json.dumps(extract(Path(sys.argv[1]), r), separators=(",", ":")), flush=True)
        gc.collect()
