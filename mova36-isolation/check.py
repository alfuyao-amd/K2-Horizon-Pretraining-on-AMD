"""Offline numerical, timing and main-queue evidence for one complete trial."""
from collections import Counter
import gc
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from queue_map import extract, load, require

SCORER = "8cfe2fbc52f9be858cc64d2e7a8e1a0f41c4a6b95c9ad67e65e697d1eff67430"
COUNTS = {"direct": 450, "relay": 450, "expert_RS": 90, "expert_AG": 90,
          "shared_RS": 50, "shared_AG": 50, "clip": 3, "bias": 1}


def role(name, scope):
    if "ncclDevKernel" not in name:
        require(not any(k in name.lower() for k in ("dda::", "nccl", "rccl", "msccl",
                "devkernel", "devfunc", "allgather", "reducescatter", "allreduce", "alltoall")),
                "Unrecognized communication kernel")
        return None
    if "mv.relay." in scope:
        return "relay"
    if "mv.comm.epcomm." in scope:
        return "direct"
    for key in ("expert_RS", "expert_AG", "shared_RS", "shared_AG"):
        if "mv.fsdpsite."+key+"/" in scope:
            return key
    for key in ("clip", "bias"):
        if "mv."+key+"/" in scope:
            return key
    raise ValueError("Unrecognized collective scope")


def inspect(timeline, report, mapping, winner):
    require(report["rank"] == timeline["rank"] == mapping["rank"], "Rank mismatch")
    require(report["timeline"]["sha256"] == mapping["timeline"] and
            report["raw"]["sha256"] == mapping["raw"], "Trace mismatch")
    require(report["data"]["i"] == 43 and report["launch_env"]["GPU_MAX_HW_QUEUES"] == "1",
            "Expected the step-43 capture from the private Q1 run")
    events = timeline["events"]
    require(all(events[i][3] == "gpu_memcpy" for i, _ in timeline["device_exceptions"]),
            "Unexpected kernel device")
    kernels = [(i,e) for i,e in enumerate(events) if e[3] == "kernel"]
    labels = mapping["labels"]
    require(len(kernels) == len(labels) == report["kernel_events"] and
            all(type(v) is int and v >= 0 for v in labels), "Incomplete queue labels")
    by_index = {i:q for (i,e),q in zip(kernels, labels)}
    require(all(by_index[i] == q for i,q in timeline["reverse_queues"]), "Compressed queue mismatch")
    gate = [e for i,e in kernels if e[4] == "_gate_dx.kd"]
    streams = {e[2] for e in gate}
    require(len(gate) == 45 and len(streams) == 1, "Missing gate stream")
    counts, primary, wire, aux = Counter(), set(), set(), Counter()
    markers = Counter()
    for (i,e),q in zip(kernels, labels):
        name, scope = e[4:6]
        kind = role(name, scope)
        if kind:
            counts[kind] += 1
            wire.add(q)
        elif e[2] in streams:
            primary.add(q)
            markers[name] += 1
        else:
            aux[q] += 1
    require(counts == COUNTS, f"Unexpected collective counts {counts}")
    require(len(primary) == len(wire) == 1 and primary.isdisjoint(wire),
            "Expected one main compute queue disjoint from one communication queue")
    for marker in ("_home107_mm.kd", "_joint192.kd"):
        require(markers[marker] == (45 if winner else 0), "Unexpected home or joint kernel count")
    return sum(aux[q] for q in wire)


def score(folder, scorer):
    require(sha256(scorer.read_bytes()).hexdigest() == SCORER, "Unexpected measurement script")
    summary = folder / "summary.json"
    subprocess.run([sys.executable, "-IB", str(scorer), str(summary)], check=True)
    record = json.loads(summary.read_bytes())
    a1,b1,b2,a2 = [sum(t["times"]) for t in record["trials"][1:]]
    rate = 2 * 40 * 64 * 8192 / (b1 + b2) / 8
    gain = (a1+a2)/(b1+b2)-1
    drift = abs(a1-a2)/max(a1,a2)
    print(f"Candidate {rate:.2f} target tokens/s/GPU, control drift {drift:.4%}, gain {gain:+.4%}")
    return rate, gain, drift


def main(root):
    folder = root / "result"
    scorer = root / "Primus/examples/mova_fsdp/measure.py"
    rate,gain,drift = score(folder, scorer)
    auxiliary = 0
    for arm in ("base", "winner"):
        trace = folder / (arm+"-trace")
        for rank in range(8):
            labels = extract(trace, rank)
            report = json.loads((trace/f"report-{rank}.json").read_bytes())
            timeline = load(trace, report["timeline"], f"timeline-{rank}.json.gz")
            auxiliary += inspect(timeline, report, labels, arm == "winner")
            del timeline, labels
            gc.collect()
        print(f"{arm} PASS main HSA queue separate from all 1,184 collective kernels on 8 ranks")
    print(f"Auxiliary kernels on the communication queue across 16 captures: {auxiliary}")
    require(drift <= .005 and gain > .01, "Speed comparison failed the public drift or gain requirement")
    print("PASS single-run timing and sampled main-queue checks")
    require(rate >= 9985.90, "Historical R143 target was not reached")
    print("R143 target reached for this run. Repeat independently on each node.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -B check.py TRIAL")
    main(Path(sys.argv[1]).resolve())
