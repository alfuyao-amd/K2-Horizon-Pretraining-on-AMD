"""Private checks additional to the unchanged public score and HSA-queue validator."""
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import sys

SYMBOL = {"w1": "_arbor_q_bwd_tiled", "quad": "_dq146_quad"}


def require(value, message):
    if not value:
        raise ValueError(message)


def events(rank, logs, variant):
    expected = []
    for arm in ("base", "winner", "confirm", "repeat"):
        if arm == "base":
            expected.extend([(arm, "base_s512", True), (arm, "base_s512", False)])
        else:
            expected.extend([("reference_"+arm, "check_reference", True), (arm, "check_candidate", True)])
        expected.extend((arm, arm+"_s8192m8", i == 0) for i in range(42))
        if arm in ("base", "winner"):
            expected.extend([(arm, "plain_probe", False), (arm, "capture", False)])
    hits = [r for r in logs if r["event"] == "peer_hits"]
    require([(r["case"], r["name"], r["validate"]) for r in hits] == expected, f"Rank {rank} dQ schedule")
    for row in hits:
        label = row["case"]
        key = variant if label in ("winner", "confirm") else "w1"
        valid = row["validate"] and key != "w1"
        tokens = 512 if row["name"].startswith("check_") or row["name"].endswith("_s512") else 65536
        want = dict(kernel=SYMBOL[key], choice=key, calls=48, elements=48*tokens*32*128,
                    checked=48 if valid else 0, oracle="w1" if valid else None,
                    exact=True if valid else None)
        require(row["rank"] == rank and row["query_proof"] == want, f"Rank {rank} {label} dQ proof")
    bulk = [r for r in logs if r["event"] == "tile_hits" and r["name"].endswith("_s8192m8")]
    require([r["case"] for r in bulk] == ["base", "winner", "confirm", "repeat"], "Tile receipts")
    for row, key in zip(bulk, ("w1", variant, variant, "w1"), strict=True):
        q = row["actions"]["q"]
        require(q["symbol"] == SYMBOL[key] and q["variant"] == key and q["steps"] == 2016
                and q["grid"] == [128, {"w1":256, "quad":64}[key]]
                and q["warps"] == {"w1":1, "quad":8}[key], f"Rank {rank} dispatch metadata")


def kernels(timeline, key, winner, kv_name='_dkv_tight'):
    ks = [e for e in timeline["events"] if e[3] == "kernel"]
    delta, kv, q = "_delta128.kd", kv_name+".kd", SYMBOL[key] + ".kd"
    seq = [e for e in ks if e[4] in (delta, kv) or e[4].startswith(("_dkv_", "_kf_kv_", "_dq", "_arbor_q", "_q_bwd"))]
    require(len(seq) == 144 and len({e[2] for e in seq}) == 1, "Attention kernel count or stream")
    wires = [e for e in ks if "ncclDevKernel" in e[4] and "mv.flash.bwd/" in e[5]
             and "/mv.comm.epcomm.ag_dy/" in e[5]]
    require(len(wires) == 45, "V exchange count")
    for i in range(48):
        a, b, c = seq[3*i:3*i+3]
        require([a[4], b[4], c[4]] == ([delta, kv, q] if i < 45 else [delta, q, kv])
                and a[7] == b[7] == c[7] and a[0] < b[0] < c[0]
                and int(a[6]) < int(b[6]) < int(c[6])
                and all("mv.flash.bwd/FlashAttnSplitBackward" in x[5] and x[1] > 0 and not x[8]
                        for x in (a, b, c)), f"Wrong dQ/dKV dispatch at {i}")
        if i < 45:
            require(int(b[6]) < int(wires[i][6]) < int(c[6]), "V launch dependency")
    result = dict(dq_ms=float(sum(e[1] for e in seq if e[4] == q))/1000,
                  dkv_ms=float(sum(e[1] for e in seq if e[4] == kv))/1000)
    if winner:
        order = ("_segment_map.kd", "_gate_dx.kd", "_aggregate_rows.kd", "_dw16_plan.kd", "_joint192.kd")
        chains = [e for e in ks if e[4] in order and "mv.expert.gate_up.bwd/" in e[5]]
        require(len(chains) == 225, "Missing FFN backward edge")
        for i in range(45):
            chain = chains[5*i:5*i+5]
            require(tuple(e[4] for e in chain) == order and len({e[7] for e in chain}) == 1
                    and all(e[2] == seq[0][2] and e[1] > 0 and not e[8] for e in chain), "FFN order")
        gaps = [(b[0]-a[0]-a[1])*1000 for a,b in zip(chains, chains[1:])]
        require(all(int(a[6]) < int(b[6]) for a,b in zip(chains, chains[1:])), "FFN launch dependency")
        result.update(min_ffn_gap_ns=float(min(gaps)), negative_edges=sum(g < 0 for g in gaps))
    return result


def check(folder):
    variant="quad"
    syms={15:"_dkv_tight",8330:"_dkv_roller8330"}
    for rank in range(8):
        logs=[json.loads(line) for line in (folder/f"rank-{rank}.jsonl").read_bytes().splitlines()]
        events(rank,logs,variant)
        for e in logs:
            require(e["event"] not in ("kv_screen","kv_election","direct_plan"),"Unexpected search or private direct run")
            if e["event"] not in ("tile_hits","peer_hits"): continue
            idx=8330 if e["case"] in ("winner","confirm") else 15
            if e["event"]=="tile_hits":
                info=e["actions"]["kv"]
                require(info["idx"]==idx and info["symbol"]==syms[idx],"Wrong dKV dispatch")
                if e["name"].endswith("_s8192m8"):
                    require(info["steps"]==2016 and info["grid"]==[64,256],"dKV grid/call count")
            else:
                validate=e["validate"]
                tokens=512 if e["name"].startswith("check_") or e["name"].endswith("_s512") else 65536
                proof=dict(candidate=idx,oracle=5 if validate else None,checked_pairs=48 if validate else 0,
                           exact=True if validate else None,bf16_entries=2*48*tokens*32*128 if validate else 0)
                require(e["dkv"]==dict(idx=idx,calls=48) and e["kv_raw"]==proof,"dKV K5 reference")
    results = {}
    for arm, key in (("base", "w1"), ("winner", variant)):
        trace = folder / (arm+"-trace")
        results[arm] = []
        for rank in range(8):
            report = json.loads((trace/f"report-{rank}.json").read_bytes())
            path = trace/f"timeline-{rank}.json.gz"
            require(report["rank"] == rank and report["timeline"]["sha256"] ==
                    hashlib.sha256(path.read_bytes()).hexdigest(), "Timeline binding")
            with gzip.open(path, "rt") as f:
                timeline = json.load(f, parse_float=Decimal)
            require(timeline["rank"] == rank, "Timeline rank")
            active = syms[8330 if arm=="winner" else 15]
            grid = timeline["kfkv_grids"]
            require(len(grid)==len({i for i,g,b in grid})==48 and all(timeline["events"][i][4]==active+".kd" and
                    g==[64,256,1] and b==[256,1,1] for i,g,b in grid), "Wrong dKV physical grids")
            results[arm].append(kernels(timeline,key,arm=="winner",active))
    print("PRIVATE dQ audit", json.dumps(results, sort_keys=True), flush=True)
    require(all(r["negative_edges"] == 0 for r in results["winner"]),
            "Negative FFN timestamps. Retain for diagnosis, no private qualification.")
    print("PASS fixed quad/8330 dispatch, W1/K5 parity and recorded FFN edges. Public gates separately required.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
