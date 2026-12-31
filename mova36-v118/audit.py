"""Private checks additional to the unchanged public score and HSA-queue validator."""
from decimal import Decimal
import gzip
import hashlib
import json
import importlib.util
from pathlib import Path
import sys

SYMBOL = {"w1": "_arbor_q_bwd_tiled", "quad": "_dq146_quad", "stripe77": "_dq77", "pair": "_dq138_pair"}



def shadow97(rows,n,receipt=...):
    assert len(rows)==45 and type(n)is int and n in (512,65536)
    kept=paid=0
    drop=0
    old=[]
    for i,row in enumerate(rows,3):
        l,m,size,live=row
        assert all(type(u)is int for u in row) and i==l and 0<m<=16*n
        assert size==3072*m and live in (0,1)
        hit=int(m>=8*n and kept+size<=28*(1<<30))
        kept+=hit*size
        old.append(hit)
        deny=(n==65536 and hit and kept>27136*(1<<20))
        assert live==int(hit and not deny)
        if deny:
            assert not drop
            drop=l
        paid+=live*size
    assert paid<=kept<=28*(1<<30) and (n!=65536 or paid<=27136*(1<<20))
    if receipt is not ...:
        assert type(receipt)is list and all(type(u)is int for u in receipt)
        assert receipt==[drop,kept,paid]
    return old

def evidence97(peer,n):
    record=peer['heavy']
    eligible=(peer['case'],peer['slot']) in (('winner','B1'),('confirm','Cfirst'))
    if n==65536 and eligible:
        assert peer['name'] in (peer['case']+'_s8192m8','plain_probe','capture')
        return shadow97(record['layers'],n,record['shadow97'])
    assert 'shadow97' not in record and n==512
    return shadow97(record['layers'],n)

def require(value, message):
    if not value:
        raise ValueError(message)


def kernels(timeline, key, winner, kv_name='_dkv_tight', split=False,gate_plan=None,j62=False,symbols=None):
    ks = [e for e in timeline["events"] if e[3] == "kernel"]
    delta, kv, q = "_delta128.kd", kv_name+".kd", SYMBOL[key] + ".kd"
    seq = [e for e in ks if e[4] in (delta, "_delta82.kd", kv) or e[4].startswith(("_dkv_", "_kf_kv_", "_dq", "_arbor_q", "_q_bwd"))]
    require(len(seq) == 144 and len({e[2] for e in seq}) == 1, "Attention kernel count or stream")
    wires = [e for e in ks if "ncclDevKernel" in e[4] and "mv.flash.bwd/" in e[5]
             and ("/mv.comm.epcomm.ag_dy/" in e[5] or "/mv.comm.epcomm.source_dy." in e[5])]
    require(len(wires) == 45, "V exchange count")
    for i in range(48):
        a, b, c = seq[3*i:3*i+3]
        d,k=delta,symbols[i]
        q_at='_dq105w4d0.kd' if j62 and i<44 else q
        require([a[4], b[4], c[4]] == ([d, k, q_at] if i < 45 else [d, q_at, k])
                and a[7] == b[7] == c[7] and a[0] < b[0] < c[0]
                and int(a[6]) < int(b[6]) < int(c[6])
                and all("mv.flash.bwd/FlashAttnSplitBackward" in x[5] and x[1] > 0 and not x[8]
                        for x in (a, b, c)), f"Wrong dQ/dKV dispatch at {i}")
        if i < 45:
            require(int(b[6]) < int(wires[i][6]) < int(c[6]), "V launch dependency")
    result = dict(dq_ms=float(sum(e[1] for e in seq if e[4] in (q,"_dq105w4d0.kd")))/1000,
                  dkv_ms=float(sum(e[1] for e in seq if e[4] in symbols))/1000)
    if winner:
        order = ("_segment_map.kd", "_gate_dx.kd", "_aggregate_rows.kd", "_dw16_plan.kd", ("_j62.kd" if j62 else "_joint192.kd"))
        backup=("_splitmap43.kd","_dx43.kd","_aggregate_rows.kd","_dx43.kd","_aggregate_rows.kd","_dw16_plan.kd","_j43b.kd")
        inactive=(set(order)-set(backup))if split else (set(backup)-set(order))
        require(gate_plan is None or not split and len(gate_plan)==45,'gate roles')
        if split:order=backup
        require(not any(e[4]in inactive for e in ks),"Motion crossed arms")
        n=len(order)
        approved=order if gate_plan is None else (order[0],*gate_plan,*order[2:])
        chains = [e for e in ks if e[4] in approved and "mv.expert.gate_up.bwd/" in e[5]]
        chains=module('order66',Path(__file__).with_name('physical66.py')).launch59(timeline,chains,gate_plan,j62)
        require(len(chains) == 45*n, "Missing FFN backward edge")
        for i in range(45):
            chain = chains[n*i:n*i+n]
            require(tuple(e[4] for e in chain) == (order if gate_plan is None else (order[0],gate_plan[i],*order[2:])) and len({e[7] for e in chain}) == 1
                    and all(e[2] == seq[0][2] and e[1] > 0 and not e[8] for e in chain), "FFN order")
        gaps = [(b[0]-a[0]-a[1])*1000 for a,b in zip(chains, chains[1:])]
        require(all(int(a[6]) < int(b[6]) for a,b in zip(chains, chains[1:])), "FFN launch dependency")
        result.update(plan_to_joint=[dict(layer=47-i,plan_id=int(chains[n*i+n-2][6]),joint_id=int(chains[n*i+n-1][6]),ns=float(gaps[n*i+n-2]))for i in range(45)])
        require(len(gaps)==(314 if split else 224),"Missing interlayer FFN link")
        result.update(ffn_signed_ns=[ns41(t/1000) for t in gaps],min_ffn_gap_ns=float(min(gaps)), negative_edges=sum(g < 0 for g in gaps))
    return result


def inspect_i43(timeline, report, mapping, winner, split,gate_plan,j62=False):
    require(report["rank"] == timeline["rank"] == mapping["rank"], "Rank mismatch")
    require(report["timeline"]["sha256"] == mapping["timeline"] and
            report["raw"]["sha256"] == mapping["raw"], "Trace mismatch")
    require(report["data"]["i"] == 43 and report["launch_env"]["GPU_MAX_HW_QUEUES"] == "1",
            "Expected the V118 i43 capture")
    events = timeline["events"]
    require(all(events[i][3] == "gpu_memcpy" for i, _ in timeline["device_exceptions"]),
            "Unexpected kernel device")
    kernels = [(i,e) for i,e in enumerate(events) if e[3] == "kernel"]
    labels = mapping["labels"]
    require(len(kernels) == len(labels) == report["kernel_events"] and
            all(type(v) is int and v >= 0 for v in labels), "Incomplete queue labels")
    by_index = {i:q for (i,e),q in zip(kernels, labels)}
    require(all(by_index[i] == q for i,q in timeline["reverse_queues"]), "Compressed queue mismatch")
    names=set(gate_plan) if gate_plan is not None else {"_dx43.kd" if split else "_gate_dx.kd"}
    gate = [e for i,e in kernels if e[4] in names and e[5].endswith("/mv.expert.gate_up.bwd/OverlapGroupedGemmBackward")]
    if gate_plan is not None:
        require(tuple(e[4] for e in sorted(gate,key=lambda e:int(e[6])))==gate_plan,"ordered gate kernels")
    streams = {e[2] for e in gate}
    require(len(gate) == (90 if split else 45) and len(streams) == 1, "Missing gate stream")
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
    require(markers["_home107_mm.kd"]+markers["_home192_nt.kd"]==45,"Expected exactly 45 home dispatches")
    for marker in (("_j43b.kd" if split else ("_j62.kd" if j62 else "_joint192.kd")),):
        require(markers[marker] == (45 if winner else 0), "Unexpected home or joint kernel count")
    return sum(aux[q] for q in wire)

def queue(public,timeline,report,mapping,arm,gate_plan,j62=False):
    import types
    # B replaces 44 two-hop V ag_x and 44 two-hop V rs_output, removes
    # V ag_dy / rs_score, replaces v_dy, reuses 12 weights and adds 44 X.
    # All original queue, coverage, direction and physical-ID checks still run.
    assert arm in ("base","winner","confirm") and public.COUNTS["direct"]==public.COUNTS["relay"]==450
    counts=dict(public.COUNTS,direct=394,relay=274)
    assert sum(counts.values())==952
    inspect=types.FunctionType(inspect_i43.__code__,dict(public.inspect.__globals__,COUNTS=counts))
    return inspect(timeline,report,mapping,True,False,gate_plan,j62)


def direct_order(active,late=False):
    roles=["ag_ids","ag_score"]*90
    for l in reversed(range(3,48)):
        if active and l>=4:
            roles+=["ag_dy"]+["v_weight"]*int(l>=16)+(["rs_score",f"source_x.{l}"]if late else [f"source_x.{l}","rs_score"])+[f"source_dy.{l}"]
        else:roles+=["ag_dy","v_weight","rs_score","ag_dy","v_dy","rs_score"]
    return roles


def window40(timeline,candidate,split=False,nt=False,verified=None,arm=None,gate_plan=None,j62=False,dv110=False):
    e=timeline['events']
    kernel=[t for t in e if t[3]=='kernel']
    grids={id(e[i]):(g,b)for i,g,b in timeline['adj107_grids']}
    adj=[x for x in kernel if x[4] in ('_differentiate.kd','_token40.kd','_vgrad109.kd')]
    require(len(grids)==len(adj)==len(timeline['adj107_grids'])==90,"V and FFN adjoint census")
    f=[x for x in adj if 'mv.tier107.adjoint' in x[5].split('/')]
    others=[x for x in adj if 'mv.tier107.adjoint' not in x[5].split('/')]
    special='_token40.kd' if candidate else '_differentiate.kd'
    require(len(f)==45 and all(x[4]==special and grids[id(x)]==([262144 if candidate else 1048576,1,1],[256,1,1]) for x in f),"FFN lane count")
    require(len(others)==45 and (not dv110 or arm=='confirm'),'V adjoint count')
    for label,count,g in [('mv.flash.bwd',44,65536 if dv110 else 262144),('CombineFP32Backward',1,524288)]:
        q=[x for x in others if label in x[5].split('/')]
        require(len(q)==count and all(x[4]==('_vgrad109.kd' if dv110 and label=='mv.flash.bwd' else '_differentiate.kd') and grids[id(x)]==([g,1,1],[256,1,1])for x in q),"V adjoint scope/grid")
    a=[x for x in kernel if 'ncclDevKernel'in x[4] and '/mv.comm.epcomm.ag_dy/' in x[5] and '_TokenReturnBackward/'in x[5]]
    require(arm in ('base','winner','confirm') and nt,'Missing measured arm')
    mm=[x for x in kernel if x[4]==(('_nt49half.kd' if arm!='base' else '_nt49.kd') if nt else '_grouped_bf16_persistent_gemm_kernel.kd') and 'mv.expert.down.replay/'in x[5]]
    tail=[x for x in kernel if x[4]=='_grouped_gemm_output_tail_kernel.kd'and 'mv.expert.down.replay/'in x[5]]
    dx=[x for x in kernel if x[4]==('_wide77.kd' if gate_plan is not None else '_down_mm.kd')and 'mv.expert.down.bwd/'in x[5]]
    joint=[x for x in kernel if x[4]==('_j43b.kd'if split else ('_j62.kd' if j62 else '_joint192.kd'))and ('mv.expert.joint43'if split else 'mv.expert.joint192')in x[5]]
    require(all(len(q)==45 for q in (a,mm,tail,dx,joint)),"Incomplete FFN path")
    cast='aten::to/aten::_to_copy/aten::copy_'
    def up(x):return 'converting_copy_kernel_cuda<c10::BFloat16, float>'in x[4]
    def down(x):return 'converting_copy_kernel_cuda<float, c10::BFloat16>'in x[4]
    stream=f[0][2]
    main=sorted((x for x in kernel if x[2]==stream),key=lambda x:int(x[6]))
    position={id(t):j for j,t in enumerate(main)}
    host={}
    for corr,ext,ts,dur,tid in timeline['host40']:
        require(corr not in host,"Duplicate FFN launch")
        host[corr]=(ext,ts,dur,tid)
    rows=[]
    gaps=[]
    used=set()
    prev=-1
    for j,(ag,gemm,last,op,bdw,jdw)in enumerate(zip(a,mm,tail,f,dx,joint,strict=True)):
        path=[ag,gemm,last,op,bdw,jdw]
        require(ag[2]!=stream and all(x[2]==stream for x in path[1:]),"FFN streams")
        h=[]
        for x in path:
            require(x[6] and x[7] and x[1]>0 and not x[8] and x[6]not in used,"Missing or duplicated FFN attribution")
            used.add(x[6])
            ext,at,dur,tid=host[x[6]]
            require(x[7]==ext and dur>=0,"Wrong FFN launch")
            h.append((at,tid,int(x[6])))
        require(len({t[1]for t in h})==1 and all(p[0]<q[0] and p[2]<q[2]for p,q in zip(h,h[1:])),"AG→replay→tail→adjoint→dX→joint host order")
        # The two incoming casts are unchanged. Only the post-wait full float tensor disappears.
        i=position[id(op)]
        entry=[t for t in range(prev+2,position[id(gemm)])if main[t-1][5]==cast and up(main[t-1]) and
               main[t][5].endswith('_TokenReturnBackward/_TokenReturnBackward/'+cast) and down(main[t])]
        require(len(entry)==1,"Unchanged incoming conversions")
        ix=entry[0]
        require(verified is not None and verified[47-j]==tuple(str(x[6])for x in (main[ix-1],main[ix],ag)),"Incoming raw CPU operation and GPU conversion identity")
        c=[v for v in main[position[id(last)]+1:i]if v[5].endswith('_TokenReturnBackward/_TokenReturnBackward/'+cast) and up(v)]
        require(len(c)==int(not candidate),"Unexpected post-gather conversion count")
        prev=i
        gap=[float((y[0]-x[0]-x[1])*1000)for x,y in [(ag,op),(last,op),(op,bdw),(op,jdw)]]
        gaps.extend(gap)
        rows.append(dict(layer=47-j,ids=[x[6]for x in path],external=[x[7]for x in path],thread=h[0][1],gaps_ns=gap,
                     incoming_us=float(main[ix-1][1]+main[ix][1]),full_cast_us=float(sum(q[1]for q in c)),
                     replay_us=float(gemm[1]+last[1]),adjoint_us=float(op[1]),post_tail_us=float(op[0]+op[1]-last[0]-last[1]),
                     join_to_dx_us=float(bdw[0]+bdw[1]-max(last[0]+last[1],ag[0]+ag[1])),
                     path_us=float(jdw[0]+jdw[1]-main[ix-1][0])))
    return dict(adjoint_links=len(gaps),negative_adjoint=sum(x<0 for x in gaps),minimum_adjoint_ns=min(gaps),adjoint40=rows)

def ns41(x):
    y=x*1000
    require(y==int(y),"Sub-nanosecond clock")
    return int(y)

def page41(x,k,y,q,delta,pack,total):
    end=lambda t:t[0]+t[1]
    join=max(end(q),end(y))
    raw=min(end(x),end(k))-max(x[0],k[0])
    return dict(x=ns41(x[1]),k=ns41(k[1]),y=ns41(y[1]),q=ns41(q[1]),
                raw_overlap=ns41(raw),overlap=ns41(max(0,raw)),
                delta_join=ns41(join-delta[0]),delta_pack=ns41(pack[0]-delta[0]),
                both_join=ns41(join-min(x[0],delta[0])),delta_sum=ns41(end(total)-delta[0]))

def joint41(reports,first,second):
    # Never subtract clocks across devices. Max per layer is selected independently in each arm.
    data={};low=[];summary={}
    for arm in (first,second):
        data[arm]=[]
        for rank,r in enumerate(reports[arm]):
            rows=r['phases']
            require(rank==r['rank'] and [s['layer']for s in rows]==list(range(47,3,-1)),'Page ranks and layers')
            cells=[t['window_ns']for t in rows]
            for layer,v in zip(range(47,3,-1),cells,strict=True):
                require(all(type(q)is int for q in v.values()) and min(v[k]for k in ('x','k','y','q','delta_join','delta_pack','both_join','delta_sum'))>0,'Missing or negative window')
                require(0<=v['overlap']<=min(v['x'],v['k'])and v['overlap']==max(0,v['raw_overlap']),'Invalid overlap')
                if 10*v['overlap']<9*v['x']:low.append(dict(arm=arm,rank=rank,layer=layer,ns=v))
            data[arm].append(cells)
        require(len(data[arm])==8,'Need all eight ranks')
        data[arm].append([{k:max(v[k]for v in group)for k in group[0]} for group in zip(*data[arm],strict=True)])
        summary[arm]=[{k:sum(t[k]for t in rows)for k in rows[0]}for rows in data[arm]]
    votes=[]
    for r,(a,b)in enumerate(zip(summary[first],summary[second],strict=True)):
        saves={k:a[k]-b[k]for k in a}
        votes.append(dict(rank='sum_of_layer_maxima' if r==8 else r,saved_ns=saves,
                          sufficient=100*saves['k']>=16*a['k']and min(saves['delta_join'],saves['delta_pack'])>=65000000))
    return dict(arm_sums_ns=summary,low_overlap=low,votes=votes,
                eligible=not low and all(r['sufficient']for r in votes))


def identity76(slot):
    return {'B1':('winner','winner'),'Cfirst':('confirm','confirm')}[slot]

def physical(timeline,report,slot,folder,rank,gate_plan,symbols):
    arm,_=identity76(slot)
    from collections import Counter
    import re
    assert arm in ("base","winner","confirm")
    b=True
    late=True
    all_events=timeline["events"]
    ks=[x for x in all_events if x[3]=="kernel"]
    require(not any(k in e[4] for e in ks for k in ("_nt38","_map38","_proof38")),"Unexpected shadow in i43")
    for token,scope in (((("_nt49half.kd" if arm!="base" else "_nt49.kd") if arm in ("base","winner","confirm") else "_audit_mm.kd"),"mv.tier107.mm_remote"),(("_home107_mm.kd","_home192_nt.kd"),"mv.tier107.mm_home"),((("_nt49half.kd" if arm!="base" else "_nt49.kd") if arm in ("base","winner","confirm") else "_grouped_bf16_persistent_gemm_kernel.kd"),"mv.expert.down.replay")):
        group=[e for e in ks if (e[4] in token if type(token)is tuple else e[4]==token) and scope in e[5]]
        require(len(group)==45 and all(e[7]and e[6]for e in group),"Missing native FFN "+scope)
    candidate39=True
    square,terms=("_mean66","_terms66") if arm=="confirm" else ("_gn_square","_gn_terms")
    owner91="_owner91_dw" if slot in ("Cfirst",) else "_owner33_dw"
    forbidden91="_owner33_dw" if slot in ("Cfirst",) else "_owner91_dw"
    require(not any(e[4] in (forbidden91+".kd","_word77.kd")for e in ks),"Wrong V role or shadow")
    for tok,n in ((owner91,44*int(candidate39)),("_owner33_plan",44*int(candidate39)),(square,96 if candidate39 else 192),
                  ("_gn_scale",192),(terms,96),("_gn_back",96)):
        hits=[e for e in ks if e[4]==tok+".kd"]
        require(len(hits)==n and all(e[6] and e[7] and e[1]>0 and not e[8]for e in hits),"Replay evidence "+tok)
    for front in (True,False):
        sub=[e for e in ks if ("mv.forward"in e[5].split("/"))==front]
        need=front or not candidate39
        require(sum(e[4]==square+".kd"for e in sub)==96*need and sum(e[4]=="_gn_scale.kd"for e in sub)==96,"RMS phase count")
        route=[e for e in sub if "mv.route.score/"in e[5]]
        for site,num in (("mm",90),("sigmoid",90),("gather",90),("mean",90),("dot",90),("scatter_add_",90*need),("topk",180*need)):
            scope=[e for e in route if e[5].endswith("/aten::"+site)]
            require(len(scope)==num and all(e[6] and e[7] and e[1]>0 and not e[8] for e in scope),"Router work "+site)
    wire=[e for e in ks if "ncclDevKernel" in e[4]]
    ep=[x for x in wire if "mv.comm.epcomm." in x[5] and "mv.relay." not in x[5]]
    relay=[x for x in wire if "mv.relay." in x[5]]
    roles=[re.search(r"mv\.comm\.epcomm\.([^/]+)/",x[5])[1]for x in ep]
    require(roles==direct_order(b,late) and len({x[2]for x in ep})==1,"Direct EP2 sequence")
    require(all(not e[8]and e[1]>0 for e in wire),"Collective attribution")
    require(len({x[2]for x in relay})==1 and ep[0][2]!=relay[0][2],"Logical relay vs direct")
    rem=46 if b else 90
    relay_roles=Counter(re.search(r"mv\.comm\.epcomm\.([^/]+)/",x[5])[1] for x in relay)
    require(relay_roles==dict(ag_x=2*rem,rs_output=2*rem,rs_x=90),"Relay coverage")
    stages=Counter(re.search(r"mv\.relay\.([^.]+)\.",x[5])[1]for x in relay)
    require(stages==dict(first=len(relay)//2,second=len(relay)//2),"Relay hop count")
    require(all(int(l[6])<int(r[6])for l,r in zip(ep,ep[1:])),"EP2 launch order")
    world=[x for x in wire if "mv.source.world." in x[5]]
    world_ids=[int(re.search(r"mv\.source\.world\.(\d+)/",x[5])[1])for x in world]
    require(world_ids==(list(range(4,48))if b else [])and
            all("mv.fsdpsite.expert_AG/" in x[5] for x in world),"WORLD gathers")
    schedule=[x for x in report["launch_schedule"] if x["kind"].startswith("source_")]
    project=[x for x in ks if x[4] in ("_source64.kd","_pair75.kd")]
    count=56 if b else 0
    require(len(project)==count and all(x[1]>0 and not x[8] for x in project),"Source projections")
    require(not any(x[4]=="_source20_x.kd"for x in ks),"Old half transfers")
    capture,=[p for p in map(json.loads,(folder/f"rank-{rank}.jsonl").read_bytes().splitlines()) if p["event"]=="peer_hits" and p["case"]==arm and p["slot"]==slot and p["name"]=="capture"]
    launches,=[p["observed"] for p in map(json.loads,(folder/f"rank-{rank}.jsonl").read_bytes().splitlines()) if p["event"]=="lookup_grid" and p["case"]==arm and p["slot"]==slot]
    hits=sum(q[-1]for q in capture['heavy']['layers'])
    old97=evidence97(capture,65536) if arm!='base' else []
    trace_counts={}
    for (mode,bwd,num,tile,warps),(i,g,bk) in zip(launches,timeline["lookup_grids"],strict=True):
        kind=mode+("_b"if bwd else"_f")
        trace_counts[kind]=trace_counts.get(kind,0)+1
        require(timeline["events"][i][4]=="_bf16_lookup.kd" and g==[(num+tile-1)//tile,1,1] and bk==[64*warps,1,1],"LUT gridding")
    require(trace_counts==capture["lookup53"],"Lookup dispatch count")
    require(sum(x[4]=="_peer_rows_copy.kd"for x in ks)==capture["stats"]["select"]==(45+hits if arm!="base"else 90),"Peer selections")
    require(len(timeline["lookup_grids"])==sum(capture["lookup53"].values())==(237 if slot in ("Cfirst",)else 378 if arm!="base"else 423),"Full lookup count")
    require(sum(x[4]=="_lookup53.kd"for x in ks)==(90 if arm=="winner"else 2*sum(old97) if arm=="confirm" else 0),"Segmented lookups")
    if not b:
        require(not schedule and not any("mv.source." in x[5]for x in ks),"Control crossed into treatment")
        return dict(collective=len(wire),negative_source=0)
    require([(r["kind"],r["layer"])for r in schedule]==[("source_world",i)for i in range(4,48)]+
            [(k,i)for i in range(47,3,-1)for k in ("source_x","source_dy")],"Source schedule")
    records=[json.loads(line)for line in (folder/f"rank-{rank}.jsonl").read_bytes().splitlines() if b'"source_train"' in line]
    cache,=[x["cache"]for x in records if x["event"]=="source_train"and x["case"]==arm and x["slot"]==slot and x["name"]=="capture"]
    grids={id(all_events[i]):(g,w)for i,g,w in timeline["source_grids"]}
    stream,={k[2] for k in ks if k[4] in (gate_plan if gate_plan is not None else ("_gate_dx.kd",)) and k[5].endswith("/mv.expert.gate_up.bwd/OverlapGroupedGemmBackward")}
    require(all(grids[id(x)]==([16896,1,1],[256,1,1]) and x[2]==stream for x in project),"Source projection grid")
    require(sum("mv.expert.v.fwd/" in x[5] for x in project)==44 and
            sum("mv.expert.v.replay/" in x[5]for x in project)==12,"W/Y split")
    tags={k:v for k,v in report["calls"].items()if k.startswith("source.projection.")}
    require(tags=={f"source.projection.{l}":2 for l in range(4,48)},"Per-layer capture scopes")
    layers=list(range(4,48))+list(range(15,3,-1))
    for j,(l,e) in enumerate(zip(layers,project,strict=True)):
        phase="fwd" if j<44 else "replay"
        piece=False
        require(e[4]==('_pair75.kd' if piece else '_source64.kd'),'Active V projection')
        require(f"mv.expert.v.{phase}/mv.source.projection.{l}" in e[5] and
                [s for s in e[5].split("/") if s.startswith("mv.source.projection.")]==[f"mv.source.projection.{l}"],
                "Wrong source projection owner or phase")
    host={}
    for corr,ext,ts,dur,thread in timeline["source_host"]:
        require(corr not in host,"Duplicate launch")
        host[corr]=(ext,ts,dur,thread)
    def launch(x):
        ext,t,d,tid=host[x[6]]
        require(ext==x[7] and d>=0,"Correlation or external id")
        return t,tid
    by_role=dict(zip(roles,ep,strict=True))
    dqs=[x for x in ks if x[4].startswith(('_dq','_arbor_q','_q_bwd'))]
    require([x[4]for x in dqs]==(['_dq105w4d0.kd']*44+['_dq77.kd']*4 if slot=='Cfirst' else ['_dq77.kd' if slot=='Cfirst' else '_dq146_quad.kd']*48),'dQ launch roster')
    kvs=[x for x in ks if x[4].startswith("_dkv_")]
    deltas=[x for x in ks if x[4] in ("_delta128.kd","_delta82.kd")]
    n82=0
    require(tuple(x[4]for x in kvs)==symbols,"Unknown dKV")
    require([x[4]for x in deltas]==["_delta82.kd"]*n82+["_delta128.kd"]*(48-n82),"Unknown delta")
    ropes=[x for x in ks if x[4] in ("_rope_pack_fwd.kd","_rope113.kd")]
    require([x[4]for x in ropes]==[("_rope113.kd" if slot=="Cfirst"else "_rope_pack_fwd.kd")]*96,"Rotary census")
    ropes=ropes[48:]
    joints=[x for x in ks if x[4]==("_j62.kd" if slot=="Cfirst" else "_joint192.kd")]
    assert len(ropes)==48 and len(joints)==45
    ff25=[x for x in ks if x[2]==stream and ("mv.expert.gate_up.replay/"in x[5] or "mv.expert.down.replay/"in x[5])]
    rows25=[]
    phases=[]
    previous_pack=None
    owners68=[]
    reuse=[]
    gaps=[]
    def edge(left,right):
        gaps.append((right[0]-left[0]-left[1])*1000)
    for j,l in enumerate(range(47,3,-1)):
        row=cache[l-4]
        require(row["layer"]==l and sum(row["recv"])>0,"Source owner rows")
        ag=schedule[l-4]
        require(ag["send"]==20*2**20 and ag["ranks"]==list(range(rank%2,8,2)),"EDP4 input")
        sx,sy=schedule[44+j*2:46+j*2]
        amt=row["exchanged"]
        require(sx["ranks"]==sy["ranks"]==row["ep2"] and sx["send"]==sx["recv"]==[65536,2560]
                and sy["send"]==[max(amt[0],1),1024] and sy["recv"]==[max(amt[1],1),1024],
                "EP2 X or dY payload")
        x,y=by_role[f"source_x.{l}"],by_role[f"source_dy.{l}"]
        k,q=kvs[j],dqs[j]
        (kt,ki),(yt,yi),(qt,qi)=map(launch,(k,y,q))
        require(ki==yi==qi and kt<yt<qt and int(k[6])<int(y[6])<int(q[6]),"dKV/dY/dQ host dependency")
        owner=[e for e in ks if f"mv.source.owner.{l}" in e[5].split("/")]
        selected=[]
        for e in owner:
            name=e[4]
            if name.startswith(("Cijk_Ailk_Bjlk_","Cijk_Ailk_Bljk_")) or name=="_pw79.kd":selected.append(("mm",e))
            elif name in ("_peer_rows_copy.kd","_source20_dy.kd","_grouped_variable_k_gemm_kernel.kd","_owner33_plan.kd",owner91+".kd",
                          "_v64_index.kd","_v64_mm.kd","_v90_sum.kd"):selected.append((name,e))
        # Identity from CPU launches; preserving original raw device endpoints.
        selected.sort(key=lambda z:launch(z[1])[0])
        owners68.append((l,[e[6]for _,e in selected]))
        received=[n for n in row["recv"] if n]
        dw39=["_owner33_plan.kd",owner91+".kd"]if candidate39 else ["_grouped_variable_k_gemm_kernel.kd"]
        want=["_peer_rows_copy.kd"]+["_source20_dy.kd"]*len(received)+dw39+[
              "mm","mm","_v64_index.kd","_v64_mm.kd","_v90_sum.kd"]
        require([k for k,e in selected]==want,"Source actual dW, QKG and dX sequence")
        seq=[e for k,e in selected]
        if candidate39:
            p,d=seq[-7:-5]
            (pt,pi),(dt,di)=map(launch,(p,d))
            require(pi==di and pt<dt and p[7]==d[7] and p[7] and
                    grids[id(p)]==([32,1,1],[64,1,1]) and grids[id(d)]==([2560,1,1],[512,1,1]),
                    "V39 dW launch or grid")
        require(seq[-5][4].startswith("Cijk_Ailk_Bjlk_") and seq[-4][4].startswith("Cijk_Ailk_Bljk_"),"QKG order")
        require(all(e[2]==stream and e[1]>0 and not e[8]for e in seq),"Source compute stream")
        require(f"mv.source.pack_X.{l}" in seq[0][5].split("/") and grids[id(seq[0])]==([sum(received),1,1],[256,1,1]),
                "Packed owner X")
        for t,n in enumerate(received,1):
            require(f"mv.source.pack_dY.{l}" in seq[t][5].split("/") and grids[id(seq[t])]==([n,1,1],[256,1,1]),"Packed source dY")
        if previous_pack is not None:
            # Cross-stream proof, distinct from the original within-layer edges.
            (pt,pi),(xt,xi)=map(launch,(previous_pack,x))
            require(pi==xi and pt<xt and int(previous_pack[6])<int(x[6]),"Host X slot reuse order")
            reuse.append((x[0]-previous_pack[0]-previous_pack[1])*1000)
        previous_pack=seq[0]
        # Independent of host/API overlap, the two EP2 dispatches are ordered.
        # Insert no timing or synchronization in the model.
        dx=next(index for index,z in enumerate(ep)if z is x)
        score=ep[dx-1] if late else ep[dx+1]
        require("mv.comm.epcomm.rs_score" in score[5].split("/"),"FFN score adjacency")
        delta=deltas[j]
        (xt,xi),(dt,di),(st,si)=map(launch,(x,delta,score))
        require(di==xi==ki and int(x[6])<int(delta[6])<int(k[6]) and xt<dt<kt,"Host X Ã¢â€ â€™ delta Ã¢â€ â€™ dKV")
        first,second=(score,x)if late else (x,score)
        require((st<xt if late else xt<st) and int(first[6])<int(second[6]),"Host X/rs_score order")
        require(("mv.flash.bwd" in x[5].split("/"))==late and
                (f"mv.source.projection.{l}"in x[5].split("/"))!=late,
                "X phase identity")
        require(row["phase25"]==("pre_delta" if late else "replay") and row["delta25"] is True,"Software X phase")
        phases.append((second[0]-first[0]-first[1])*1000)
        if late:phases.append((y[0]-x[0]-x[1])*1000)
        def overlap(a,b):
            return max(0,min(a[0]+a[1],b[0]+b[1])-max(a[0],b[0]))
        def us(e):return float(e[1])
        def gap(a,b):return float(b[0]-a[0]-a[1])
        # Signed times and pair ids remain available. A positive gap is not
        # an isolated wait. All device times below are local to this rank.
        begin,finish=ropes[j],joints[j]
        assert begin[2]==finish[2]==stream and begin[0]<finish[0]<delta[0]
        replay=[e for e in ff25 if begin[0]<=e[0]<finish[0]]
        gate=[e for e in replay if "mv.expert.gate_up.replay/"in e[5]]
        down=[e for e in replay if "mv.expert.down.replay/"in e[5]]
        # Some gate values may be retained, in which case the replay cost is zero.
        rows25.append(dict(layer=l,window_ns=page41(x,k,y,q,delta,seq[0],seq[-1]),
            rope_to_joint=gap(begin,finish)+us(begin)+us(finish),
            joint_to_delta=gap(finish,delta),delta_to_K=gap(delta,k),
            rope_to_pack=float(seq[0][0]-begin[0]),score_to_X=gap(score,x),
            owner_dw_us=us(seq[-6])+(us(seq[-7])if candidate39 else 0),
            gate_replay=sum(us(e)for e in gate),down_replay=sum(us(e)for e in down),
            X_vs_gate=float(sum(overlap(x,e)for e in gate)),
            X_vs_down=float(sum(overlap(x,e)for e in down)),
            X_vs_delta=float(overlap(x,delta)),ids=[int(e[6])for e in (score,x,delta,k,y,q,seq[0])],
            score_api_thread=si,caller_thread=xi,X=us(x),dKV=us(k),dY=us(y),dQ=us(q),delta=us(delta),
            score=us(score),X_vs_K=float(overlap(x,k)),Y_vs_Q=float(overlap(y,q)),
            X_to_Y=gap(x,y),X_to_pack=gap(x,seq[0]),Y_to_pack=gap(y,seq[0]),Q_to_pack=gap(q,seq[0]),
            K_to_Y=gap(k,y),score_to_K=gap(score,k),delta_to_Y=gap(delta,y),
            local_span=float(seq[0][0]-min(x[0],score[0])),post_Q=max(0,-gap(y,q)-us(q)),
            K_start_to_Y_end=float((y[0]+y[1])-k[0]),K_start_to_pack=float(seq[0][0]-k[0])))

        edge(k,y)
        for dep in (x,y,q):edge(dep,seq[0])
        for first,last in zip(seq,seq[1:]):
            require(int(first[6])<int(last[6]),"Owner dispatch order")
            edge(first,last)
    require(len(reuse)==43,"Incomplete X slot dependencies")
    require(len(phases)==(88 if late else 44) and len(rows25)==44,"Incomplete X phase checks")
    return dict(owners68=owners68,held53=hits,shadow53=sum(old97),phases=rows25,phase_edges=len(phases),negative_phase=sum(t<0 for t in phases),
                min_phase_ns=float(min(phases)),reuse_links=len(reuse),minimum_reuse_ns=float(min(reuse)),negative_reuse=sum(x<0 for x in reuse),
                collective=len(wire),source_links=len(gaps),negative_source=sum(x<0 for x in gaps),
                minimum_ns=float(min(gaps)),world=len(world),source_pairs=44)


def mode(variant,arm):
    b=arm in ("base","winner","confirm","repeat")
    require(variant=="source118l","Wrong treatment")
    return b,b,b

def head_physical(timeline,variant,arm,gate_plan,slot):
    require(slot in ("B1","Cfirst") and arm==("winner" if slot=="B1" else "confirm"),"head slot")
    pair="_head108.kd" if slot=="Cfirst" else "_head_pair.kd"
    require([e[4] for e in timeline["events"] if e[4].startswith("_head")]==[pair]*32,"mixed pairs")
    fold,div,exp=mode(variant,arm)
    scope="mv.head.fwd/_ChunkedCE"
    expected_grids=[]
    selected=[]
    durations={}
    streams={e[2] for e in timeline["events"] if e[3]=="kernel" and e[4] in (gate_plan if gate_plan is not None else ("_gate_dx.kd",)) and e[5].endswith("/mv.expert.gate_up.bwd/OverlapGroupedGemmBackward")}
    require(len(streams)==1,"Main stream identity")
    for i,e in enumerate(timeline["events"]):
        if e[3]!="kernel": continue
        name=e[4]
        if name in (pair,"_head_exp.kd","_head_grad.kd","_exp_sum_only.kd","_exp64_merge.kd","_reexp_grad.kd"):
            require(scope in e[5],"Unexpected head call")
            grid,block={pair:(19580,512),"_exp_sum_only.kd":(65536,512),"_exp64_merge.kd":(1024,64)}.get(name,(63488,256))
            expected_grids.append([i,[grid,1,1],[block,1,1]])
        if scope not in e[5]:continue
        label=None
        for prefix,k in (("Cijk_Alik_Bljk_","proj"),("Cijk_Ailk_Bljk_","dx"),("Cijk_Ailk_Bjlk_","dw")):
            if name.startswith(prefix):label=k
        if name==pair or name.startswith(("_ce_","_head_")) or name in ("_exp_sum_only.kd","_exp64_merge.kd","_reexp_grad.kd"):label=name
        for k in ("add_","div_","exp_","sum"):
            if e[5].endswith("aten::"+k):label=k
        if label is None: continue
        require(e[2] in streams and e[1]>0 and not e[8],"Head stream or scope")
        selected.append((label,e))
        durations[label]=durations.get(label,0.)+float(e[1])*.001
    require(expected_grids==timeline["head_grids"],"Physical head dispatch")
    want=[]
    for i in range(64):
        want+=["proj","_ce_max.kd"]
        if arm in ("base","winner","confirm"):
            want+=["_exp_sum_only.kd","_exp64_merge.kd","_reexp_grad.kd"]
        else:
            want+=["_head_exp.kd"] if exp else ["_ce_shift.kd","exp_"]
            want+=["sum"]
            want+=["_head_grad.kd"] if div else ["div_","_ce_grad.kd"]
        want+=["dx"]
        if not fold:want+=["dw","add_","add_"]
        elif i%2:want+=[pair]
    require(len(want)==416 and [k for k,e in selected]==want,"Head per-chunk identity or order")
    require(all(int(b[6])>int(a[6]) and a[0]<b[0] for (_,a),(_,b) in zip(selected,selected[1:])),"Head launch order")
    gaps=[(b[0]-a[0]-a[1])*1000 for (_,a),(_,b) in zip(selected,selected[1:])]
    native48=[e[1]*1000 for k,e in selected if k==pair]
    require(len(native48)==32 and all(v>0 and v==int(v)for v in native48),"Pair timings")
    return dict(native48_ns=list(map(int,native48)),head_ms=durations,head_min_ns=float(min(gaps)),negative_head=sum(g<0 for g in gaps))



def boundaries(timeline,arm):
    assert arm in ("base","winner","confirm")
    ks=[k for k in timeline["events"]if k[3]=="kernel"]
    def last(label):
        return [e for e in ks if label in e[5].split("/")][-1]
    v=[e for e in ks if "mv.expert.v.fwd/mv.source.projection.47" in e[5]][-1]
    world=last("mv.source.world.47")
    x,=[e for e in ks if "mv.comm.epcomm.source_x.47" in e[5].split("/")]
    head=[e for e in ks if "mv.head.fwd/_ChunkedCE" in e[5]]
    a,b=head[0],head[-1]
    assert len(head)>0 and all(k[2]==v[2] and k[1]>0 and not k[8] for k in head)
    assert x[2]!=a[2] and world[1]>0 and not world[8]
    api={}
    for corr,ext,ts,dur,thread in timeline["source_host"]:
        assert corr not in api and dur>=0
        api[corr]=ext,ts,thread
    def edge(label,u,w,same_thread):
        i,j=u[6],w[6]
        ue,ut,ui=api[i]
        we,wt,wi=api[j]
        assert int(i)<int(j) and ue==u[7] and we==w[7] and ut<wt
        # Initial head and last V projection are on the forward host thread.
        # The autograd engine submits X on its own host thread and EP2 stream.
        assert not same_thread or ui==wi
        return dict(label=label,corr=[i,j],threads=[ui,wi],streams=[u[2],w[2]],host_us=float(wt-ut),
                    ns=float(1000*(w[0]-u[0]-u[1])))
    links=[edge("world_to_head",world,a,False),edge("v_to_head",v,a,True),edge("head_to_x",b,x,False)]
    return dict(lifetime_links=links,negative_lifetime=sum(z["ns"]<0 for z in links))



def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def measurement(root):
    # The original checker ships in the fixed training tree.
    base=root/"Primus/examples/mova_fsdp"
    for name,expected in (("measure_direct.py","efb087b5dd3d6a10ba1acd676b3ecfc70463a32709f257e2b3edf1b82579a5c1"),
                          ("measure.py","8cfe2fbc52f9be858cc64d2e7a8e1a0f41c4a6b95c9ad67e65e697d1eff67430")):
        path=base/name
        require(not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest()==expected,
                "Measurement source mismatch")
    return module("measure_direct",base/"measure_direct.py")

def _rankset76(root,kit,variant,slot):
    import gc
    m=measurement(root)
    folder=root/"result"
    for name,digest in {"check.py":"155703607940c8039863ffaa3392cae1e15690e986681c979b1aa48080a47350",
                        "queue_map.py":"524e60eda147e2c612cf79a1db0fc3aaaf5c7cd295176b48d18a6b008caf97af"}.items():
        require(hashlib.sha256((kit/name).read_bytes()).hexdigest()==digest,"Unpinned queue checker")
    sys.path.insert(0,str(kit))
    public=module("stock_checker",kit/"check.py")
    provider=module("edge49",Path(__file__).with_name("physical66.py"))
    wire=module("edge43",Path(__file__).with_name("physical43.py"))
    reports={};failures=[]
    for slot in (slot,):
        arm,dirname=identity76(slot)
        require(provider.identity76(slot)==wire.identity76(slot)==(arm,dirname),'Physical role aliases')
        q,idx=m.spec(variant,arm,slot)
        kv="_dkv_"+m.KV[idx]
        expected=("stripe77",4103,"_dkv_wavelateqp") if slot in ("Cfirst",) else ("quad",4103,"_dkv_wavelateqp")
        require((q,idx,kv)==expected,'Unexpected attention selection')

        trace=folder/(dirname+"-trace")
        reports[slot]=[]
        for rank in range(8):
            timeline=None
            try:
                labels=public.extract(trace,rank)
                report=json.loads((trace/f"report-{rank}.json").read_bytes())
                timeline=public.load(trace,report["timeline"],f"timeline-{rank}.json.gz")
                # R143 home/joint execution is compulsory in both direct arms.
                gate_plan=provider.capture_plan77p(folder,rank,slot)
                ids107=provider.plan107(folder,rank,slot)
                symbols=tuple(provider._DESC107[k][0]+'.kd' for k in ids107)
                require(gate_plan=={'B1':None,'Cfirst':('_gate_dx.kd',)*45}[slot],'D and G roles')
                aux=queue(public,timeline,report,labels,arm,gate_plan,slot=="Cfirst")
                timeline=labels=None
                with gzip.open(trace/f"timeline-{rank}.json.gz","rt") as inp:
                    timeline=json.load(inp,parse_float=Decimal)
                grid=timeline["kfkv_grids"]
                require(len(grid)==48 and len({r[0]for r in grid})==48 and
                        all(type(i)is int and i>=0 and timeline['events'][i][4]==sym and g==[*provider._DESC107[k][1:3],1] and
                            b==[provider._DESC107[k][3],1,1] and all(type(v)is int for v in g+b)
                            for (i,g,b),k,sym in zip(sorted(grid,key=lambda z:int(timeline['events'][z[0]][6])),ids107,symbols,strict=True)),"Physical dKV grids")
                require(not any(tag in z[4]for z in timeline['events']for tag in ('_dq100g51.kd','_j3a.kd','_dkv_pathd2k0','_dkv_pathd2t1','_dkv_pathd2h4','_direct93.kd','dkv_half89','_dkv_pathg4m2','_s88.kd','_confirm46','_h3plain46','_h2stripe46','_h3stripe46','_k47b','_k47c','_q47b','_q47c','_delta47','_soft47','_rope47','_exp64_reg','_four.kd','_proof48','_proof49','_backup49','_fp49','_reset50','_scan53','_checkorder53','_wipe53','_side53','_verify53','_dwproof67','_audit70','_coverage71','_v70dw','_v71ring','_down70','_plan70','_down72','_plan72','_gate72','_probe75','_prefix83','_place83','_offset83','_local83','_scan83','_checkpage82','_word77','_tileword77','_paired77','_quad94','_lens94','_pw92.kd','_px92.kd','_proof93.kd','_fresh77','_dkv_early77','_ow79','_gategrad79','_wide_dw79','_pw79','_sq_dw79','_pfr79','_px79')),"Shadow in capture")
                data=kernels(timeline,q,True,kv,False,gate_plan,slot=="Cfirst",symbols)
                require(len(data["ffn_signed_ns"])==224,"Native gate count")
                data.update(physical(timeline,report,slot,folder,rank,gate_plan,symbols))
                data.update(head_physical(timeline,variant,arm,gate_plan,slot))
                data.update(boundaries(timeline,arm))
                data["wire43"]=wire.check43(timeline,rank,slot,folder)
                data.update(rank=rank,auxiliary_on_wire=aux)
                data['provider49']=provider.check66(timeline,rank,slot,folder,data,ids107=ids107)
                verified={l:tuple(ids) for l,*ids in data['provider49']['incoming55']}
                require(len(verified)==45,'Raw incoming coverage')
                data.update(window40(timeline,True,False,True,verified,arm,gate_plan,slot=="Cfirst",dv110=slot=="Cfirst" and arm=="confirm"))
                require(data['provider49']['added']==495,'Incomplete NT edges')
                extra=data["provider49"]["extra53"]
                require(extra["added"]==(1213-6*data["held53"]+2*data["shadow53"] if arm=="confirm" else 1303-6*data["held53"])+225-2*data["held53"],"Missing V and FFN links")
                require(data['provider49']['rms66']['added']==96*(13 if arm=='confirm' else 15),'Missing Compact links')
                d=data['provider49']['dx72']
                require(d['added']==45*6+3*d['pieces'],'dX execution graph')
                act=data['provider49']['act84']
                require(act['added']==(391 if slot!='B1' else 583),'Activation consumer graph')
                require(act['overlap']==224+3*d['pieces'],'Owner activation coverage')
                s=data['provider49']['storage73']
                require(s['added']==16*5+(396 if slot=='B1' else 308)+6*s['piece'],'saved activations')
                data.update(slot=slot,case=arm,dirname=dirname)
                reports[slot].append(data)
            except Exception as exc:
                import traceback
                failures.append(dict(arm=slot,case=arm,rank=rank,kind=type(exc).__name__,where=traceback.format_exc(limit=5)))
            del timeline
            gc.collect()
    return dict(slot=slot,rows=reports[slot],failures=failures)

def _read76(root,kit,variant,order):
    # Start no children until trainer, stock measurement, both candidate views,
    # and every recorded gradient and lifetime check have returned to the caller.
    import subprocess
    workers={}
    try:
        for slot in order:
            try:
                workers[slot]=subprocess.Popen(
                    [sys.executable,"-IBS",str(Path(__file__).resolve()),"--read76",
                     str(root.resolve()),str(kit.resolve()),variant,slot],
                    stdout=subprocess.PIPE,stdin=subprocess.DEVNULL)
            except OSError as e:
                workers[slot]=e
        for slot in order:
            child=workers[slot]
            try:
                if isinstance(child,OSError):raise child
                packet=child.communicate()[0]
                require(child.returncode==0,'Physical verifier exit '+str(child.returncode))
                payload=json.loads(packet)
                require(payload['slot']==slot,'Physical role response')
                rows=payload['rows']; fail=payload['failures']
                arm,dirname=identity76(slot)
                require(all(t['slot']==slot and t['case']==arm and t['dirname']==dirname for t in rows),'Physical role result')
                require(all(t['arm']==slot and t['case']==arm for t in fail),'Physical failure identity')
                require(sorted(t['rank']for t in rows+fail)==list(range(8)),'Physical response ranks')
            except (OSError,ValueError,KeyError,TypeError,AssertionError)as exc:
                rows=[]
                fail=[dict(arm=slot,case=identity76(slot)[0],rank=i,
                           kind='VerifierExit',where=str(exc)[:500]) for i in range(8)]
            yield slot,rows,fail
    finally:
        for child in workers.values():
            if not isinstance(child,OSError) and child.returncode is None:child.communicate()

def compare117(result):
    import math
    sec=result['window_seconds']
    require(type(sec)is list and len(sec)==4 and
            all(type(t)in(int,float)and math.isfinite(t)and t>0 for t in sec),'Four BCCB windows')
    a,b,c,d=sec
    tokens=8192*64*40
    actual=dict(control=tokens*2/(a+d)/8,treatment=tokens*2/(b+c)/8,
                gain=(a+d)/(b+c)-1,drift=abs(a-d)/max(a,d))
    require(all(type(result[k])in(int,float)and math.isfinite(result[k])and result[k]==v
                for k,v in actual.items()),'Unbound BCCB totals')
    require(result['gain']>.01 and result['drift']<=.005,'Private gain or control drift')
    a,b,c,d=(Decimal(str(v))for v in sec)
    require(100*(a+d)>101*(b+c) and 200*abs(a-d)<=max(a,d),'Exact BCCB threshold')
    require(result['treatment']>=9985.90,'Historical R143 target not reached')
    # Absolute targets are reported independently of these historical qualification checks.

def check(root,kit,variant,output=None):
    import gc
    m=measurement(root)
    folder=root/"result"
    result=m.evaluate(folder/"summary.json",root/"Primus/examples/mova_fsdp/measure.py")
    require(result["private_direct"]==variant,"Treatment changed")
    order=['B1','Cfirst']
    require(result['scored'] is True and list(result['pairs'])==['Cfirst','Crepeat'] and
            all(type(v['economic'])is bool and v['scored'] is True for v in result['pairs'].values()) and
            type(result['economic'])is bool and result['economic']is result['pairs']['Cfirst']['economic'] and
            'window_seconds' in result and 'drift' in result,'Incomplete BCCB windows')
    reports={};failures=[]
    for slot,records,failed in _read76(root,kit,variant,order):
        reports[slot]=records
        failures.extend(failed)
    require(list(reports)==order,'Incomplete ordered responses')
    if failures:
        with ((output or folder)/"source118l-physical.json").open("x")as file:
            json.dump(dict(arm_order=order,update=43,incomplete=True,eligible=False,
                           failures=failures,screen=result,reports=reports),file,separators=(",",":"),allow_nan=False)
        raise ValueError("Incomplete rank evidence",failures)
    old41={slot:joint41(reports,'B1',slot) for slot in order[1:]}
    direct77=old41['Cfirst']
    direct78={'B1-Cfirst':direct77}
    low=list(direct77['low_overlap'])
    negatives=sum(e[k] for arm in reports.values()for e in arm for k in
        ("negative_edges","negative_source","negative_reuse","negative_phase","negative_head","negative_lifetime","negative_adjoint"))
    negatives+=sum(r["wire43"]["negative"] for records in reports.values() for r in records)
    added=sum(r["provider49"]["negative"] for records in reports.values() for r in records)
    extra=sum(r["provider49"]["extra53"]["negative"] for records in reports.values() for r in records)
    rms=sum(r["provider49"]["rms66"]["negative"] for records in reports.values() for r in records)
    owner=sum(r['provider49']['dx72']['negative'] for records in reports.values() for r in records)
    storage=sum(r['provider49']['storage73']['negative'] for records in reports.values() for r in records)
    projected=sum(r['provider49']['mat80']['negative'] for records in reports.values()for r in records)
    pages=sum(r['provider49']['page82']['negative'] for records in reports.values()for r in records)
    require(all(r['provider49']['page82']['added']==88 for records in reports.values()for r in records),'Missing page links')
    activations=sum(r['provider49']['act84']['negative'] for records in reports.values()for r in records)
    require(sum(r['provider49']['act84']['added'] for records in reports.values()for r in records)==7792,'Missing activation links')
    advance=sum(r['provider49']['index86']['negative'] for records in reports.values()for r in records)
    require(all(r['provider49']['index86']['added']==(1890 if slot!='B1' else 900) for slot,records in reports.items() for r in records),'FFN launch edges')
    negatives+=added+extra+rms+owner+storage+projected+pages+activations+advance
    pg81=module("pgverify81",Path(__file__).with_name("physical66.py")).matched81(reports,folder)
    with ((output or folder)/"source118l-physical.json").open("x")as file:
        json.dump(dict(arm_order=order,update=43,pg81=pg81,low_overlap=low,negative66=rms,negative72=owner,negative73=storage,negative80=projected,negative82=pages,negative84=activations,negative86=advance,screen=result,attention_diagnostic=old41,paired77=direct77,paired78=direct78,reports=reports,negative=negatives,negative49=added,negative53=extra),file,separators=(",",":"),allow_nan=False)
    print("V118_PHYSICAL",negatives,"pg81",pg81["verified"],"nt",added,"additional",extra,"rms",rms,"owner",owner,"storage",storage,"projection",projected,"page82",pages,"activation84",activations,"inter86",advance,"warm",result["economic"],"kq_vs_control",[z["eligible"] for z in old41.values()],"kq_paired",direct77["eligible"],"paired78",[z["eligible"] for z in direct78.values()],flush=True)
    require(negatives==0,"Physical ordering")
    require(not any(row['provider49']['unit_fixture118'] for rows in reports.values() for row in rows),'Synthetic BCCB is not a measured result')
    require(direct77['eligible'],'KQ window sufficiency')
    require(result["economic"],"BCCB economics")
    require(not low,"Source X coverage")
    require(pg81["verified"],"Original team8 identity and grid")
    require(not any(row['provider49']['early112']['unit_fixture112'] for rows in reports.values() for row in rows),'Unit fixture is not a device result')
    require(sum(row['provider49']['early112']['negative']for rows in reports.values()for row in rows)==0,'Expert correction ordering')
    require(not any(row['provider49']['rotary113']['unit_fixture113']for rows in reports.values()for row in rows),'Rotary unit fixture is not a device result')
    require(sum(row['provider49']['rotary113']['negative']for rows in reports.values()for row in rows)==0,'Rotary dependency ordering')
    require(not any(row['provider49']['route116']['unit_fixture116']for rows in reports.values()for row in rows),'Route unit fixture is not a device result')
    require(sum(row['provider49']['route116']['negative']for rows in reports.values()for row in rows)==0,'Cross-stream route dependency ordering')
    compare117(result)

if __name__=="__main__":
    if len(sys.argv)==6 and sys.argv[1]=="--read76":
        require(__debug__ and sys.flags.isolated and sys.dont_write_bytecode,'Physical verifier settings')
        json.dump(_rankset76(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],sys.argv[5]),
                  sys.stdout,separators=(",",":"),allow_nan=False)
    else:
        check(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
