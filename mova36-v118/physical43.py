"""Non-scored V43 physical FFN transport, in addition to the original FFN checker.
The public validator and the 224/314 compute-side edges are independently required.
No endpoint arithmetic across ranks. Every signed gap uses untouched Kineto ns."""
from decimal import Decimal
import gzip
import json
from pathlib import Path


def _ok(test, why):
    if not test:
        raise ValueError('physical43: '+why)


def _ns(value):
    _ok(type(value) in (int, Decimal), 'read timeline with parse_float=Decimal')
    exact=value*1000
    _ok(exact==int(exact), 'fractional ns')
    return int(exact)


def _layout(rows, split, newer=False,j62=False):
    # One prefix index, followed by 128-row tile groups of eight.
    def tiles(m):
        return (((m+127)//128+49+7)//8)*8
    if newer:
        assert not split
        m=sum(rows)
        return dict(index=('_segment_map.kd',50,64),remote=('_gategrad79.kd',((m+255)//256+56)//8*64,512),
                    send=('_aggregate_rows.kd',393216,256),plan=('_dw16_plan.kd',50,64),joint=('_j62.kd' if j62 else '_joint192.kd',6000,512))
    if split:
        return dict(index=('_splitmap43.kd',50,64),remote=('_dx43.kd',10*tiles(rows[1]),512),
                    send=('_aggregate_rows.kd',196608,256),home=('_dx43.kd',10*tiles(rows[0]),512),
                    own=('_aggregate_rows.kd',196608,256),plan=('_dw16_plan.kd',50,64),
                    joint=('_j43b.kd',9000,512))
    return dict(index=('_segment_map.kd',50,64),remote=('_gate_dx.kd',20*tiles(sum(rows)),256),
                send=('_aggregate_rows.kd',393216,256),plan=('_dw16_plan.kd',50,64),
                joint=('_j62.kd' if j62 else '_joint192.kd',6000,512))


def _load(raw, wanted):
    gpu,host={},{}
    for e in raw:
        a=e.get('args',{})
        c=str(a.get('correlation',''))
        if c not in wanted:
            continue
        if e['cat']=='kernel':
            table=gpu
        elif 'LaunchKernel' in e['name'] and ('runtime' in e['cat'] or 'driver' in e['cat']):
            table=host
        else:
            continue
        _ok(c not in table and e['ph']=='X' and e['dur']>0, 'raw launch uniqueness '+c)
        table[c]=e
    _ok(wanted==gpu.keys()==host.keys(),'missing raw event')
    return gpu,host


def _hist(rows,rank):
    hist={}
    for layer,v,recv,counts in rows:
        if v:
            continue
        _ok(layer not in hist and len(recv)==2 and len(counts)==50
            and all(type(n)is int and 0<n<=524288 for n in recv)
            and all(type(n)is int and n>=0 for n in counts)
            and sum(recv)==sum(counts),'owner histogram')
        hist[layer]=(recv[rank%2],recv[(rank%2)^1])
    _ok(set(hist)==set(range(3,48)),'45 owners')
    return hist


def _check(timeline,rank,split,recv,raw,newer=False,j62=False,panel=False):
    _ok(timeline['rank']==rank and rank in range(8), 'timeline rank')
    events=timeline['events']
    chosen=[e for e in events if e[3]=='kernel' and 'mv.expert.gate_up.bwd/' in e[5]]
    shared=[e for e in events if e[3]=='kernel' and 'mv.fsdpsite.shared_RS/' in e[5] and 'nccl' in e[4]]
    packs=[e for e in events if e[3]=='kernel' and 'mv.fsdpsite.expert_RS/' in e[5]
           and e[5].endswith('aten::_chunk_cat')]
    _ok(len(chosen)==45*(12 if split else 10) and len(shared)==50 and len(packs)==90,'incomplete trace')
    complete=chosen+shared+packs
    cids={str(e[6]) for e in complete}
    _ok(len(cids)==len(complete) and all(e[6] and e[7] and not e[8] for e in complete),'correlation/external')
    gpu,host=_load(raw,cids)
    def match(e):
        h=host[e[6]]
        g=gpu[e[6]]
        a=g['args']
        _ok((e[4],e[2],e[7],rank)==(g['name'],a['stream'],str(a['External id']),a['device'])
            and e[7]==str(h['args']['External id']) and type(a.get('hsa_queue')) is int
            and a['hsa_queue']>=0 and a['block']==h['args']['block'] and a['grid']==h['args']['grid']
            and e[0]==g['ts'] and e[1]==g['dur'] and e[1]>0,'raw mismatch '+e[6])
        return [_ns(e[0]),_ns(e[0])+_ns(e[1])]
    times={e[6]:match(e) for e in complete}
    parents={}
    for e in raw:
        if e.get('cat')=='cpu_op' and e['name']=='OverlapGroupedGemmBackward':
            ext=str(e['args']['External id'])
            _ok(ext not in parents,'duplicate CPU owner')
            parents[ext]=e
    layouts=[_layout(recv[l],split,newer,j62) for l in range(47,2,-1)]
    _ok(not panel,'disabled panel dispatch')
    compute=list(layouts[0])
    gate_plan=tuple(v['remote'][0]for v in layouts)if newer else None
    legal={z[0] for item in layouts for z in item.values()}
    bodies=[e for e in chosen if e[4] in legal]
    import importlib.util
    spec=importlib.util.spec_from_file_location('order59wire',Path(__file__).with_name('physical66.py'))
    f=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)
    bodies=f.launch59(timeline,bodies,gate_plan,j62)
    _ok(len(bodies)==45*len(compute),'compute count')
    hop1=[e for e in chosen if 'mv.relay.first.' in e[5]]
    hop2=[e for e in chosen if 'mv.relay.second.' in e[5]]
    flips=[e for e in chosen if e[5].endswith('aten::flip')]
    adds=[e for e in chosen if e[5].endswith('aten::add')]
    scores=[e for e in chosen if 'mv.comm.epcomm.rs_score/' in e[5]]
    _ok(all(len(seq)==45 for seq in (hop1,hop2,flips,adds,scores)),'transport count')
    _ok(len({e[6] for e in bodies+hop1+hop2+flips+adds+scores})==len(chosen),'multiple categories')
    physical={}
    for ix,q in timeline['reverse_queues']:
        c=events[ix][6]
        if c in cids:
            _ok(c not in physical and type(q)is int and q>=0,'queue index')
            physical[c]=q
    cpus={}
    for ts,dur,name,c,ext,tags,tid in timeline['host_calls']:
        if 'LaunchKernel' in name and c in cids:
            _ok(c not in cpus,'duplicate CPU launch')
            cpus[c]=[ts,dur,name,ext,tid]
    queue_map={}
    rows=[]
    gaps=[]
    types={}
    for i,l in enumerate(range(47,2,-1)):
        fmt=layouts[i]
        entries=bodies[i*len(compute):(i+1)*len(compute)]
        z=dict(zip(compute,entries,strict=True))
        z.update(first=hop1[i],flip=flips[i],second=hop2[i],add=adds[i],score=scores[i],pack=packs[2*i])
        cid={k:e[6] for k,e in z.items()}
        at={k:times[c] for k,c in cid.items()}
        args={k:gpu[c]['args'] for k,c in cid.items()}
        label='mv.expert.joint43' if split else 'mv.expert.joint192'
        _ok(len({e[7] for e in entries})==1 and
            all([v for v in z[k][5].split('/') if v.startswith('mv.expert.joint')]==[label]
                for k in ('plan','joint')),'CPU owner')
        for k,(name,grid,block) in fmt.items():
            _ok(z[k][4]==name and args[k]['grid']==[grid,1,1] and args[k]['block']==[block,1,1],
                f'FFN launch L{l} {k}')
        for hop in ('first','second'):
            _ok(f'mv.comm.epcomm.rs_x/mv.relay.{hop}.{i+1}.2560.8/' in z[hop][5] and
                'ncclDevKernel' in z[hop][4],'relay binding')
        _ok('ncclDevKernel' in z['score'][4] and 'index_elementwise' in z['flip'][4]
            and 'vectorized_elementwise' in z['add'][4], 'wire kernels')
        parent=parents[z['index'][7]]
        for k,c in cid.items():
            h=host[c]
            _ok(cpus[c]==[h['ts'],h['dur'],h['name'],z[k][7],h['tid']],'host launch record')
            if k!='pack':
                _ok((h['pid'],h['tid'])==(parent['pid'],parent['tid'])
                    and parent['ts']<=h['ts'] and h['ts']+h['dur']<=parent['ts']+parent['dur'],'backward CPU parent')
        streams={k:a['stream']for k,a in args.items()}
        queues={k:a['hsa_queue']for k,a in args.items()}
        _ok(streams['first']==streams['second'] and streams['flip']==streams['add']
            and len({streams[k]for k in ('index','first','flip','score')})==4, 'stream roles')
        _ok(len({streams[k] for k in compute+['pack']})==1 and
            len({queues[k] for k in compute+['pack']})==1 and queues['first']==queues['second']
            and queues['flip']==queues['add'],'physical roles')
        for k,c in cid.items():
            _ok(queue_map.setdefault(physical[c],queues[k])==queues[k], 'HSA alias')
            _ok(types.setdefault(k,(streams[k],queues[k]))==(streams[k],queues[k]), 'physical switch')
        order=['index','remote','send','first','flip','second']+(['home','own'] if split else [])+[
            'add','score','plan','joint','pack']
        _ok(len({(host[c]['pid'],host[c]['tid']) for c in cid.values()})==1,'thread')
        for a,b in zip(order,order[1:]):
            u,v=host[cid[a]],host[cid[b]]
            _ok(int(cid[a])<int(cid[b]) and u['ts']+u['dur']<=v['ts'],'host order '+a+'-'+b)
        edges=[('send','first'),('first','flip'),('flip','second'),('second','add'),
               ('add','score'),('score','pack'),('joint','pack')]
        if split:
            edges.append(('own','add'))
        gs={a+'_'+b:at[b][0]-at[a][1] for a,b in edges}
        gaps.extend(gs.values())
        anchor=times[shared[i][6]][1]
        _ok(anchor<at['pack'][0]<times[shared[i+1][6]][0],'anchor')
        cross=0
        if split:
            both=[]
            for p in ('first','second'):
                for q in ('home','own'):
                    x,y=max(at[p][0],at[q][0]),min(at[p][1],at[q][1])
                    if y>x:both.append((x,y))
            seen=-1
            for x,y in sorted(both):
                if y>seen:cross+=y-max(x,seen)
                seen=max(seen,y)
        rows.append(dict(layer=l,local=recv[l][0],other=recv[l][1],corr=cid,at_ns=at,gaps_ns=gs,
            plan_joint_ns=at['joint'][0]-at['plan'][1],
            dx_ns=sum(at[k][1]-at[k][0] for k in (('remote','home') if split else ('remote',))),
            agg_ns=sum(at[k][1]-at[k][0] for k in (('send','own') if split else ('send',))),
            dw_ns=at['joint'][1]-at['joint'][0],
            hop1_ns=at['first'][1]-at['first'][0],hop2_ns=at['second'][1]-at['second'][0],
            index_pack_ns=at['pack'][0]-at['index'][0],dx_pack_ns=at['pack'][0]-at['remote'][0],
            shared_pack_ns=at['pack'][0]-anchor,
            home_wire_ns=cross))
    _ok(len(set(queue_map.values()))==len(queue_map) and len(gaps)==(360 if split else 315),'coverage')
    return dict(min_ns=min(gaps),negative=sum(t<0 for t in gaps),count=len(gaps),rows=rows,roles=types)



def identity76(slot):
    return {'B1':('winner','winner'),'Cfirst':('confirm','confirm')}[slot]

def check43(timeline,rank,slot,directory):
    arm,dirname=identity76(slot)
    _ok(type(rank)is int and 0<=rank<8 and arm in ('base','winner','confirm'),'arm')
    root=Path(directory)
    hist,=[r for r in map(json.loads,(root/f'rank-{rank}.jsonl').read_bytes().splitlines())
           if r['event']=='expert_hist'and r['case']==arm and r['slot']==slot]
    _ok(hist['rank']==rank and hist['i']==43 and hist['dispatch117']==('B1' if slot=='B1' else 'C2'),'sample')
    with gzip.open(root/(dirname+'-trace')/f'kineto-{rank}.json.gz','rb') as f:
        raw=json.load(f,parse_float=Decimal)['traceEvents']
    return _check(timeline,rank,False,_hist(hist['rows'],rank),raw,False,slot=='Cfirst',False)
