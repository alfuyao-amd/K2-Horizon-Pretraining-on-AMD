"""V78 provider links and dKV launch evidence at i43. V49 links stay in place for both owner branches. Existing head and backbone checks stay in audit.
Connection by true Kineto launch correlation, external ID and stream on this rank.
Base V50B uses K64 down. Winner uses only K32 on remote and replay down.
Confirm uses fused gate pairs on 8K misses only. Replay misses still use K64. The home branch is unchanged.
Never sort by device start to infer issue order or clamp an interval."""
from decimal import Decimal
from pathlib import Path
import gzip
import json


def _ok(test,where):
    if not test:
        raise ValueError('physical66: '+where)


def _ns(x):
    _ok(type(x) in (int,Decimal) and int(x*1000)==x*1000,'exact ns')
    return int(x*1000)


def _tiles(n,b):
    return (((n+b-1)//b+49+7)//8)*8


def _audit(timeline,rank,candidate,recv,raw,wire,split=False,direct=False,grid81=None,slot=None):
    _ok(slot in ("B1","Cfirst"),"head slot")
    head_name="_head108.kd" if slot=="Cfirst" else "_head_pair.kd"
    _ok(type(rank)is int and 0<=rank<8 and timeline['rank']==rank,'rank')
    _ok(len(recv)==len(wire['rows'])==45,'receipts')
    # The decision uses the complete two-source owner size. Do not infer the path from a kernel name.
    _ok(all(type(pair) in (tuple,list) and len(pair)==2 and
            all(type(n) is int and 0<n<=524288 for n in pair) for pair in recv),'owner rows')
    _ok(not direct or split,'direct arm')
    selected_home=[candidate and sum(pair)>=524288 for pair in recv]
    moved=sum(selected_home)
    events=sorted((e for e in timeline['events'] if e[3]=='kernel'),key=lambda e:int(e[6] or -1))
    head='mv.head.fwd/_ChunkedCE'
    fwd=[e for e in events if '/mv.forward/' in e[5] and
         ('/mv.tier107.'in e[5] or ('/mv.comm.epcomm.rs_output/mv.relay.' in e[5] and '.2560.8/' in e[5]))]
    rep=[e for e in events if '/mv.expert.down.replay/DownDerivative' in e[5] and e[4].startswith('_')]
    ce=[e for e in events if head in e[5] and (e[4].startswith('_') or e[5].endswith('/aten::sum'))]
    nr=3 if candidate else 2
    _ok(len(fwd)==450 and len(rep)==45*nr and len(ce)==288,'scope census')
    selected=fwd+rep+ce
    _ok(all(e[6] and e[7] and not e[8] and int(e[6])>0 and int(e[7])>0 for e in selected),'missing ID')
    cset={e[6] for e in selected}
    exts={e[7] for e in selected}
    _ok(len(cset)==len(selected),'correlation reuse')
    h,g,p={},{},{}
    forbidden={'_proof49.kd','_backup49.kd','_fp49.kd','_exp64_reg.kd','_reset50.kd',
               '_wipe53.kd','_side53.kd','_checkorder53.kd','_verify53.kd'}
    # Keep both K32 gate paths out of both arms, wherever they occur.
    forbidden.update({'_gate53half.kd','_replay58.kd'})
    if not direct:forbidden.update({'_gate53.kd','_replay53.kd'})
    down_mm='_nt49half.kd' if direct else '_nt49.kd'
    forbidden.add('_nt49.kd' if direct else '_nt49half.kd')
    _ok(not any(e[4] in forbidden for e in events),'unexpected side or oracle in timeline')
    _ok(sum(e[4]==down_mm for e in events)==(90 if candidate else 0),'NT timeline census')
    symbols={down_mm:0,'_map49.kd':0,'_exp_sum_only.kd':0,'_exp64_merge.kd':0,
             '_reexp_grad.kd':0,'_head_exp.kd':0,'_head_grad.kd':0,'_audit_mm.kd':0,
             '_tier107_map.kd':0,'_home107_mm.kd':0,'_home192_nt.kd':0}
    for a in raw:
        args=a.get('args',{})
        name=a.get('name','')
        ext=str(args.get('External id',''))
        if a.get('cat')=='cpu_op' and ext in exts:
            _ok(ext not in p and a['ph']=='X' and a['dur']>0,'CPU op uniqueness '+ext)
            p[ext]=a
        if a.get('cat')=='kernel':
            _ok(name not in forbidden,'verification in capture')
            if name in symbols:
                symbols[name]+=1
        cid=str(args.get('correlation',''))
        if cid not in cset:
            continue
        if a['cat']=='kernel':
            dst=g
        elif 'LaunchKernel' in name and ('runtime' in a['cat'] or 'driver' in a['cat']):
            dst=h
        else:
            continue
        _ok(cid not in dst and a['ph']=='X' and a['dur']>0,'ambiguous launch '+cid)
        dst[cid]=a
    _ok([z['name']for z in raw if z.get('cat')=='kernel'and z.get('name','').startswith('_head')]==[head_name]*32,'head family census')
    _ok(h.keys()==g.keys()==cset and p.keys()==exts,'incomplete launch')
    want=([90,90+moved,64,64,64,0,0,0,45-moved,45-moved,moved] if candidate
          else [0,0,0,0,0,64,64,45,90,45,0])
    _ok(list(symbols.values())==want,'candidate census')
    times={}
    def bind(e,name,grid,block,parent,role='index'):
        c=e[6]
        k=g[c]
        a=k['args']
        b=h[c]['args']
        op=p[e[7]]
        _ok(k['name']==e[4]==name and k['ts']==e[0] and k['dur']==e[1] and
            e[2]==a['stream'] and rank==a['device'] and
            e[7]==str(a['External id'])==str(b['External id']) and
            [a['stream'],a['hsa_queue']]==list(wire['roles'][role]),'kernel or queue '+c)
        _ok(op['name']==parent and op['tid']==h[c]['tid'] and
            op['ts']<=h[c]['ts'] and h[c]['ts']+h[c]['dur']<=op['ts']+op['dur'],'host scope '+c)
        def dims(n):
            return [n,1,1] if type(n)is int else n
        _ok(a['grid']==b['grid']==dims(grid) and a['block']==b['block']==dims(block),'geometry '+c)
        if name==head_name:
            _ok(type(b["shared memory"])is int and b["shared memory"]==(98336 if slot=="Cfirst" else 99872) and all(type(i)is int for t in (a,b) for k in ("grid","block") for i in t[k]),"head LDS")
        times[c]=(_ns(e[0]),_ns(e[0])+_ns(e[1]))
    def issued(seq):
        hosts=[h[e[6]] for e in seq]
        _ok(len({x['tid'] for x in hosts})==1 and
            all(a['ts']+a['dur']<=b['ts'] for a,b in zip(hosts,hosts[1:])),'host order')
    issued(fwd+ce)
    issued(rep)
    grad=('_reexp_grad.kd' if candidate else '_head_grad.kd')
    ce_ext=ce[0][7]
    j=0
    for i in range(64):
        spec=[('_ce_max.kd',63488,256)]
        if candidate:
            spec.extend([('_exp_sum_only.kd',65536,512),('_exp64_merge.kd',1024,64)])
        else:
            spec.extend([('_head_exp.kd',63488,256),(None,[1024,64,1],[64,8,1])])
        spec.append((grad,63488,256))
        if i%2:
            spec.append((head_name,19580,512))
        for name,grid,block in spec:
            e=ce[j]
            j+=1
            if name is None:
                _ok(e[4].startswith('void at::native::reduce_kernel') and e[5].endswith('/aten::sum'),'CE sum')
                bind(e,e[4],grid,block,'aten::sum')
            else:
                _ok(e[7]==ce_ext and e[5].endswith(head),'CE owner')
                bind(e,name,grid,block,'_ChunkedCE')
    _ok(j==len(ce),'CE coverage')
    rows=[]
    gaps=[]
    for i in range(45):
        layer=i+3
        pair=recv[i]
        back=wire['rows'][44-i]
        _ok(len(pair)==2 and all(type(n)is int and 0<n<=524288 for n in pair) and
            (layer,pair[rank%2],pair[1-rank%2])==(back['layer'],back['local'],back['other']),'FFN histogram')
        chunk=fwd[10*i:10*i+10]
        rm,mm,agg,first,flip,second,hm,home,own,add=chunk
        _ok(len({e[7] for e in (rm,mm,agg,flip,hm,home)})==1,'forward owner')
        for e,scope in zip(chunk,('mm_remote','mm_remote','remote',None,'flip',None,
                                  'mm_home','mm_home','home/CombineFP32Local',('add' if direct else 'add/aten::add'))):
            if scope:
                _ok(e[5].endswith('/mv.tier107.'+scope),'forward role '+scope)
        op='OverlapGroupedGemm'if split else 'DownDerivative'
        bind(rm,'_map49.kd' if candidate else '_tier107_map.kd',50,64,op)
        if candidate:
            bind(mm,down_mm,10*_tiles(back['other'],256),512,op)
        else:
            bind(mm,'_audit_mm.kd',20*_tiles(back['other'],128),256,op)
        bind(agg,'_aggregate_rows.kd',327680,256,op)
        for e,role in ((first,'first'),(second,'second')):
            _ok('/mv.comm.epcomm.rs_output/mv.relay.%s.%d.2560.8/'%(role,layer-1) in e[5] and
                e[4].startswith('ncclDevKernel_') and e[5].endswith('/nccl:all_to_all'),'relay direction')
            bind(e,e[4],grid81[int(e[6])],256,'record_param_comms',role)
        bind(flip,'_flip107.kd',163840,256,op,'flip')
        actual=selected_home[i]
        bind(hm,'_map49.kd' if actual else '_tier107_map.kd',50,64,op)
        bind(home,'_home192_nt.kd' if actual else '_home107_mm.kd',192,512 if actual else 256,op)
        bind(own,'_aggregate_rows.kd',327680,256,'CombineFP32Local')
        if direct:
            _ok(add[5].endswith('/mv.forward/_TokenReturn/mv.tier107.add'),'join owner')
            bind(add,'_join54.kd',81920,256,'_TokenReturn')
        else:
            _ok(add[4].startswith('void at::native::vectorized_elementwise_kernel') and
                'CUDAFunctor_add<float>' in add[4],'FP32 add')
            bind(add,add[4],163840,256,'aten::add')
        replay=rep[nr*(44-i):nr*(45-i)]
        _ok(len({e[7] for e in replay})==1 and
            all('/_TokenReturnBackward/' in e[5] for e in replay),'replay owner')
        rmm,tail=replay[-2:]
        if candidate:
            parent='DownDerivative'
            bind(replay[0],'_map49.kd',50,64,parent)
            bind(rmm,down_mm,10*_tiles(sum(pair),256),512,parent)
        else:
            parent='primus_turbo::grouped_gemm_impl'
            bind(rmm,'_grouped_bf16_persistent_gemm_kernel.kd',256,512,parent)
        bind(tail,'_grouped_gemm_output_tail_kernel.kd',256,256,parent)
        _ok(int(tail[6])<int(back['corr']['index']) and
            (i==44 or int(wire['rows'][43-i]['corr']['index'])<int(replay[0][6])),'replay layer')
        keys=['map','mm','remote','first','flip','second','home_map','home','own','add']
        keys+=(['replay_map'] if candidate else [])+['replay','tail']
        corr={key:e[6] for key,e in zip(keys,chunk+replay,strict=True)}
        links=[('map','mm'),('mm','remote'),('remote','first'),('first','flip'),
               ('flip','second'),('second','add'),('home_map','home'),('home','own'),
               ('own','add'),('replay','tail')]
        if candidate:
            links.append(('replay_map','replay'))
        signed={a+'_'+b:times[corr[b]][0]-times[corr[a]][1] for a,b in links}
        gaps.extend(signed.values())
        rows.append(dict(layer=layer,recv=pair,corr=corr,gaps_ns=signed,home192_nt=actual))
    _ok(len(gaps)==(495 if candidate else 450),'signed coverage')
    return dict(negative=sum(gap<0 for gap in gaps),added=len(gaps),min_ns=min(gaps),rows=rows)


# Rebuild the frozen plan from the two original i1 receive sequences.
# The runtime selector never reads its mate. Both original sides must agree here.
_DESC107={4103:('_dkv_wavelateqp',64,256,256,81920),10301:('_dkv_pathd2bpx1',64,256,128,43008),10601:('_dkv_pathp106a',64,128,256,86016)}
def _table107(rows):
    _ok(type(rows)is list and len(rows)==45,'107 full prefix')
    U=524288
    shadow=held=denied=0
    out=[]
    for l,row in enumerate(rows,3):
        _ok(type(row)is list and len(row)==2 and all(type(t)is int and 0<=t<=U for t in row),'107 count')
        m=sum(row)
        n=m*3072
        pay=m>=U and shadow+n<=28<<30
        hit=pay and held+n<=27136<<20
        if pay and not hit:
            _ok(not denied,'107 repeat veto')
            denied=l
        out.append((m,shadow,held,shadow+pay*n,held+hit*n,int(hit)))
        shadow+=pay*n
        held+=hit*n
    return out,[denied,shadow,held]

def _pair107(left,right):
    answer=[]
    for w,(a,b)in enumerate(zip(left,right,strict=True)):
        ra=a['tier107']['recv'];rb=b['tier107']['recv']
        own,signed=_table107(ra)
        mate,_=_table107(rb)
        _ok(all(x+y==524288 for z,q in zip(ra,rb,strict=True)for x,y in zip(z,q,strict=True)),'107 mate columns')
        expected=[]
        prev=None
        for l,(x,y)in enumerate(zip(own,mate,strict=True),3):
            h,u=sorted((x,y),reverse=True)
            room=min(h[4],u[4])>(27136<<20)-(1536<<20)
            full=max(0,(28<<30)-min(h[3],u[3]))<1536<<20
            original=3072*h[0]>=5120*u[0] and ((h[5] and room) or full)
            # Only a current pair of actual paid P increments can cross. Charge L3 as the prefix seed.
            side=0 if x[4]-x[2]>=1<<31 else 1 if y[4]-y[2]>=1<<31 else None
            flip=prev is not None and side is not None and side!=prev
            live=4103 if l==3 else (10601 if original or flip else 10301)
            prev=side
            expected.append([l,x[0],y[0],*x[1:5],*y[1:5],live])
        if w==0:
            frozen=[s[-1]for s in expected]
        for row,k in zip(expected,frozen,strict=True):
            row.append(k)
        heavy=a['heavy']
        _ok(heavy['shadow97']==signed and all(type(i)is int for i in signed+heavy['shadow97']) and
            type(heavy['peak'])is int and heavy['peak']==signed[2] and
            heavy['layers']==[[l,t[0],3072*t[0],t[5]]for l,t in enumerate(own,3)] and
            all(type(i)is int for z in heavy['layers']for i in z),'107 true allocation')
        _ok(a['s107']==expected and all(type(n)is int for z in a['s107']for n in z),'107 current and i1 proof')
        k=a['k89']
        _ok(len(k)==44 and all(type(n)is int for z in k for n in z) and
            k==[[l,frozen[l-3],k[0][2]]for l in range(47,3,-1)],'107 per-window launches')
        answer.append(tuple(frozen[1:][::-1]+[4103]*4))
    _ok(len(answer) in (42,44) and len(set(answer))==1,'107 frozen')
    return answer[0]

def _rank107(folder,r):
    slots=('Cfirst','Crepeat')
    windows={s:[] for s in slots}
    actions={s:[] for s in slots}
    with (Path(folder)/f'rank-{r}.jsonl').open('rb')as f:
        for line in f:
            if b'"peer_hits"'not in line and b'"tile_hits"'not in line:continue
            a=json.loads(line)
            if a['event']not in ('peer_hits','tile_hits'):continue
            _ok(type(a['rank'])is int and a['rank']==r,'107 rank')
            sl=a['slot']
            live=sl in slots and a['case']=='confirm' and a['name']in ('confirm_s8192m8','plain_probe','capture')
            if live:_ok(a['dispatch117']=='C2','107 dispatch role')
            if a['event']=='peer_hits':
                if live:windows[sl].append(a)
                else:_ok(a['s107']==[],'107 inactive')
            elif live:
                _ok(a['name']=='confirm_s8192m8','107 tile event')
                actions[sl].append(a['actions']['kv'])
            else:
                kv=a['actions'].get('kv',{})
                _ok('actual106'not in kv and 'base_only'not in kv,'107 extra roster')
    for sl in slots:
        _ok([a['name']for a in windows[sl]]==['confirm_s8192m8']*42+(['plain_probe','capture']if sl=='Cfirst'else[]) and
            all(a['validate']is(i==0)for i,a in enumerate(windows[sl]))and len(actions[sl])==1,'107 windows')
    return {s:(windows[s],actions[s][0])for s in slots}

def plan107(folder,rank,slot):
    if slot=='B1':return (4103,)*48
    _ok(slot=='Cfirst','107 role')
    lhs=_rank107(folder,rank)
    rhs=_rank107(folder,rank^1)
    plans=[]
    for sl in ('Cfirst','Crepeat'):
        left,a=lhs[sl]
        right,b=rhs[sl]
        ids=_pair107(left,right)
        _ok(_pair107(right,left)==ids,'107 pair')
        roster=[[47-i,k,*_DESC107[k][:4]]for i,k in enumerate(ids)]*42
        for q in (a,b):
            _ok(q['idx']==4103 and q['base_only']is True and q['steps']==2016 and q['actual106']==roster and
                all(type(j)is int for row in q['actual106']for j in row[:2]+row[3:]),'107 action roster')
        plans.append(ids)
    _ok(plans[0]==plans[1],'107 repeated dispatch')
    return plans[0]

def _attention52(timeline,rank,slot,row,raw,ids107):
    # Preserve the signed windows in the original audit. This independent route
    # joins them to the exact GPU/host launches, not another signed gate.
    events=timeline['events']
    kernels=sorted((e for e in events if e[3]=='kernel'),key=lambda e:int(e[6] or -1))
    sections=row['phases']
    _ok(slot in ('B1','Cfirst') and rank==timeline['rank'] and len(sections)==44,'attention arm')
    _ok([s['layer']for s in sections]==list(range(47,3,-1)),'wire layers')
    selected_k='_dkv_wavelateqp.kd'
    delta='_delta128.kd'
    deltas=(delta,'_delta82.kd')
    kvs=(selected_k,'_dkv_pathp106a.kd','_dkv_pathd2bpx1.kd')
    _ok(type(ids107)is tuple and len(ids107)==48 and ids107[44:]==(4103,)*4 and all(
        type(k)is int and (k in (10301,10601) if slot=='Cfirst' else k==4103) for k in ids107[:44]),'107 dKV plan')
    dq='_dq77.kd' if slot in ('Cfirst',) else '_dq146_quad.kd'
    seq=[e for e in kernels if e[4].startswith(('_dkv_','_kf_kv_','_dq','_arbor_q','_q_bwd')) or e[4] in deltas]
    _ok(len(seq)==144 and all(e[5].endswith('/mv.flash.bwd/FlashAttnSplitBackward') for e in seq),'attention scope')
    def grids(name,symbols,g,b):
        observed=timeline[name]
        _ok(len(observed)==48 and len({x[0] for x in observed})==48,'grid census')
        _ok(all(type(i)is int and 0<=i<len(events) and events[i][4] in symbols and a==([64,128,1] if events[i][4]==kvs[1] else g) and t==([128,1,1] if events[i][4]==kvs[2] else b) and all(type(v)is int for v in a+t) for i,a,t in observed),'grid records')
        _ok({id(events[i]) for i,a,t in observed}=={id(e)for e in seq if e[4] in symbols},'grid match')
    grids('kfkv_grids',kvs,[64,256,1],[256,1,1])
    grids('delta_grids',deltas,[131072,1,1],[256,1,1])
    owners={}
    for e in kernels:
        for scope in e[5].split('/'):
            for role,tag in (('x','mv.comm.epcomm.source_x.'),('y','mv.comm.epcomm.source_dy.'),('pack','mv.source.pack_X.'),('sum','mv.source.owner.')):
                if not scope.startswith(tag) or (role=='sum' and e[4]!='_v90_sum.kd'):
                    continue
                layer=int(scope[len(tag):])
                _ok(4<=layer<=47 and (role,layer)not in owners,'duplicate wire owner')
                owners[role,layer]=e
    _ok(len(owners)==176,'wire census')
    selected=seq+list(owners.values())
    _ok(all(not e[8] and int(e[6]or 0)>0 and int(e[7]or 0)>0 for e in selected),'missing IDs')
    ids={e[6]:e for e in selected}
    exts={e[7]for e in selected}
    _ok(len(ids)==len(selected),'repeated IDs')
    h,g,p,flows={},{},{},{}
    for v in raw:
        a=v.get('args',{})
        cat=v.get('cat','')
        cid=str(a.get('correlation',''))
        ext=str(a.get('External id',''))
        if cat=='cpu_op' and ext in exts:
            _ok(ext not in p and v['ph']=='X' and v['dur']>0,'CPU owner')
            p[ext]=v
        if cat=='kernel' and (v['name'].startswith(('_dkv_','_kf_kv_','_dq','_arbor_q','_q_bwd')) or v['name'] in deltas):
            _ok(cid in ids and v['name']==ids[cid][4],'unexpected raw attention')
        if cat=='ac2g' and str(v.get('id','')) in ids:
            k=str(v['id']),v['ph']
            _ok(k not in flows,'ambiguous flow')
            flows[k]=v
        if cid not in ids:
            continue
        if cat=='kernel':
            dst=g
        elif ('runtime' in cat or 'driver' in cat) and 'LaunchKernel' in v.get('name',''):
            dst=h
        else:
            continue
        _ok(v['ph']=='X' and v['dur']>0 and cid not in dst,'duplicate launch')
        dst[cid]=v
    _ok(ids.keys()==g.keys()==h.keys() and p.keys()==exts,'launch census')
    compute=list(row['wire43']['roles']['index'])
    network=row['wire43']['roles']['first'][1]
    _ok(compute[1]!=network,'shared queue')
    def bind(e,parent,grid=None,block=None,comm=False):
        c=e[6]
        k=g[c]
        api=h[c]
        a,b=k['args'],api['args']
        op=p[e[7]]
        _ok(e[4]==k['name'] and e[0]==k['ts'] and e[1]==k['dur'] and
            e[2]==a['stream'] and rank==a['device'] and e[7]==str(a['External id'])==str(b['External id']),'GPU record '+c)
        if comm:
            _ok(e[4].startswith('ncclDevKernel') and a['hsa_queue']==network and e[2]!=compute[0],'wire '+c)
        else:
            _ok([e[2],a['hsa_queue']]==compute,'compute '+c)
        _ok(a['grid']==b['grid'] and a['block']==b['block'] and
            (grid is None or a['grid']==grid) and (block is None or a['block']==block),'dims '+c)
        _ok(op['name']==parent and op['tid']==api['tid'] and op['pid']==api['pid'] and
            op['ts']<=api['ts'] and api['ts']+api['dur']<=op['ts']+op['dur'],'CPU scope '+c)
        for event,phase in ((api,'s'),(k,'f')):
            link=flows[c,phase]
            _ok(all(event[v]==link[v]for v in ('ts','tid','pid')),'ac2g '+c)
    def start(e):return _ns(e[0])
    def end(e):return start(e)+_ns(e[1])
    def span(a,b):return min(end(a),end(b))-max(start(a),start(b))
    result=[]
    chain=[]
    for i in range(48):
        l=47-i
        d,u,v=seq[i*3:i*3+3]
        k,q=(u,v) if l>=3 else (v,u)
        pick=0
        _ok(d[4]==deltas[pick] and k[4]==_DESC107[ids107[i]][0]+'.kd'
            and q[4]==('_dq105w4d0.kd' if slot=='Cfirst' and l>=4 else dq) and d[7]==k[7]==q[7],'layer mapping '+str(l))
        for e,grid,block in ((d,[131072,1,1],256),(k,[*_DESC107[ids107[i]][1:3],1],_DESC107[ids107[i]][3]),(q,[128,64,1],256 if slot=='Cfirst' and l>=4 else 512)):
            bind(e,'FlashAttnSplitBackward',grid,[block,1,1])
        if slot=='Cfirst' and l>=4:
            smq=h[q[6]]['args'].get('shared memory')
            _ok(type(smq)is int and smq==65536,'W4D0 shared memory')
        shared=h[k[6]]['args'].get('shared memory')
        _ok(type(shared)is int and shared==_DESC107[ids107[i]][4] and h[k[6]]['name']=='hipModuleLaunchKernel','K shared memory and API')
        _ok(all(type(z)is int for e in [h[k[6]],g[k[6]]]for key in ('grid','block') for z in e['args'][key]),'107 K integer geometry')
        items={'delta':d,'k':k,'q':q}
        order=[d,u,v]
        record=dict(layer=l,symbol=k[4],k_ns=_ns(k[1]),q_ns=_ns(q[1]))
        if l>=4:
            x,y,pack,total=[owners[role,l]for role in ('x','y','pack','sum')]
            for e in (x,y):bind(e,'record_param_comms',comm=True)
            _ok(x[2]==y[2] and pack[7]==total[7] and pack[4]=='_peer_rows_copy.kd','consumer')
            bind(pack,'ProjectionBackward',block=[256,1,1])
            bind(total,'ProjectionBackward',[327680,1,1],[256,1,1])
            order=[x,d,k,y,q,pack,total]
            _ok([int(e[6])for e in order[:-1]]==sections[i]['ids'][1:],'phase IDs')
            join=max(end(y),end(q))
            cross=span(x,k)
            obs=dict(x=_ns(x[1]),k=_ns(k[1]),y=_ns(y[1]),q=_ns(q[1]),
                     raw_overlap=cross,overlap=max(0,cross),delta_join=join-start(d),
                     delta_pack=start(pack)-start(d),both_join=join-min(start(x),start(d)),
                     delta_sum=end(total)-start(d))
            _ok(sections[i]['window_ns']==obs,'changed endpoint')
            items.update(x=x,y=y,pack=pack,total=total)
            record.update(window_ns=obs,queue=[x[2],network],yq_raw_ns=span(y,q),
                          join_to_pack_ns=start(pack)-join,pack_to_sum_ns=end(total)-start(pack),
                          y_minus_q_ns=end(y)-end(q),x_to_y_ns=start(y)-end(x))
        chain.extend(order)
        record.update(corr={a:e[6]for a,e in items.items()},ext={a:e[7]for a,e in items.items()},
                      device_ns={a:[start(e),end(e)]for a,e in items.items()},
                      lead_ns={a:start(e)-_ns(h[e[6]]['ts'])-_ns(h[e[6]]['dur'])for a,e in items.items()})
        result.append(record)
    hosts=[h[e[6]]for e in chain]
    _ok(len({x['tid']for x in hosts})==1 and
        all(a['ts']+a['dur']<=b['ts'] for a,b in zip(hosts,hosts[1:])),'attention issue order')
    _ok(len({d['ext']['delta'] for d in result})==48,'repeated layer owner')
    return result


def pages82(slot,peer,stream,records):
    """Two directed intervals per layer on the original compute lane.
    The 44th outgoing edge reaches the next native delta, not a fictional free event.
    """
    _ok(peer['slot']==slot and peer['name']=='capture' and type(stream)is int,'page owner')
    active=False
    _ok('page82' not in peer and 'route83' not in peer,'no pages or asynchronous sorting')
    edges=[]
    def signed(l,role,src,k,dst,j):
        a,b=src['corr'][k],dst['corr'][j]
        _ok(int(a)<int(b),'page issuance')
        gap=dst['device_ns'][j][0]-src['device_ns'][k][1]
        edges.append([l,role,a,b,gap])
    for i in range(44):
        now,nxt=records[i:i+2]
        _ok(now['layer']==47-i==nxt['layer']+1,'page layers')
        signed(47-i,'produce_read',now,'delta',now,'k')
        signed(47-i,'read_next' if i<43 else 'read_tail',now,'k',nxt,'delta')
    _ok(len(edges)==len({(n[2],n[3])for n in edges})==88,'page edge census')
    return dict(active=active,added=len(edges),negative=sum(q[-1]<0 for q in edges),rows=edges)

# FFN enumeration uses actual launch order, never fitted device times.
_STEPS59=('_segment_map.kd','_gate_dx.kd','_aggregate_rows.kd','_dw16_plan.kd','_joint192.kd')

"""Executed unchanged as part of both numerical and physical readers."""

def route77p(case,slot,name):
    return case=='confirm' and slot in ('Cfirst',) and name in ('confirm_s8192m8','plain_probe','capture')

def gates77p(peer):
    """Return the exact ordered gate names. No selection from a GPU symbol or grid."""
    live=route77p(peer['case'],peer['slot'],peer['name'])
    rows=peer['dense77p']
    width=1
    assert type(rows)is list and len(rows)==(45*width if live else 0)
    if not live:return None
    recv=peer['tier107']['recv']
    assert len(recv)==45 and peer['provider49']['rows']==65536 and peer['provider49']['case']=='confirm'
    assert peer['attn77']==dict(Q=48)
    stream=rows[0][5]
    names=[]
    for i,row in enumerate(rows):
        assert type(row)is list and len(row)==8
        l,role,m,mask,tiles,lane,xb,wb=row
        assert all(type(x)is int for x in (l,m,mask,tiles,lane,xb,wb))
        gate=i%width
        assert l==47-i//width and role==('D','G')[gate]
        k,n=((2560,768),(1536,2560))[gate]
        assert len(recv[l-3])==2 and all(type(z)is int and 0<z<=524288 for z in recv[l-3])
        assert m==sum(recv[l-3]) and tiles==(((m+255)//256+56)//8*8 if gate else ((m+127)//128+56)//8*8)
        assert lane==stream>=0 and xb>=m*k*2 and wb>=100*k*n
        wide=m*n*2>=1<<31
        assert mask==4+int(xb<1<<31)+2*int(wb<1<<31)+8*int(not wide)
        if gate:names.append('_gategrad79.kd')
        else:
            assert not wide
            if width==1:names.append('_gate_dx.kd')
    return tuple(names)

def agree77p(peer,tickets,stream):
    assert len(tickets)==len(peer['dense77p'])
    for row,t in zip(peer['dense77p'],tickets,strict=True):
        assert row==[t['layer'],t['role'],t['m'],t['mask'],(t['grids'][1]//8 if t['role']=='G' else t['dims']['tiles']),stream,t['ranges'][0][2],t['ranges'][1][2]]
        assert t['stream']==stream

def capture_plan77p(folder,rank,slot):
    case,_=identity76(slot)
    rx,=[row for row in map(json.loads,(folder/f'rank-{rank}.jsonl').read_bytes().splitlines())
         if row['event']=='peer_hits' and row['slot']==slot and row['name']=='capture' and row['case']==case]
    _ok(rx['rank']==rank and rx['validate'] is False,'dX slot')
    return gates77p(rx)

def _ffn59(timeline,gate_plan=None,j62=False):
    steps=(_STEPS59[:-1]+('_j62.kd',)) if j62 else _STEPS59
    allowed=steps if gate_plan is None else (steps[0],*gate_plan,*steps[2:])
    return [e for e in timeline['events'] if e[3]=='kernel' and e[4] in allowed and
            'mv.expert.gate_up.bwd/' in e[5]]

def launch59(timeline,items,gate_plan=None,j62=False):
    steps=(_STEPS59[:-1]+('_j62.kd',)) if j62 else _STEPS59
    """Host ordering only. Existing guard counts every original signed gap."""
    _ok(len(items)==225 and list(items)==_ffn59(timeline,gate_plan,j62),'FFN body census')
    selected={e[6]:e for e in items}
    _ok(len(selected)==225 and all(e[6] and e[7] and not e[8] and e[1]>0 for e in items),'FFN identity')
    submission=[h for h in timeline['host_calls'] if h[3] in selected and 'LaunchKernel' in h[2]]
    _ok(len(submission)==len({h[3]for h in submission})==225,'FFN host census')
    _ok(len({h[6]for h in submission})==len({e[2]for e in items})==1,'FFN thread and stream')
    submission.sort(key=lambda h:h[0])
    ordered=[selected[h[3]]for h in submission]
    parents=set()
    for i,(e,h) in enumerate(zip(ordered,submission,strict=True)):
        _ok(e[4]==(gate_plan[i//5] if gate_plan is not None and i%5==1 else steps[i%5]) and h[4]==e[7] and h[1]>0 and
            '/mv.expert.gate_up.bwd/OverlapGroupedGemmBackward' in e[5],'FFN dispatch')
        if i%5==0:
            _ok(e[7] not in parents,'FFN repeated owner')
            parents.add(e[7])
        _ok(e[7]==ordered[i-i%5][7],'FFN parent')
        if i:
            p=submission[i-1]
            _ok(int(p[3])<int(h[3]) and p[0]+p[1]<=h[0],'FFN host order')
    return ordered

def _trace59(t,rank,raw,row,gate_plan,j62=False):
    items=_ffn59(t,gate_plan,j62)
    ordered=launch59(t,items,gate_plan,j62)
    ids={int(e[6])for e in ordered}
    ext={int(e[7])for e in ordered}
    device,host,ops,flow={},{},{},{}
    def put(dst,key,value):
        _ok(key not in dst,'FFN duplicate raw event')
        dst[key]=value
    for rec in raw:
        cat=rec.get('cat')
        if cat=='ac2g' and rec['id']in ids:
            put(flow,(rec['id'],rec['ph']),rec)
        args=rec.get('args',{})
        c=args.get('correlation')
        if c in ids and cat in ('cuda_runtime','kernel'):
            put(host if cat=='cuda_runtime' else device,c,rec)
        if cat in ('cpu_op','user_annotation') and args.get('External id') in ext:
            put(ops,args['External id'],rec)
    _ok(set(host)==set(device)==ids and set(ops)==ext and len(flow)==2*len(ids),'FFN raw census')
    calls={a[3]:a for a in t['host_calls']if 'LaunchKernel' in a[2] and a[3]and int(a[3])in ids}
    lanes=set()
    signed=[];reversals=[]
    for j,e in enumerate(ordered):
        c=int(e[6]);u=host[c];v=device[c];p=ops[int(e[7])]
        a=v['args'];h=calls[e[6]]
        if j%5==4:
            sm=u['args']['shared memory']
            _ok(type(sm)is int and sm==(90112 if j62 else 114688) and
                a['block']==u['args']['block']==[512,1,1] and a['grid']==u['args']['grid']==[6000,1,1],
                'J99 raw launch layout')
        _ok(p['cat']=='cpu_op' and p['name']=='OverlapGroupedGemmBackward' and
            (u['pid'],u['tid'])==(p['pid'],p['tid']) and
            p['ts']<=u['ts'] and u['ts']+u['dur']<=p['ts']+p['dur'],'FFN actual parent')
        _ok(h[:5]==[u['ts'],u['dur'],u['name'],str(c),str(u['args']['External id'])] and
            h[6]==u['tid'] and a['External id']==int(e[7]) and a['device']==rank and
            e[:5]==[v['ts'],v['dur'],a['stream'],v['cat'],v['name']],'FFN actual binding')
        for k,q in [('s',u),('f',v)]:
            _ok((c,k)in flow and all(flow[c,k][f]==q[f] for f in ('pid','tid','ts')),'FFN ac2g')
        lanes.add((u['pid'],u['tid'],a['hsa_queue'],a['stream']))
        if j:
            prev=ordered[j-1]
            delta=_ns(e[0])-_ns(prev[0])
            gap=delta-_ns(prev[1])
            signed.append(gap)
            if delta<0:
                _ok(gap<0,'FFN inverted device interval')
                reversals.append([47-(j-1)//5,int(prev[6]),c,delta,gap])
    _ok(len(lanes)==1 and len(signed)==224 and signed==row['ffn_signed_ns'],'FFN signed ledger')
    _ok(items==ordered or min(signed)<0,'FFN device order')
    return dict(calls=len(ids),parents=len(ext),reversed_start=reversals,
                negative=sum(v<0 for v in signed),min_ns=min(signed))


def identity76(slot):
    return {'B1':('winner','winner'),'Cfirst':('confirm','confirm')}[slot]

def check66(timeline,rank,slot,folder,row,verified=None,ids107=None):
    arm,dirname=identity76(slot)
    _ok(arm in ('base','winner','confirm'),'arm')
    root=Path(folder)
    peer,=[a for a in map(json.loads,(root/f'rank-{rank}.jsonl').read_bytes().splitlines())
            if a['event']=='peer_hits' and a['case']==arm and a['slot']==slot and a['name']=='capture']
    _ok(peer['rank']==rank and peer['dispatch117']==('B1' if slot=='B1' else 'C2'),'peer capture')
    with gzip.open(root/(dirname+'-trace')/f'kineto-{rank}.json.gz','rb') as f:
        document=json.load(f,parse_float=Decimal)
        raw=document['traceEvents']
    verified_raw=_incoming(timeline,rank,arm,raw)
    _ok(verified is None or verified==verified_raw,'incoming bindings')
    pg81=_pg81(timeline,rank,slot,raw,row)
    grid81={v[0]:v[3] for v in pg81['rows']}
    data=_audit(timeline,rank,True,peer['tier107']['recv'],raw,row['wire43'],arm!='base',arm!='base',grid81,slot)
    data['pg81']=pg81
    data["ffn59"]=_trace59(timeline,rank,raw,row,gates77p(peer),slot=='Cfirst')
    data['incoming55']=[[l,*verified_raw[l]] for l in range(47,2,-1)]
    data['binding68']=_proof68(timeline,rank,raw,verified_raw,row['owners68'])
    if ids107 is None:ids107=plan107(folder,rank,slot)
    data['dkv53']=_attention52(timeline,rank,slot,row,raw,ids107)
    records=[r for r in map(json.loads,(root/f'rank-{rank}.jsonl').read_bytes().splitlines())
             if r.get('case')==arm and r.get('name')=='capture' and r['slot']==slot and r['event'] in ('source_train','replay39')]
    trained,=[r['cache'] for r in records if r['event']=='source_train']
    replay,=[r for r in records if r['event']=='replay39']
    _ok(len(trained)==44 and len({s['streams'][0] for s in trained})==1 and replay['n']==65536 and
        replay['validate'] is False and replay['released'] is True,'captured normalization')
    fused=arm=='confirm'
    _check_pair66(peer,trained[0]['streams'][0],fused)
    signature86(peer,trained[0]['streams'][0],slot,rank)
    signature89(peer,trained[0]['streams'][0],slot,rank,trained,ids107)
    data['extra53']=_new53(timeline,rank,arm!='base',raw,peer,row['wire43'],data,arm!='base',fused,grid81)
    data['dx72']=_dx72(timeline,rank,arm,row,raw,peer,trained[0]['streams'][0],data['extra53']['rows'])
    data['page82']=pages82(slot,peer,trained[0]['streams'][0],data['dkv53'])
    data['storage73']=_storage73(timeline,rank,slot,raw,trained,data,row)
    data['ow79']=physicalow79(timeline,rank,slot,raw)
    data['q79']=q79hot(timeline,rank,slot,raw,'w')
    data['mat80']=matrix80(timeline,rank,slot,raw,data)
    data['act84']=activation84(timeline,rank,slot,raw,peer,trained[0]['streams'][0],data)
    data['rms66']=_rms66(timeline,rank,arm,raw,row['wire43'],replay['sites'])
    anchors={v['layer']:v['corr'] for v in data['rms66']['rows'] if v['site']=='post'}
    for g in data['extra53']['rows']:
        if g['scope']=='FFN':
            l=g['layer'];a=g['corr']
            _ok(a['r_post']==anchors[l]['replay'] and a.get('post',anchors[l]['scale'])==anchors[l]['scale'],'post RMS identity')
    data['joint87']=joint87(timeline,peer,trained[0]['streams'][0],slot,row)
    data['index86']=index86(timeline,rank,slot,raw,peer,trained,data)
    data['direct88']=direct88(timeline,raw,row,peer,trained,data)
    data['early112']=expert112(timeline,rank,slot,raw)
    mark=document.get('unit_fixture112')
    _ok(mark is None or (slot=='Cfirst' and mark=='synthetic-e112-v1'),'invalid test tag')
    meta=json.loads((root/(dirname+'-trace')/f'report-{rank}.json').read_bytes())
    _ok(meta.get('unit_fixture112')==mark,'inconsistent test tag')
    data['early112']['unit_fixture112']=mark
    assert mark is None and 'unit_fixture112' not in document and 'unit_fixture112' not in meta
    roster=peer.get('r113',[])
    assert ('r113'in peer)==(slot=='Cfirst') and type(roster)is list and len(roster)==96*int(slot=='Cfirst')
    for i,z in enumerate(roster):
        assert type(z)is list and len(z)==8 and all(type(v)is int for v in z[:2]+z[3:])
        assert z[:7]==[i,i if i<48 else 95-i,'_rope113',65536,5,64,0] and 0<=z[7]<=31
    data['rotary113']=rotary113(timeline,rank,slot,raw,data['storage73'])
    mark=document.get('unit_fixture113')
    assert mark is None or (slot=='Cfirst' and mark=='synthetic-rope113-v1')
    assert meta.get('unit_fixture113')==mark
    assert ('unit_fixture113'in document)==('unit_fixture113'in meta)==bool(mark)
    data['rotary113']['unit_fixture113']=mark
    assert mark is None and 'unit_fixture113' not in document and 'unit_fixture113' not in meta
    data['route116']=route116(timeline,rank,slot,raw,peer,trained,row['wire43'],data['storage73'])
    mark=document.get('unit_fixture116')
    assert mark is None or (slot=='Cfirst' and mark=='synthetic-v116-v1')
    assert meta.get('unit_fixture116')==mark
    assert ('unit_fixture116'in document)==('unit_fixture116'in meta)==bool(mark)
    data['route116']['unit_fixture116']=mark
    assert mark is None and 'unit_fixture116' not in document and 'unit_fixture116' not in meta
    for obj in (document,meta):
        assert all(k=='unit_fixture118' or not k.startswith('unit_fixture') for k in obj)
    marker=document.get('unit_fixture118')
    assert marker in (None,'synthetic-bccb118-v1') and meta.get('unit_fixture118')==marker
    assert ('unit_fixture118'in document)==('unit_fixture118'in meta)==bool(marker)
    data['unit_fixture118']=marker
    return data

def _check_pair66(peer,stream,fused):
    rows=peer['pair66']
    _ok(type(rows)is list and len(rows)==(45 if fused else 0),'paired forward census')
    for i,z in enumerate(rows):
        l,m,space,keep=peer['heavy']['layers'][i]
        mask=54+int(5120*m<2**31)+8*int(3072*m<2**31)
        _ok(type(z)is list and all(type(x)is int for x in z) and
            z==[3+i,m,keep,mask,stream] and l==3+i and m*3072==space,'pair forward receipt')
    _ok(peer['used66']==[z[:3]for z in reversed(rows)],'pair replay receipt')

def signature86(peer,stream,slot,rank):
    assert (slot,rank)==(peer['slot'],peer['rank']) and type(stream)is int
    assert peer['name']=='capture' and peer['validate'] is False
    assert len(peer['heavy']['layers'])==45 and len(peer['tier107']['recv'])==45
    picks=[]
    for i,(l,m,sz,hit) in enumerate(peer['heavy']['layers']):
        assert all(type(x)is int for x in (l,m,sz,hit)) and hit in (0,1)
        assert i+3==l and 0<m<=1048576 and sz==m*3072
        recv=peer['tier107']['recv'][i]
        assert len(recv)==2 and sum(recv)==m
        picks.append([l,65536,m,(1048576-m)*(rank%2),3+4*int(m*5120<2**31)])
    got=peer['pick55']
    assert got==picks and all(type(v)is int for z in got for v in z)
    assert 'fast85' not in peer and 'lease85' not in peer

# Existing second->clone, second->pick, order->pick remain exclusively in extra53.
_LINK86=(('norm','router'),('norm','first'),('norm','own_copy'),('norm','linear'),
         ('topk','ids_cast'),('router','score_cast'),('ids_cast','ids'),('score_cast','score'),
         ('ids','score'),('ids','sort_copy'),('score','remote'),('score','own'),
         ('first','flip'),('own_copy','flip'),('flip','second'),
         ('linear','sort_copy'),('sort_copy','sort_begin'),('order','endmap'),('endmap','clone'),
         ('clone','pick'))
_FLIP86=tuple('flip'+(str(j) if j else '') for j in range(8))
_ALIAS86=(tuple(x for x in _LINK86 if 'flip' not in x)
          +tuple(('first',n)for n in _FLIP86)+tuple(zip(_FLIP86,_FLIP86[1:]))
          +tuple((n,'second')for n in _FLIP86)+(('second','own_copy'),('own_copy','clone')))
assert len(_ALIAS86)==len(set(_ALIAS86))==42
def index86(t,rank,slot,raw,peer,trained,data):
    """Order by host issue. Keep measured signed device gaps and overlap distinct."""
    import hashlib,bisect
    assert t['rank']==rank and peer['rank']==rank and peer['slot']==slot
    streams,={tuple(r['streams'])for r in trained}
    assert len(streams)==2 and all(type(q)is int for q in streams) and streams[0]!=streams[1]
    treatment=slot in ('Cfirst',)
    receipt=peer['inter86']
    assert type(receipt)is list and len(receipt)==45*int(treatment)
    # All 952 launch IDs are retained. Derive the FFN endpoints from existing V53 and RMS joins.
    ev={int(e[6]):e for e in t['events'] if e[6] and e[3]in ('kernel','gpu_memcpy','gpu_memset')}
    keys=sorted(ev)
    comm=[c for c in keys if ev[c][4].startswith('ncclDevKernel')]
    assert len(comm)==952
    ix={c:i for i,c in enumerate(comm)}
    norm={v['layer']:int(v['corr']['scale']) for v in data['rms66']['rows'] if v['site']=='post'}
    layers=[z for z in data['extra53']['rows'] if z['scope']=='FFN']
    assert len(layers)==len(data['rows'])==45
    need={};rows=[];back=comm.copy()
    for off,(z,y)in enumerate(zip(layers,data['rows'])):
        l=off+3
        assert l==z['layer']==y['layer']
        p=z['corr'];normid=norm[l];second=int(p['agx']);copy=int(p['clone'])
        region=keys[bisect.bisect_right(keys,normid):bisect.bisect_left(keys,copy)]
        def has(sub,suffix=False):
            return [c for c in region if (ev[c][5].endswith(sub) if suffix else sub in ev[c][5])]
        def suffix(s):
            c,=has(s,True)
            return c
        first,=[c for c in has('/mv.comm.epcomm.ag_x/mv.relay.first.%d.2560.8/'%(l-1)) if c in ix]
        local_old=has('/mv.relay.first.%d.2560.8/aten::copy_'%(l-1))
        if treatment:
            assert not local_old and not has('/mv.forward/aten::flip',True)
            pieces=has('/mv.forward/aten::copy_',True)
            assert len(pieces)==9
            own_copy=pieces.pop()
            flip=pieces[0]
        else:
            own_copy,=local_old
            flip=suffix('/mv.forward/aten::flip')
        assert '/mv.comm.epcomm.ag_x/mv.relay.second.%d.2560.8/'%(l-1) in ev[second][5]
        ids,=has('/mv.comm.epcomm.ag_ids/')
        score,=has('/mv.comm.epcomm.ag_score/')
        cast=[c for c in has('/mv.route.score/') if ev[c][5].endswith('/aten::copy_')][-1]
        router=suffix('/mv.route.score/aten::mm')
        topk=has('/mv.route.score/aten::topk',True)[-1]
        idcast,=[c for c in has('/mv.forward/aten::to/aten::_to_copy/aten::copy_',True)if cast<c<ids]
        linear=suffix('/mv.forward/aten::linear/aten::matmul/aten::mm')
        sort_copy=suffix('/mv.forward/aten::argsort/aten::sort/aten::copy_')
        sort=has('/mv.forward/aten::argsort/aten::sort',True)
        endmap=suffix('/mv.forward/aten::bitwise_or_')
        assert sort[-1]==int(p['order']) and ev[sort_copy][3]=='gpu_memcpy'
        block=[c for c in region if c in ix]
        assert block==([first,ids,score,second] if treatment else [ids,score,first,second]),('cross-group issue order',rank,slot,l,block)
        s=ix[second]
        assert comm[s-3:s+1]==block
        back[s-3:s+1]=[ids,score,first,second]
        route=[router,topk,cast,idcast,ids,score]
        head=([first,*pieces,*route,second,own_copy] if treatment else [*route,first,own_copy,flip,second])
        chain=[normid,*head,linear,sort_copy,sort[0],sort[-1],endmap,copy,int(p['pick']),int(y['corr']['remote']),int(y['corr']['own'])]
        assert all(a<b for a,b in zip(chain,chain[1:])),('activation submit',rank,slot,l)
        nodes=dict(norm=normid,first=first,own_copy=own_copy,flip=flip,router=router,topk=topk,
                   score_cast=cast,ids_cast=idcast,ids=ids,score=score,second=second,linear=linear,sort_copy=sort_copy,
                   sort_begin=sort[0],order=sort[-1],endmap=endmap,clone=copy,pick=int(p['pick']),
                   remote=int(y['corr']['remote']),own=int(y['corr']['own']))
        if treatment:nodes.update(zip(_FLIP86,pieces,strict=True))
        assert len(nodes)==len(set(chain))==(27 if treatment else 20) and not need.keys()&set(chain)
        need.update({c:k for k,c in nodes.items()})
        rows.append(dict(layer=l,corr=nodes,launch=chain))
    allids=set(comm)|set(need)
    ext={int(ev[c][7])for c in need}
    assert all(int(ev[r['corr']['sort_begin']][7])==int(ev[r['corr']['order']][7])for r in rows)
    assert len(ext)==len(need)-45
    gpu={};api={};cpu={};wait={};sw={};flow={}
    for v in raw:
        a=v.get('args',{});c=a.get('correlation');cat=v.get('cat');e=a.get('External id')
        if cat=='ac2g'and int(v.get('id',-1)) in need:
            k=(int(v['id']),v['ph'])
            assert k not in flow
            flow[k]=v
        if cat in ('gpu_memcpy','kernel')and c in allids:
            assert c not in gpu
            gpu[c]=v
        elif cat=='cuda_runtime':
            if c in need and ('LaunchKernel'in v['name']or v['name']=='hipMemcpyAsync'):
                assert c not in api
                api[c]=v
            if v['name']=='hipStreamWaitEvent'and e:
                sw.setdefault(e,[]).append(v)
        elif cat=='cpu_op':
            if e in ext:
                assert e not in cpu
                cpu[e]=v
            if v['name']=='record_param_comms' and a.get('Collective name')=='wait':
                wait.setdefault((a['Process Group Name'],a['Seq']),[]).append(v)
    assert gpu.keys()==allids and api.keys()==need.keys() and ext==cpu.keys() and len(flow)==2*len(need)
    def tm(c):return _ns(api[c]['ts'])
    def finish(c):return tm(c)+_ns(api[c]['dur'])
    def begin(c):return _ns(ev[c][0])
    def end(c):return begin(c)+_ns(ev[c][1])
    def args(c):return gpu[c]['args']
    team=data['pg81']['group'];lane=data['pg81']['lane']
    assert team=='7'
    roles={'first','second','ids','score'}
    small={'ids','score'}
    groups=set();negative=0
    for i,r in enumerate(rows):
        l=r['layer'];d=r['corr'];chain=r['launch']
        m=peer['heavy']['layers'][i][1]
        pg=args(d['ids'])['Process Group Name']
        groups.add(pg)
        assert type(pg)is str and pg!=team
        if treatment:
            trace=receipt[i]
            assert type(trace)is list and trace==[l,65536,*streams,pg,team]
            assert all(type(k)is int for k in trace[:4]) and all(type(k)is str for k in trace[4:])
        assert all(finish(x)<=tm(y)for x,y in zip(chain,chain[1:])),'host API issue'
        host,={(api[c]['pid'],api[c]['tid'])for c in chain}
        assert args(d['ids'])['Seq']+1==args(d['score'])['Seq']
        assert args(d['first'])['Seq']+1==args(d['second'])['Seq']
        assert ev[d['ids']][2]==ev[d['score']][2] and ev[d['flip']][2]==ev[d['own_copy']][2]
        assert len({ev[d[k]][2]for k in ('first','ids','flip','norm')})==4
        waits={}
        for c in chain:
            tag=need[c];a=args(c);e=ev[c];h=api[c];g=gpu[c];x=int(e[7]);op=cpu[x]
            assert g['name']==e[4] and g['cat']==e[3]and not e[8]and g['ts']==e[0]and g['dur']==e[1]>0
            assert a['device']==rank and a['stream']==e[2] and x==a['External id']==h['args']['External id']
            assert (op['pid'],op['tid'])==host and op['ts']<=h['ts'] and h['ts']+h['dur']<=op['ts']+op['dur']
            for ph,entity in (('s',h),('f',g)):
                assert all(flow[c,ph][k]==entity[k]for k in ('pid','tid','ts'))
            edge=tag in roles or tag=='own_copy' or tag in _FLIP86
            if tag in _FLIP86:assert e[2]==ev[d['own_copy']][2]
            assert a['hsa_queue']==(lane[1]if edge else args(d['norm'])['hsa_queue'])
            if not edge:assert e[2]==ev[d['norm']][2]
            if tag in ('sort_copy','clone','own_copy') or (treatment and tag in _FLIP86):
                assert e[3]=='gpu_memcpy' and e[4]=='Memcpy DtoD (Device -> Device)'
                size=41943040 if tag in _FLIP86 else 4194304 if tag=='sort_copy' else 335544320
                assert a['kind']=='DtoD' and str(h['args']['kind'])=='3' and a['bytes']==h['args']['bytes']==size
                assert h['name']=='hipMemcpyAsync' and op['name']=='aten::copy_'
            else:
                assert e[3]=='kernel'and 'LaunchKernel'in h['name']
                assert a['grid']==h['args']['grid'] and a['block']==h['args']['block']
                parent='record_param_comms'if tag in roles else next(k for k in reversed(e[5].split('/'))if not k.startswith('mv.'))
                assert op['name']==parent,(l,tag,op['name'],parent)
                if tag=='flip':assert a['grid']==[327680,1,1] and a['block']==[128,1,1]
                if tag=='pick':assert e[4]=='_pick55.kd' and a['grid']==[m,1,1]
            if tag not in roles:continue
            k=op['args']
            assert k['Is asynchronized op']is True
            assert all(k[field]==a[field]for field in ('Collective name','Group size','Process Group Name','Process Group Ranks','dtype','Seq','Comms Id','In msg nelems','Out msg nelems','In split size','Out split size'))
            grp=a['Process Group Name'];seq=a['Seq']
            if tag in small:
                assert grp==pg and a['Collective name']=='_allgather_base' and a['Group size']==2
                assert json.loads(a['Process Group Ranks'])==[rank&~1,rank|1]
                assert a['dtype']==('Int' if tag=='ids' else 'BFloat16')and a['In msg nelems']==524288 and a['Out msg nelems']==1048576
                assert a['In split size']==a['Out split size']=='[]'
            else:
                assert grp==team and e[2]==lane[0] and a['grid']==[64,1,1]
            wc,=wait[grp,seq]
            wu=wc['args']['External id']
            assert x!=wu and wc['args']['Is asynchronized op']is False
            before,=sw[x];after,=sw[wu]
            assert all((z['pid'],z['tid'])==host for z in (wc,before,after))
            assert op['ts']<=before['ts']and before['ts']+before['dur']<=h['ts']and op['ts']+op['dur']<=wc['ts']<=after['ts']and after['ts']+after['dur']<=wc['ts']+wc['dur']
            waits[tag]=[grp,seq,x,wu,before['args']['correlation'],after['args']['correlation'],_ns(wc['ts']),_ns(wc['ts']+wc['dur'])]
        if treatment:
            assert finish(d['first'])<=waits['first'][-2]<waits['first'][-1]<=tm(d['flip'])
            assert waits['second'][-1]<=tm(d['own_copy']) and finish(d['own_copy'])<=tm(d['linear'])
        else:
            assert finish(d['own_copy'])<=waits['first'][-2]<waits['first'][-1]<=tm(d['flip'])
        assert finish(d['second'])<=waits['second'][-2]<waits['second'][-1]<=tm(d['linear'])
        assert finish(d['linear'])<=waits['ids'][-2]<=waits['ids'][-1]<=waits['score'][-2]<=waits['score'][-1]<=tm(d['sort_copy'])
        gaps={a+'__'+b:begin(d[b])-end(d[a]) for a,b in (_ALIAS86 if treatment else _LINK86)}
        assert len(gaps)==(42 if treatment else 20)
        negative+=sum(v<0 for v in gaps.values())
        r.update(wait=waits,host=list(host),api_ns={k:[tm(c),finish(c)] for k,c in d.items()},
                 gap_ns=gaps,chronology_ns=[begin(d['ids'])-end(d['first']),begin(d['second'])-end(d['score'])],
                 overlap_ns=[max(0,min(end(d[x]),end(d[y]))-max(begin(d[x]),begin(d[y]))) for x in ('first','second')for y in ('ids','score')])
    assert len(groups)==1
    def identity(c):
        a=args(c)
        return [ev[c][4],*[a[k] for k in ('Process Group Name','Process Group Ranks','Collective name','Group size','In msg nelems','Out msg nelems','In split size','Out split size','dtype','stream','hsa_queue','grid','block')]]
    def digest(ids):return hashlib.sha256(json.dumps([identity(c)for c in ids],separators=(',',':')).encode()).hexdigest()
    return dict(rows=rows,ep=next(iter(groups)),active=treatment,added=45*(42 if treatment else 20),negative=negative,
                original=digest(back),issued=digest(comm),others=digest([c for c in comm if args(c)['Process Group Name']!=team]))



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

def _new53(timeline,rank,split,raw,peer,wire,data,direct=False,fused=False,grid81=None):
    # New producer/consumer evidence. Only gate operators are replaced; replay
    # down MM stays in DownDerivative. The original 495 tests are independent.
    role=list(wire['roles']['index'])
    _ok(direct==split,'production arms')
    universe=sorted([x for x in timeline['events'] if x[3] in ('kernel','gpu_memcpy') and x[6]],key=lambda e:int(e[6]))
    pos={e[6]:i for i,e in enumerate(universe)}
    _ok(len(pos)==len(universe),'duplicate copy or kernel')
    ev=sorted((x for x in timeline['events'] if x[3]=='kernel' and x[2]==role[0]),key=lambda e:int(e[6]))
    ix={e[6]:i for i,e in enumerate(ev)}
    _ok(len(ix)==len(ev),'duplicate compute correlation')
    forbidden=('_seal53','_verify53','_checkorder53','_wipe53','_side53','_scan53','_paircheck54','_joinproof54','_rword66','_dwproof67')
    _ok(not any(a.get('cat')=='kernel' and a['name'].startswith(forbidden) for a in raw),'shadow in capture')
    selected={}
    groups=[]
    origins={}
    def assign(e,parent,grid,block,state):
        origins[e[6]]=state
        return request(e,None,parent,grid,block)
    def request(e,name,parent,grid=None,block=None):
        _ok((name is None or e[4]==name) and not e[8] and int(e[6])>0 and int(e[7])>0,'owner or name '+str(name))
        _ok(e[6] not in selected,'duplicate endpoint '+e[6])
        selected[e[6]]=(e,parent,grid,block)
        return e
    def finish(scope,layer,nodes,edges,**kv):
        gaps={}
        for a,b in edges:
            u,v=nodes[a],nodes[b]
            _ok(int(u[6])<int(v[6]),'issue order '+a+' '+b)
            gaps[a+'__'+b]=_ns(v[0])-_ns(u[0])-_ns(u[1])
        _ok(len(gaps)==len(edges),'repeated dependency')
        groups.append(dict(scope=scope,layer=layer,corr={k:v[6] for k,v in nodes.items()},
                           gap_ns=gaps,**kv))
    sums=[i for i,e in enumerate(ev) if e[4]=='_v90_sum.kd' and 'mv.source.owner.' in e[5]]
    _ok(len(sums)==44,'V layers')
    for i,l in zip(sums,range(47,3,-1),strict=True):
        p='mv.source.owner.'+str(l)+'/'
        q,e=ev[i-3],ev[i]
        _ok(p in q[5] and p in e[5] and q[4].startswith('Cijk_Ailk_Bljk_') and
            q[5].endswith('/ProjectionBackward/aten::mm') and
            [a[4]for a in ev[i-2:i]]==['_v64_index.kd','_v64_mm.kd'],'V source')
        n=dict(qkg=request(q,None,'aten::mm',2560,256),
               total=request(e,'_v90_sum.kd','ProjectionBackward',327680,256))
        tail=i+1
        edges=[('qkg','add')]
        if not split:
            cast=ev[tail]
            _ok(p in cast[5] and cast[5].endswith('/aten::to/aten::_to_copy/aten::copy_') and
                'converting_copy_kernel_cuda<float, c10::BFloat16>' in cast[4],'FP32 to BF16')
            n['cast']=request(cast,None,'aten::copy_',81920,256)
            tail+=1
            edges.extend([('total','cast'),('cast','add')])
        else:
            edges.append(('total','add'))
        # The unrelated chunk_cat may interleave. It is not a consumer of dX.
        while ev[tail][5].endswith('/aten::_chunk_cat'):
            tail+=1
        a=ev[tail]
        parent=a[5].rsplit('/',1)[-1]
        _ok(parent in ('aten::add_', 'aten::add') and
            a[5].endswith('evaluate_function: _ProjectionBackward/'+parent) and
            'CUDAFunctor_add<c10::BFloat16>' in a[4],'shared dX add')
        n['add']=request(a,None,parent,81920,256)
        finish('V',l,n,edges,add_form=parent)
    # Identify the last gather writing the original X at each layer by scope.
    # Never assume one gather for a very large M. The packed dX uses the same M.
    gate='_grouped_bf16_persistent_gemm_kernel.kd'
    tail='_grouped_gemm_output_tail_kernel.kd'
    owner='primus_turbo::grouped_gemm_impl'
    old='OverlapGroupedGemm'
    live=peer['heavy']['layers']
    _ok(len(live)==45,'cache receipts')
    treatment=False  # V86 restores the full original FFN path for both C arms
    skipped=sum(1-x[3] for x in live) if treatment else 0
    expected_new={'_pair66_s88.kd':0,'_gate53_s88.kd':0,'_replay53_s88.kd':0,'_pair85.kd':0,'_replay85.kd':0,'_pair66.kd':0,'_map53.kd':0,'_gate53half.kd':0,'_replay58.kd':0,'_gate53.kd':0,'_lookup53.kd':0,'_replay53.kd':0,'_split53.kd':0,'_front54.kd':0,'_pick55.kd':45-skipped if direct else 0,'_join54.kd':45 if direct else 0}
    def gateblock(n,edges,part,seq,cols,path):
        _ok(len(seq)==(3 if path=='fwd' and not fused else 2),'split gate size')
        m,k=seq[:2]
        _ok(all('/mv.expert.gate_up.'+path+'/OverlapGroupedGemm' in e[5] and e[7]==m[7] for e in seq),'gate parent')
        expected_new['_map53.kd']+=1
        name=('_pair66.kd' if fused else '_gate53.kd') if path=='fwd' else '_replay53.kd'
        if fast:name='_pair85.kd' if path=='fwd' else '_replay85.kd'
        expected_new[name]+=1
        n[part+'_idx']=request(m,'_map53.kd',old,50,64)
        n[part+'_gemm']=request(k,name,old,6*cols,512)
        edges.append((part+'_idx',part+'_gemm'))
        if path=='fwd':
            if not fused:
                expected_new['_lookup53.kd']+=1
                n[part+'_lut']=request(seq[2],'_lookup53.kd',old,96*cols,256)
            if fast:
                edges.extend([('clone' if part=='peer' else 'post',part+'_gemm'),('order',part+'_gemm')])
            elif direct:
                edges.append(('pick',part+'_gemm'))
            else:
                edges.append(('x',part+'_gemm'))
            if not fused:edges.append((part+'_gemm',part+'_lut'))
        else:
            edges.extend([('cut',part+'_idx'),(part+'_gemm','down' if fast else 'r_lut'),(part+'_gemm','joint')])
    records=peer.get('gate53')
    if split:
        _ok(type(records)is list and len(records)==90 and
            all(type(z)is list and len(z)==8 and all(type(x)is int for x in z) for z in records),'gate receipts')
    else:
        _ok(records in (None,[]),'unexpected gate receipts')
    last=0
    def bfadd(x,scope):
        _ok(x[5].endswith(scope) and 'CUDAFunctor_add<c10::BFloat16>' in x[4],'BF16 add '+x[6])
        return request(x,None,x[5].rsplit('/',1)[-1],81920,256)
    def conversion(x,parent):
        _ok(x[5].endswith(parent+'/aten::to/aten::_to_copy/aten::copy_') and
            'converting_copy_kernel_cuda<float, c10::BFloat16>' in x[4],'BF16 conversion '+x[6])
        return request(x,None,'aten::copy_',81920,256)
    def linear(x,scope,prefix):
        _ok(x[5].endswith(scope) and x[4].startswith(prefix),'shared linear '+x[6])
        return request(x,None,'aten::mm',2560,256)
    def signed_pair(x,y):
        _ok(int(x[6])<int(y[6]),'unexpected host order')
        return _ns(y[0])-_ns(x[0])-_ns(x[1])
    mixed=fused
    old97=evidence97(peer,65536) if split else []
    first_post=[e for e in ev if e[4]=='_gn_scale.kd' and e[5]=='mv.step/mv.forward/Compact'][1::2]
    replay_post=[e for e in ev if e[4]=='_gn_scale.kd' and e[5].endswith('/_TokenReturnBackward/Compact')][1::2]
    _ok(len(first_post)==48 and len(replay_post)==45,'post RMS binding')
    for index,d in enumerate(data['rows']):
        l=index+3
        layer,m,storage,hit=live[index]
        fused=mixed and not old97[index]
        fast=treatment and not hit
        _ok(not fast or fused,'85 requires original fused miss')
        _ok(l==d['layer']==layer and m==sum(d['recv']) and storage==m*3072 and
            type(hit)is int and hit in (0,1),'cache shape')
        c=d['corr']
        into=lambda key:ev[ix[c[key]]]
        begin=last
        last=ix[c['add']]+1
        seg=ev[begin:ix[c['map']]]
        if direct and l==3:
            early=universe[pos[seg[0][6]]:pos[c['map']]]
            v3,=[e for e in early if '/mv.forward/mv.comm.epcomm.ag_x/mv.relay.second.1.2560.8/' in e[5]]
            f3,=[e for e in early if '/mv.forward/mv.comm.epcomm.ag_x/mv.relay.second.2.2560.8/' in e[5]]
            clone,=[e for e in early if int(v3[6])<int(e[6])<int(f3[6]) and e[3]=='gpu_memcpy' and e[5].endswith('/mv.forward/aten::clone/aten::copy_')]
            floor,gather=[e for e in seg if '/mv.forward/_TokenUnpack/' in e[5]]
            _ok(floor[5].endswith('/_TokenUnpack/aten::floor_divide') and 'div_floor_kernel' in floor[4] and
                gather[5].endswith('/_TokenUnpack/aten::index_select/aten::gather') and 'gather_kernel' in gather[4],'V3 unpack')
            vmm,=[e for e in seg if '/mv.expert.v.fwd/' in e[5] and e[4]=='_grouped_bf16_persistent_gemm_kernel.kd']
            vtail,=[e for e in seg if '/mv.expert.v.fwd/' in e[5] and e[4]=='_grouped_gemm_output_tail_kernel.kd']
            start=[e for e in seg if e[4]=='_gn_scale.kd' and e[5].endswith('/mv.forward/Compact')][-1]
            chain=[v3,clone,floor,gather,vmm,vtail,start,f3]
            _ok(all(int(x[6])<int(y[6]) for x,y in zip(chain,chain[1:])) and ix[floor[6]]+1==ix[gather[6]],'V3 before FFN3')
            request(floor,None,'aten::floor_divide')
            request(gather,None,'aten::gather')
            seg=ev[ix[start[6]]:ix[c['map']]]
        xlist=[e for e in seg if e[5].endswith('/mv.forward/_TokenUnpack/aten::index_select/aten::gather')]
        nodes={'remote':into('mm'),'home':into('home'),'down':into('replay')}
        if direct:
            _ok(not xlist and not any(e[5].endswith('/mv.forward/_TokenUnpack/aten::floor_divide') for e in seg),'hot FFN gather')
            # Fast source rows use the remote clone and the post-normalization output directly.
            # Select the FFN (not V) gather by actual hop number. Use launch IDs, not GPU timestamps.
            region=universe[pos[ev[begin][6]]:pos[c['map']]]
            ag,=[e for e in region if '/mv.forward/mv.comm.epcomm.ag_x/mv.relay.second.%d.2560.8/'%(l-1) in e[5]]
            _ok(ag[4].startswith('ncclDevKernel_') and ag[5].endswith('/nccl:all_to_all'),'FFN X second')
            nodes['agx']=assign(ag,'record_param_comms',grid81[int(ag[6])],256,'second')
            copies=[e for e in region if int(e[6])>int(ag[6]) and e[3]=='gpu_memcpy' and e[5].endswith('/mv.forward/aten::clone/aten::copy_')]
            _ok(len(copies)==1,'FFN remote clone')
            nodes['clone']=assign(copies[0],'aten::copy_',None,None,'clone')
            compact=[e for e in seg if e[4]=='_gn_scale.kd' and e[5].endswith('/mv.forward/Compact')]
            norms=compact[-1]
            _ok(norms==first_post[l],'post RMS location')
            nodes['r_post']=request(replay_post[47-l],'_gn_scale.kd','Compact',163840,256)
            if fast:nodes['post']=request(norms,'_gn_scale.kd','Compact',163840,256)
            orders=[e for e in seg if int(e[6])>int(ag[6]) and e[5].endswith('/mv.forward/aten::argsort/aten::sort')]
            _ok(orders and len({e[7] for e in orders})==1 and 'merge_sort' in orders[-1][4],'ORDER sort')
            nodes['order']=request(orders[-1],None,'aten::sort',1024,512)
            _ok(int(norms[6])<int(ag[6])<int(orders[0][6])<=int(orders[-1][6])<int(copies[0][6]),'source issue chain')
            picks=[e for e in seg if e[4]=='_pick55.kd']
            if fast:
                _ok(not picks,'hot pick on direct gather')
            else:
                _ok(len(picks)==1 and picks[0][5].endswith('/mv.forward/_TokenUnpack'),'owner pick')
                _ok(int(copies[0][6])<int(picks[0][6])<int(c['map']),'pick issue order')
                nodes['pick']=request(picks[0],'_pick55.kd','_TokenUnpack',m,256)
        else:
            _ok(xlist and 'gather_kernel' in xlist[-1][4],'TokenUnpack gather')
            nodes['x']=request(xlist[-1],None,'aten::gather')
        joint=wire['rows'][44-index]
        _ok(joint['layer']==l,'FFN replay layer')
        j=ev[ix[joint['corr']['joint']]]
        nodes['joint']=request(j,'_j62.kd' if peer['slot']=='Cfirst' else '_joint192.kd','OverlapGroupedGemmBackward',6000,512)
        edges=[] if fast else [('r_lut','down')]
        if direct:
            edges.append(('agx','clone'))
            if not fast:edges.extend([('agx','pick'),('order','pick')])
        lookup=(m*768+1023)//1024
        tr,to=(_tiles(d['recv'][s],256) for s in ((rank%2)^1,rank%2))
        if split:
            left,right=records[index],records[89-index]
            _ok(left[:7]==[l,0,*d['recv'],tr,2,to] and left[7]==2 and
                right[:4]==[l,1,*d['recv']],'gate selection')
            if hit:
                _ok(right[4:]==[0,0,0,0],'hit')
            else:
                _ok(right[4:7]==[tr,2,to] and right[7] in (1,2),'miss')
            # Find real operator emissions, never assign layers by GPU times.
            gates=[e for e in ev[begin:last] if '/mv.expert.gate_up.fwd/OverlapGroupedGemm' in e[5]
                   and e[4] in ('_map53.kd','_gate53.kd','_lookup53.kd','_pair66.kd','_pair66_s88.kd','_gate53_s88.kd','_pair85.kd',tail)]
            width=2 if fused else 3
            _ok(len(gates)==2*width+1 and len({e[7] for e in gates})==1,'forward gates')
            _ok(int(nodes['clone' if fast else 'pick'][6])<int(gates[0][6]),'gather before gate')
            gateblock(nodes,edges,'peer',gates[:width],tr,'fwd')
            gateblock(nodes,edges,'local',gates[width:2*width],to,'fwd')
            _ok(int(gates[width-1][6])<int(c['map'])<int(c['second'])<int(gates[width][6])
                and int(gates[-2][6])<int(c['home_map']) and
                gates[0][7]==gates[width][7]==into('mm')[7],'split issue order')
            nodes['tail']=request(gates[-1],tail,old,256,256)
            output='_gemm' if fused else '_lut'
            edges.extend([('peer'+output,'remote'),('local'+output,'home'),('local_gemm','tail')])
        else:
            f=ix[c['map']]
            g,t,a=ev[f-4:f-1]
            _ok('/mv.expert.gate_up.fwd/OverlapGroupedGemm/' in g[5] and g[7]==t[7] and
                a[5].endswith('/mv.forward/Packed'),'forward identity')
            nodes['gate']=request(g,gate,owner,256,512)
            nodes['tail']=request(t,tail,owner,256,256)
            nodes['act']=request(a,'_bf16_lookup.kd','Packed',lookup,256)
            edges.extend([('x','gate'),('gate','tail'),('gate','act'),('act','remote'),('act','home')])
        z=ix[c['replay_map']]
        if not fast:
            _ok(ev[z-2][5].endswith('/_TokenReturnBackward/Packed'),'actual replay')
            nodes['r_lut']=request(ev[z-2],'_bf16_lookup.kd','Packed',lookup,256)
        if split and not hit:
            first=ix[wire['rows'][43-index]['corr']['joint']]+1 if index<44 else last
            forced=[e for e in ev[first:z] if '/_TokenReturnBackward/' in e[5] and
                    (e[4] in ('_split53.kd','_map53.kd','_replay53.kd','_replay53_s88.kd','_replay85.kd') or
                     (e[4]==tail and '/mv.expert.gate_up.replay/' in e[5]))]
            _ok(len(forced)==6 and len({e[7] for e in forced})==1,'reconstruction gate')
            _ok(not any(e[4]=='_peer_rows_copy.kd' and e[5].endswith('/_TokenReturnBackward/_TokenUnpack')
                        and int(e[6])>int(forced[0][6]) for e in ev[first:z]),'copy after replay split')
            nodes['cut']=request(forced[0],'_split53.kd',old,50,64)
            gateblock(nodes,edges,'r_peer',forced[1:3],tr,'replay')
            gateblock(nodes,edges,'r_local',forced[3:5],to,'replay')
            nodes['r_tail']=request(forced[5],tail,old,256,256)
            if fast:_ok(forced[-1][6]==ev[z-2][6],'replay directly precedes down setup')
            edges.append(('r_local_gemm','r_tail'))
            edges.extend([('order','cut'),('order','r_peer_gemm'),('order','r_local_gemm'),('clone','r_peer_gemm'),('r_post','r_local_gemm')])
            expected_new['_split53.kd']+=1
        else:
            copy=ev[z-(4 if hit else 6)]
            _ok(copy[5].endswith('/_TokenReturnBackward/_TokenUnpack'),'copy owner')
            nodes['copy']=request(copy,'_peer_rows_copy.kd','_TokenUnpack',m,256)
            edges.append(('copy','joint'))
            if split:edges.extend([('clone','copy'),('order','copy'),('r_post','copy')])
            if hit:
                edges.extend([('peer_gemm','r_lut'),('local_gemm','r_lut')] if split else [('gate','r_lut')])
            else:
                g,t=ev[z-4:z-2]
                _ok('/mv.expert.gate_up.replay/OverlapGroupedGemm/' in g[5] and g[7]==t[7],'replay gate')
                nodes['r_gate']=request(g,gate,owner,256,512)
                nodes['r_tail']=request(t,tail,owner,256,256)
                edges.extend([('copy','r_gate'),('r_gate','r_lut'),('r_gate','r_tail')])
        # Placement matters separately from dependency. The gradient pack is not a consumer of dX.
        ixadd=ix[c['add']]
        nodes['combine']=into('add')
        nodes['shared']=linear(ev[ixadd-1],'/mv.forward/aten::linear/aten::matmul/aten::mm','Cijk_Alik_Bljk_')
        if direct:
            nodes['residual']=bfadd(ev[ixadd+1],'/mv.forward/aten::add')
            edges.extend([('shared','combine'),('combine','residual')])
        else:
            nodes['rounded']=conversion(ev[ixadd+1],'/mv.forward')
            nodes['merge']=bfadd(ev[ixadd+2],'/mv.forward/aten::add')
            nodes['residual']=bfadd(ev[ixadd+3],'/mv.forward/aten::add')
            edges.extend([('combine','rounded'),('rounded','merge'),('shared','merge'),('merge','residual')])
        at=joint['corr']
        pack=ev[ix[at['pack']]]
        nodes['rs']=universe[pos[at['add']]]
        nodes['dxcast']=dx=conversion(ev[ix[at['pack']]+1],'/_TokenUnpackBackward')
        body=ev[ix[at['pack']]+1:ix[at['pack']]+10]
        shared=[e for e in body if e[4].startswith('Cijk_Ailk_Bljk_') and e[5].endswith('/MmBackward0/aten::mm')]
        _ok(len(shared)==1,'FFN shared gradient')
        nodes['linear']=linear(shared[0],'/MmBackward0/aten::mm','Cijk_Ailk_Bljk_')
        nodes['acc']=bfadd(ev[ix[shared[0][6]]+1],'evaluate_function: MmBackward0/aten::add_')
        order={'pack_cast':signed_pair(pack,dx)}
        edges.extend([('rs','dxcast'),('dxcast','acc'),('linear','acc')])
        finish('FFN',l,nodes,edges,hit=hit,m=m,ordering_ns=order)
    # Endpoints already covered by provider49 use its own owner/geometry checks.
    gp,host,ops={},{},{}
    seen=dict.fromkeys(expected_new,0)
    for e in universe:
        if e[4] in seen:seen[e[4]]+=1
    _ok(seen==expected_new,'FFN timeline census')
    actual=dict.fromkeys(expected_new,0)
    exts={e[7]for e,*_ in selected.values()}
    for e in raw:
        a=e.get('args',{})
        cat=e.get('cat')
        c=str(a.get('correlation',''))
        ext=str(a.get('External id',''))
        if cat=='cpu_op' and ext in exts:
            _ok(ext not in ops,'op reuse')
            ops[ext]=e
        if cat=='kernel' and e['name'] in actual:
            actual[e['name']]+=1
        if c not in selected: continue
        copying=origins.get(c)=='clone'
        if cat==('gpu_memcpy' if copying else 'kernel'):
            table=gp
        elif ('runtime' in cat or 'driver' in cat) and (e.get('name')=='hipMemcpyAsync' if copying else 'LaunchKernel' in e.get('name','')):
            table=host
        else:continue
        _ok(c not in table and e['ph']=='X' and e['dur']>0,'nonunique endpoint')
        table[c]=e
    _ok(actual==expected_new and selected.keys()==gp.keys()==host.keys() and ops.keys()==exts,'endpoint census')
    for c,(e,parent,grid,block) in selected.items():
        k,h,op=gp[c],host[c],ops[e[7]]
        a,b=k['args'],h['args']
        _ok(e[4]==k['name'] and e[0]==k['ts'] and e[1]==k['dur'] and
            [a['stream'],a['hsa_queue']]==(list(wire['roles']['second']) if origins.get(c)=='second' else role) and a['device']==rank and e[2]==a['stream'] and
            str(a['External id'])==str(b['External id'])==e[7],'binding '+c)
        if origins.get(c)=='clone':
            _ok(a['kind']=='DtoD' and str(b['kind'])=='3' and a['bytes']==b['bytes']==335544320 and
                e[3]=='gpu_memcpy' and e[4]=='Memcpy DtoD (Device -> Device)','remote copy ABI')
        else:
            _ok(a['block']==b['block'] and a['grid']==b['grid'] and
                (grid is None or a['grid']==[grid,1,1]) and (block is None or a['block']==[block,1,1]),'ABI '+e[4][:40]+' '+c)
            if origins.get(c)=='second':
                _ok(a['Collective name']=='all_to_allv' and a['Group size']==8 and a['dtype']=='BFloat16'
                    and a['In msg nelems']==a['Out msg nelems']==167772160,'X second hop')
        _ok(op['name']==parent and op['tid']==h['tid'] and h['pid']==op['pid'] and
            op['ts']<=h['ts'] and h['ts']+h['dur']<=op['ts']+op['dur'],'parent '+c)
    # Verify the actual API and device endpoints for each transformed operator.
    ids85={c for c,(v,*_)in selected.items() if v[4] in ('_pair85.kd','_replay85.kd')}
    _ok(len(ids85)==4*skipped,'fast85 geometry census')
    flows85={}
    for x in raw:
        c=str(x.get('id',''))
        if x.get('cat')=='ac2g' and c in ids85:
            ph=x['ph']
            _ok((c,ph) not in flows85 and ph in ('s','f'),'fast85 flow census')
            flows85[c,ph]=x
    for c in ids85:
        for ph,ref in [('s',host[c]),('f',gp[c])]:
            _ok(all(flows85[c,ph][key]==ref[key] for key in ('ts','pid','tid')),'fast85 flow binding')
    # Explicitly bind the emitted order of all additional producers/consumers.
    # Logged order-only pack gaps remain separate from tensor dependencies.
    for group in groups:
        emits=sorted([host[c] for c in group['corr'].values() if c in host],
                     key=lambda z:int(z['args']['correlation']))
        _ok(len(emits)>1 and all(a['ts']+a['dur']<=b['ts'] for a,b in zip(emits,emits[1:])), 'host chain')
        for forward in (False,True):
            _ok(len({(host[c]['pid'],host[c]['tid']) for c in group['corr'].values()
                     if c in host and ('/mv.forward/' in selected[c][0][5])==forward})<=1,'launch thread')
    values=[v for group in groups for v in group['gap_ns'].values()]
    hits=sum(g.get('hit',0) for g in groups)
    copies=[e for e in ev if e[4]=='_peer_rows_copy.kd' and e[5].endswith('/_TokenReturnBackward/_TokenUnpack')]
    # One unchanged L3 V copy precedes/joins the FFN copy stream.
    _ok(len(copies)==1+(hits if split else 45),'peer replay census')
    expected=(1303-6*hits-(2*(45-sum(old97)) if mixed else 0) if split else 132+45*17-2*hits)
    expected+=225-2*hits-skipped if split else 0
    _ok(len(groups)==89 and len(values)==expected,'V and FFN count')
    inplace=sum(g.get('add_form')=='aten::add_' for g in groups)
    func=sum(g.get('add_form')=='aten::add' for g in groups)
    _ok(inplace+func==44,'V add census')
    return dict(rows=groups,added=len(values),negative=sum(v<0 for v in values),
                min_ns=min(values),kernels=actual,inplace=inplace,functional=func)

# There is no new signed test on incoming casts. Their actual autograd parents
# are not preserved by the three-component compressed path. Validate both views.
from collections import defaultdict
C='aten::to/aten::_to_copy/aten::copy_'
D='_TokenReturnBackward/_TokenReturnBackward/'+C
up='converting_copy_kernel_cuda<c10::BFloat16, float>'
down='converting_copy_kernel_cuda<float, c10::BFloat16>'
def _one(arm,rank,stream,role,event,kernel,host,frames):
    name='_TokenReturnBackward'if role=='down' else '_Join54Backward'if arm!='base'else 'ToCopyBackward0'
    path=['autograd::engine::evaluate_function: '+name,name,*C.split('/')]
    _ok([e['name']for e in frames]==path,'raw incoming ancestry')
    k,h=kernel['args'],host['args']
    _ok(all(q['ph']=='X'and q['dur']>0 for q in [kernel,host]+frames),'raw incoming ancestry')
    _ok(all(q['cat']=='cpu_op'and (q['tid'],q['pid'])==(host['tid'],host['pid'])for q in frames),'raw incoming ancestry')
    _ok(host['cat']=='cuda_runtime'and host['name']=='hipLaunchKernel','raw incoming ancestry')
    for f,g in zip(frames,frames[1:]+[host],strict=True):
        _ok(f['ts']<=g['ts']and g['ts']+g['dur']<=f['ts']+f['dur'],'raw incoming ancestry')
    _ok(kernel['cat']==event[3]=='kernel' and kernel['ts']==event[0]and kernel['dur']==event[1],'raw incoming ancestry')
    _ok(k['device']==rank and k['stream']==stream==event[2] and not event[8],'raw incoming ancestry')
    _ok(str(k['correlation'])==event[6]==str(h['correlation']),'raw incoming ancestry')
    _ok(str(k['External id'])==event[7]==str(h['External id'])==str(frames[-1]['args']['External id']),'raw incoming ancestry')
    _ok(k['grid']==h['grid']==[81920,1,1] and k['block']==h['block']==[256,1,1],'raw incoming ancestry')
    _ok((up if role=='up' else down) in kernel['name']==event[4],'raw incoming ancestry')
    observed=C if role=='up' else '/'.join(path)
    _ok(observed==event[5],'raw incoming ancestry')
    return (k['stream'],k['hsa_queue'])
def _pairs(t,arm):
    k=[e for e in t['events']if e[3]=='kernel']
    adj=[e for e in k if e[4]=='_token40.kd']
    ag=[e for e in k if 'ncclDevKernel'in e[4] and '/mv.comm.epcomm.ag_dy/'in e[5] and '_TokenReturnBackward/'in e[5]]
    mm=[e for e in k if e[4]==('_nt49half.kd' if arm!='base' else '_nt49.kd') and 'mv.expert.down.replay/'in e[5]]
    _ok(len(ag)==len(mm)==len(adj)==45,'raw incoming ancestry')
    main=sorted((e for e in k if e[2]==adj[0][2]),key=lambda e:int(e[6]))
    pos={e[6]:j for j,e in enumerate(main)}
    out=[];prior=-1
    for i,(a,b,c)in enumerate(zip(ag,mm,adj)):
        j,=[j for j in range(prior+2,pos[b[6]])if main[j][5].endswith(D)and down in main[j][4]and main[j-1][5]==C and up in main[j-1][4]]
        _ok(int(main[j-1][6])<int(main[j][6])<int(a[6])<int(b[6])<int(c[6]),'raw incoming ancestry')
        out.append((47-i,main[j-1],main[j],a))
        prior=pos[c[6]]
    return out
def _incoming(t,rank,arm,raw):
    _ok(arm in ('base','winner','confirm') and type(rank) is int and 0<=rank<8 and rank==t['rank'],'raw incoming ancestry')
    p=_pairs(t,arm)
    target={e[6]for _,a,b,c in p for e in (a,b,c)}
    k={};hosts={};members=defaultdict(list);parents={}
    for e in raw:
        if e.get('ph')!='X':continue
        tag=e.get('cat');corr=str(e.get('args',{}).get('correlation'))
        if tag in ('cpu_op','user_annotation','python_function'):
            members[e['pid'],e['tid']].append(e)
        if corr not in target or tag not in ('cuda_runtime','kernel'):continue
        d=k if tag=='kernel'else hosts
        _ok(corr not in d,'raw incoming ancestry')
        d[corr]=e
        if tag=='cuda_runtime':members[e['pid'],e['tid']].append(e)
    _ok(set(k)==set(hosts)==target,'raw incoming ancestry')
    for tid in {(x['pid'],x['tid']) for x in hosts.values()}:
        frames=[]
        for e in sorted(members[tid],key=lambda s:(s['ts'],-s['dur'])):
            frames=[z for z in frames if z['ts']+z['dur']>e['ts']]
            if e['cat']=='cuda_runtime':
                parents[str(e['args']['correlation'])]=frames[:]
            else:frames.append(e)
    out={}
    for l,a,b,c in p:
        ids=[a[6],b[6],c[6]]
        _ok(len({(hosts[x]['pid'],hosts[x]['tid'])for x in ids})==1,'raw incoming ancestry')
        _ok(all(hosts[x]['ts']+hosts[x]['dur']<=hosts[y]['ts']for x,y in zip(ids,ids[1:])),'raw incoming ancestry')
        _ok(k[c[6]]['name']==c[4] and k[c[6]]['ts']==c[0] and k[c[6]]['dur']==c[1] and c[2]!=a[2],'raw incoming ancestry')
        v=[]
        for role,e in zip(('up','down'),(a,b)):
            ident=e[6]; case=(arm,rank,a[2],role,e,k[ident],hosts[ident],parents[ident])
            v.append(_one(*case))
        _ok(v[0]==v[1],'raw incoming ancestry')
        out[l]=tuple(ids)
    return out

def incoming55(timeline,rank,slot,folder):
    arm,dirname=identity76(slot)
    _ok(arm in ('base','winner','confirm') and type(rank) is int and 0<=rank<8,'input')
    with gzip.open(Path(folder)/(dirname+'-trace')/f'kineto-{rank}.json.gz','rb') as f:
        raw=json.load(f,parse_float=Decimal)['traceEvents']
    return _incoming(timeline,rank,arm,raw)


def _rms66(t,rank,arm,raw,wire,plan):
    """Compact first inverse, replay reuse, and backward. No GPU-order reconstruction."""
    fused = arm=='confirm'
    stream,queue=wire['roles']['index']
    fw='mv.step/mv.forward/Compact'
    bw='autograd::engine::evaluate_function: CompactBackward/CompactBackward'
    terms='CompactBackward/aten::sum_to_size/aten::sum'
    ops=set(('_mean66.kd','_terms66.kd','_rword66.kd','_dwproof67.kd','_gn_square.kd','_gn_terms.kd','_gn_back.kd','_gn_scale.kd'))
    def scope(e):
        return e[3]=='kernel' and ('Compact' in e[5] or e[4] in ops)
    ordered=sorted([e for e in t['events'] if scope(e)],key=lambda x:int(x[6]))
    ids={e[6]:e for e in ordered}
    _ok(len(ids)==len(ordered)==96*(12 if fused else 14),'Compact census')
    start=[[l,k] for l in range(48) for k in ('input','post')]
    again=[[l,k] for l in range(47,-1,-1) for k in ('input','post')]
    _ok(plan['put']==start and plan['get']==again,'saved inverse chronology')
    ext={e[7] for e in ordered}
    gpu={};host={};cpu={};flow=set()
    for x in raw:
        cat=x.get('cat')
        a=x.get('args',{})
        c=str(a.get('correlation',''))
        ex=str(a.get('External id',''))
        if cat=='cpu_op' and ex in ext:
            _ok(ex not in cpu,'reused CPU operation')
            cpu[ex]=x
        if cat=='kernel' and x['name'] in ops:
            _ok(c in ids and ids[c][4]==x['name'],'orphan norm kernel')
        if cat=='ac2g' and str(x.get('id','')) in ids:
            k=(str(x['id']),x['ph'])
            _ok(k not in flow,'duplicate norm flow')
            flow.add(k)
        if c not in ids:continue
        if cat=='kernel':dest=gpu
        elif cat=='cuda_runtime' and 'LaunchKernel' in x['name']:dest=host
        else:continue
        _ok(c not in dest and x['ph']=='X' and x['dur']>0,'nonunique norm launch')
        dest[c]=x
    _ok(ids.keys()==gpu.keys()==host.keys() and ext==cpu.keys() and
        flow=={(c,k) for c in ids for k in ('s','f')},'norm launch coverage')
    calls={}
    for h in t['host_calls']:
        if h[3] in ids and 'LaunchKernel' in h[2]:
            _ok(h[3] not in calls,'duplicate compressed host launch')
            calls[h[3]]=h
    cursor=iter(ordered)
    dense=([163840,1,1],[256,1,1])
    row=([131072,1,1],[64,1,1])
    scalar=([128,1,1],[256,1,1])
    dr=([16384,1,1],[64,8,1])
    dw=([10,256,1],[64,2,1])
    def take(path,name,abi):
        e=next(cursor)
        c=e[6];g=gpu[c];h=host[c];p=cpu[e[7]]
        u=g['args'];v=h['args']
        _ok(e[5]==path and e[2]==stream and not e[8] and int(e[7])>0 and
            e[:5]==[g['ts'],g['dur'],u['stream'],'kernel',g['name']] and
            u['device']==rank and u['hsa_queue']==queue and
            str(u['External id'])==str(v['External id'])==e[7] and
            u['grid']==v['grid']==abi[0] and u['block']==v['block']==abi[1],
            'norm physical binding '+c)
        _ok(e[4]==name if name.endswith('.kd') else e[4].startswith('void at::native::'+name),
            'norm op '+name)
        _ok(p['name']==path.rsplit('/',1)[-1] and h['tid']==p['tid'] and h['pid']==p['pid']
            and p['ts']<=h['ts'] and h['ts']+h['dur']<=p['ts']+p['dur'],'norm raw parent')
        if c in calls:
            h0=calls[c]
            _ok(h0[:5]==[h['ts'],h['dur'],h['name'],c,e[7]] and h0[6]==h['tid'],'norm host identity')
        return c
    sites={}
    for l,k in start:
        nodes={}
        if not fused:nodes['square']=take(fw,'_gn_square.kd',dense)
        nodes['mean']=take(fw,'_mean66.kd',row) if fused else take(fw+'/aten::mean','reduce_kernel<512, 1,',dr)
        nodes['eps']=take(fw+'/aten::add','vectorized_elementwise_kernel<',scalar)
        nodes['inv']=take(fw+'/aten::rsqrt','vectorized_elementwise_kernel<',scalar)
        nodes['scale']=take(fw,'_gn_scale.kd',dense)
        sites[l,k]=nodes
    rows=[]
    for l in range(47,-1,-1):
        origin='_TokenReturnBackward' if l>=3 else 'MmBackward0'
        path='autograd::engine::evaluate_function: '+origin+'/'+origin+'/Compact'
        for k in ('input','post'):
            sites[l,k]['replay']=take(path,'_gn_scale.kd',dense)
        for k in ('post','input'):
            n=sites[l,k]
            n['terms']=take(bw,'_terms66.kd',row) if fused else take(bw,'_gn_terms.kd',dense)
            if not fused:n['dr']=take(terms,'reduce_kernel<512, 1,',dr)
            n['dw']=take(terms,'reduce_kernel<128, 4,',dw)
            for key,op in (('half','mul'),('pow','pow'),('mix','mul'),('div','div')):
                n[key]=take(bw+'/aten::'+op,'vectorized_elementwise_kernel<',scalar)
            n['back']=take(bw,'_gn_back.kd',dense)
            _ok(ids[n['terms']][7]==ids[n['back']][7] and
                (fused or ids[n['square']][7]==ids[n['scale']][7]) and
                (not fused or ids[n['mean']][7]==ids[n['scale']][7]),'Compact CPU owner')
            edges=[('mean','eps'),('eps','inv'),('inv','scale'),('inv','replay'),('inv','pow'),('inv','terms'),('inv','back'),
                   ('terms','dw'),('terms' if fused else 'dr','half'),('half','mix'),
                   ('pow','mix'),('mix','div'),('div','back')]
            if not fused:edges.extend((('square','mean'),('terms','dr')))
            gaps={}
            for ka,kb in edges:
                a,b=n[ka],n[kb]
                _ok(int(a)<int(b) and host[a]['ts']+host[a]['dur']<=host[b]['ts'],'norm host order')
                gaps[ka+'__'+kb]=_ns(ids[b][0])-_ns(ids[a][0])-_ns(ids[a][1])
            rows.append(dict(layer=l,site=k,corr=n,gap_ns=gaps))
    _ok(next(cursor,None) is None,'trailing norm kernels')
    v=[a for g in rows for a in g['gap_ns'].values()]
    return dict(rows=rows,kernels=len(ids),added=len(v),negative=sum(x<0 for x in v),min_ns=min(v))

def _proof68(t,rank,raw,pairs,owners):
    """Bind identities in host issue order. Do not change the device record or its signed gaps."""
    _ok(len(pairs)==45 and len(owners)==44,'incidence')
    src={r[0]:r[1:] for r in t['source_host']}
    lane,={v[2] for v in t['events'] if v[4]=='_token40.kd'}
    main=sorted((v for v in t['events'] if v[3]=='kernel' and v[2]==lane),key=lambda v:int(v[6]))
    pos={v[6]:i for i,v in enumerate(main)}
    _ok(len(pos)==len(main),'duplicate main kernel')
    chains=[]
    for l in range(47,2,-1):
        a,b,c=pairs[l]
        _ok(pos[b]==pos[a]+1 and pos[a]>0,'casts not adjacent')
        chains.append((l,'incoming',[main[pos[a]-1][6],a,b,c]))
        if l>3:
            j,ids=owners[47-l]
            _ok(j==l and len(ids) in (9,10),'owner layer')
            chains.append((l,'owner',ids))
    target={cid for l,tag,ids in chains for cid in ids}
    _ok(len(target)==sum(len(ids)for l,tag,ids in chains),'reused submission')
    events={v[6]:v for v in t['events'] if v[3]=='kernel' and v[6] in target}
    cpu={};api={};gpu={};flow={};lane_ids=set()
    for e in raw:
        kind=e.get('cat')
        if kind=='cpu_op':
            x=str(e.get('args',{}).get('External id'))
            if x not in cpu:cpu[x]=e
            else:cpu[x]=None
        if kind=='ac2g':
            k=(str(e.get('id')),e['ph'])
            if k[0] in target:
                _ok(k not in flow,'duplicate host-device flow')
                flow[k]=e
        if kind not in ('kernel','cuda_runtime'):continue
        d=e.get('args',{});cid=str(d.get('correlation'))
        if kind=='kernel' and d.get('device')==rank and d.get('stream')==lane:
            lane_ids.add(cid)
        if cid not in target:continue
        dest=gpu if kind=='kernel' else api
        _ok(cid not in dest,'duplicate GPU or API')
        dest[cid]=e
    _ok(set(api)==set(gpu)==set(events)==target,'unpaired correlation')
    _ok(set(pos)<=lane_ids,'main stream mismatch')
    order=sorted(lane_ids,key=int)
    offset={c:i for i,c in enumerate(order)}
    out=[]
    for l,tag,ids in chains:
        host=[];gaps=[];thread=set();queue=set()
        for i,cid in enumerate(ids):
            v=events[cid];g=gpu[cid];h=api[cid];gd=g['args'];hd=h['args']
            x=v[7];p=cpu[x]
            _ok(p and x==str(hd['External id'])==str(gd['External id']) and not v[8] and
                g['ts']==v[0]and g['dur']==v[1]>0 and v[4]==g['name'] and
                'LaunchKernel'in h['name'] and h['dur']>0,'raw launch')
            _ok((p['pid'],p['tid'])==(h['pid'],h['tid']) and
                p['ts']<=h['ts'] and h['ts']+h['dur']<=p['ts']+p['dur'],'CPU parent')
            _ok(gd['device']==rank and gd['stream']==v[2] and
                gd['grid']==hd['grid'] and gd['block']==hd['block'],'issuance grid')
            for ph,s in [('s',h),('f',g)]:
                _ok(all(flow[cid,ph][k]==s[k] for k in ('ts','pid','tid')),'flow cross-check')
            if tag=='owner':
                _ok(p['name']==('aten::mm' if v[4].startswith('Cijk_') else 'ProjectionBackward')
                    and v[5].endswith('/'+p['name']) and src[cid]==[x,h['ts'],h['dur'],h['tid']],
                    'owner submitter')
            elif i==3:
                _ok(p['name']=='record_param_comms'and v[2]!=lane,'gather')
            else:
                _ok(p['name']==('aten::copy_' if i else v[5].split('/')[-1]),'incoming parent')
                _ok(offset[cid]==offset[ids[0]]+i,'interleaved real launch')
            if tag=='owner' or i!=3:
                _ok(v[2]==lane,'wrong primary stream')
                queue.add(gd['hsa_queue'])
            thread.add((h['pid'],h['tid']))
            if i:
                prev=ids[i-1];z=gpu[prev];a=api[prev]
                host.append(_ns(h['ts']-a['ts']-a['dur']))
                gaps.append(_ns(g['ts']-z['ts']-z['dur']))
                _ok(int(prev)<int(cid) and host[-1]>=0,'host order')
        _ok(len(thread)==len(queue)==1,'owner stream or thread')
        out.append([l,tag,ids,host,gaps])
    return out


def _dx72(t,rank,arm,row,raw,peer,torch_stream,groups):
    """Both derivative paths, identified from their actual issue order and CPU scopes."""
    alt=False
    _ok(arm in ('winner','confirm') and t['rank']==rank and peer['rank']==rank and
        peer['case']==arm and peer['name']=='capture','dX identity')
    new=peer['slot'] in ('Cfirst',)
    tri=False
    act84=peer["slot"] in ("Cfirst",)
    _ok(peer['dkv']==dict(idx=4103,calls=48),'dKV selection')
    _ok(peer['attn77']==({'Q':48} if peer['slot'] in ('Cfirst',) else {}) and
        all(type(v)is int for v in peer['attn77'].values()),'attention dispatch receipt')
    proof=peer['f_dx']
    plan77=gates77p(peer)
    _ok((plan77 is not None)==new,'dX branch')
    if new:_ok(all(x[5]==torch_stream for x in peer['dense77p']),'dX stream')
    _ok(proof['dispatch']==(7902 if tri else 7901 if new else 5) and proof['calls']==45 and proof['empty']==0,'gate dispatch')
    _ok('dx72' not in peer,'V72 dX cannot be active')
    plan=[]
    _ok(type(plan)is list and len(plan)==(45 if alt else 0) and len(proof['capture_rows'])==45,'dX receipts')
    wire=row['wire43'];recv=peer['tier107']['recv']
    _ok(len(wire['rows'])==len(recv)==45 and type(torch_stream)is int,'wire evidence')
    lane=wire['roles']['index']
    _ok(tuple(wire['roles']['remote'])==tuple(lane),'owner lane')
    dn=('_plan72.kd','_down72.kd') if alt else ('_down_index.kd','_wide77.kd' if new else '_down_mm.kd')
    layers={x['layer']:x for x in groups if x['scope']=='FFN'}
    _ok(set(layers)==set(range(3,48)),'FFN inputs')
    down_scope='/mv.expert.down.bwd/DownDerivativeBackward'
    gate_scope='/mv.expert.gate_up.bwd/OverlapGroupedGemmBackward'
    packed='PackedBackward/PackedBackward'
    events=t['events']
    kernels=[e for e in events if e[3]=='kernel']
    name_set={'_plan72.kd','_down72.kd','_down_index.kd','_down_mm.kd','_segment_map.kd','_gate_dx.kd','_gate_dx_s88.kd','_gate72.kd','_down70.kd','_plan70.kd','_wide77.kd','_fresh77.kd','_gategrad79.kd','_tileword77.kd'}
    ops=[e for e in kernels if e[4]in name_set]
    gt=('_gate72.kd',)if alt else ('_segment_map.kd',*plan77) if new else ('_segment_map.kd','_gate_dx.kd')
    _ok(len(ops)==45*(4 if new else len(gt)+2) and all(e[6] and e[2]==lane[0] and
        ((e[4]in dn and e[5].endswith(down_scope)) or (e[4]in gt and e[5].endswith(gate_scope))) for e in ops),'owner dispatch')
    main=sorted((e for e in kernels if e[2]==lane[0]),key=lambda e:int(e[6]))
    ends=[i for i,e in enumerate(main) if e[4]==dn[1] and e[5].endswith(down_scope)]
    _ok(len(ends)==45,'45 owner downs')
    # Use real launch correlation. ATen reads the strided original gate and
    # writes dg, with a second part at the actual 32-bit TensorIterator boundary.
    selected={x[6]:x for x in main}
    _ok(len(selected)==len(main),'duplicate main correlation')
    chains=[];chosen={};placed=set();parents=set()
    for i,pos in enumerate(ends):
        l=47-i
        group=wire['rows'][i]
        m=sum(recv[l-3])
        _ok(l==group['layer'] and m==proof['capture_rows'][i]==group['local']+group['other'],'layer rows')
        splits=[m] if 2*((m-1)*1536+767)<2**31 else [m//2,m-m//2]
        if act84:splits=[]
        s=len(splits)
        end=pos+(4 if alt else 5)+s
        _ok(pos>0 and end<=len(main),'truncated owner')
        pack=main[pos-1:end]
        tab,d=pack[:2];g,c=pack[-2:];ci=group['corr']
        _ok((tab[4],d[4])==dn and g[4]==(plan77[i] if new else gt[-1]) and c[4]=='_aggregate_rows.kd','owner signature')
        _ok(tab[5]==d[5] and tab[7]==d[7] and g[7]==c[7] and g[5].endswith(gate_scope),'optimizer scope')
        _ok([g[6],c[6]]==[ci[k]for k in ('remote','send')],'existing owner correlation')
        tiles=_tiles(m,128)
        checks=[(tab,'DownDerivativeBackward',50,64),(d,'DownDerivativeBackward',tiles*(3 if new else 6),256)]
        p=pack[2]
        _ok(p[4]==('_active84.kd'if act84 else '_bf16_lookup.kd') and p[5].endswith(packed),'Packed derivative')
        checks.append((p,'PackedBackward',(m*768+1023)//1024,256))
        mp=pack[-3];ss=pack[3:-3]
        _ok(mp[6]==ci['index'] and mp[4]=='_segment_map.kd' and mp[5]==g[5]and mp[7]==g[7],'native DP map')
        roles=['down_map','down','packed']+['silu'+str(k)for k in range(s)]+(['gate'] if alt else ['gate_map','gate'])
        _ok(len(ss)==s and all('silu_backward' in x[4] and x[5]==p[5]+'/aten::silu_backward'
             and x[7]==ss[0][7] for x in ss),'SiLU consumers')
        ids={d[7],p[7],g[7]}|{x[7] for x in ss}
        _ok(len(ids)==3+int(not act84) and not ids&parents,'owner ancestry')
        parents.update(ids)
        checks.extend((x,'aten::silu_backward',(part*768+1023)//1024,128) for x,part in zip(ss,splits,strict=True))
        if not alt:checks.append((mp,'OverlapGroupedGemmBackward',50,64))
        checks.append((g,'OverlapGroupedGemmBackward',_tiles(m,256)*8 if tri else tiles*20,512 if tri else 256))
        for e,cpu,grid,block in checks:
            _ok(e[2]==lane[0] and e[6] and e[7] and e[1]>0 and not e[8] and e[6] not in chosen,'duplicate dX')
            chosen[e[6]]=(e,cpu,[grid,1,1],[block,1,1])
        for x in ((tab,d,g)if alt else(tab,d,mp,g)):
            placed.add(id(x))
        chains.append((l,m,pack[:-1],roles,ci,group['at_ns']))
    _ok({id(e) for e in ops}==placed,'extra dispatch')
    for key,scope in (('dx5_grids',gate_scope),('down_mm_grids',down_scope)):
        found=set()
        for index,grid,block in t[key]:
            _ok(type(index)is int and 0<=index<len(events) and index not in found,'grid index')
            found.add(index);v=events[index]
            _ok(v[5].endswith(scope) and v[6] in chosen and chosen[v[6]][0] is v and
                (grid,block)==chosen[v[6]][2:],'owner grid')
        _ok(len(found)==(45 if alt and key=='dx5_grids' else 90),'owner grid count')
    host40={}
    for cid,ext,ts,dur,tid in t['host40']:
        if cid in chosen:
            _ok(cid not in host40,'duplicate compressed down')
            host40[cid]=(ext,ts,dur,tid)
    api={};dev={};cpu={};flow={}
    for e in raw:
        cat=e.get('cat');a=e.get('args',{})
        c=str(a.get('correlation',''));ext=str(a.get('External id',''))
        if cat=='kernel' and (e['name'] in name_set or
                (ext in parents and (e['name']in ('_bf16_lookup.kd','_active84.kd') or 'silu_backward' in e['name']))):
            _ok(c in chosen and chosen[c][0][4]==e['name'],'orphan raw owner')
        if cat=='ac2g' and str(e['id']) in chosen:
            token=str(e['id']),e['ph']
            _ok(token not in flow,'duplicate dX flow')
            flow[token]=e
        elif cat in ('cpu_op','user_annotation')and ext in parents:
            _ok(ext not in cpu and cat=='cpu_op','parent ambiguity')
            cpu[ext]=e
        elif cat in ('cuda_runtime','kernel') and c in chosen:
            dst=api if cat=='cuda_runtime' else dev
            _ok(c not in dst and e['ph']=='X' and e['dur']>0,'dX raw uniqueness')
            dst[c]=e
    _ok(len(flow)==2*len(chosen) and chosen.keys()==dev.keys()==api.keys() and cpu.keys()==parents,'dX raw census')
    rows=[];all_gaps=[];threads=set();last=None
    for l,m,pack,roles,ci,at in chains:
        pairs=[];times={};grids={}
        cells=dict(zip(roles,pack,strict=True))
        for role,x in cells.items():
            c=x[6]
            _,parent,grid,block=chosen[c]
            h=api[c];v=dev[c];u=cpu[x[7]]
            a=v['args'];b=h['args']
            _ok(u['name']==parent and u['ph']=='X' and (h['pid'],h['tid'])==(u['pid'],u['tid']) and
                u['ts']<=h['ts'] and h['ts']+h['dur']<=u['ts']+u['dur'],'dX launch owner')
            _ok('LaunchKernel' in h['name'] and v['name']==x[4] and x[:2]==[v['ts'],v['dur']] and rank==a['device']
                and (a['stream'],a['hsa_queue'])==tuple(lane) and str(a['External id'])==str(b['External id'])==x[7]
                and a['grid']==b['grid']==grid and a['block']==b['block']==block,'dX geometry')
            if parent=='DownDerivativeBackward':
                _ok(host40[c]==(x[7],h['ts'],h['dur'],h['tid']),'down launch record')
            for stage,evt in (('s',h),('f',v)):
                f=flow[c,stage]
                _ok(all(f[k]==evt[k] for k in ('ts','tid','pid')),'dX flow endpoint')
            threads.add((h['pid'],h['tid']))
            if last:
                _ok(int(last['args']['correlation'])<int(c) and last['ts']+last['dur']<=h['ts'],'dX host sequence')
            last=h
            t0=_ns(x[0])
            times[role]=[t0,t0+_ns(x[1])]
            grids[role]=[grid[0],block[0]]
        info=layers[l];ext=info['corr']
        _ok(info['m']==m and ext['joint']==ci['joint'],'layer producer binding')
        before='' if info['hit'] else 'r_'
        for side in ('peer','local'):
            role=side+'_p'
            x=selected[ext[before+side+'_gemm']]
            cells[role]=x;times[role]=[_ns(x[0]),_ns(x[0])+_ns(x[1])]
        cells['joint']=selected[ci['joint']];times['joint']=at['joint']
        # On confirm, plan->down, down->gate, gate->send, send->joint are registered in the 224.
        # PackedBackward consumes both producer halves and the down result. Its gradients
        # and each native SiLU segment feed the gate derivative and the joint dW kernel.
        pairs=[('down_map','gate'),('down_map','joint')] if alt else [('down_map','down')]
        pairs.extend([('down','packed'),('packed','gate'),('packed','joint')])
        produce='packed'
        pairs.extend([(side+'_p',produce)for side in ('peer','local')])
        for part in roles:
            if part.startswith('silu'):
                pairs.extend([(produce,part),(part,'gate'),(part,'joint')])
        _ok(all(int(cells[a][6])<int(cells[b][6])for a,b in pairs),'consumer issue order')
        gaps={a+'__'+b:times[b][0]-times[a][1]for a,b in pairs}
        _ok(len(gaps)==(7 if alt else 6)+3*sum(k.startswith('silu')for k in roles),'consumer coverage')
        rows.append(dict(layer=l,m=m,corr={k:e[6]for k,e in cells.items()},at_ns=times,grids=grids,gaps_ns=gaps))
        all_gaps.extend(gaps.values())
    _ok(len(threads)==1 and len(rows)==45,'dX thread')
    return dict(pieces=sum(sum(k.startswith('silu') for k in v['corr'])for v in rows),added=len(all_gaps),negative=sum(v<0 for v in all_gaps),min_ns=min(all_gaps),rows=rows)




def _storage73(t,rank,slot,raw,trained,data,row):
    """Partial V replay and saved FA: original CIDs, raw parents and unadjusted signed edges."""
    arm,_=identity76(slot)
    combined=slot in ('Cfirst',)
    N=262144
    stream,queue=row['wire43']['roles']['index']
    extra=('_pair75.kd','_order73.kd','_map73.kd','_one75.kd','_combine75.kd')
    extra+=('_save73.kd','_load73.kd','_local73.kd')
    banned=()
    dims={}
    kernels=[x for x in t['events'] if x[3]=='kernel']
    indexed={x[6]:x for x in kernels}
    _ok(len(kernels)==len(indexed) and len(trained)==44 and arm in ('winner','confirm'),'storage input')
    grids={}
    for i,g,b in t['source_grids']:
        e=t['events'][i]
        _ok(e[3]=='kernel' and e[6] not in grids,'source grids')
        grids[e[6]]=g,b
    threads={}
    for c,ext,ts,dur,tid in t['source_host']:
        _ok(c not in threads,'host duplicate')
        threads[c]=[ext,ts,dur,tid]
    fw='mv.step/mv.forward/'
    re='autograd::engine::evaluate_function: _TokenReturnBackward/_TokenReturnBackward/'
    tail='/FlashAttnSplit/FlashAttnFunc/flash_attn::_flash_attn_forward'
    exact={}
    for x in kernels:exact.setdefault(x[5],[]).append(x)
    by_cid=lambda xs:sorted(xs,key=lambda e:int(e[6]))
    fwd=by_cid(exact.get(fw+'mv.flash.fwd'+tail,[]))
    replay=by_cid(exact.get(re+'mv.flash.replay'+tail,[]))
    soft=by_cid([x for x in exact.get(re+'Soft',[]) if x[4]=='_bf16_lookup.kd'])
    back=by_cid([x for x in exact.get('autograd::engine::evaluate_function: SoftBackward/SoftBackward',[]) if x[4]==('_active84.kd'if slot!='B1'else '_bf16_lookup.kd')])
    _ok(len(fwd)==len(back)==48 and len(soft)==45 and
        sum('flash_attn::_flash_attn_forward' in x[5] for x in kernels)==len(fwd)+len(replay) and
        len({x[4] for x in fwd+replay})==1,'original attention launches')
    seen={};owner=set();slots={};new=set();balance=0
    def bind(e,parent,g=None,b=None,source=False):
        c=e[6]
        _ok(c and e[2]==stream and e[7] and not e[8] and e[1]>0 and c not in seen,'source dispatch')
        if source:
            _ok(c in threads and grids[c]==([g,1,1],[b,1,1]),'compressed source dimensions')
        if e[4]in extra:new.add(c)
        if g is not None:dims[c]=([g,1,1],[b,1,1])
        seen[c]=(e,parent);owner.add(e[7])
    def single(path,name):
        v=[x for x in exact.get(path,[]) if x[4]==name]
        _ok(len(v)==1,'one source operation '+name)
        return v[0]
    for l,r in enumerate(trained,4):
        _ok(r['layer']==l and r['n']==65536 and r['rank']==rank%2 and len(r['recv'])==2,'layer shape')
        m=r['recv'][rank%2]
        _ok(type(m)is int and 0<=m<=N and r['exchanged']==[N-m,r['recv'][1-rank%2]],'source routing')
        active=arm=='confirm' and l>=16
        piece=active and 0<m<N
        hit=active and l>=32 and balance>=1096
        if active:
            _ok(r['piece73'] is piece and r['keep73'] is hit,'dynamic prefix')
        else:_ok('piece73' not in r and 'keep73' not in r,'control storage')
        size=(160<<20) if l<16 else (N-m if piece else N)*2048
        _ok(r['stored']==size and r['save']==('Y' if l>=16 else 'W'),'source saved bytes')
        balance+=int(piece)*(m//1024)*2-520*int(hit)
        s=slots[l]=dict(layer=l,m=m,piece=piece,keep=hit,balance=balance)
        f=fw+'mv.expert.v.fwd/mv.source.projection.%d/Projection'%l
        z=re+'mv.expert.v.replay/mv.source.projection.%d/Projection'%l
        d='autograd::engine::evaluate_function: FlashAttnSplitBackward/mv.flash.bwd/FlashAttnSplitBackward'
        split=False
        cut=(m if rank%2==0 else N-m) if split else -1
        counts=[cut,N-cut] if split else [N]
        if combined:
            _ok(r['v75']==[[i,cut,r['streams'][0]]for i in range(2+int(split))],'V dispatch receipt')
        else:_ok('v75'not in r,'unexpected V receipt')
        proj=single(f,'_pair75.kd' if split else '_source64.kd')
        bind(proj,'Projection',16896,256,True)
        nodes=dict(project=proj);pairs=[]
        if l<16:
            u=single(z,'_source64.kd')
            bind(u,'Projection',16896,256,True)
            nodes['recompute']=u
        if piece:
            tile=(((m+127)//128+38)//8)*8
            if not split:
                grid=(N-m+3)//4
                for role,path,name in [('save',f,'_save73.kd'),('load',z,'_load73.kd')]:
                    u=single(path,name)
                    bind(u,'Projection',grid,256,True)
                    nodes[role]=u
                _ok(nodes['save'][7]==proj[7],'save owner')
                pairs.extend([('project','save'),('save','load')])
            roles=['order','map','local']
            names=('_order73.kd','_map73.kd','_one75.kd' if split else '_local73.kd')
            for role,name,(g,b) in zip(roles,names,((256,256),(32,64),(tile*8,256)),strict=True):
                u=single(z,name)
                bind(u,'Projection',g,b,True)
                nodes[role]=u
            _ok(len({nodes[k][7] for k in roles})==1 and proj[7]!=nodes['order'][7],'source CPU identity')
            _ok(int(nodes['order'][6])<int(nodes['map'][6]),'V plan order')
            if not split:
                issue=[int(nodes[k][6])for k in ['project','save','order','map','load','local']]
                _ok(nodes['load'][7]==nodes['local'][7] and issue==sorted(issue),'storage sequence')
            pairs.extend([('order','local'),('map','local')])
        ids=data['dkv53'][47-l]['corr']
        parent=indexed[ids['delta']][7]
        diffs=[x for x in exact.get(d,[]) if x[4]==('_vgrad109.kd' if slot=='Cfirst' and arm=='confirm' else '_differentiate.kd') and x[7]==parent]
        _ok(len(diffs)==1,'actual V adjoint')
        diff=nodes['diff']=diffs[0]
        if slot=='Cfirst':_ok(arm=='confirm' and r['dv110']==[l,r['streams'][0],'hot',['B','_vgrad109',65536,256,64,63]],'D4 hot receipt')
        else:_ok('dv110' not in r,'D4 control')
        bind(diff,'FlashAttnSplitBackward',65536 if slot=='Cfirst' else N,256)
        def series(path,token):
            return by_cid([x for x in exact.get(path,[]) if token in x[4]])
        def value(key,e,par,g):
            nodes[key]=e
            bind(e,par,g,256,e[4]=='_combine75.kd')
        adj=[e for e in series(d+'/aten::silu_backward','silu_backward_kernel') if int(diff[6])<int(e[6])<int(ids['y'])]
        _ok(len(adj)==len(counts) and len({e[7] for e in adj})==len(adj),'dSiLU split')
        for i,(e,count) in enumerate(zip(adj,counts,strict=True)):
            value('ds'+str(i),e,'aten::silu_backward',(count+1)//2)
        for path,phase in ((f,'f'),(z,'r')):
            u=series(path+'/aten::silu','silu_kernel')
            v=by_cid([e for e in exact.get(path,[]) if e[4] in ('_aggregate_rows.kd','_combine75.kd')])
            name,k=('_aggregate_rows.kd',2) if not combined else ('_combine75.kd',1)
            _ok(len(u)==len(counts) and len({e[7] for e in u})==len(u) and len(v)==k and
                all(e[4]==name and e[7]==v[0][7]for e in v),'V activation and output')
            _ok(int(v[-1][6])<int((fwd[l] if phase=='f' else soft[47-l])[6]),'attention use')
            if phase=='f':_ok(v[0][7]==proj[7],'first projection id')
            elif piece or l<16:_ok(v[0][7]==nodes['local' if piece else 'recompute'][7],'replay projection id')
            for j,e in enumerate(v):
                value(phase+'out'+str(j),e,'Projection',65536)
            for i,(e,count) in enumerate(zip(u,counts,strict=True)):
                key=phase+'s'+str(i)
                value(key,e,'aten::silu',(count+1)//2)
                source='project'
                if phase=='r':
                    if split and rank%2==i:source='local'
                    if piece and not split:
                        source='local'
                        pairs.extend([('load',key),('load','ds0')])
                    if l<16:source='recompute'
                    g='ds'+str(i)
                    pairs.extend([(key,'diff'),('diff',g),(source,g)])
                pairs.append((source,key))
                pairs.extend((key,phase+'out'+str(j))for j in range(k))
        _ok(int(nodes['fout0'][6])<int(nodes['rs0'][6]) and int(nodes['rout0'][6])<int(diff[6]),'source phase order')
        if piece and not split:
            _ok(int(nodes['local'][6])<int(nodes['rs0'][6]),'load and local before activation')
        _ok(len(pairs)==len(set(pairs)),'duplicate dependence')
        s.update(nodes=nodes,pairs=pairs,cut=cut)
    _ok(new=={e[6]for e in kernels if e[4]in extra+banned},'partial source count')
    _ok(len(replay)==16-sum(v['keep'] for v in slots.values()),'replay census')
    it=iter(replay)
    # D4 replaces the conversion and one V adjoint. Check launch order, not timestamp sign here.
    vnodes={slots[l]['nodes']['diff'][6]for l in range(4,48)}
    _ok(len(vnodes)==44 and {str(ev['args']['correlation'])for ev in raw if ev.get('cat')=='kernel'and ev['name']=='_vgrad109.kd'}==(vnodes if slot=='Cfirst'else set()),'D4 raw census')
    seq=by_cid(kernels)
    for pos,e in enumerate(seq):
        if e[6] not in vnodes:continue
        if slot=='Cfirst':v,adjoint,bias,ds=seq[pos-1:pos+3]
        else:
            v,up,adjoint,bias,ds=seq[pos-2:pos+3]
            _ok(up[5].endswith('/aten::copy_') and up[2]==stream,'original V conversion')
        _ok(v[5]==e[5]+'/aten::sum' and bias[5]==e[5]+'/aten::add' and ds[5]==e[5]+'/aten::silu_backward'
            and all(x[2]==stream for x in (v,adjoint,bias,ds)),'V adjoint consumers')
    for l in range(47,31,-1):
        s=slots[l];n=s['nodes'];j=47-l
        att=fwd[l] if s['keep'] else next(it)
        if not s['keep']:_ok(int(n['rout0'][6])<int(att[6])<int(soft[j][6]),'real flash replay site')
        bind(att,'flash_attn::_flash_attn_forward')
        bind(soft[j],'Soft');bind(back[j],'SoftBackward')
        n.update(fa=att,soft=soft[j],back=back[j])
        for key in ('delta','k','q'):
            x=indexed[data['dkv53'][j]['corr'][key]]
            bind(x,'FlashAttnSplitBackward');n[key]=x
        s['pairs']+= [('fa',v) for v in ('soft','back','delta','k','q')]
    hip={};gpu={};cpu={};flow={}
    for ev in raw:
        cat=ev.get('cat');a=ev.get('args',{})
        c=str(a.get('correlation',''));x=str(a.get('External id',''))
        if cat=='kernel' and ev['name'] in extra+banned:
            _ok(c in new and ev['name']==seen[c][0][4],'orphan raw partial')
        if cat=='ac2g' and str(ev['id']) in seen:
            k=(str(ev['id']),ev['ph'])
            _ok(k not in flow,'partial flow')
            flow[k]=ev
        elif cat in ('cuda_runtime','kernel') and c in seen:
            d=gpu if cat=='kernel' else hip
            _ok(c not in d and ev['ph']=='X' and ev['dur']>0,'partial launch')
            d[c]=ev
        elif cat in ('cpu_op','user_annotation') and x in owner:
            _ok(x not in cpu and cat=='cpu_op','partial parent')
            cpu[x]=ev
    _ok(len(flow)==2*len(seen) and hip.keys()==gpu.keys()==seen.keys() and cpu.keys()==owner,'partial raw census')
    by_thread={}
    for c,(e,parent) in seen.items():
        h=hip[c];v=gpu[c];p=cpu[e[7]];a=v['args'];b=h['args']
        _ok(e[:5]==[v['ts'],v['dur'],a['stream'],'kernel',v['name']] and a['device']==rank and
            a['hsa_queue']==queue and str(a['External id'])==str(b['External id'])==e[7] and
            a['grid']==b['grid'] and a['block']==b['block'],'source raw device')
        _ok('LaunchKernel'in h['name'] and p['name']==parent and (p['pid'],p['tid'])==(h['pid'],h['tid']) and
            p['ts']<=h['ts'] and h['ts']+h['dur']<=p['ts']+p['dur'],'source raw parent '+parent)
        if e[4] in ('_vgrad109.kd','_differentiate.kd'):
            _ok(type(b['shared memory'])is int and b['shared memory']==(64 if e[4]=='_vgrad109.kd' else 16)
                and h['name']=='hipModuleLaunchKernel' and all(type(i)is int for t in (a,b)for k in ('grid','block')for i in t[k]),'actual V adjoint geometry')
        if c in dims:_ok(dims[c]==(a['grid'],a['block']),'projection dispatch shape')
        if c in grids:
            _ok(grids[c]==(a['grid'],a['block']) and threads[c]==[e[7],h['ts'],h['dur'],h['tid']],'source raw launch')
        if parent=='flash_attn::_flash_attn_forward':
            _ok(a['grid']==[32,64,8] and a['block']==[256,1,1],'FA original dimensions')
        for tag,y in (('s',h),('f',v)):
            _ok(all(flow[c,tag][key]==y[key] for key in ('pid','tid','ts')),'source ac2g')
        by_thread.setdefault((h['pid'],h['tid']),[]).append((int(c),h['ts'],h['dur']))
    for seq in by_thread.values():
        seq.sort()
        _ok(all(a[1]+a[2]<=b[1] for a,b in zip(seq,seq[1:])),'source actual host order')
    times=[]
    for s in slots.values():
        n=s.pop('nodes');pairs=s.pop('pairs')
        _ok(all(int(n[a][6])<int(n[b][6]) and hip[n[a][6]]['ts']+hip[n[a][6]]['dur']<=hip[n[b][6]]['ts'] for a,b in pairs),'source dependency order')
        corr={k:e[6]for k,e in n.items()}
        interval={k:[_ns(e[0]),_ns(e[0])+_ns(e[1])] for k,e in n.items()}
        gaps={a+'__'+b:interval[b][0]-interval[a][1] for a,b in pairs}
        s.update(corr=corr,at_ns=interval,gaps_ns=gaps)
        times.extend(gaps.values())
    return dict(piece=sum(s['piece'] for s in slots.values()),held=16-len(replay),balance=balance,rows=list(slots.values()),
                added=len(times),negative=sum(x<0 for x in times),min_ns=min(times))

"""Additional receipts only. Keep all original edges and signed values."""
def physicalow79(t,rank,slot,raw):
    import hashlib
    assert slot in ('B1','Cfirst') and t['rank']==rank
    def ns(x):
        assert int(x*1000)==x*1000
        return int(x*1000)
    def digest(x): return hashlib.sha256(x.encode()).hexdigest()
    rows=[];pairs=[];ids={};old='MmBackward0'
    ops=sorted([u for u in t['events'] if u[3]=='kernel' and u[2]==1],key=lambda u:int(u[6]))
    pos=[j for j,x in enumerate(ops)if x[4]==('_active84.kd'if slot!='B1'else '_bf16_lookup.kd') and x[5].endswith('/SoftBackward')]
    assert len(pos)==48
    assert sum(v[4]=='_wide_dw79.kd' for v in t['events'])==0
    assert not any(v[4] in ('_word77.kd','_ow79.kd','_sq_dw79.kd') for v in t['events'])
    for l,j in zip(range(47,2,-1),pos[:45],strict=True):
        new=False
        a,w,b,s=ops[j-3:j+1]
        assert a[5].endswith('evaluate_function: ViewBackward0/aten::add_')
        assert b[5].endswith('/'+('_Output79Backward' if new else old)+'/aten::mm')
        assert digest(b[4])=='5873a6b530ea90690efdd4c356154dce17c6f73b5deddb4d4899fe794ad8bfe8'
        if new:assert w[5].endswith('/_Output79Backward')and w[4]=='_wide_dw79.kd'
        else:
            assert w[5].endswith('/MmBackward0/aten::mm')
            assert digest(w[4])=='58b52acdb010d08448bd9065d14108b95fc7f5ef1da2d8c1ae21d132218c8b3e'
        for q,grid,block in ((a,81920,256),(w,192 if new else 256,512 if new else 256),(b,4096,256),(s,262144 if slot!="B1"else 131072,256 if slot!="B1"else 512)):
            assert q[6] not in ids and int(q[7])>0 and not q[8] and q[1]>0
            ids[q[6]]=(q,[grid,1,1],[block,1,1])
        rows.append(dict(layer=l,cid=[v[6] for v in (a,w,b,s)]))
        for direction,f,g in [('dy_ow',a,w),('dy_ox',a,b),('ow_ox_issue',w,b),('ox_soft',b,s)]:
            pairs.append((direction,f,g))
    cpu={};gpu={};hip={};flow={};ext={v[0][7] for v in ids.values()}
    for v in raw:
        cat=v.get('cat');args=v.get('args',{});cid=str(args.get('correlation',''));ex=str(args.get('External id',''))
        if cat=='kernel' and v['name']=='_wide_dw79.kd':assert cid in ids
        if cat=='cpu_op' and ex in ext:
            assert ex not in cpu;cpu[ex]=v
        if cat=='ac2g' and str(v.get('id','')) in ids:
            key=str(v['id']),v['ph']
            assert key not in flow;flow[key]=v
        if cid not in ids:continue
        if cat=='kernel':d=gpu
        elif cat=='cuda_runtime' and 'LaunchKernel' in v['name']:d=hip
        else:continue
        assert cid not in d and v['dur']>0;d[cid]=v
    assert hip.keys()==gpu.keys()==ids.keys() and ext==cpu.keys()
    assert flow.keys()=={(k,z) for k in ids for z in ('s','f')}
    for c,(v,grid,block)in ids.items():
        g,h,p=gpu[c],hip[c],cpu[v[7]]
        x,y=g['args'],h['args']
        assert v[:5]==[g['ts'],g['dur'],x['stream'],'kernel',g['name']]
        assert x['device']==rank and x['hsa_queue']==1 and str(x['External id'])==str(y['External id'])==v[7]
        assert x['grid']==y['grid']==grid and x['block']==y['block']==block
        assert p['name']==v[5].split('/')[-1] and (p['tid'],p['pid'])==(h['tid'],h['pid'])
        assert p['ts']<=h['ts'] and h['ts']+h['dur']<=p['ts']+p['dur']
        for tag,u in (('s',h),('f',g)):
            assert all(flow[c,tag][key]==u[key]for key in ('ts','pid','tid'))
    negative=0;count=0
    for tag,f,g in pairs:
        u,v=hip[f[6]],hip[g[6]]
        assert int(f[6])<int(g[6]) and u['tid']==v['tid'] and u['ts']+u['dur']<=v['ts']
        gap=ns(g[0])-ns(f[0]+f[1])
        rows[count//4][tag]=gap
        count+=1
        negative+=int(gap<0)
    assert count==180
    return dict(added=count,negative=negative,rows=rows)

"""New signature witnesses. Original source owner and v90 negative checks remain separate."""
def q79hot(t,rank,slot,raw,profile):
    import hashlib
    def H(s):return hashlib.sha256(s.encode()).hexdigest()
    assert t['rank']==rank and slot in ('B1','Cfirst') and profile in ('w','frwx')
    f='4e109b870f904abb5e4231f6e83e720406a408661e5aea5a6f82e141a40f1eb9'
    old=dict(f=f,r=f,w='362eba7bf07e0b02dc3c0a060eb1f8de2f8b19dd4fb0c81fdeac3423a50bd0a8',
             x='5873a6b530ea90690efdd4c356154dce17c6f73b5deddb4d4899fe794ad8bfe8')
    new=dict(f='_pfr79.kd',r='_pfr79.kd',w='_pw79.kd',x='_px79.kd')
    ev=sorted([x for x in t['events']if x[3]=='kernel'and x[2]==1],key=lambda x:int(x[6]))
    ids={};tags={};sites=[]
    def bind(k,l,e):
        change=False
        parent='_Projection'if k in 'fr'else'ProjectionBackward'
        if change:
            assert new[k]==e[4] and e[5].endswith('/'+parent)
            grid=dict(f=6144,r=6144,w=240,x=2048)[k]
        else:
            assert old[k]==H(e[4]) and e[5].endswith('/'+parent+'/aten::mm')
            grid=dict(f=9216,r=9216,w=480,x=2560)[k]
        assert e[6]not in ids and int(e[7])>0 and not e[8] and e[1]>0
        ids[e[6]]=e,[grid,1,1],[512 if change else 256,1,1]
        tags[k,l]=e[6]
        sites.append([k,l,e[6],change])
    proj=[v for v in ev if v[5].endswith(('/_Projection/aten::mm','/_Projection'))]
    assert len(proj)==90
    for j in range(45):
        a,b=proj[j],proj[45+j]
        assert 'mv.forward'in a[5].split('/') and '_TokenReturnBackward'in b[5].split('/')
        bind('f',3+j,a);bind('r',47-j,b)
    sums=[j for j,e in enumerate(ev)if e[4]=='_v90_sum.kd'and'mv.source.owner.' in e[5]]
    assert len(sums)==44
    for l,i in zip(range(47,3,-1),sums,strict=True):
        w,x=ev[i-4:i-2]
        assert all(f'mv.source.owner.{l}' in u[5].split('/')for u in (w,x))
        bind('w',l,w);bind('x',l,x)
    assert not any(v[4]=='_word77.kd'for v in t['events'])
    n=sum(u[-1]for u in sites)
    assert n==0
    assert n==sum(v[4]in new.values()for v in t['events'])
    cpu={};gpu={};hip={};flow={};ext={v[0][7]for v in ids.values()}
    for v in raw:
        cat=v.get('cat');args=v.get('args',{});cid=str(args.get('correlation',''));ex=str(args.get('External id',''))
        if cat=='kernel' and v['name']in new.values():assert cid in ids
        if cat=='cpu_op' and ex in ext:
            assert ex not in cpu;cpu[ex]=v
        if cat=='ac2g'and str(v.get('id',''))in ids:
            key=str(v['id']),v['ph']
            assert key not in flow;flow[key]=v
        if cid not in ids:continue
        if cat=='kernel':d=gpu
        elif cat=='cuda_runtime'and'LaunchKernel'in v['name']:d=hip
        else:continue
        assert cid not in d and v['dur']>0;d[cid]=v
    assert hip.keys()==gpu.keys()==ids.keys()and ext==cpu.keys()
    assert flow.keys()=={(k,z)for k in ids for z in ('s','f')}
    for c,(v,grid,block)in ids.items():
        g,h,p=gpu[c],hip[c],cpu[v[7]]
        x,y=g['args'],h['args']
        assert v[:5]==[g['ts'],g['dur'],x['stream'],'kernel',g['name']]
        assert x['device']==rank and x['hsa_queue']==1 and str(x['External id'])==str(y['External id'])==v[7]
        assert x['grid']==y['grid']==grid and x['block']==y['block']==block
        assert p['name']==v[5].split('/')[-1] and (p['tid'],p['pid'])==(h['tid'],h['pid'])
        assert p['ts']<=h['ts'] and h['ts']+h['dur']<=p['ts']+p['dur']
        for tag,u in (('s',h),('f',g)):
            assert all(flow[c,tag][key]==u[key]for key in ('ts','pid','tid'))
    # Preserve the existing W -> X signed test in audit.physical. Do not create duplicate edges.
    return dict(count=len(sites),changed=n,sites=sites)


def matrix80(t,rank,slot,raw,proof):
    """Match the existing owner W/X edge and add the gradient producers and shared weight pack."""
    main=sorted((v for v in t['events']if v[3]=='kernel'and v[2]==1),key=lambda v:int(v[6]))
    ev={v[6]:v for v in main}
    rope=[v for v in main if v[4]=='_rope_pack_bwd.kd']
    assert len(rope)==48 and len(ev)==len(main)
    o=proof['ow79'];q=proof['q79']
    assert q['count']==178 and q['changed']==0
    assert o['added']==180 and [x['layer']for x in o['rows']]==list(range(47,2,-1))
    pw={(l,part):cid for part,l,cid,new in q['sites']}
    old={l:ids for l,tag,ids,_,_ in proof['binding68']if tag=='owner'}
    assert len(pw)==178 and len(old)==44
    rows=[];pairs=[];ids={}
    for item in o['rows']:
        l=item['layer'];ow=item['cid'][1]
        scope=f'mv.fsdpsite.shared_RS/FSDP::post_backward_reduce (layers.{l})/fsdp::chunk_cat_mixed_dtype'
        pack,=[v for v in main if v[5]==scope and 'chunk_cat_cuda_kernel<float, c10::BFloat16>'in v[4]]
        assert not pack[8]and pack[6] not in ids
        ids[pack[6]]=([9863,8,1],[128,1,1])
        row=dict(layer=l,ow=ow,shared=pack[6]);rows.append(row)
        pairs.append((row,'ow_shared',ow,pack[6]))
        if l>3:
            r=rope[47-l];w=pw[l,'w']
            assert old[l][-5:-3]==[w,pw[l,'x']] and r[5].endswith('/RotaryBackward')and not r[8]and r[6]not in ids
            ids[r[6]]=([65536,5 if slot!='B1' else 9,1],[256,1,1])
            row.update(rope=r[6],pw=w)
            pairs.extend([(row,'rope_pw',r[6],w),(row,'pw_shared',w,pack[6])])
    keys={c for _,_,a,b in pairs for c in (a,b)}
    assert len(keys)==178 and len(ids)==89 and len(pairs)==133
    api={};gpu={};cpu={};flows={};ext={ev[c][7]for c in ids}
    for e in raw:
        cat=e.get('cat');a=e.get('args',{});cid=str(a.get('correlation',''));ex=str(a.get('External id',''))
        if cat=='cpu_op' and ex in ext:
            assert ex not in cpu;cpu[ex]=e
        if cat=='ac2g' and str(e.get('id','')) in ids:
            key=(str(e['id']),e['ph']);assert key not in flows;flows[key]=e
        if cid not in keys:continue
        if cat=='cuda_runtime' and 'LaunchKernel'in e['name']:d=api
        elif cat=='kernel':d=gpu
        else:continue
        assert cid not in d and e['dur']>0;d[cid]=e
    assert gpu.keys()==api.keys()==keys and cpu.keys()==ext and flows.keys()=={(c,k)for c in ids for k in ('s','f')}
    for c,(grid,block)in ids.items():
        v=ev[c];g,h,p=gpu[c],api[c],cpu[v[7]]
        x,y=g['args'],h['args']
        assert v[:5]==[g['ts'],g['dur'],x['stream'],'kernel',g['name']]
        assert x['device']==rank and x['hsa_queue']==1 and str(x['External id'])==str(y['External id'])==v[7]
        assert x['grid']==y['grid']==grid and x['block']==y['block']==block
        assert p['name']==v[5].split('/')[-1] and (p['tid'],p['pid'])==(h['tid'],h['pid'])
        assert p['ts']<=h['ts'] and h['ts']+h['dur']<=p['ts']+p['dur']
        for tag,u in (('s',h),('f',g)):
            assert all(flows[c,tag][key]==u[key]for key in ('ts','pid','tid'))
    n=0
    for row,tag,a,b in pairs:
        u,v=api[a],api[b]
        assert int(a)<int(b) and (u['pid'],u['tid'])==(v['pid'],v['tid']) and u['ts']+u['dur']<=v['ts']
        gap=_ns(ev[b][0]-ev[a][0]-ev[a][1])
        row[tag]=gap;n+=int(gap<0)
    return dict(added=180+len(pairs),negative=o['negative']+n,extra_negative=n,rows=rows)


def _pg81(t,rank,slot,raw,row):
    """Reconstruct all 952 calls on original launch IDs. No grid inferred from requested options."""
    import collections,hashlib,re
    def digest(obj):
        return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    kernels={int(e[6]):e for e in t['events']if e[3]=='kernel'and e[4].startswith('ncclDevKernel')}
    _ok(len(kernels)==952 and all(not e[8] for e in kernels.values()),'952 actual comms')
    gpu={};api={};flow={}
    for w in raw:
        a=w.get('args',{});c=a.get('correlation')
        if w.get('cat')=='ac2g'and int(w.get('id',-1))in kernels:
            k=(int(w['id']),w['ph'])
            _ok(k not in flow,'communication flow duplicate')
            flow[k]=w
        if c not in kernels:continue
        if w['cat']=='kernel':target=gpu
        elif w['cat']=='cuda_runtime' and 'LaunchKernel'in w['name']:target=api
        else:continue
        _ok(c not in target,'communication launch duplicate')
        target[c]=w
    _ok(gpu.keys()==api.keys()==kernels.keys() and set(flow)=={(c,k)for c in gpu for k in ('s','f')},'communication flow')
    wire=row['wire43'];roles=wire['roles'];lane=list(roles['first'])
    _ok(lane==list(roles['second']) and lane[1]!=roles['index'][1],'separate engines')
    matched=[];other=[];cpu=[];identities=set();checks=collections.Counter();allpg=set()
    for c,e in sorted(kernels.items()):
        g=gpu[c];p=api[c];a=g['args'];b=p['args']
        _ok(g['ts']==e[0] and g['dur']==e[1]>0 and e[4]==g['name'] and a['device']==rank and
            a['stream']==e[2] and a['hsa_queue']==lane[1] and a['grid']==b['grid'] and a['block']==b['block']
            and str(a['External id'])==e[7]==str(b['External id']),'communication launch join')
        for ph,task in (('s',p),('f',g)):
            _ok(all(flow[c,ph][k]==task[k]for k in ('ts','tid','pid')),'dispatch flow point')
        pg=a['Process Group Name'];ranks=json.loads(a['Process Group Ranks']);key=a['Collective name']
        _ok(type(pg)is str and pg and rank in ranks and len(set(ranks))==len(ranks)==a['Group size'] and
            type(a['Seq'])is int and type(a['Comms Id'])is int,'communication identity')
        m=re.search(r'mv\.comm\.epcomm\.(ag_x|rs_output|rs_x)/mv\.relay\.(first|second)\.(\d+)\.(\d+)\.8/',e[5])
        if not m:
            _ok('mv.relay.'not in e[5]and e[2]!=lane[0],'non-relay isolated')
            allpg.add(pg)
            other.append([key,pg,ranks,e[2],a['hsa_queue'],a['dtype'],a['block'],a['grid'],e[4],a['In msg nelems'],
                a['Out msg nelems'],a['In split size'],a['Out split size']])
            continue
        grid=a['grid'][0];f,x,ix,width=m.groups();ix=int(ix);width=int(width)
        _ok(a['grid']==[grid,1,1] and type(grid)is int and grid>0 and a['block']==[256,1,1] and
            ranks==list(range(8))and key=='all_to_allv'and [e[2],a['hsa_queue']]==lane,'relay launch identity')
        _ok(a['In msg nelems']==a['Out msg nelems']==65536*width and a['dtype']==('BFloat16' if f=='ag_x'else'Float') and
            a['In split size']==a['Out split size']=='[]'and width==(1024 if f=='rs_output' and ix==1 else 2560),'relay payload')
        if f=='rs_x':_ok(int(wire['rows'][ix-1]['corr'][x])==c,'wire43 collective')
        checks[f,x]+=1
        _ok(checks[f,x]==ix,'relay order')
        identities.add(pg)
        cpu.append((_ns(p['ts']),_ns(p['ts'])+_ns(p['dur']),p['pid'],p['tid']))
        matched.append([f,x,ix,width,c,a['Seq'],a['Comms Id'],grid,e[4]])
    _ok(len(other)==678 and len(identities)==1 and not identities&allpg,'other groups')
    _ok(checks=={(f,b):n for f,n in [('ag_x',46),('rs_output',46),('rs_x',45)]for b in ('first','second')},'all 274')
    _ok(all(p[1]<=q[0]for p,q in zip(cpu,cpu[1:])) and all(x[2:]==y[2:]for x,y in zip(cpu[::2],cpu[1::2])),'host order')
    _ok(all(q[5]==p[5]+1 for p,q in zip(matched,matched[1:])) and len({(next(iter(identities)),x[5])for x in matched})==274,'sequence')
    _ok(all(x[0]==y[0]and x[1]=='first'and y[1]=='second'and x[2:4]==y[2:4]for x,y in zip(matched[::2],matched[1::2])),'hop order')
    return dict(group=next(iter(identities)),lane=lane,other=sorted(allpg),other_hash=digest(sorted(other)),
        other_count=len(other),all_ranks=digest([x[:4]+x[5:]for x in matched]),placement=digest([x[:4]+x[8:]for x in matched]),
        rows=[x[4:8]for x in matched],hosts=sorted(collections.Counter(x[3]for x in cpu).values()),
        grids=sorted([list(e)for e in collections.Counter(x[7] for x in matched).items()]))

def matched81(reports,folder):
    """Original physical results have already been assembled. Preserve them on any mechanism failure."""
    rows=[]
    try:
        for slot in ('B1','Cfirst'):
            q=[v['provider49']['pg81'] for v in reports[slot]]
            _ok(len(q)==8 and len({(x['group'],x['all_ranks'])for x in q})==1,'team signature '+slot)
        for rank in range(8):
            b,z=(reports[k][rank]['provider49']['pg81']for k in ('B1','Cfirst'))
            _ok(b['group']==z['group']=='7','Original PG7 only')
            _ok(b['other_hash']==z['other_hash'] and b['other']==z['other'] and
                b['placement']==z['placement'],'non-relay or relay identity changed')
            ix=[reports[k][rank]['provider49']['index86'] for k in ('B1','Cfirst')]
            _ok([r['active'] for r in ix]==[False,True],'activation role')
            _ok(len({r['original'] for r in ix})==len({r['others'] for r in ix})==len({r['ep'] for r in ix})==1,'unchanged 952 and 678 after declared permutation')
            _ok(ix[0]['issued']!=ix[1]['issued'],'sole cross-PG change')
            _ok(b['lane']==z['lane'],'original stream or HSA changed')
            for row,first in ((b,17191),(z,30691)):
                _ok([v[1]for v in row['rows']]==list(range(first,first+274)),'team8 sequence range')
            _ok(b['grids']==z['grids']==[[64,274]],'original team8 grid changed')
            rows.append([rank,b['group'],z['group'],b['grids'],z['grids'],z['other_hash']])
        return dict(verified=True,ranks=rows)
    except Exception as exc:
        return dict(verified=False,ranks=rows,kind=type(exc).__name__,detail=str(exc)[:512])


_COLD84=('_multiply84.kd', '_decode84.kd', '_estimate84.kd', '_raw84.kd', '_bitmap84.kd', '_proof84.kd', '_compare84.kd', '_round84b.kd', '_handoff84.kd', '_seed84.kd', '_painted84.kd', '_witness84.kd', '_prefix84.kd', '_prefix85.kd', '_seedproof84.kd', '_against84.kd', '_anti84.kd', '_cold118.kd', '_stage118.kd', '_table118.kd')
def _bind84(rank,q,events,rows,slot,skipped=0):
    from collections import Counter
    changed=slot!='B1'
    # rows in true backward input order, layer 47 -> 3. No use of historical M as a template in new runs.
    assert len(rows)==45 and all(type(m)is int and 0<m<=1048576 for m in rows)
    ks=sorted((e for e in q if e[2]==1 and e[3]=='kernel'),key=lambda e:int(e[6]))
    before=[i for i,e in enumerate(ks)if e[4]in ('_bf16_lookup.kd','_active84.kd')and e[5].endswith(('PackedBackward','SoftBackward'))]
    assert len(before)==141
    allowed={'_active84.kd','_rope_pack_bwd.kd','_bf16_lookup.kd'}
    assert not any(x[4] in _COLD84 for x in q)
    # Signed source-to-consumer links remain in CID issue order even when timestamps cross.
    assert len({e[6] for e in ks})==len(ks)
    assert len([e for e in q if e[4]in allowed and e[2]!=1])==0
    assert sum(e[4]=='_bf16_lookup.kd'for e in q)==378-141*changed-skipped
    assert sum(e[4]=='_active84.kd'for e in q)==141*changed
    assert sum(e[4]=='_rope_pack_bwd.kd'for e in q)==48
    assert sum(e[3]=='kernel'and e[5].endswith(('SoftBackward/aten::softplus_backward','PackedBackward/aten::silu_backward')) for e in q)==sum(1+(2*((m-1)*1536+767)>=2**31)for m in rows)*(not changed)+96*(not changed)
    need={};ext=set();pairs=[];pieces=Counter()
    def bind(i,g=None,b=None):
        e=ks[i]
        assert e[6] and e[7] and e[1]>0 and not e[8] and e[6] not in need
        need[e[6]]=(e,g,b);ext.add(e[7])
    def mm(i):return ks[i][4].startswith('Cijk_A') and ks[i][5].endswith('/aten::mm')
    def link(a,b,role):
        assert a<b
        pairs.append((layer,role,ks[a][6],ks[b][6]))
    z=0
    for layer in range(47,-1,-1):
        for role in (('shared','wide','soft') if layer>=3 else ('shared','soft')):
            i=before[z];z+=1;soft=role=='soft'
            m=rows[47-layer] if role=='wide'else 65536
            w=4096 if soft else 768 if layer>=3 else 6144
            old=not changed
            assert ks[i][4]==('_bf16_lookup.kd' if old else '_active84.kd')
            assert ks[i][5].endswith('/SoftBackward'if soft else '/PackedBackward')
            bind(i,[(m*w+(2047 if soft and old else 1023))//(2048 if soft and old else 1024),1,1],512 if soft and old else 256)
            bind(i-1);link(i-1,i,role+'-input')
            k=i+1;producer=[i]
            if old:
                parts=(m//2,m-m//2)if role=='wide'and 2*((m-1)*1536+767)>=2**31 else(m,)
                for n in parts:
                    assert ks[k][5]==ks[i][5]+('/aten::softplus_backward'if soft else '/aten::silu_backward')
                    bind(k,[(n*w+1023)//1024,1,1],128)
                    link(i,k,role+'-internal')
                    producer.append(k);k+=1
            if soft:
                assert mm(i-1) and ks[k][4]=='_delta128.kd'
                rp,=[p for p in range(k,min(len(ks),k+30))if ks[p][4]=='_rope_pack_bwd.kd']
                mms=[p for p in range(rp+1,min(len(ks),rp+18))if mm(p)]
                w1,x1=mms[:2]
                suffix='mv.source.owner.'+str(layer)+'/ProjectionBackward/aten::mm'if layer>=4 else 'mv.expert.v.bwd/OverlapGroupedGemmBackward/aten::mm'if layer==3 else 'MmBackward0/aten::mm'
                assert ks[w1][5].endswith(suffix)and ks[x1][5].endswith(suffix)
                bind(k,[131072,1,1],256);bind(rp,[65536,9 if old else 5,1],256)
                link(i,k,'soft-delta')
                # Existing native->rope tail copy vs shared storage single handoff to front-5 writer.
                link(producer[-1],rp,'soft-rope-boundary')
                for a,tag in ((w1,'pw'),(x1,'px')):
                    bind(a)
                    link(producer[-1],a,'soft-'+tag)
                    link(rp,a,'rope-'+tag)
            else:
                if role=='wide':
                    assert ks[i-1][4]==('_down_mm.kd' if slot=='B1' else '_wide77.kd') and ks[k][4]=='_segment_map.kd' and ks[k+1][4]==('_gate_dx.kd')
                    j,=[n for n in range(k,k+8)if ks[n][4]==('_j62.kd' if slot=='Cfirst' else '_joint192.kd')]
                    consumers=[(k+1,'gate'),(j,'joint')]
                else:
                    assert mm(i-1)
                    order=[v for v in range(k,k+40)if mm(v)]
                    consumers=[(order[0],'dw'),(order[1],'dx')]
                    assert 'Ailk_Bjlk'in ks[order[0]][4] and 'Ailk_Bljk'in ks[order[1]][4]
                for b,tag in consumers:
                    bind(b)
                    for a in producer:link(a,b,role+'-'+tag)
            pieces[role]+=len(producer)-1
    cpu={};api={};gpu={};flow={}
    for e in events:
        kind=e.get('cat');a=e.get('args',{});c=str(a.get('correlation',''));x=str(a.get('External id',''))
        if kind=='kernel' and e['name'] in _COLD84:raise ValueError('cold-only kernel in raw capture')
        if kind=='kernel' and e['name'] in ('_active84.kd','_rope_pack_bwd.kd'):
            assert c in need and e['name']==need[c][0][4]
        if kind in ('kernel','cuda_runtime')and c in need:
            dst=gpu if kind=='kernel'else api
            assert c not in dst and e['ph']=='X'and e['dur']>0
            dst[c]=e
        elif kind in ('user_annotation','cpu_op')and x in ext:
            assert x not in cpu and kind=='cpu_op'
            cpu[x]=e
        elif kind=='ac2g' and str(e['id'])in need:
            k=str(e['id']),e['ph']
            assert k not in flow
            flow[k]=e
    assert api.keys()==gpu.keys()==need.keys()and cpu.keys()==ext and len(flow)==2*len(need)
    tids=set();last=None
    for c in sorted(need,key=int):
        e,g,b=need[c];v=gpu[c];a=api[c];u=cpu[e[7]];ga=v['args'];ha=a['args']
        assert e[:5]==[v['ts'],v['dur'],1,'kernel',v['name']]
        assert (ga['stream'],ga['hsa_queue'],ga['device'])==(1,1,rank)
        assert str(ga['External id'])==str(ha['External id'])==e[7]
        assert ga['grid']==ha['grid']and ga['block']==ha['block']
        assert g is None or (ga['grid']==g and ga['block']==[b,1,1]),(rank,c,g,b,ga['grid'],ga['block'])
        assert 'LaunchKernel'in a['name'] and u['name']==next(x for x in reversed(e[5].split('/'))if not x.startswith('mv.')),(c,e[5],a['name'],u['name'])
        assert (a['pid'],a['tid'])==(u['pid'],u['tid'])and u['ts']<=a['ts'] and a['ts']+a['dur']<=u['ts']+u['dur']
        for tag,m in (('s',a),('f',v)):assert all(m[k]==flow[c,tag][k]for k in ('ts','pid','tid'))
        assert last is None or last<=a['ts']
        tids.add(a['tid']);last=a['ts']+a['dur']
    assert len(tids)==1
    assert len(set((c,d)for l,kind,c,d in pairs))==len(pairs)
    gaps=[]
    for l,kind,c,d in pairs:
        a=gpu[c];b=gpu[d]
        v=(b['ts']-a['ts']-a['dur'])*1000
        assert int(v)==v
        gaps.append([l,kind,c,d,int(v)])
    assert len(pairs)==(615 if changed else 615+3*(pieces['wide']+48)+48), len(pairs)
    return len(need),gaps,dict(pieces)

def activity84(peer,slot,rank,stream,rows):
    h=peer['act84']
    if slot=='B1':
        assert h is None and peer['lookup53']==dict(soft_f=96,silu_f=141,soft_b=48,silu_b=93)
        return
    skipped=0
    assert peer['lookup53']==dict(soft_f=96,silu_f=141-skipped)
    assert h['event']=='counts84' and h['mode']=='resident' and h['verify'] is False
    assert h['stream']==stream and h['rank']==rank and all(type(h[a]) is int for a in ('rank','stream'))
    assert h['counts']==dict(packed=93,soft=48,rope=48,before=45,after=45) and all(type(k)is int for k in h['counts'].values())
    records=h['rows']
    assert len(records)==279
    assert all(type(v)is list and len(v)==4 and all(type(v[k])is int for k in (0,2,3)) for v in records)
    i=0
    for l in range(47,-1,-1):
        pre=[[l,'shared',65536,768 if l>=3 else 6144]]
        if l>=3:pre.append([l,'wide',rows[47-l],768])
        pre.append([l,'soft',65536,4096])
        assert records[i:i+len(pre)]==pre
        i+=len(pre)
        ptr=records[i][3]
        assert ptr>0 and ptr%16==0
        for step in (('rope','before-mm','after-mm') if l>=3 else ('rope',)):
            assert records[i]==[l,step,65536,ptr]
            i+=1
    assert i==len(records)

def activation84(t,rank,slot,raw,peer,stream,proof):
    # Use full CID pairs to avoid double counting existing FFN and projection edges.
    assert slot in ('B1','Cfirst') and peer['rank']==rank and peer['slot']==slot and peer['name']=='capture'
    rows=peer['f_dx']['capture_rows']
    assert rows==[v['m'] for v in proof['dx72']['rows']]
    assert peer['qkg']==dict(projection=90,tap=45,preview=45,consume=45)
    activity84(peer,slot,rank,stream,rows)
    skipped=0
    launches,spans,pieces=_bind84(rank,t['events'],raw,rows,slot,skipped)
    prior={}
    def old(lab,layer,x,y,d):
        assert (x,y) not in prior
        prior[x,y]=(layer,lab,d)
    for v in proof['dx72']['rows']:
        l=v['layer'];c=v['corr']
        for tag,d in v['gaps_ns'].items():
            a,b=tag.split('__')
            role=('wide-input' if tag=='down__packed' else 'wide-internal' if b.startswith('silu')
                else 'wide-'+b if a=='packed' or a.startswith('silu') else None)
            if role:old(role,l,c[a],c[b],d)
    for v in proof['ow79']['rows']:
        old('soft-input',v['layer'],*v['cid'][2:4],v['ox_soft'])
    for v in proof['mat80']['rows']:
        if v['layer']>3:old('rope-pw',v['layer'],v['rope'],v['pw'],v['rope_pw'])
    assert pieces.get('wide',0)==proof['dx72']['pieces']
    assert len(prior)==224+3*proof['dx72']['pieces']
    extra=[]
    for row in spans:
        l,tag,x,y,d=row
        shared=tag.startswith('wide-') or (tag=='soft-input' and l>=3) or (tag=='rope-pw' and l>=4)
        if shared:
            assert prior.pop((x,y))==(l,tag,d)
        else:
            assert (x,y)not in prior
            extra.append(row)
    assert not prior and len(extra)==(391 if slot!='B1'else 583)
    return dict(launches=launches,pieces=pieces,seen=len(spans),overlap=len(spans)-len(extra),
                added=len(extra),negative=sum(z[-1]<0 for z in extra),min_ns=min(z[-1] for z in extra),rows=extra)


def joint87(t,peer,stream,slot,row):
    # CPU/GPU identities and signed gaps are checked by launch59, wire43 and kernels.
    # Register the join against the very same IDs. No double counting.
    grid=6000
    assert peer['slot']==slot and slot in ('B1','Cfirst') and peer['name']=='capture'
    target='_j62.kd' if slot=='Cfirst' else '_joint192.kd'
    expect=[[l,m,stream,grid]for l,m,_,_ in reversed(peer['heavy']['layers'])]
    got=peer['joint87']
    assert type(got)is list and got==expect and all(type(v)is int for z in got for v in z)
    ev=t['events']
    assert not any(e[4].startswith('_jword87') for e in ev)
    census=[n for n,e in enumerate(ev)if e[4]in ('_j62.kd','_j3a.kd','_joint192.kd','_joint87.kd','_dw16_plan.kd')]
    extra=peer['j99']
    assert type(extra)is list and len(extra)==45*int(slot=='Cfirst')
    for receipt,role in zip(extra,expect if slot=='Cfirst' else [],strict=True):
        assert type(receipt)is list and len(receipt)==7 and all(type(v)is int for v in receipt)
        mask=receipt[-1]
        assert receipt[:6]==role+[512,90112] and 112<=mask<=127
        # A storage may be wider than its view. Only the opposite is impossible.
        assert all(not(mask>>bit&1) or role[1]*width<1<<31 for bit,width in enumerate((3072,5120,1536,5120)))
    dg=t['dw16_grids']
    assert [z[0]for z in dg]==census and len(dg)==90
    out=[]
    for i,(e,w,g) in enumerate(zip(expect,row['wire43']['rows'],row['plan_to_joint'],strict=True)):
        l,m,_,_=e
        assert 47-i==l==w['layer']==g['layer'] and m==w['local']+w['other']
        c=w['corr']
        for j,(role,name,n,b)in enumerate((('plan','_dw16_plan.kd',50,64),('joint',target,grid,512))):
            k,gs,bs=dg[2*i+j]
            assert gs==[n,1,1] and bs==[b,1,1] and all(type(v)is int for v in (k,*gs,*bs))
            assert ev[k][4]==name and int(ev[k][6])==int(c[role])==g[role+'_id']
        assert w['plan_joint_ns']==g['ns']
        at=w['at_ns']
        gap=at['pack'][0]-max(at['joint'][1],at['score'][1])
        assert gap==min(w['gaps_ns'][x+'_pack']for x in ('joint','score'))
        out.append([*e,int(c['plan']),int(c['joint']),int(c['score']),int(c['pack']),gap])
    return dict(grid=grid,rows=out,j99=extra)

def direct88(t,raw,row,peer,trained,data):
    """Verify the backward calling chain on the actual hop CIDs. API names and IDs
    establish the handoff pattern. HIP event handles are not present in this trace."""
    from bisect import bisect_left,bisect_right
    from collections import defaultdict
    rank=t['rank'];slot=peer['slot'];early=False
    streams,={tuple(item['streams'])for item in trained}
    assert len(set(streams))==2 and all(type(v)is int for v in streams)
    group=data['pg81']['group'];ep=data['index86']['ep']
    assert group=='7'and ep!=group
    expected=[[l,65536,*streams,ep,group]for l in range(47,2,-1)] if early else []
    receipt=peer['early88']
    assert receipt==expected and type(receipt)is list and all(type(z)is list and all(type(v)is int for v in z[:4])and all(type(v)is str for v in z[4:]) for z in receipt)
    roles=('send','first','flip','second','add','score','plan','joint','pack')
    info=row['wire43'];feed=info['rows'];assert len(feed)==45
    cids={int(w['corr'][k])for w in feed for k in roles}
    assert len(cids)==45*len(roles)
    pre='hipEventRecordWithFlags';post='hipEventRecord';wait='hipStreamWaitEvent'
    groups=defaultdict(dict);api={};ops={};seq={}
    for v in raw:
        cat=v.get('cat');a=v.get('args',{});i=a.get('correlation');e=a.get('External id')
        if cat=='cuda_runtime':
            if i in cids or v['name']in (pre,post,wait,'hipEventSynchronize','hipStreamSynchronize','hipDeviceSynchronize'):
                assert type(i)is int and i not in api
                api[i]=v
                groups[v['pid'],v['tid']][i]=v
        elif cat=='cpu_op' and v['name']=='record_param_comms' and a.get('Process Group Name')==group:
            id=a['Seq'],a['Collective name']
            assert id not in ops
            ops[id]=v
        elif cat=='kernel' and i in cids and a.get('Process Group Name')==group:
            assert i not in seq
            seq[i]=a
    assert len(seq)==90 and len(ops)==548 and cids<=api.keys()
    indexed={k:sorted(v) for k,v in groups.items()}
    compact={int(i):(name,str(e),tid,x,y)for x,y,name,i,e,_,tid in t['host_calls']if i and int(i)in api}
    def lo(h):return _ns(h['ts'])
    def hi(h):return lo(h)+_ns(h['dur'])
    def outer(h):return h['args']['External id']
    found=[];touched=set()
    for i,w in enumerate(feed):
        l=w['layer'];assert l==47-i
        c={k:int(w['corr'][k]) for k in roles}
        host,={(api[x]['pid'],api[x]['tid'])for x in c.values()}
        ids=indexed[host];e={k:outer(api[x])for k,x in c.items()}
        def interval(left,right):
            a,b=c[left],c[right]
            sub=ids[bisect_right(ids,a):bisect_left(ids,b)]
            chain=[a]+sub+[b]
            assert a<b and all(hi(api[x])<=lo(api[y])for x,y in zip(chain,chain[1:]))
            return sub
        spans={}
        for tag,left,right in (('first','send','flip'),('second','flip','add')):
            before,after=interval(left,tag),interval(tag,right)
            call=c[tag];arg=seq[call];n=arg['Seq']
            assert n=={'B1':17191,'Cfirst':30691}[slot]+184+2*i+int(tag=='second')
            a,b=ops[n,'all_to_allv'],ops[n,'wait']
            assert all((v['pid'],v['tid'])==host and v['args']['Rank']==rank for v in (a,b))
            assert outer(a)==e[tag]==arg['External id']!=outer(b)
            assert all(a['args'][k]==arg[k]for k in ('Collective name','Process Group Name','Process Group Ranks','Group size','In msg nelems','Out msg nelems','dtype','In split size','Out split size','Seq','Comms Id'))
            assert a['args']['Is asynchronized op']is True and b['args']['Is asynchronized op']is False
            hop=tag=='first'and not early
            assert [api[x]['name']for x in before]==[pre,wait]*(1+int(hop))
            assert [api[x]['name']for x in after]==[pre,post,wait]
            assert [outer(api[x])for x in before]==[e[left]]*(2*int(hop))+[e[tag]]*2
            assert [outer(api[x])for x in after]==[e[tag],e[tag],outer(b)]
            assert hi(api[c[left]])<=lo(a)<=lo(api[before[-2]]) and hi(api[after[1]])<=hi(a)<=lo(b)<=lo(api[after[2]]) and hi(api[after[2]])<=hi(b)<=lo(api[c[right]])
            if hop:assert hi(api[before[1]])<=lo(a)
            for x in [*before,call,*after]:
                v=api[x]
                assert x not in touched and compact[x]==(v['name'],str(outer(v)),v['tid'],v['ts'],v['dur'])
                touched.add(x)
            spans[tag]=[n,outer(a),outer(b),before,call,after,lo(a),hi(a),lo(b),hi(b)]
        assert hi(api[c['score']])<=lo(api[c['plan']])<=lo(api[c['joint']])
        at=w['at_ns'];g=w['gaps_ns']
        assert at['first'][0]-at['send'][1]==g['send_first']
        assert at['pack'][0]-max(at['score'][1],at['joint'][1])==min(g['joint_pack'],g['score_pack'])
        found.append(dict(layer=l,hop=spans,api_first_lead=lo(api[c['joint']])-hi(api[c['first']]),device_first_lag=at['first'][0]-at['joint'][0]))
    assert len(touched)==45*(12 if early else 14)
    return dict(active=early,api_count=len(touched),rows=found)


def signature89(peer,stream,slot,rank,trained,ids107):
    # Verify all dispatched roles against the original hit decisions, source order
    # and torch stream. Actual raw symbols and grids are proved independently.
    assert type(stream)is int and slot==peer['slot'] and rank==peer['rank'] and peer['name']=='capture'
    k,g,f,v=[peer[tag]for tag in ('k89','g89','f89','v92')]
    assert all(type(rows)is list and all(type(z)is list and all(type(x)is int for x in z)for z in rows) for rows in (k,g,f,v))
    if slot=='B1':
        assert k==g==f==v==[]
        return
    assert slot in ('Cfirst',) and len(trained)==44
    assert v==[[l,sum(trained[l-4]['recv']),stream,2560]for l in range(47,3,-1)]
    assert f==[]
    assert k==[[l,ids107[47-l],stream]for l in range(47,3,-1)] and g==[]


def expert112(t,rank,slot,raw):
    """Bind actual HIP and device activities. Preserve the original dependency denominator."""
    import hashlib
    assert slot in ('B1','Cfirst') and rank==t['rank'] and rank in range(8)
    early=slot=='Cfirst'
    scope='mv.fsdpsite.shared_RS/mv.ep.half/aten::_foreach_mul_' if early else 'mv.step/mv.clip/aten::_foreach_mul_'
    events=t['events']
    def scalar(s):return 'BinaryOpScalarFunctor<float'in s and 'std::multiplies<float>'in s
    e=[v for v in events if scalar(v[4])]
    assert len(e)==204 and all(v[5]==scope for v in e)
    assert sum('mv.ep.half'in v[5]for v in events)==204*int(early)
    sym,={v[4] for v in e}
    assert hashlib.sha256(sym.encode()).hexdigest()=='9415a108814ba442c9d018328b53f0567d6447feff112565fc4ee244d981ae41'
    norm=[v for v in events if v[5].endswith('_foreach_norm')]
    assert len(norm)==226 and all(v[5]=='mv.step/mv.clip/aten::_foreach_norm'for v in norm)
    normal,={v[2] for v in norm}
    stream,={v[2] for v in e};ext,={v[7]for v in e}
    assert (stream!=normal)==early and ext
    rs=[v for v in events if 'ncclDevKernel'in v[4] and '_RS/'in v[5]]
    assert len(rs)==140
    ex=[v for v in rs if 'expert_RS/'in v[5]];sh=[v for v in rs if 'shared_RS/'in v[5]]
    assert len(ex)==90 and len(sh)==50
    pick={v[6]:v for v in e+rs+norm}
    assert len(pick)==570
    h2d=[v for v in events if v[5]=='mv.step/mv.clip/aten::to/aten::_to_copy/aten::copy_' and v[4]=='Memcpy HtoD (Host -> Device)'and v[2]==normal]
    assert h2d
    for v in h2d:assert v[6]not in pick;pick[v[6]]=v
    assert all(c and v[7]and not v[8] and v[1]>0 for c,v in pick.items())
    def lo(z):return _ns(z['ts'])
    def hi(z):return _ns(z['ts']+z['dur'])
    def pid(z):return (z['pid'],z['tid'])
    def inner(v,z):return pid(v)==pid(z)and lo(v)<=lo(z)and hi(z)<=hi(v)
    def enter(v):return _ns(v[0])
    def leave(v):return _ns(v[0]+v[1])
    def gap(a,b):return enter(b)-leave(a)
    gpu={};api={};arrow={};parents=[];half=[];shared=[];group=[]
    eu={v[6]for v in e}
    for z in raw:
        cat=z.get('cat');a=z.get('args',{});c=str(a.get('correlation',''))
        if cat=='ac2g' and str(z['id'])in eu:
            key=str(z['id']),z['ph']
            assert key not in arrow
            arrow[key]=(pid(z),lo(z))
        if cat=='user_annotation':
            if z['name']=='mv.ep.half':half.append(z)
            if z['name']=='mv.fsdpsite.shared_RS':shared.append(z)
            if z['name'].startswith('FSDP::post_backward_reduce ('):group.append(z)
        if cat=='cpu_op'and str(a.get('External id',''))==ext:parents.append(z)
        if cat in ('kernel','gpu_memcpy','gpu_memset')and scalar(z['name']):assert c in eu
        if cat=='cuda_runtime'and 'LaunchKernel'in z['name']and str(a.get('External id',''))==ext:assert c in eu
        if c not in pick:continue
        if cat in ('kernel','gpu_memcpy'):d=gpu
        elif cat=='cuda_runtime':d=api
        else:continue
        assert c not in d and z['ph']=='X' and z['dur']>0
        d[c]=z
    assert api.keys()==gpu.keys()==pick.keys()
    assert len(parents)==1 and parents[0]['name']=='aten::_foreach_mul_' and len(half)==int(early)
    assert len(arrow)==408
    for c,v in pick.items():
        a,b=gpu[c],api[c];u=a['args'];w=b['args']
        assert (a['cat'],a['name'],lo(a),hi(a),u['stream'],str(u['External id']),str(w['External id']))==(v[3],v[4],enter(v),leave(v),v[2],v[7],v[7])
        if v[3]=='kernel':
            assert type(u['hsa_queue'])is int and u['hsa_queue']>=0 and a['pid']==u['device']==rank and a['tid']==v[2]
            assert 'LaunchKernel'in b['name'] and u['grid']==w['grid'] and u['block']==w['block']
        if c in eu:
            assert b['name']=='hipLaunchKernel' and inner(parents[0],b)
            assert w['shared memory']==0 and w['block']==[512,1,1]
            assert arrow[c,'s']==(pid(b),lo(b)) and arrow[c,'f']==(pid(a),lo(a))
    def host(v):return api[v[6]]
    def dev(v):return gpu[v[6]]['args']
    def order(v):return lo(host(v))
    for a in (e,norm,rs,ex,sh,h2d):a.sort(key=order)
    assert all(hi(host(a))<=order(b) for a,b in zip(e,e[1:]))
    assert [int(v[6])for v in e]==sorted(map(int,eu))
    assert [dev(v)['grid']for v in e]==[[320,1,1]]*203+[[65,1,1]]
    queue,={dev(v)['hsa_queue']for v in e}
    assert [dev(v)['Out msg nelems']for v in rs]==[80200000]+[73728000,20971520,5050240]*45+[10486400]*3+[80199680]
    for rows,width in ((ex,4),(sh,8)):
        for v in rows:
            d=dev(v)
            assert d['Group size']==width and d['dtype']=='Float' and d['In msg nelems']==width*d['Out msg nelems']
    assert sum(dev(v)['Out msg nelems']for v in ex)==4261478400
    assert sum(dev(v)['grid'][0]for v in e)*65536==4261478400
    post=[v for v in sh if order(v)>order(ex[-1])]
    assert len(post)==5
    first,next_=post[:2]
    hit,=[z for z in shared if inner(z,host(first))]
    owner,=[z for z in group if inner(z,hit)]
    cross=[v for v in h2d if hi(host(sh[-1]))<=order(v) and hi(host(v))<=order(norm[0])]
    assert len(cross)==1
    copy=cross[0]
    assert hi(host(ex[-1]))<=order(first) and hi(host(sh[-1]))<=order(copy)
    if early:
        assert inner(hit,half[0]) and inner(half[0],parents[0])
        assert hi(host(first))<=lo(half[0]) and hi(half[0])<=order(next_)
        assert pid(host(first))==pid(host(e[0]))==pid(host(next_))
        assert all((v[6]in eu)==('mv.ep.half'in v[5])for v in events)
    else:
        assert hi(host(sh[-1]))<=lo(parents[0]) and hi(parents[0])<=order(copy)
        assert pid(host(e[0]))==pid(host(norm[0]))
    pairs=[('expert_E',ex[-1],e[0]),('shared_E',first if early else sh[-1],e[0]),
        ('E_next',e[-1],next_ if early else copy),('E_norm',e[-1],norm[0]),('copy_norm',copy,norm[0])]
    links=[[k,a[6],b[6],gap(a,b)]for k,a,b in pairs]
    intern=[[a[6],b[6],gap(a,b)]for a,b in zip(e,e[1:])]
    gaps=[x[-1]for x in links+intern]
    return dict(early=early,rank=rank,stream=stream,queue=queue,clip_stream=normal,
        rs_stream=first[2],rs_queue=dev(first)['hsa_queue'],external=ext,first_shared_parent=owner['name'],
        host_thread=pid(host(e[0])),shared_thread=pid(host(first)),clip_thread=pid(host(norm[0])),
        issue=[v[6]for v in e],expert=[v[6]for v in ex],post=[v[6]for v in post],
        words=4261478400,first_norm=norm[0][6],last_norm=norm[-1][6],copy=copy[6],
        cpu_ns=[order(e[0]),hi(host(e[-1]))],device_ns=[enter(e[0]),leave(e[-1])],
        active_ns=sum(leave(v)-enter(v)for v in e),links=links,internal=intern,
        negative=sum(v<0 for v in gaps),minimum=min(gaps))

def rotary113(t,rank,slot,raw,storage):
    """Bind original producer, both real Q/K consumers, and all HIP and device launches.
    Projection's untouched R slice is not an output of the rotation kernel."""
    import hashlib
    assert rank==t['rank'] and slot in ('B1','Cfirst')
    new=slot=='Cfirst'
    names=('_rope_pack_fwd.kd','_rope113.kd')
    ev=t['events']
    rv=[v for v in ev if v[4] in names]
    assert len(rv)==96 and all(v[4]==names[new] for v in rv)
    main=sorted([v for v in ev if v[3]=='kernel' and v[2]==1],key=lambda v:int(v[6]))
    hashq='4e109b870f904abb5e4231f6e83e720406a408661e5aea5a6f82e141a40f1eb9'
    pairs=[];mark=None
    for i,v in enumerate(main):
        if v[4].startswith('Cijk_'):mark=v
        if v[4] in names:
            assert mark and hashlib.sha256(mark[4].encode()).hexdigest()==hashq
            assert mark[5].endswith('/aten::mm')
            pairs.append((mark,v,main[i+1]))
            mark=None
    assert len(pairs)==96
    kv=[x for x in main if x[4].startswith('_dkv_')]
    assert len(kv)==48
    store=storage['rows']
    assert [u['layer']for u in store]==list(range(4,48)) and all(type(u['keep']) is bool for u in store)
    extra={u['layer']for u in store if u['layer']>=32 and not u['keep']}
    checks=[];all_uses=[]
    def add(l,phase,role,u,v):
        assert int(u[6])<int(v[6]) and u[2]==v[2]==1
        checks.append([l,phase,role,u[6],v[6],_ns(v[0])-_ns(u[0]+u[1])])
        all_uses.extend((u,v))
    for j,(q,x,w) in enumerate(pairs):
        l=j if j<48 else 95-j
        phase='f' if j<48 else 'r'
        scope='mv.step/mv.forward/Rotary' if j<48 else 'autograd::engine::evaluate_function: '+('_TokenReturnBackward/_TokenReturnBackward/Rotary' if l>=3 else 'MmBackward0/MmBackward0/Rotary')
        assert x[5]==scope and (l<3 or q[5].endswith('/_Projection/aten::mm'))
        add(l,phase,'qkg',q,x)
        flash=w[5].endswith('/flash_attn::_flash_attn_forward')
        assert flash==(j<48 or l in extra)
        if flash:
            if l>=32 and (j>=48 or store[l-4]['keep']):assert w[6]==store[l-4]['corr']['fa']
            add(l,phase,'flash',x,w)
        else:
            assert j>=48 and w[4]=='_bf16_lookup.kd' and w[5].endswith('/Soft')
        if j>=48:
            k=kv[j-48]
            assert k[5].endswith('/FlashAttnSplitBackward')
            if l>=32:assert k[6]==store[l-4]['corr']['k']
            add(l,phase,'dkv',x,k)
            if j<95:assert int(k[6])<int(pairs[j+1][1][6])
    assert len(checks)==192+len(extra)
    pick={u[6]:u for u in all_uses}
    assert len(pick)==len(checks)+96 and all(x[6] and x[7] and not x[8] and x[1]>0 for x in pick.values())
    ids={v[6] for v in rv};ext={v[7] for v in rv}
    assert len(ext)==len(ids)==96
    cpu={};hip={};gpu={};arrows={}
    for u in raw:
        cat=u.get('cat');a=u.get('args',{});c=str(a.get('correlation',''));z=str(a.get('External id',''))
        if cat=='ac2g' and str(u['id']) in ids:
            key=str(u['id']),u['ph']
            assert key not in arrows
            arrows[key]=u
        if cat=='cpu_op' and (z in ext or u['name']=='Rotary'):
            assert z in ext and z not in cpu and u['name']=='Rotary'
            cpu[z]=u
        if cat=='kernel' and (z in ext or u['name'] in names):assert c in ids
        if cat=='cuda_runtime' and 'LaunchKernel'in u['name'] and z in ext:assert c in ids
        if c not in pick:continue
        if cat in ('kernel','gpu_memcpy','gpu_memset'):dst=gpu
        elif cat=='cuda_runtime':dst=hip
        else:continue
        assert c not in dst and u['ph']=='X' and u['dur']>0
        dst[c]=u
    assert len(arrows)==192 and cpu.keys()==ext and gpu.keys()==hip.keys()==pick.keys()
    block=[64 if new else 256,1,1]
    for c,v in pick.items():
        g,h=gpu[c],hip[c]
        a,b=g['args'],h['args']
        assert (g['cat'],g['name'],_ns(g['ts']),_ns(g['dur']))==('kernel',v[4],_ns(v[0]),_ns(v[1]))
        assert a['device']==g['pid']==rank and g['tid']==a['stream']==v[2]==1 and a['hsa_queue']==1
        assert str(a['External id'])==v[7]==str(b['External id'])
        assert 'LaunchKernel'in h['name'] and a['grid']==b['grid'] and a['block']==b['block']
        if c not in ids:continue
        assert h['name']=='hipModuleLaunchKernel' and a['grid']==[65536,5,1] and a['block']==block
        assert b['shared memory']==0
        p=cpu[v[7]]
        assert (p['pid'],p['tid'])==(h['pid'],h['tid']) and p['ts']<=h['ts'] and h['ts']+h['dur']<=p['ts']+p['dur']
        for tag,u in (('s',h),('f',g)):
            assert all(arrows[c,tag][key]==u[key] for key in ('pid','tid','ts'))
    assert all(hip[c]['ts']+hip[c]['dur']<=hip[d]['ts'] for l,ph,k,c,d,gap in checks)
    return dict(count=96,changed=96*int(new),block=block,rows=checks,negative=sum(x[-1]<0 for x in checks))

def _route116parts(t):
    from bisect import bisect_left
    ev={int(e[6]):e for e in t['events'] if e[6] and e[5].startswith('mv.step/mv.forward')}
    keys=sorted(ev)
    sc=lambda c:ev[c][5]
    nm=lambda c:ev[c][4]
    q=[i for i in keys if sc(i)=='mv.step/mv.forward/_Projection/aten::mm']
    ids=[i for i in keys if '/mv.comm.epcomm.ag_ids/' in sc(i) and nm(i).startswith('ncclDevKernel')]
    scores=[i for i in keys if '/mv.comm.epcomm.ag_score/' in sc(i) and nm(i).startswith('ncclDevKernel')]
    dest=[i for i in keys if nm(i)=='_source64.kd']
    assert len(ids)==len(scores)==90 and len(q)==45 and len(dest)==44
    base='mv.step/mv.forward/aten::'
    out=[];moved=[]
    for l,(j,v) in enumerate(zip(q[1:],dest,strict=True),4):
        n=2*(l-3);a,b=ids[n],scores[n]
        assert a<b<j<v<ids[n+1] and f'/mv.source.projection.{l}/'in sc(v)
        k=keys[bisect_left(keys,j)+1:bisect_left(keys,v)]
        d,=[i for i in k if 'DtoH'in nm(i)]
        sort=k[:23];table=k[23:31];rhs=k[32:]
        assert len(k)==63 and k[31]==d
        assert sc(sort[0])==base+'argsort/aten::sort/aten::copy_' and all(sc(i)==base+'argsort/aten::sort' for i in sort[1:])
        cast='to/aten::_to_copy/aten::copy_'
        assert [sc(i)for i in [*table,d]]==[base+x for x in (cast,'new_zeros/aten::zero_','ones_like/aten::fill_','scatter_add_',cast,'sum',cast,'sum',cast)]
        assert all('/mv.ep.inverse/' in sc(i)for i in rhs[:3])
        assert [sc(i) for i in rhs[3:6]]==[base+x for x in ('__lshift__',cast,'bitwise_or_')]
        assert nm(rhs[-1])=='_v64_index.kd' and 'split_with_sizes_copy' in nm(rhs[7])
        out.append((l,a,b,j,sort,table,d,rhs,v))
        moved.extend(k[:32])
    assert len(moved)==len(set(moved))==1408
    return out,moved

def route116(t,rank,slot,raw,peer,trained,wire,storage):
    # Rebuild dependency endpoints by issue identity. Stream handle and Kineto ID are distinct namespaces.
    parts,moved=_route116parts(t)
    receipt=peer['v116'];target=slot=='Cfirst'
    assert type(receipt)is list and len(receipt)==44*int(target) and len(trained)==len(storage['rows'])==44
    main,side,comm=(list(wire['roles'][role])for role in ('index','flip','score'))
    assert main[0]!=side[0] and main[1]!=comm[1] and side[0]!=comm[0]
    want=set()
    for l,a,b,j,s,k,d,r,v in parts:want.update([a,b,j,*s,*k,d,*r,v])
    ev={int(e[6]):e for e in t['events'] if e[6] and int(e[6])in want}
    gpu={};host={};flows={}
    for x in raw:
        cat=x.get('cat')
        if cat=='ac2g' and x.get('id')in want:
            key=x['id'],x['ph'];assert key not in flows
            flows[key]=x
        c=x.get('args',{}).get('correlation')
        if c not in want or cat not in ('kernel','gpu_memcpy','gpu_memset','cuda_runtime'):continue
        collection=host if cat=='cuda_runtime'else gpu
        assert c not in collection and x['dur']>0
        collection[c]=x
    assert ev.keys()==host.keys()==gpu.keys()==want and len(flows)==2*len(want)
    ts=lambda i:_ns(gpu[i]['ts'])
    end=lambda i:ts(i)+_ns(gpu[i]['dur'])
    start=lambda i:_ns(host[i]['ts'])
    done=lambda i:start(i)+_ns(host[i]['dur'])
    stacks=set()
    for i,e in ev.items():
        x,y=gpu[i],host[i];u=x['args'];w=y['args']
        assert x['cat']==e[3] and x['name']==e[4] and x['pid']==u['device']==rank
        assert e[2]==x['tid']==u['stream'] and str(u['External id'])==str(w['External id'])==e[7]
        assert _ns(Decimal(str(e[0])))==ts(i) and _ns(Decimal(str(e[1])))==_ns(x['dur'])
        for z,f in ((x,'f'),(y,'s')):
            point=flows[i,f]
            assert all(point[n]==z[n] for n in ('tid','pid','ts'))
        if x['cat']=='kernel':
            assert 'LaunchKernel' in y['name'] and w['grid']==u['grid'] and w['block']==u['block']
        else:assert w['bytes']==u['bytes']
        stacks.add((y['pid'],y['tid']))
    assert len(stacks)==1
    rows=[];cost=[];aux=[]
    def lane(c):
        a=gpu[c]['args'];return [a['stream'],a['hsa_queue']]
    for l,a,b,j,s,k,d,r,v in parts:
        z=trained[l-4]
        assert z['layer']==l and z['rank']==rank%2 and int(storage['rows'][l-4]['corr']['project'])==v
        if target:
            claim=receipt[l-4];handle=peer['inter86'][l-3][2:4]
            assert type(claim)is list and all(type(x)is int for x in claim)
            assert handle==z['streams'] and claim==[l,*handle,rank%2,*z['recv']]
        assert lane(a)==lane(b)==comm and all(lane(i)==main for i in [j,*r[:6],*r[7:],v])
        assert gpu[r[6]]['args']['kind']=='HtoD' and lane(r[6])[0]==main[0]

        assert all(lane(i)==(side if target else main)for i in [*s,*k,d])
        assert host[d]['name']=='hipMemcpyWithStream' and gpu[d]['args']['bytes']==16
        assert gpu[s[0]]['args']['bytes']==2097152 and gpu[k[1]]['args']['bytes']==512
        assert gpu[j]['args']['grid']==[9216,1,1] and gpu[j]['args']['block']==[256,1,1]
        assert all(done(i)<=start(n)for i,n in zip([a,b,j,*s,*k,d,*r],[b,j,*s,*k,d,*r,v]))
        e=[]
        def add(label,x,y):
            e.append([label,x,y,ts(y)-end(x)])
        # Recorded Work waits precede the first side sort; the table and receive read retain the original relative order.
        for name,u in (('ids',a),('score',b)):add(name+'_wait',u,s[0])
        add('ids_long',a,k[0])
        add('sort_order',s[0],s[-1])
        for n in range(3):add(('indices','zero','ones')[n],k[n],k[3])
        add('owner_cast',k[3],k[4]);add('owner_reduce',k[4],k[5])
        add('recv_cast',k[3],k[6]);add('recv_reduce',k[6],k[7])
        add('recv_read',k[7],d);add('owner_fence',k[5],d);add('order_fence',s[-1],d)
        add('read_inverse',d,r[0]);add('main_inverse',j,r[0])
        add('order_inverse',s[-1],r[2]);add('order_convert',s[-1],r[4]);add('ids_shift',a,r[3])
        add('map_ids',r[3],r[5]);add('map_order',r[4],r[5])
        add('inverse_source',r[2],v);add('packed_source',r[5],v);add('index_source',r[-1],v)
        # The original synchronous host read remains the only handoff. All adjacent device gaps also retained for review.
        h=done(d)-end(d);assert start(d)<=ts(d) and h>=0
        chain=[*s,*k,d];adj=[ts(y)-end(x)for x,y in zip(chain,chain[1:])]
        rows.append(dict(layer=l,corr=[a,b,j,*chain,*r[:6],r[-1],v],service=[end(j)-ts(j),end(d)-ts(s[0]),ts(v)-end(d)],read_tail=h,edges=e,adjacent=adj))
        cost.extend(x[-1]for x in e);aux.extend(adj)
    assert len(rows)==44 and len(cost)==44*24
    return dict(rows=rows,count=len(cost),negative=sum(i<0 for i in cost),min_ns=min(cost),
                consecutive=len(aux),consecutive_negative=sum(i<0 for i in aux),changed=1408 if target else 0)
