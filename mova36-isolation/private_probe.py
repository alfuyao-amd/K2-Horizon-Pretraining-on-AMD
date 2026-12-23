"""Diagnostic for 8 MI355X. torchrun --standalone --nproc-per-node=8 private_probe.py /path/to/Primus
Actual nested FSDP2, miniature identity layers, EP2 and the original team8 relay.
The profile adds production-size EP2, team8 relay and EDP4 RS, four ordered ARs and GEMM. No model weights or training.
"""
import collections, hashlib, importlib.util, json, os, sys, tempfile
from datetime import timedelta
from pathlib import Path
import torch
from torch import nn
import private_compute as private
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.profiler import profile, ProfilerActivity

def main():
    rank = r = int(os.environ["RANK"])
    assert __debug__ and int(os.environ["WORLD_SIZE"]) == 8 and int(os.environ["LOCAL_RANK"]) == r
    assert torch.version.hip and torch.cuda.device_count() == 8
    torch.cuda.set_device(r)
    assert "MI355X" in torch.cuda.get_device_name(r)
    path = Path(sys.argv[1])/"primus/backends/mova_fsdp/relay.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "ab6492b2b5851bf39a30ed550f2c8f2b75e7bdc15e12248e47f878161a7edc67"
    spec = importlib.util.spec_from_file_location("mova_relay",path)
    relay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(relay)
    assert os.getenv("TORCH_NCCL_HIGH_PRIORITY") == "1" and os.getenv("GPU_MAX_HW_QUEUES") == "1"
    before = torch.tensor([r+1], device="cuda", dtype=torch.int32)
    state = private.activate(r)
    try:
        assert bool((before==r+1).all()) and torch.cuda.current_stream()==state[0]
        before.add_(1)
        actual(r,rank,relay,state)
    finally:
        private.finish(state,on_error=sys.exc_info()[0] is not None)
    assert bool((before==r+2).all()) and torch.cuda.current_stream()==torch.cuda.default_stream()
    print(f"MOVA_PRIVATE_RESTORED rank={r} ok",flush=True)


def actual(r,rank,relay,state):
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        world = init_device_mesh("cuda",(8,),mesh_dim_names=("dp",))
        mesh = init_device_mesh("cuda",(4,2),mesh_dim_names=("edp","ep"))
        ep,edp = mesh["ep"].get_group(),mesh["edp"].get_group()
        assert dist.get_process_group_ranks(ep) == [r&~1,r|1]
        assert dist.get_process_group_ranks(edp) == list(range(r%2,8,2))
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32)
        def shard(mod,grid):
            return fully_shard(mod,mesh=grid,mp_policy=policy,reshard_after_forward=True)
        def make(grid,pg,source):
            mod = nn.Linear(1024,1024,bias=False,device="cuda",dtype=torch.float32)
            with torch.no_grad():
                mod.weight.copy_(torch.eye(1024,device="cuda"))
                dist.broadcast(mod.weight,src=source,group=pg)
            return shard(mod,grid)
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.dense = nn.ModuleList([make(world,world.get_group(),0) for _ in range(3)])
                self.expert = make(mesh["edp"],edp,r%2)
            def forward(self,x):
                for layer in self.dense:
                    x = layer(x)
                ids = torch.full((x.shape[0],4),r,device="cuda",dtype=torch.int32)
                score = torch.full_like(ids,r+1,dtype=torch.float32)
                ai = ids.new_empty((len(ids)*2,4))
                ap = score.new_empty((len(ids)*2,4))
                wi = dist.all_gather_into_tensor(ai,ids,group=ep,async_op=True)
                wp = dist.all_gather_into_tensor(ap,score,group=ep,async_op=True)
                y,work = relay.launch(x.detach(),True,team,"ag_x")
                wi.wait()
                wp.wait()
                work.wait()
                self.test = ((ai[::len(ids),0]==ids.new_tensor([r&~1,r|1])).all() &
                             (ap==ai+1).all() & (y==1).all())
                return self.expert(x)
        model = shard(Tiny(),world)
        team = dist.new_group(list(range(8)),timeout=timedelta(seconds=160),backend="nccl")
        tiny = torch.ones((32,1024),device="cuda",dtype=torch.bfloat16)
        model.eval()
        with torch.no_grad():
            ref = model(tiny)
            assert bool(model.test) and bool((ref==1).all())
        model.train()
        out = model(tiny)
        assert bool(model.test) and bool((out==1).all())
        out.float().sum().backward()
        for param in model.parameters():
            assert param.grad is not None and bool((param.grad.to_local()==32).all())
        model.zero_grad(set_to_none=True)
        dy = torch.full((65536,1024),r+1,dtype=torch.bfloat16,device="cuda")
        ag = dy.new_empty((131072,1024))
        score = torch.full((131072,8),r+1,dtype=torch.float32,device="cuda")
        rs = score.new_empty((65536,8))
        a = torch.ones((4096,4096),dtype=torch.bfloat16,device="cuda")
        c = torch.empty_like(a)
        side = torch.cuda.Stream(device=r)
        mainstream = torch.cuda.current_stream()
        assert mainstream == state[0] and mainstream != torch.cuda.default_stream()
        # Keep the existing group order. A high-priority helper models the FSDP
        # reduction stream. The EP2 direct calls use the group's async stream.
        rs_stream = torch.cuda.Stream(device=r,priority=-1)
        assert rs_stream.priority == -1
        def real():
            pair = (r&~1,r|1)
            for role,width in (("ag_x",2560),("rs_output",1024),("rs_output",2560),("rs_x",2560)):
                gather = role=="ag_x"
                dtype = torch.bfloat16 if gather else torch.float32
                x = torch.full((65536 if gather else 131072,width),r+1,device="cuda",dtype=dtype)
                direct = x.new_empty((131072 if gather else 65536,width))
                fn = dist.all_gather_into_tensor if gather else dist.reduce_scatter_tensor
                work = fn(direct,x,group=ep,async_op=True)
                torch.mm(a,a,out=c)
                work.wait()
                relayed,work = relay.launch(x,gather,team,role)
                torch.mm(a,a,out=c)
                work.wait()
                expected = [v+1 for v in pair] if gather else [sum(pair)+2]
                for output in (direct,relayed):
                    assert all(bool((v==n).all()) for v,n in zip(output.chunk(len(expected)),expected))
            for numel in (32*1024*2560,50*3*768*2560):
                x = torch.full((numel,),r+1,device="cuda",dtype=torch.float32)
                y = x.new_empty(numel//4)
                rs_stream.wait_stream(mainstream)
                with torch.cuda.stream(rs_stream):
                    dist.reduce_scatter_tensor(y,x,group=edp,op=dist.ReduceOp.SUM)
                torch.mm(a,a,out=c)
                mainstream.wait_stream(rs_stream)
                assert bool((y==sum(j+1 for j in range(r%2,8,2))).all())
            for length,group,op in ((1,None,dist.ReduceOp.SUM),(2,None,dist.ReduceOp.SUM),
                                     (1,None,dist.ReduceOp.MAX),(90,world.get_group(),dist.ReduceOp.SUM)):
                x = torch.full((length,),r+1,device="cuda",dtype=torch.float32)
                dist.all_reduce(x,op=op,group=group,async_op=True).wait()
                assert bool((x==(8 if op==dist.ReduceOp.MAX else 36)).all())
            assert torch.cuda.current_stream()==mainstream
        def step():
            wa = dist.all_gather_into_tensor(ag,dy,group=ep,async_op=True)
            torch.mm(a,a,out=c)
            wa.wait()
            side.wait_stream(mainstream)
            with torch.cuda.stream(side):
                wr = dist.reduce_scatter_tensor(rs,score,group=ep,async_op=True)
                wr.wait()
            torch.mm(a,a,out=c)
            mainstream.wait_stream(side)
        step()
        real()
        dist.barrier()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as p:
            result = model(tiny)
            result.float().sum().backward()
            real()
            for _ in range(6):
                step()
            torch.cuda.synchronize()
        assert bool(model.test) and bool((result==1).all())
        for param in model.parameters():
            assert param.grad is not None and bool((param.grad.to_local()==32).all())
        assert bool((c==4096).all()) and bool((rs==2*(r&~1)+3).all())
        assert all(bool((v==n+1).all()) for v,n in zip(ag.chunk(2),(r&~1,r|1)))
        with tempfile.TemporaryDirectory(prefix="epq-") as wd:
            file=Path(wd)/"trace.json"
            p.export_chrome_trace(str(file))
            events=json.loads(file.read_bytes())["traceEvents"]
        queues={}
        hist=collections.Counter()
        others=collections.Counter()
        spans=collections.defaultdict(list)
        for e in events:
            if e.get("cat","").lower() not in ("kernel","gpu_kernel","gpu_user_kernel"):
                continue
            args=e.get("args",{})
            stream=args.get("stream",e.get("tid"))
            q=args.get("hsa_queue")
            local=queues.setdefault(str(q),len(queues)) if q is not None else None
            name=e["name"].lower()
            if "nccldevkernel" in name:
                group="nccl"
            elif "dda::common::dda" in name:
                group="dda"
            elif "gemm" in name or "cijk" in name or "rocblas" in name:
                group="compute"
            else:
                others[(stream,local,e["name"][:90])]+=1
                continue
            hist[(group,stream,local)]+=1
            spans[group].append((e["ts"],e["ts"]+e["dur"]))
        # Expected visible NCCL kernels: 12 direct calls (6 AG + 6 RS),
        # two AGs for IDs and scores, two relay hops and four FSDP reductions.
        # Plus 4 direct + 8 relay + 2 EDP4 + 4 ordered AR. DDA IPC kernels
        # can replace generic NCCL kernels, so include them in physical checks.
        nnccl,ncompute=len(spans["nccl"]),len(spans["compute"])
        def by(g,idx):
            return {x[idx] for x in hist if x[0]==g}
        def comm(idx):
            return by("nccl",idx) | by("dda",idx)
        shared=None if any(x[2] is None for x in hist) else bool(comm(2)&by("compute",2))
        overlap=sum(max(0,min(b,d)-max(a,c)) for a,b in spans["nccl"]+spans["dda"] for c,d in spans["compute"])
        env={k:os.getenv(k) for k in ("GPU_MAX_HW_QUEUES","TORCH_NCCL_HIGH_PRIORITY","DEBUG_HIP_DYNAMIC_QUEUES","DEBUG_HIP_IGNORE_STREAM_PRIORITY")}
        report=dict(nccl=nnccl,dda=len(spans["dda"]),compute=ncompute,other_kernels=others.most_common(10) if rank==0 else [],main_private=(mainstream==state[0]),rank=rank,env=env,hsa_shared=shared,stream_shared=bool(comm(1)&by("compute",1)),
                    hist=[[g,s,q,n] for (g,s,q),n in hist.items()],overlap_us=round(overlap,3),
                    checks="nested-fsdp-grad-real-ep-relay-edp4-ordered-ar",hip=torch.version.hip,git=torch.version.git_version)
        print(json.dumps(report),flush=True)
        assert nnccl>=20 and nnccl+len(spans["dda"])>=38 and ncompute>=33,repr(hist)
        assert shared is False and len(by("compute",2))==1, "missing or aliased physical compute queue"
    finally:
        dist.destroy_process_group()

if __name__=="__main__":
    main()
