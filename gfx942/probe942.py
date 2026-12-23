"""Single-process preflight on one GPU, before any distributed training."""
import json, os, sys
from pathlib import Path
import torch
sys.path.insert(0, 'primus/backends/megatron/k2_horizon')
import k2_cdna3 as k2
from k2_fsdp import get_spec

size = sys.argv[1]
spec = get_spec(size)
B,H,S,D = int(os.environ['K2_MICRO_BATCH']), spec['num_attention_heads'],8192,spec['kv_channels']
scale = D**-.5
k2.install(size,spec['num_layers'])
torch.manual_seed(325)
def rand(heads):
    return torch.randn(B,S,heads,D,device='cuda',dtype=torch.bfloat16).transpose(1,2)
q,k,v = [rand(n).requires_grad_() for n in (H,8,8)]
dy = torch.randn(S,B,H,D,device='cuda',dtype=torch.bfloat16).permute(1,2,0,3)
def full(fn, upstream=dy):
    y = fn(q,k,v,scale)
    return (y.detach(), *torch.autograd.grad(y,(q,k,v),upstream))
got = full(k2.attention)
if k2.backend != 'aot':
    ref = full(k2.flash)
    errors = []
    for a,b in zip(got,ref):
        delta = a.float() - b
        errors.append([float(delta.abs().max()),float(delta.norm()/b.float().norm())])
        assert errors[-1][1] < .02, errors
    print('K2_CDNA3_ERROR',json.dumps(errors),flush=True)
    del ref
else:
    assert all(torch.isfinite(t).all() for t in got)
# Independently check a subset of full-length causal rows against dense FP32.
rows = torch.tensor([0,1,63,64,1023,4095,8191],device='cuda')
heads = torch.tensor([0,H//2,H-1],device='cuda')
group = heads//(H//8)
with torch.no_grad():
    qs = q[:,heads][:,:,rows].float()
    score = (qs @ k[:,group].float().transpose(-1,-2))*scale
    score.masked_fill_(torch.arange(S,device='cuda')>rows[:,None],-torch.inf)
    gold = score.softmax(-1) @ v[:,group].float()
    err = (got[0][:,heads][:,:,rows].float()-gold).norm()/gold.norm()
    assert float(err) < .02, float(err)
    print('K2_CDNA3_CAUSAL_ROWS_L2',float(err),flush=True)
if int(os.environ.get('K2_RECOMPUTE_LAYERS','0')):
    with torch.no_grad():
        recomputed=k2.attention(q,k,v,scale)
        assert not recomputed.requires_grad
        rel=float((got[0].float()-recomputed).norm()/got[0].float().norm())
        assert rel<.02,rel
        print('K2_CDNA3_NO_GRAD_L2',rel,flush=True)
        del recomputed
del got
isolated = torch.zeros_like(dy)
isolated[0,0,2048] = dy[0,0,2048]
_,dq,dk,dv = full(k2.attention,isolated)
for t in (dq,dk,dv):
    assert torch.isfinite(t).all() and t[0,0].count_nonzero().item() > 0
    assert not t[1:].count_nonzero().item() and not t[0,1:].count_nonzero().item()
    assert not t[0,0,2049:].count_nonzero().item()
del dq,dk,dv,isolated,_
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
    full(k2.attention)
    torch.cuda.synchronize()
names = [e.name for e in prof.events() if 'CUDA' in str(e.device_type)]
print('K2_CDNA3_KERNELS',json.dumps([n[:350] for n in names]),flush=True)
lower = [n.lower() for n in names]
assert k2.backend == 'group' and D == 128
from native942 import verify_native
print('K2_CDNA3_NATIVE',size,k2.backend,D,verify_native(names,k2.backend,D),flush=True)
print('K2_CDNA3_DISPATCH_OK',size,k2.backend,flush=True)
