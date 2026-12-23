"""Compare two live 7B attention calls to isolated AOTriton before timing begins."""
import json
import math

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


_samples = {}


def _snapshot(row, name, tensor):
    assert name not in row and tensor.dtype == torch.bfloat16
    row[name] = tensor.detach().clone(memory_format=torch.preserve_format)


def _compare(layer, row, scale):
    q, k, v = [row[x].requires_grad_() for x in ("q", "k", "v")]
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            ref = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True, dropout_p=0., scale=scale)
        grads = torch.autograd.grad(ref, (q, k, v), row["dout"])
    errors = {}
    for name, gold in zip(("out", "dq", "dk", "dv"), (ref.detach(), *grads)):
        actual = row[name]
        assert actual.dtype == gold.dtype == torch.bfloat16 and actual.shape == gold.shape
        x, y = actual.float(), gold.float()
        delta = x - y
        ref_l2 = y.norm()
        errors[name] = [delta.abs().max().item(), (delta.norm() / ref_l2).item(),
                        ref_l2.item(), x.norm().item()]
    print("K2_LIVE_CHECK", json.dumps(dict(layer=layer, scale=scale, errors=errors)), flush=True)
    return all(all(math.isfinite(t) for t in values) and values[1] < .02
               for values in errors.values())


done=False
def observe(layer,depth,q,k,v,out,scale):
    global done
    if done:
        return
    if len(_samples)==2 and all(len(row)==8 for row in _samples.values()):
        preference=torch.backends.cuda.preferred_rocm_fa_library
        old=preference()
        switch=not str(old).endswith(".AOTriton")
        try:
            if switch:
                preference("aotriton")
            assert str(preference()).endswith(".AOTriton")
            checks=[_compare(i,_samples[i],scale) for i in (1,depth)]
        finally:
            if switch:
                preference(old)
            _samples.clear()
        assert all(checks) and preference()==old
        done=True
        print("K2_LIVE_OK",1,depth,str(old),flush=True)
        return
    # Checkpointed layers only register their real gradient-producing pass.
    if layer in (1,depth) and layer not in _samples and out.requires_grad:
        row=_samples[layer]={}
        for name,x in zip(("q","k","v","out"),(q,k,v,out)):
            assert x.requires_grad
            _snapshot(row,name,x)
            x.register_hook(lambda dx,key="d"+name: _snapshot(row,key,dx))
        print("K2_LIVE_CAPTURE",layer,flush=True)
