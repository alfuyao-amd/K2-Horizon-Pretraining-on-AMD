"""Pinned K2 Dense attention on gfx942. SDPA flash-only or AITER varlen, never preselected binary objects."""
import atexit
import os
from functools import lru_cache
from importlib.metadata import version

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

backend = os.getenv('K2_ATTN', 'aot')
_calls = _with_grad = _depth = 0
_func = None


def install(size, layers):
    global _depth, _func
    _depth = layers
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    assert props.gcnArchName.split(':')[0] == 'gfx942'
    assert getattr(torch.version, 'hip', None)
    assert backend in ('aot','group','batch','tri')
    if not str(torch.backends.cuda.preferred_rocm_fa_library()).endswith('.AOTriton'):
        torch.backends.cuda.preferred_rocm_fa_library('aotriton')
    assert str(torch.backends.cuda.preferred_rocm_fa_library()).endswith('.AOTriton')
    if backend in ('group','batch','tri'):
        if backend=='tri':
            from aiter.ops.triton.attention import mha
        else:
            from aiter.ops import mha
        print('K2_CDNA3_CK_FLAG',getattr(mha,'ENABLE_CK','unreported'),flush=True)
        _func = mha.flash_attn_varlen_func if backend=='group' else mha.flash_attn_func
        print('K2_CDNA3_AITER', version('amd-aiter'), _func.__module__, _func.__name__, flush=True)
    print('K2_CDNA3_ATTENTION', size, backend, props.name, props.gcnArchName, _depth, flush=True)
    atexit.register(report)


def report():
    print('K2_CDNA3_VISITS', os.getenv('RANK'), backend, _calls, _with_grad, flush=True)


@lru_cache(None)
def _offsets(device, batch):
    with torch.inference_mode(False):
        return torch.arange(batch+1, device=device, dtype=torch.int32) * 8192


def _dense(x):
    if (x.storage_offset() or x.data_ptr() % 16 or not x.is_contiguous()
            or x.untyped_storage().nbytes() != x.nbytes):
        return x.clone(memory_format=torch.contiguous_format)
    return x


def flash(q, k, v, scale):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=0., scale=scale, enable_gqa=True)


def attention(q, k, v, scale):
    global _calls, _with_grad
    b, h, s, d = q.shape
    assert s == 8192 and h in (32,64) and d in (64,128) and k.shape == v.shape == (b,8,s,d)
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert abs(scale - d**-.5) < 1.e-7
    grad = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    if backend == 'aot':
        y = flash(q,k,v,scale)
    elif backend in ('batch','tri'):
        qt,kt,vt = [_dense(t.transpose(1,2)) for t in (q,k,v)]
        assert len({qt.data_ptr(),kt.data_ptr(),vt.data_ptr()}) == 3
        options = dict(how_v3_bf16_cvt=0) if backend=='batch' else dict(backend='triton')
        y,lse = _func(qt,kt,vt,dropout_p=0.,causal=True,softmax_scale=scale,
                      deterministic=False,return_lse=True,**options)
        assert lse.dtype == torch.float32 and lse.numel() == b*s*h and y.shape == qt.shape
        if grad:
            y.register_hook(_dense)
        y = y.transpose(1,2)
    elif backend == 'group':
        # One independent interval per example. Keep FP32 LSE for the native backward.
        qt,kt,vt = [_dense(t.transpose(1,2).flatten(0,1)) for t in (q,k,v)]
        assert len({qt.data_ptr(),kt.data_ptr(),vt.data_ptr()}) == 3
        cu = _offsets(q.device,b)
        y,lse = _func(qt,kt,vt,cu,cu,s,s,dropout_p=0.,causal=True,softmax_scale=scale,
                      deterministic=False,how_v3_bf16_cvt=0,return_lse=True)
        assert lse.dtype == torch.float32 and lse.numel() == b*s*h and y.shape == qt.shape
        if grad:
            y.register_hook(_dense)
        y = y.view(b,s,h,d).transpose(1,2)
    else:
        raise RuntimeError(backend)
    assert y.shape == q.shape and y.dtype == q.dtype and y.requires_grad == grad
    _calls += 1
    _with_grad += int(grad)
    return y


