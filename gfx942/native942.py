"""Validate the gfx942 AITER BF16 native call against actual device traces."""
def verify_native(names, mode, width):
    assert mode in ('group','batch') and width in (64,128)
    lower=[name.lower() for name in names]
    foreign=('attn_fwd','bwd_kernel_dq','attn_bwd','flash_attn','aotriton','_k2_gqa','bwd_dqdkdv')
    assert not any(s in name for s in foreign for name in lower),'mixed attention trace'
    ck=[n for n in lower if 'ck_tile::fmhafwdkernel<' in n and 'ck_tile::blockfmhapipeline' in n and 'bfloat16' in n]
    prefix=f'fmha_bwd_hd{width}_'
    bwd=[n for n in lower if 'fmha_bwd' in n]
    assert bwd and all('aiter' in n and prefix in n and 'bf16' in n for n in bwd),bwd
    assert all(('_group' in n)==(mode=='group') for n in bwd),bwd
    fwd=[n for n in lower if 'fmha_fwd' in n and 'aiter' in n and 'bf16' in n and 'causal' in n]
    assert ck or fwd,lower
    assert any(prefix+'odo_bf16' in n for n in bwd),bwd
    assert any(prefix+'dq_convert_bf16' in n for n in bwd),bwd
    assert any(prefix+'bf16_causal' in n and '_a32' in n for n in bwd),bwd
    return 'ck_tile+aiter' if ck else 'aiter+aiter'

