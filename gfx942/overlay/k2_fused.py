"""Optional BF16 K2 dense kernels for the TP1 training comparison."""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm_fwd(X, W, Y, Inv, EPS: tl.constexpr, K: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    mask = c < K
    off = row * K + c
    x = tl.load(X + off, mask, 0.).to(tl.float32)
    w = tl.load(W + (row % G) * K + c, mask, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / K + EPS)
    tl.store(Inv + row, inv)
    tl.store(Y + off, x * inv * w, mask)


@triton.jit
def _norm_bwd(X, W, DY, Inv, DX, DW, M, K: tl.constexpr, G: tl.constexpr,
              R: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(1)
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, BLOCK)
    idx = group * K + cols
    ok = (rows[:, None] < M) & (cols[None, :] < K)
    off = rows[:, None] * (K * G) + idx[None, :]
    x = tl.load(X + off, ok, 0.).to(tl.float32)
    dy = tl.load(DY + off, ok, 0.).to(tl.float32)
    w = tl.load(W + idx, cols < K, 0.).to(tl.float32)
    inv = tl.load(Inv + rows * G + group, rows < M, 0.)
    n = x * inv[:, None]
    d = dy * w[None, :]
    dot = tl.sum(d * n, axis=1) / K
    dx = inv[:, None] * (d - n * dot[:, None])
    tl.store(DX + off, dx, ok)
    partial = tl.sum(dy * n, axis=0)
    tl.store(DW + tl.program_id(0) * (K * G) + idx, partial, cols < K)


class GroupNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, groups, eps):
        assert x.dtype == torch.bfloat16 and x.is_cuda and w.is_contiguous()
        h = x.size(-1)
        assert h == w.numel() and h % groups == 0
        m, k = x.numel() // h, h // groups
        x = x.contiguous()
        y = torch.empty_like(x)
        inv = torch.empty(m * groups, dtype=torch.float32, device=x.device)
        _norm_fwd[(m * groups,)](x, w, y, inv, eps, k, groups, triton.next_power_of_2(k), num_warps=4)
        ctx.save_for_backward(x, w, inv)
        ctx.args = (m, k, groups)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, inv = ctx.saved_tensors
        m, k, groups = ctx.args
        blocks = triton.cdiv(m, 4)
        dx = torch.empty_like(x)
        part = torch.empty((blocks, groups*k), dtype=torch.float32, device=x.device)
        _norm_bwd[(blocks,groups)](x, w, dy.contiguous(), inv, dx, part, m, k, groups,
                                    4, triton.next_power_of_2(k), num_warps=4)
        return dx, part.sum(dim=0).to(w.dtype), None, None


@triton.jit
def _glu(X, DY, OUT, F: tl.constexpr, BWD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    row = i // (F // BLOCK)
    off = row * (2 * F) + (i % (F // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    pos = i * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(X + off).to(tl.float32)
    u = tl.load(X + off + F).to(tl.float32)
    sig = tl.sigmoid(g)
    # The unfused eager path rounds the gated activation before multiplying it.
    silu = (g * sig).to(tl.bfloat16).to(tl.float32)
    if BWD:
        dy = tl.load(DY + pos).to(tl.float32)
        dg = (dy * u).to(tl.bfloat16).to(tl.float32) * sig * (1. + g * (1. - sig))
        tl.store(OUT + off, dg)
        tl.store(OUT + off + F, dy * silu)
    else:
        tl.store(OUT + pos, silu * u)


class SwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        f = x.size(-1) // 2
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and f % 1024 == 0 and x.numel() < 2**31
        y = torch.empty((*x.shape[:-1], f), dtype=x.dtype, device=x.device)
        _glu[(y.numel() // 1024,)](x, x, y, f, False, 1024, num_warps=4)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        _glu[(dy.numel() // 1024,)](x, dy.contiguous(), dx, x.size(-1) // 2, True, 1024, num_warps=4)
        return dx


def mlp_forward(self, hidden_states, per_token_scale=None, **kwargs):
    from megatron.core.transformer.mlp import apply_module
    assert per_token_scale is None and not self.config.add_bias_linear
    assert self.config.gated_linear_unit and self.config.activation_func_clamp_value is None
    assert self.config.glu_linear_offset == 0
    x, bias = apply_module(self.linear_fc1)(hidden_states)
    assert bias is None
    return apply_module(self.linear_fc2)(SwiGLUFn.apply(x))


def self_test(h, groups, f):
    def sample(n):
        return torch.randn(n, dtype=torch.bfloat16, device='cuda', requires_grad=True)
    def check(label, left, right):
        a, b = left.float(), right.float()
        err = ((a-b).norm() / b.norm().clamp_min(1e-8)).item()
        assert err < 0.004, (label, err)
        return err
    x, w = sample((33,2,h)), sample(h)
    g = x.float().unflatten(-1, (groups, -1))
    y = ((g * torch.rsqrt(g.square().mean(-1,keepdim=True)+1e-6)).flatten(-2) * w).bfloat16()
    z = GroupNormFn.apply(x,w,groups,1e-6)
    dy = torch.randn_like(y)
    a,b = torch.autograd.grad(y,(x,w),dy)
    c,d = torch.autograd.grad(z,(x,w),dy)
    errs = [check("RMS",z,y), check("dx",c,a), check("dw",d,b)]
    x = sample((33,2,f*2))
    gate, up = x.chunk(2, dim=-1)
    y = torch.nn.functional.silu(gate) * up
    z = SwiGLUFn.apply(x)
    dy = torch.randn_like(y)
    a, = torch.autograd.grad(y,x,dy)
    b, = torch.autograd.grad(z,x,dy)
    errs += [check("glu",z,y), check("glu_grad",b,a)]
    print("K2_TUNE_OP_CHECK", h, groups, f, "relative_l2", errs, flush=True)

