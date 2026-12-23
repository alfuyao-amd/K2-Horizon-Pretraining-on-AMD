"""Registry builder for the four IFM K2 Horizon dense checkpoints."""
import json
import os
from pathlib import Path

import torch
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig

from .k2_fsdp import get_spec
from .k2_norm import K2RMSNorm, set_yarn


# Isolated K2 verification with causal, flash-only, grouped-query SDPA.
from torch.nn.attention import SDPBackend, sdpa_kernel
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType


class PerfAttention(DotProductAttention):
    reported = False

    def forward(self, query, key, value, attention_mask, attn_mask_type=None,
                attention_bias=None, packed_seq_params=None, **kwargs):
        assert attention_mask is None and attention_bias is None and packed_seq_params is None
        assert (self.attn_mask_type if attn_mask_type is None else attn_mask_type) == AttnMaskType.causal
        assert self.config.attention_dropout == 0 and self.config.context_parallel_size == 1
        assert query.dtype == key.dtype == value.dtype == torch.bfloat16
        assert query.size(0) == key.size(0) == 8192 and query.size(2) % key.size(2) == 0
        assert abs(self.softmax_scale - query.size(-1)**-0.5) < 1e-7
        q, k, v = (x.permute(1,2,0,3) for x in (query, key, value))
        from . import k2_cdna3 as cdna3
        out = cdna3.attention(q,k,v,self.softmax_scale)
        if cdna3.backend != 'aot':
            from . import family_live
            if not family_live.done:
                family_live.observe(self.k2_index,cdna3._depth,q,k,v,out,self.softmax_scale)
        if not PerfAttention.reported:
            print("K2_PERF_SDPA", dict(backend=cdna3.backend, causal=True, dropout=0,
                  q=tuple(q.shape), k=tuple(k.shape), dtype=str(q.dtype), scale=self.softmax_scale,
                  grad_fn=str(type(out.grad_fn)), requires_grad=out.requires_grad), flush=True)
            PerfAttention.reported = True
        return out.permute(2,0,1,3).contiguous().flatten(2)



class HorizonNorm(K2RMSNorm):
    """Megatron spec constructor. The scale is a parameter, initialized to one."""

    def __init__(self, config, hidden_size, eps, **kwargs):
        super().__init__(
            hidden_size, config.k2_groups, eps,
            device="cpu" if config.use_cpu_initialization else torch.cuda.current_device(),
            dtype=config.params_dtype,
        )
        self.weight.sequence_parallel = config.sequence_parallel


def k2_builder(args, pre_process=True, post_process=True, vp_stage=None, config=None, pg_collection=None):
    """A TP1 family, using full layers, untied embeddings and no QK normalization."""
    by_hidden = {get_spec(k)["hidden_size"]: k for k in ("0.9B", "3.7B", "7B", "32B")}
    size = by_hidden[args.hidden_size]
    shape = get_spec(size)
    vocab = shape.pop("vocab_size")
    theta = shape.pop("rotary_base")
    groups = shape.pop("groups")
    pp = args.pipeline_model_parallel_size
    if args.tensor_model_parallel_size != 1 or vp_stage is not None or shape["num_layers"] % pp:
        raise ValueError("Use TP1 with equal, non-interleaved stages")
    if args.padded_vocab_size != vocab or args.num_layers != shape["num_layers"]:
        raise ValueError("K2 requires its original vocabulary size and depth")
    if config is None:
        rc = int(os.environ["K2_RECOMPUTE_LAYERS"])
        activation = dict(recompute_granularity="full",recompute_method="block",recompute_num_layers=rc) if rc else {}
        config = TransformerConfig(
            **activation,
            **shape, pipeline_model_parallel_size=pp, tensor_model_parallel_size=1,
            pipeline_dtype=torch.bfloat16, params_dtype=args.params_dtype, bf16=True,
            activation_func=torch.nn.functional.silu, gated_linear_unit=True,
            normalization="RMSNorm", transformer_impl="local", add_bias_linear=False, add_qkv_bias=False, qk_layernorm=False,
            hidden_dropout=0.0, attention_dropout=0.0, attention_softmax_in_fp32=True,
            gradient_accumulation_fusion=False, masked_softmax_fusion=False,
            bias_dropout_fusion=False, bias_activation_fusion=False, apply_rope_fusion=False,
            use_cpu_initialization=False, perform_initialization=getattr(args, "perform_initialization", True),
        )
    for key, value in shape.items():
        if getattr(config, key) != value:
            raise ValueError(f"K2 {size} requires {key}={value}")
    if (config.transformer_impl != "local" or config.apply_rope_fusion or config.rotary_interleaved or config.add_bias_linear
            or config.qk_layernorm or config.layernorm_zero_centered_gamma or config.add_qkv_bias
            or not config.gated_linear_unit or config.normalization != "RMSNorm"):
        raise ValueError("Incompatible K2 normalization, projection or RoPE setting")
    config.k2_groups = groups
    config.position_embedding_type = "rope"
    config.rotary_base = theta
    layer = get_gpt_layer_local_spec(normalization="RMSNorm", qk_layernorm=False)
    layer.submodules.self_attention.submodules.core_attention = PerfAttention
    print("K2_PERF_CONFIG", size, args.seq_length, args.micro_batch_size, args.global_batch_size, args.train_iters,
          config.recompute_granularity, config.recompute_method, config.recompute_num_layers, flush=True)
    import atexit
    def peak():
        print("K2_PERF_PEAK_BYTES", os.environ.get("RANK"), torch.cuda.max_memory_allocated(),
              torch.cuda.max_memory_reserved(), flush=True)
    atexit.register(peak)
    layer.submodules.input_layernorm = HorizonNorm
    layer.submodules.pre_mlp_layernorm = HorizonNorm
    block = TransformerBlockSubmodules(layer_specs=[layer] * (shape["num_layers"] // pp), layer_norm=HorizonNorm)
    extras = {}
    if pg_collection is not None:
        extras["pg_collection"] = pg_collection
    model = GPTModel(
        config=config, transformer_layer_spec=block, vocab_size=vocab,
        max_sequence_length=131072 if size == "0.9B" else 524288, pre_process=pre_process,
        post_process=post_process, parallel_output=True, share_embeddings_and_output_weights=False,
        position_embedding_type="rope", rotary_percent=1.0, rotary_base=theta, **extras,
    )
    if size == "0.9B":
        set_yarn(model)
    if root := os.getenv("K2_IFM_CHECKPOINT"):
        from .k2_hf import load_hf

        root = Path(root)
        manifest = json.loads((root / "verified_files.json").read_text())
        if (manifest["repo"] != f"IFM/K2-Horizon-{size}"
                or manifest["revision"] != (root / "pinned_revision.txt").read_text().strip()
                or manifest["revision"] != os.environ["K2_IFM_REVISION"]):
            raise ValueError("Wrong K2 checkpoint or revision")
        load_hf(model, root)
        print("K2_CLI_HF", size, manifest["revision"], flush=True)
        if os.getenv("K2_IFM_CHECK_LOGITS") == "1" and post_process:
            from .k2_reference import compare_hf, text_ids

            def compare_once(module, inputs, output):
                handle.remove()
                values = output[0] if isinstance(output, tuple) else output
                tokens = text_ids(root, args.seq_length, values.device)
                compare_hf(root, tokens, values.detach().transpose(0, 1))

            handle = model.output_layer.register_forward_hook(compare_once)
    from .k2_install import install
    install(model)
    return model
