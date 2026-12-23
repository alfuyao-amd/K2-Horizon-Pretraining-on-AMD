"""Opt-in bindings to K2-only TP1 modules, leaving upstream and smoke paths intact."""
import types
from .k2_fused import mlp_forward
from .k2_ce import compute_language_model_loss


def install(model):
    assert model.config.tensor_model_parallel_size == model.config.pipeline_model_parallel_size == 1
    assert len(model.decoder.layers) == model.config.num_layers
    for layer in model.decoder.layers:
        mlp = layer.mlp
        assert hasattr(mlp, 'linear_fc1') and hasattr(mlp, 'linear_fc2')
        mlp.forward = types.MethodType(mlp_forward, mlp)
    model.compute_language_model_loss = types.MethodType(compute_language_model_loss, model)
    print("K2_TUNE_INSTALLED grouped_rmsnorm swiglu tp1_ce", len(model.decoder.layers), flush=True)


    from . import k2_rope
    k2_rope.install(model)

    from . import k2_cdna3
    k2_cdna3.install("7B",len(model.decoder.layers))
    for i,block in enumerate(model.decoder.layers,1):
        block.self_attention.core_attention.k2_index=i
