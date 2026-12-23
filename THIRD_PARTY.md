# Third-party software and data

This repository distributes incremental Git bundles for two upstream projects. The upstream terms and copyright notices remain in effect. Public access does not place the software, model checkpoints or datasets in the public domain. No additional license for third-party material is granted here.

| Source | Pinned revision | Included notices |
|---|---|---|
| AMD-AGI/Primus | `f7f931485151b1b86fc7322f74f4c69934dec09a` | [MIT license and AMD copyright](LICENSES/Primus-MIT.txt) |
| ifm-ai/xllm | `743479eb753b3af14bf5561cd960469c9f796836` | [Apache License 2.0 and MBZUAI copyright](LICENSES/xLLM-Apache-2.0.txt) |
| NVIDIA Transformer Engine subset in xLLM | `xllm/csrc/transformer_engine` at the xLLM revision above | [Notice](LICENSES/Transformer-Engine-NOTICE.txt) and [Apache License 2.0](LICENSES/Transformer-Engine-Apache-2.0.txt) |
| DLRM V4 source in Primus | `primus/backends/recommendation/dlrm_v4/src` at the Primus revision above | [Apache License 2.0](LICENSES/DLRM-Apache-2.0.txt) |

The [source notices](LICENSES/Source-notices.txt) include the original PyTorch, Caffe2 and ODC attributions from files represented in the fixtures.

## Changes to upstream code

The Primus bundle adds K2 Horizon model definitions, ROCm kernels, launchers, two xLLM integration paths and verification scripts. The optional [four-file MoVA patch](mova36-isolation/isolation.patch) ships separately with the [Primus MIT notice](mova36-isolation/Primus-MIT.txt). The `gfx942/` directory contains additional overrides for MI325X and MI300X.

The xLLM bundle modifies the following upstream files for ROCm. Changes cover imports, model construction, numerical operations, distributed training, optimizer updates and logging. Case-specific copies under `rocm/k2/variants/` and the integration overlays in Primus `examples/k2_bridges/` also adapt upstream source. The [porting guide](PORTING.md) reconstructs each change from the pinned base and provides the exact Git diffs.

```text
train.py
xllm/__init__.py
xllm/configuration/configuration.py
xllm/data/dataset_streamer/tokenizer/__init__.py
xllm/distributed/__init__.py
xllm/models/__init__.py
xllm/models/blocks/__init__.py
xllm/models/blocks/llm_head.py
xllm/models/blocks/mha_ffn.py
xllm/models/build.py
xllm/models/transformer.py
xllm/modules/__init__.py
xllm/modules/causal_attention.py
xllm/modules/causal_conv.py
xllm/modules/fused_ops/__init__.py
xllm/modules/layer_norm.py
xllm/modules/model_parallel/layers.py
xllm/modules/residual/ortho.py
xllm/modules/rms_norm.py
xllm/monitor.py
```

## Input fixtures and external dependencies

The 7B timing corpus contains xLLM source, including ROCm changes. The native 375B pipeline fixture contains tokenized windows of the pinned xLLM and Primus source and documentation. The notices above apply to those source excerpts too. The 36B reference fixture contains output logits for a short input.

Model weights are downloaded separately from the [pinned model repositories](REPRODUCE.md#models). Check the terms of each model before use. NVIDIA Megatron-LM, ROCm containers and Python dependencies are fetched separately and retain their own licenses.
