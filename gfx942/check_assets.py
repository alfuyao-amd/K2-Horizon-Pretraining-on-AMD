import json,sys,os,hashlib
from pathlib import Path
import torch
size=sys.argv[1]
sys.path.insert(0,"examples/megatron/k2_horizon")
from fetch_dense import REVISIONS
assert torch.cuda.device_count()==int(os.environ["GPUS_PER_NODE"])
print("K2_IMAGE",torch.__version__,torch.version.hip,torch.cuda.get_device_name(0),flush=True)
props = torch.cuda.get_device_properties(0)
assert props.gcnArchName.split(":")[0] == "gfx942"
device = os.environ["K2_DEVICE"]
# Some MI325X runtimes return a generic name. Check the full-device HBM class as well.
expected = 192 if device == "MI300X" else 256
assert abs(props.total_memory / (1 << 30) - expected) < 4, (device, props.total_memory)
assert device in props.name or props.name == "AMD Radeon Graphics", props.name
torch.backends.cuda.preferred_rocm_fa_library("aotriton")
print("K2_AOT",str(torch.backends.cuda.preferred_rocm_fa_library()),flush=True)
assert str(torch.backends.cuda.preferred_rocm_fa_library()).endswith(".AOTriton")
gpu_id=getattr(torch.cuda.get_device_properties(0),"uuid",None)
if gpu_id is not None:
    print("K2_GPU_UUID_SHA256",hashlib.sha256(str(gpu_id).encode()).hexdigest(),flush=True)
assert os.environ["K2_IFM_REVISION"]==REVISIONS[size]
root=Path(os.environ["K2_IFM_CHECKPOINT"])
d=json.loads((root/"verified_files.json").read_text())
assert d["revision"]==REVISIONS[size] and d["repo"]==f"IFM/K2-Horizon-{size}"
verified=json.loads((Path("examples/megatron/k2_horizon/checkpoint-hashes.json")).read_text())[size]
assert d["revision"]==verified["revision"] and d["repo"]==verified["repo"]
d=verified
must={"config.json","tokenizer.json","model.safetensors.index.json"}
must.update(json.loads((root/"model.safetensors.index.json").read_text())["weight_map"].values())
assert must <= set(d["files"])
total=0
for name,digest in d["files"].items():
    src=root/name
    assert src.is_file() and src.name==name and not src.is_symlink()
    n=src.stat().st_size
    sha=hashlib.sha256() if len(digest)==64 else hashlib.sha1(f"blob {n}\0".encode())
    with src.open("rb") as fp:
        while chunk:=fp.read(4<<20):
            sha.update(chunk)
    assert sha.hexdigest()==digest
    total+=n
print("K2_CACHE_CHECK",size,len(d["files"]),total,flush=True)
sys.path.insert(0,"primus/backends/megatron/k2_horizon")
import k2_fused,k2_ce,k2_fsdp
spec=k2_fsdp.get_spec(size)
torch.manual_seed(668)
k2_fused.self_test(spec["hidden_size"],spec["groups"],spec["ffn_hidden_size"])
k2_ce.self_test()
if Path("primus/backends/megatron/k2_horizon/widecheck.py").is_file():
    import widecheck
    widecheck.check(size)
if Path("primus/backends/megatron/k2_horizon/k2_rope.py").is_file():
    import k2_rope
    k2_rope.self_test()
torch.cuda.synchronize()
print("K2_TUNE_VERIFIED",size,flush=True)
