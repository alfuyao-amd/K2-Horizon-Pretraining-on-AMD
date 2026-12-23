"""Read separate private-stream safety probe logs only. A passing probe is not a qualifying benchmark."""
import json, sys, re, pathlib
def validate(path,cap):
    text=path.read_text(errors="replace")
    decoder=json.JSONDecoder()
    def matches(prefix):
        values=[decoder.raw_decode(text[pos.start():])[0] for pos in re.finditer(re.escape(prefix),text)]
        assert len(values)==8 and sorted(x['rank']for x in values)==list(range(8))
        return sorted(values,key=lambda x:x['rank'])
    masks=matches('{"rank":')
    hist=matches('{"nccl":')
    restored=sorted(int(v) for v in re.findall(r"MOVA_PRIVATE_RESTORED rank=(\d+) ok", text))
    assert restored==list(range(8))
    for d in masks:
        assert d["inherited_cus"]==d["visible_cus"]==256 and d["words"]==8
        assert d["inherited_sha256"]==d["requested_sha256"]==d["readback_sha256"]
        assert d["flags"]==d["priority"]==0 and d["pool"]==cap and d["private_current"] and d["hip"]=='7.18.26451'
    for x in hist:
        assert x["main_private"] and not x["stream_shared"] and not x["hsa_shared"]
        assert x["env"]==dict(GPU_MAX_HW_QUEUES=str(cap),TORCH_NCCL_HIGH_PRIORITY="1",DEBUG_HIP_DYNAMIC_QUEUES=None,DEBUG_HIP_IGNORE_STREAM_PRIORITY=None)
        assert x["nccl"]+x["dda"]>=38 and x["compute"]>=33
        queues={q for g,s,q,n in x["hist"] if g in ("nccl","dda")}
        calc={q for g,s,q,n in x["hist"] if g=="compute"}
        assert len(calc)==1 and queues and calc.isdisjoint(queues) and None not in calc|queues
        if cap==1:assert len(queues)==1
        print(x['rank'],x['nccl'],x['dda'],x['compute'],'worker',sorted(calc),'collective',sorted(queues),'overlap_us',x['overlap_us'])
if __name__=="__main__":
    validate(pathlib.Path(sys.argv[1]),int(sys.argv[2]))
    print("PROBE_CHECK_PASS",sys.argv[1])
