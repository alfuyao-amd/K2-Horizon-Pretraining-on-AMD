"""Lossless field-list JSONL for existing rows. Only 5 exact ordered memory schemas are columnized."""
from pathlib import Path
import hashlib,json,re,sys,os,time
TAG='@76'
FIELDS=tuple(tuple(z.split())for z in (
    'peak retries oom device requested requested_in requested_out allocated allocated_in allocated_out active active_in active_out reserved reserved_in reserved_out blocks blocks_in blocks_out live live_in live_out free total capacity after_query queried_peak query_retries query_oom end_device legacy',
    'positive requested_le_allocated allocated_le_active active_le_reserved reserved_le_capacity',
    'checks prior pending_bytes pending_blocks requested_excess requested_le_active',
    'peak retries oom device requested requested_in requested_out allocated allocated_in allocated_out active active_in active_out reserved reserved_in reserved_out blocks blocks_in blocks_out live live_in live_out end_device legacy',
    'delta logical physical retired_blocks returned charged_release'))
NAMES={s:i for i,s in enumerate(FIELDS)}
assert __debug__ and len(NAMES)==len(FIELDS)==5
def dump(x):return json.dumps(x,allow_nan=False,separators=(',',':')).encode('ascii')
def signature(b):return hashlib.sha256(b).hexdigest()
def exact(pairs):
    d=dict(pairs)
    assert len(d)==len(pairs)
    return d
def column(d):
    assert TAG not in d
    k=NAMES.get(tuple(d))
    return d if k is None else {TAG:[k,*d.values()]}
def expand(d):
    if TAG not in d:return d
    q=d[TAG]
    assert len(d)==1 and type(q)is list and q and type(q[0])is int and 0<=q[0]<len(FIELDS)
    return dict(zip(FIELDS[q[0]],q[1:],strict=True))
def transform(body,name):
    assert re.fullmatch(r'(rank|trace118l)-[0-7]\.jsonl',name) and 0<len(body)<=64<<20 and body.endswith(b'\n')
    raw=body.splitlines(keepends=True)
    header=[name,len(raw),len(body),signature(body),FIELDS]
    out=[dump(header)+b'\n']
    for i,ln in enumerate(raw):
        d=json.loads(ln,object_pairs_hook=lambda pairs:column(exact(pairs)))
        assert type(d)is dict and 'event'in d
        out.append(dump([i,signature(ln),d])+b'\n')
    b=b''.join(out)
    assert len(b)<=64<<20
    return b
def restore(b,name):
    assert re.fullmatch(r'(rank|trace118l)-[0-7]\.jsonl',name) and 0<len(b)<=64<<20 and b.endswith(b'\n')
    hdr,*rows=b.splitlines(keepends=True)
    v=json.loads(hdr)
    assert type(v)is list and len(v)==5 and v[0]==name and type(v[1])is int and v[1]==len(rows)>0
    assert type(v[2])is int and 0<v[2]<=64<<20 and hdr==dump([name,len(rows),v[2],v[3],FIELDS])+b'\n'
    result=bytearray()
    for i,ln in enumerate(rows):
        q=json.loads(ln,object_pairs_hook=lambda pairs:expand(exact(pairs)))
        assert type(q)is list and len(q)==3 and type(q[0])is int and q[0]==i and type(q[2])is dict and 'event'in q[2]
        line=dump(q[2])+b'\n'
        assert signature(line)==q[1] and len(result)+len(line)<=v[2]
        result.extend(line)
    assert len(result)==v[2] and signature(result)==v[3]
    return bytes(result)

def regular76(p):
    assert p.resolve()==p and not p.is_symlink() and p.is_file()
    before=p.stat()
    assert before.st_nlink==1 and 0<before.st_size<=64<<20
    raw=p.read_bytes()
    after=p.stat()
    fields=('st_dev','st_ino','st_mode','st_nlink','st_size','st_mtime_ns','st_ctime_ns')
    assert len(raw)==before.st_size and all(getattr(before,k)==getattr(after,k)for k in fields)
    return raw
def _worker76(folder,rank):
    assert type(rank)is int and rank in range(8)
    for tag in ('rank','trace118l'):
        name=f'{tag}-{rank}.jsonl'
        src=folder/name
        if not src.exists():continue
        initial=time.monotonic()
        raw=regular76(src)
        dst=folder/'ledger76'/name
        assert dst.resolve()==dst and not dst.exists()
        frame=transform(raw,name)
        assert restore(frame,name)==raw
        with dst.open('xb')as f:
            assert f.write(frame)==len(frame)
        assert regular76(dst)==frame and regular76(src)==raw
        print('LEDGER76',name,len(raw),signature(raw),len(frame),signature(frame),
              round(time.monotonic()-initial,6),flush=True)
        del frame,raw
def cleanlogs76(folder):
    """After training only. Publish complete reversible JSONL members, preserving original files."""
    import subprocess
    folder=Path(folder)
    assert folder.resolve()==folder and folder.is_dir() and not folder.is_symlink()
    missing=[]
    for rank in range(8):
        for tag in ('rank','trace118l'):
            if not (folder/f'{tag}-{rank}.jsonl').exists():missing.append((tag,rank))
    if len(missing)==16 and not (folder/'summary.json').exists():return
    if (folder/'summary.json').is_file():assert not missing
    out=folder/'ledger76'
    out.mkdir()
    assert out.resolve()==out
    start=time.monotonic()
    workers=[]
    try:
        for rank in range(8):
            workers.append(subprocess.Popen([sys.executable,'-IBS',str(Path(__file__).resolve()),str(folder),str(rank)]))
    finally:
        codes=[x.wait()for x in workers]
    assert codes==[0]*8 and len(list(out.iterdir()))==16-len(missing)
    print('LEDGER76_DONE',16-len(missing),round(time.monotonic()-start,6),flush=True)
MAX=64<<20
MAGIC=b"REFUSED118\t"
def sha(raw):
    return hashlib.sha256(raw).hexdigest()
def identity(context,name):
    if not re.fullmatch('[0-9a-f]{64}',context) or not re.fullmatch('(rank|trace118l)-[0-7][.]jsonl',name):
        raise ValueError('identity')
def header(items):
    return MAGIC+json.dumps(items,allow_nan=False,separators=(',',':')).encode('ascii')+b'\n'
def seal(body,name,context,codec):
    identity(context,name)
    if type(body)!=bytes or len(body)>MAX:
        raise ValueError('source bytes')
    n=body.rfind(b'\n')+1
    prefix=b''
    kind='empty' if not body else 'tail'
    if n:
        try:
            prefix=codec['transform'](body[:n],name)
            if codec['restore'](prefix,name)!=body[:n]:
                raise ValueError('not a canonical source')
            kind='lines'
        except (ValueError,KeyError,AssertionError,UnicodeError,TypeError,RecursionError,OverflowError):
            kind='raw'
            n=0
            prefix=b''
    frame=header([context,name,kind,len(body),sha(body),n,len(prefix)])+prefix+body[n:]
    if len(frame)>MAX:
        raise ValueError('output bytes, retain source in separate failure evidence only')
    return frame
def unseal(frame,name,context,codec,digest):
    identity(context,name)
    if type(frame)!=bytes or not 0<len(frame)<=MAX or sha(frame)!=digest or not frame.startswith(MAGIC):
        raise ValueError('refusal evidence mismatch')
    first,nl,data=frame.partition(b'\n')
    if not nl or len(first)>512:
        raise ValueError('header size')
    info=json.loads(first[len(MAGIC):])
    if type(info)!=list or len(info)!=7 or header(info)!=first+nl or info[:2]!=[context,name]:
        raise ValueError('header identity')
    kind,length,key,n,k=info[2:]
    if not all(type(v)==int for v in (length,n,k)) or not (0<=n<=length<=MAX and 0<=k<=len(data)):
        raise ValueError('counts')
    if kind not in ('lines','empty','tail','raw') or (kind=='lines')!=(n>0) or bool(n)!=bool(k):
        raise ValueError('format')
    prefix=codec['restore'](data[:k],name)if k else b''
    body=prefix+data[k:]
    if len(prefix)!=n or len(body)!=length or sha(body)!=key or seal(body,name,context,codec)!=frame:
        raise ValueError('native bytes or noncanonical frame')
    return body

def failed_body118(path):
    before=path.lstat()
    assert not path.is_symlink() and path.is_file() and path.resolve(strict=True)==path
    assert before.st_nlink==1 and 0<=before.st_size<=MAX
    raw=path.read_bytes()
    after=path.lstat()
    assert len(raw)==before.st_size and all(getattr(before,k)==getattr(after,k)for k in ('st_dev','st_ino','st_mode','st_nlink','st_size','st_mtime_ns','st_ctime_ns'))
    return raw

def write118(path,data):
    assert path.resolve()==path
    with path.open('xb')as f:
        assert f.write(data)==len(data)
        f.flush()
        os.fsync(f.fileno())
    assert failed_body118(path)==data

def failed_rank118(arg):
    folder,rank,context=arg
    rows=[]
    for tag in ('rank','trace118l'):
        name=f'{tag}-{rank}.jsonl'
        src=folder/name
        if not os.path.lexists(src):
            rows.append([name,'absent'])
            continue
        try:
            raw=failed_body118(src)
            frame=seal(raw,name,context,globals())
            assert unseal(frame,name,context,globals(),sha(frame))==raw
            dst=folder/'refused118'/(name+'.part')
            write118(dst,frame)
            assert failed_body118(src)==raw
            row=[name,'saved',len(raw),sha(raw),len(frame),sha(frame),raw.count(b'\n'),len(raw)-raw.rfind(b'\n')-1]
        except Exception as exc:
            row=[name,'incomplete',type(exc).__name__]
        rows.append(row)
    return rows

def failed118(root,err):
    """Post-failure only. Never used by an acceptance path. Preserve initial exception."""
    try:
        assert isinstance(err,BaseException)
        folder=Path(root)/'result'
        assert folder.resolve(strict=True)==folder and folder.is_dir() and not folder.is_symlink()
        job=os.environ['MOVA_PRE118_JOB']
        assert re.fullmatch('[1-9][0-9]{0,18}',job) and failed_body118(folder.parent/'run-id')==(job+'\n').encode()
        study=failed_body118(folder.parent/'study.json')
        source=signature(regular76(Path(__file__).resolve().with_name('SHA256SUMS')))
        meta=json.loads(study)
        assert meta['variant']=='source118l' and meta['source_sha256']==source
        basis=dict(accepted=False,variant='source118l',job=job,study=sha(study),source=source,
                   ledger=sha(regular76(Path(__file__).resolve())),first_error=type(err).__name__)
        context=sha(dump(basis))
        output=folder/'refused118'
        output.mkdir(mode=0o700)
        assert output.resolve()==output
        todo=[(folder,r,context)for r in range(8)]
        if sys.platform=='linux' and __name__ not in ('<run_path>','__main__'):
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork')) as pool:
                grouped=list(pool.map(failed_rank118,todo))
        else:
            grouped=list(map(failed_rank118,todo))
        rows=[item for part in grouped for item in part]
        assert len(rows)==16
        body=dump(dict(identity=basis,context=context,records=rows))+b'\n'
        write118(output/'manifest.json',body)
        print('REFUSED118',signature(body),[row[1]for row in rows],flush=True)
        return True
    except Exception as other:
        print('REFUSED118_INCOMPLETE',type(other).__name__,flush=True)
        return False

if __name__=='__main__':
    assert sys.flags.isolated and sys.dont_write_bytecode and len(sys.argv)==3
    _worker76(Path(sys.argv[1]),int(sys.argv[2]))
