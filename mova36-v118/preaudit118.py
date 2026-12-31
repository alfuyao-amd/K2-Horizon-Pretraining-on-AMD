"""Closed-writer evidence staging. No network, GPU access, directory scanning outside the private snapshot, or scoring."""
from pathlib import Path
import hashlib,json,os,re,runpy,shutil,stat,sys,time
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode and sys.flags.no_site
HERE=Path(__file__).resolve().parent
VAR='source118l'
M=1<<20
PHYS='result/'+VAR+'-physical.json'
WL='51ca7d49c097f5fa15800a9470c297abf6559328a288a3d1bc49017d2791ad91'
LG='e67d5eaaff6d49650581b185c281ed36e258a282d0853eb343ba5287c94b0d4f'
def digest(b):
    return hashlib.sha256(b).hexdigest()
def dump(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode('ascii')+b'\n'
def snap(s):
    return s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_uid,s.st_size,s.st_mtime_ns,s.st_ctime_ns
def owner(s):
    if hasattr(os,'getuid'):assert s.st_uid==os.getuid()
def directory(p,private=False):
    assert p.is_absolute() and p.resolve(strict=True)==p and not p.is_symlink()
    st=p.lstat()
    assert stat.S_ISDIR(st.st_mode)
    owner(st)
    if private and os.name=='posix':assert st.st_mode&0o777==0o700
def regular(p,limit=64*M):
    assert p.is_absolute() and p.resolve(strict=True)==p and not p.is_symlink()
    st=p.lstat()
    owner(st)
    assert stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_size<=limit
    return snap(st)
def measure(p,into=None,expected=None):
    basis=regular(p)
    if expected is not None:assert expected==basis
    h=hashlib.sha256()
    n=0
    with p.open('rb') as f:
        assert snap(os.fstat(f.fileno()))==basis
        while block:=f.read(M):
            n+=len(block)
            assert n<=basis[5]
            h.update(block)
            if into is not None:assert into.write(block)==len(block)
        assert n==basis[5] and snap(os.fstat(f.fileno()))==basis
    assert regular(p)==basis
    return h.hexdigest(),n
def small(p,limit=65536):
    a=regular(p,limit)
    data=p.read_bytes()
    assert len(data)==a[5] and regular(p,limit)==a
    return data
def durable(f,data=b''):
    if data:assert f.write(data)==len(data)
    f.flush()
    os.fsync(f.fileno())
def new(p,data):
    with p.open('xb') as f:durable(f,data)
    assert small(p)==data
def names():
    item=small(HERE/'whitelist118.txt')
    assert digest(item)==WL and measure(HERE/'ledger76.py')[0]==LG
    names=item.decode('ascii').splitlines()
    assert names==sorted(set(names)) and len(names)==114 and PHYS in names
    ledgers=[n for n in names if n.startswith('result/ledger76/')]
    first=[n for n in names if n!=PHYS and n not in ledgers]
    assert len(first)==97 and len(ledgers)==16
    return first+ledgers
def original(n):
    return n.replace('result/ledger76/','result/')
def length_ok(n,k):
    return k>0 or ('/logs/pre_trainer/' in n and n.endswith('.log'))
def identify(root,job):
    assert re.fullmatch('[1-9][0-9]{0,18}',job)
    directory(root)
    directory(root/'result')
    for p in (HERE/'preaudit118.py',HERE/'SHA256SUMS'):regular(p)
    code=measure(HERE/'preaudit118.py')[0]
    source=measure(HERE/'SHA256SUMS')[0]
    study=small(root/'study.json',M)
    x=json.loads(study)
    assert x['variant']==VAR and x['source_sha256']==source
    assert json.loads(small(root/'result/summary.json',64*M))['private_direct']==VAR
    return dict(job=job,variant=VAR,helper=code,source=source,study=digest(study),whitelist=WL,ledger=LG)
def marker(snapshot,records,utc):
    assert re.fullmatch(r'20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z',utc)
    count=len(records)
    assert count in (97,113)
    return dict(utc=utc,count=count,bytes=sum(r[1]for r in records),metadata=digest(small(snapshot/'identity.json')),
                journal=digest(b''.join(map(dump,records))),official=False)
def restore_one(pair):
    a,b=pair
    ledger=runpy.run_path(str(HERE/'ledger76.py'))
    assert ledger['restore'](ledger['regular76'](a),a.name)==ledger['regular76'](b)
    return True
def check(snapshot,meta,root=None):
    directory(snapshot,True)
    order=names()
    assert small(snapshot/'identity.json')==dump(meta)
    raw=small(snapshot/'journal.jsonl')
    lines=raw.splitlines(keepends=True)
    assert len(lines)==113
    total=0
    records=[]
    files={'identity.json','journal.jsonl','complete97.json','complete113.json'}
    for name,ln in zip(order,lines,strict=True):
        p=snapshot/'files'/name
        h,k=measure(p)
        total+=k
        row=[name,k,h]
        assert dump(row)==ln and total<=1024*M and length_ok(name,k)
        if root is not None:assert measure(root/name)==(h,k)
        files.add('files/'+name)
        records.append(row)
        if len(records)in (97,113):
            saved=small(snapshot/f'complete{len(records)}.json')
            assert saved==dump(marker(snapshot,records,json.loads(saved)['utc']))
    for item in snapshot.rglob('*'):
        if item.is_dir():directory(item,True)
        else:
            regular(item)
            files.remove(item.relative_to(snapshot).as_posix())
    assert not files
    if root is not None:
        pairs=[(root/n,root/original(n)) for n in order[97:]]
        if sys.platform=='linux':
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing
            with ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'))as ex:
                assert list(ex.map(restore_one,pairs))==[True]*16
        else:
            assert all(map(restore_one,pairs))
    return total
def stage(root,snapshot,meta):
    directory(snapshot.parent,True)
    assert not os.path.lexists(snapshot) and not os.path.lexists(root/'result/ledger76')
    assert not os.path.lexists(root/PHYS)
    order=names()
    initial={n:regular(root/original(n)) for n in order}
    assert len({s[:2]for s in initial.values()})==113 and all(length_ok(n,s[5])for n,s in initial.items())
    assert measure(root/'study.json')[0]==meta['study']
    assert shutil.disk_usage(snapshot.parent).free>=(1024+520+48+64)*M
    assert sum(initial[n][5]for n in order[:97])<=1024*M
    snapshot.mkdir(mode=0o700)
    directory(snapshot,True)
    new(snapshot/'identity.json',dump(meta))
    records=[]
    total=0
    with (snapshot/'journal.jsonl').open('xb') as log:
        for group in (order[:97],order[97:]):
            if len(group)==16:
                assert all(regular(root/original(n))==initial[n]for n in group)
                runpy.run_path(str(HERE/'ledger76.py'))['cleanlogs76'](root/'result')
            info={n:regular(root/n) for n in group}
            assert total+sum(s[5]for s in info.values())<=1024*M
            for n in group:
                if n==original(n):assert info[n]==initial[n]
                target=snapshot/'files'/n
                target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                directory(target.parent,True)
                with target.open('xb')as f:
                    h,k=measure(root/n,f,info[n])
                    durable(f)
                assert measure(target)==(h,k)
                total+=k
                record=[n,k,h]
                durable(log,dump(record))
                records.append(record)
            assert small(snapshot/'journal.jsonl')==b''.join(map(dump,records))
            stamp=marker(snapshot,records,time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            new(snapshot/f'complete{len(records)}.json',dump(stamp))
            print('PREAUDIT118',json.dumps(stamp),int(time.time()),flush=True)
    return total
def main():
    assert len(sys.argv)==3 and sys.argv[1] in ('stage','verify')
    os.umask(0o077)
    root=Path(sys.argv[2]).parent
    assert sys.argv[2]==str(root/'result')
    directory(root,True)
    assert os.environ['MOVA_PRE118_ROOT']==str(root)
    assert os.environ['MOVA_PRE118']==str(HERE/'preaudit118.py')
    assert os.environ['MOVA_PRE118_SHA']==measure(HERE/'preaudit118.py')[0]
    job=os.environ['MOVA_PRE118_JOB']
    assert small(root/'run-id',20)==(job+'\n').encode()
    snapshot=root/'preaudit'
    meta=identify(root,job)
    start=time.monotonic()
    n=stage(root,snapshot,meta)if sys.argv[1]=='stage'else check(snapshot,meta,root)
    print('PREAUDIT118_DONE',sys.argv[1],meta['job'],n,round(time.monotonic()-start,6),flush=True)
if __name__=='__main__':main()
