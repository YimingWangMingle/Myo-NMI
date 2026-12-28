"""Run on the Mac. Verify backup bytes only, no statistical analysis or simulation."""
from pathlib import Path
import csv,json,hashlib,tarfile,zipfile,os,sys
os.chdir(Path(__file__).resolve().parents[1])
def check(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for v in iter(lambda:f.read(4<<20),b''):h.update(v)
    return h.hexdigest()
def index(p):
    values={}
    for line in p.read_text().splitlines():
        digest,f=line.split('  ',1)
        assert f not in values and not Path(f).is_absolute() and '..' not in Path(f).parts
        values[f]=digest
        assert check(p.parent/f)==digest,f
    return len(values)
def volume(d):
    count=index(d/'SHA256SUMS')
    ids=set()
    size=0
    files=0
    for i in sorted(d.glob('*.index.json')):
        contents=json.loads(i.read_text())
        path=d/i.name.replace('.index.json','.tar')
        assert contents['bytes']==path.stat().st_size
        size+=path.stat().st_size
        with tarfile.open(path,'r') as archive:
            names=set()
            for m in archive:
                assert m.isfile() and m.name not in names
                names.add(m.name)
                f=Path(m.name)
                assert not f.is_absolute() and '..' not in f.parts
                h=hashlib.sha256()
                with archive.extractfile(m) as src:
                    for v in iter(lambda:src.read(2<<20),b''):h.update(v)
                assert h.hexdigest()==contents['files'][m.name],m.name
                files+=1
                if m.name.startswith('results/runs/') and f.name=='trace.npz':
                    assert f.parent.name not in ids
                    ids.add(f.parent.name)
            assert names==set(contents['files'])
    return ids,dict(checked_outer=count,checked_inner=files,bytes=size,cases=len(ids),manifest=check(d/'SHA256SUMS'))
if __name__=='__main__':
    total=set()
    out={}
    for h in 'AB':
        ids,x=volume(Path('Archive')/h)
        assert not (ids & total)
        out[h]=x
        total.update(ids)
    d=Path('Delivery')
    out['handoff']=index(d/'handoff.sha')
    out['report']=index(d/'report/SHA256SUMS')
    with (d/'report/manifest.csv').open() as f:
        assert total=={x['id'] for x in csv.DictReader(f)} and len(total)==1308
    with zipfile.ZipFile(d/'H2_meeting.zip') as z:
        assert z.testzip() is None and len([x for x in z.namelist() if x.endswith('.mp4')])==5
        for n in z.namelist():
            assert hashlib.sha256(z.read(n)).hexdigest()==check(d/'report'/n)
    out['video_count']=5
    out['zip']=check(d/'H2_meeting.zip')
    out['report_sha']=check(d/'report/SHA256SUMS')
    Path('VERIFIED.json').write_text(json.dumps(out,indent=2)+'\n')
    print('verified',len(total),out['report'],out['zip'],out['report_sha'])

