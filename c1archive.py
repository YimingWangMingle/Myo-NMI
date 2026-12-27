"""Hash or verify the portable C1 simulation artifacts, excluding temporary files."""
from pathlib import Path
from hashlib import sha256
import sys,json
def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def create():
    assert Path('results/verified.json').is_file()
    files=[]
    for folder in ['logs','seed','results']:
        for p in sorted(Path(folder).rglob('*')):
            if p.is_symlink() or not p.is_file() or p.suffix in ['.part','.tmp']:continue
            files.append([p.as_posix(),p.stat().st_size,digest(p)])
    tmp=Path('archive.part')
    tmp.write_text(json.dumps(files,indent=1)+'\n')
    tmp.replace('archive.json')
    print('sealed',len(files),sum(n for p,n,h in files),digest(Path('archive.json')))
def verify(root):
    meta=root/'archive.json'
    rows=json.loads(meta.read_text())
    failures=[]
    for name,n,h in rows:
        p=root/name
        assert p.resolve().is_relative_to(root.resolve())
        if not p.is_file() or p.stat().st_size!=n or digest(p)!=h:failures.append(name)
    print(root.name,len(rows),sum(n for p,n,h in rows),digest(meta),'mismatches',len(failures))
    if failures:raise ValueError(failures[:6])
if __name__=='__main__':
    if sys.argv[1]=='create':create()
    elif sys.argv[1]=='verify':
        for a in sys.argv[2:]:verify(Path(a))

