"""Derive shareable summaries from completed private trajectory files."""
from p0 import *
from pathlib import Path


def digest_run(root):
    npzs=list(root.glob('*/trace.npz'))
    allrows=[]
    for path in sorted(npzs):
        out=path.parent
        r=json.loads((out/'metrics.json').read_text())
        assert digest(path)==r['trace_sha'] and (out/'ok').read_text()==digest(out/'metrics.json')
        with np.load(path) as z:
            t={k:z[k] for k in ('pose','time','interval','a2','feet','steps','cmd','exo_in','human_in','loads','heels','capacity','shield','raw')}
            c=compute(t,r['mode'] in MODES[2:],r['mode']=='bare',1)
            assert all(c[k]==r[k] for k in c)
            assert np.allclose((z['act'].astype('f8')**2).sum(1),t['a2'],rtol=1e-6)
            if r['fall'] and not (out/'last2.npz').exists():
                first=max(len(t['time'])-102,0)
                data={k:z[k][24*first if k in ('a2','height','act','force','mechanics') else first:] for k in z.files}
                np.savez_compressed(out/'last2.npz',**data)
        reduced=root/'compact'
        reduced.mkdir(exist_ok=True)
        np.savez_compressed(reduced/(out.name+'.npz'),**{k:v.astype('f4') for k,v in t.items()})
        allrows.append(r)
    return allrows


def compare(root):
    rows=json.loads((root/'summary.json').read_text())
    events=[]
    for r in rows:
        if not r['fall']:continue
        index=r['index']
        name=r['mode']
        s=dict(index=index,fall=name,seconds=r['seconds'])
        f=np.load(root/'compact'/f'{name}-{index:02d}.npz')
        for other in rows:
            if other['index']!=index or other['mode']==name:continue
            y=other['mode']
            g=np.load(root/'compact'/f'{y}-{index:02d}.npz')
            n=min(len(g['time']),len(f['time']))
            # First discrepancies are observational diagnostics only.
            def first(mask):
                hits=np.flatnonzero(mask)
                return float(f['time'][hits[0]]) if len(hits) else None
            s[y]=dict(first_contact_difference=first(np.any(f['feet'][:n-1]!=g['feet'][:n-1],axis=1)),
                first_height_2cm=first(abs(f['pose'][:n,2]-g['pose'][:n,2])>.02),
                first_lateral_5cm=first(abs(f['pose'][:n,1]-g['pose'][:n,1])>.05))
            for method,src in [(name,f),(y,g)]:
                start=max(0,len(f['time'])-102)
                if n<=start+1:
                    s[y][method]=None
                    continue
                a=src['pose'][start:n]
                s[y][method]=dict(last_t=float(src['time'][n-1]),min_h=float(a[:,2].min()),
                    lateral=float(a[-1,1]-a[0,1]),yaw_delta=float(np.unwrap(a[:,3])[-1]-a[0,3]),
                    heel_width=float(np.mean(abs(np.diff(src['heels'][start:n-1,:,1],axis=1)))),
                    gap=None if method=='bare' else float(src['interval'][start:n-1,1:3].max()))
        events.append(s)
    write(root/'failures.json',events)


if __name__=='__main__':
    import sys
    for x in sys.argv[1:]:
        root=Path(x)
        if (root/'checks.ok').exists():continue
        rows=digest_run(root)
        assert len(rows)==len(json.loads((root/'summary.json').read_text()))
        compare(root)
        (root/'checks.ok').write_text(str(len(rows)))
        print(x,len(rows))

