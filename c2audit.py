"""C2 inventory and consistency checks for a guard-stopped development run."""
from c2common import R,S,H,C,path,sha,dump,get,iso,SRC
import sys

def verify():
    from c2residual import require_human
    assert not (R/'final').exists()
    assert all(sha(S/n)==h for n,h in C['seed_files'].items())
    run=get(R/'inputs.json')
    assert run['protocol']==sha(SRC/'C2_PROTOCOL.md') and run['config']==sha(SRC/'C2.json')
    arm=R/'arms'/H
    tab=get(arm/'records.json')
    assert tab['train']==sha(path('train')) and tab['wide']==sha(path('wide'))
    assert len(tab['trials'])==8 and len(tab['dev'])==192 and len(tab['updates'])==128
    assert all(v['steps']==65536 and v['actor_l2']>0 and v['critic_l2']>0 for v in tab['trials'])
    assert not get(R/'human-finished.json')['qualified']
    stats=dict(host=H,human_steps=sum(v['steps'] for v in tab['trials']),guard_checked=False,
       formal_rows=0,metrics=0,traces=0,control_series=0,video_frames={},arm=sha(arm/'records.json'))
    for f in R.rglob('metrics.json'):
        m=get(f)
        if isinstance(m,list):
            assert all(r['split'] in ('train','wide') for r in m)
            continue
        assert m['split'] in ('dev','paired','wide')
        assert m['resets']==1 and (f.parent/'ok').read_text()==sha(f)
        stats['metrics']+=1
        if m.get('trace_sha'):
            p=f.parent/'trace.npz'
            if not p.exists():p=f.parent/'last2.npz'
            assert sha(p)==m['trace_sha'],p
            stats['traces']+=1
        if m.get('control_sha'):
            assert sha(f.parent/'control.npz')==m['control_sha']
            stats['control_series']+=1
    if H=='A':
        assert sha(path('test'))==get(path('test').with_suffix('.json'))['digest']
        assert get(path('test').with_suffix('.json'))['bins']==[5]*6
        part=get(R/'partition.json')
        assert part['sources']==162 and part['cross_stride_duplicates']==0
        selection=get(R/'selection.json')
        assert not selection['qualified'] and not selection['locked'] and selection['steps']==1048576
        assert sha(R/'selected/human.npz')==selection['human']
        assert sha(R/'selected/human.pt')==selection['checkpoint']
        try:require_human(R/'selection.json')
        except PermissionError:stats['guard_checked']=True
        else:raise AssertionError('guard must remain closed')
        for mode,video in [('reference','c1-reference'),('failure','passive-failure'),('excerpt','c1-meeting-30s')]:
            rec=get(R/'meeting'/(mode+'-verified.json'))
            assert rec['sha256']==sha(R/'meeting'/(video+'.mp4'))
            stats['video_frames'][mode]=int(rec['stream']['nb_frames'])
        assert stats['video_frames']['excerpt']==750
        assert len(get(R/'diagnostics/switch.json'))==24
        assert len(get(R/'diagnostics/history/old/summary.json'))==24
        if selection['trial']!=0:assert len(get(R/'review/wide.json'))==576
    else:
        lib=R/'library'
        assert get(lib/'training-choice.json')['seal']==sha(lib/'train.json')
        assert len(get(lib/'train.json'))==288 and len(get(lib/'wide.json'))==576
        assert len(list(lib.glob('*/*/replay.json')))==36
        assert all(get(p)['error']==0 for p in lib.glob('*/*/replay.json'))
        assert (lib/'charts/window-pairs.csv').exists()
        stats['library']=sha(lib/'wide.json')
    dump(R/'verified.json',dict(at=iso(),**stats))
    print(stats)
if __name__=='__main__':verify()
