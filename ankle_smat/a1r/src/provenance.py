"""Read a locked producer's source as data. Never import an archived program or change a live ticket."""
from host_gate import require_worker
require_worker()
from basis import sha,read,Path
def original(module,stage):
    assert stage in ('grid','impact','exchange','joint','paired')
    name=Path(module).name
    assert str(module)=='src/'+name and name.endswith('.py')
    q=read('queue/'+stage+'.json')
    assert q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['trainable']=='human'
    assert q['mode']=='bare' and q['lock']==sha('inputs.lock.json')
    expected=q['source'][name]
    for f in [Path(module),Path('work/legacy-locked',module),Path('work/ticket-source',module)]:
        if f.is_file() and not f.is_symlink() and sha(f)==expected:return f
    raise ValueError('missing exact producer source: '+name)
def producer(module,stage):
    return sha(original(module,stage))
def evidence_digest(module,digest,stage):
    # Source records created before the worker restriction are read-only and still require exact provenance.
    if sha(module)==digest:return digest
    if not Path('queue',stage+'.json').is_file():
        # An impact pilot may predate its dispatch. Cross-check its archived code and recorded data.
        assert stage=='impact' and module in ('src/impact_basis.py','src/impact_release.py')
        old=Path('work/legacy-locked',module)
        assert not old.is_symlink() and sha(old)==digest
    else:assert producer(module,stage)==digest
    return digest
