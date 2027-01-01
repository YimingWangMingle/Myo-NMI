"""Reject computation unless an authenticated operator provisioned this exact worker and run."""
import hashlib,os,sys,json,socket,time
from pathlib import Path
def identity(root):
    node=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    st=root.stat()
    payload=f'{node}\n{socket.gethostname()}\n{st.st_dev}-{st.st_ino}\n{root}\n'
    return hashlib.sha256(payload.encode()).hexdigest()
def deny(why):
    raise SystemExit('A1-R server-only execution denied. '+why)
def require_worker(role=None):
    if not __debug__ or sys.platform!='linux' or os.uname().sysname!='Linux':
        deny('Only the two enrolled Linux workers may run project computations.')
    h=os.environ.get('H')
    if h not in ('A','B') or role is not None and h!=role:deny('Worker role is missing or mismatched.')
    root=next((p for p in Path(__file__).resolve().parents if (p/'ops/compute-pins.json').is_file()),None)
    if root is None:deny('No SSH-enrolled run.')
    pins=root/'ops/compute-pins.json'
    if pins.is_symlink() or pins.stat().st_mode & 0o022:deny('Invalid enrollment permissions.')
    cfg=json.loads(pins.read_text())
    if cfg.get('scope')!='A1-R' or cfg.get('run')!=root.name or set(cfg.get('hosts',{}))!={'A','B'}:deny('Wrong run.')
    if len(set(cfg['hosts'].values()))!=2 or cfg['hosts'][h]!=identity(root):deny('Host identity differs from enrollment.')
    if hashlib.sha256((root/'inputs.lock.json').read_bytes()).hexdigest()!=cfg['inputs']:deny('Input lock mismatch.')
    if time.time()>=json.loads((root/'inputs/lease.json').read_text())['stop']:deny('Compute lease expired.')
    if (root/'STOP').exists() or (root/'STOPPED_AFTER_A1R').exists():deny('Run is stopped.')
    # Some non-interactive SSH shells inherit a host-wide mask. Use the enrolled allocation only.
    inventory=json.loads((root/'logs/preflight.json').read_text())
    cpus=set(inventory['capacity']['permitted'])
    if inventory['host']!=h or str(root)!=inventory['cwd'] or not cpus or len(cpus)!=inventory['capacity']['affinity']:
        deny('Unexpected worker allocation.')
    current=os.sched_getaffinity(0)
    if not current & cpus:deny('Outside the enrolled CPU set.')
    if not current<=cpus:os.sched_setaffinity(0,current & cpus)
    if not os.sched_getaffinity(0)<=cpus:deny('Could not honor enrolled CPU set.')
    return h
if __name__=='__main__':print('verified',require_worker(sys.argv[1] if len(sys.argv)>1 else None))
