"""Complete both private archives after cross-host confirmation. Run from the coordinator."""
from pathlib import Path
import sys, os, shlex, subprocess as sp, json, time, fcntl
from concurrent.futures import ThreadPoolExecutor
import h1bridge as b
from h1archive import fetch
O=b.O
def job(h,cmd):
    return b.remote(h,'export H='+h+' && . src/h1env.sh && '+cmd,timeout=900)
def ledger(src,dst):
    tmp=O/'final'/src
    info=['progress.jsonl','status.json']
    b.sync_files(src,tmp,['results/'+x for x in info])
    s=b.read(tmp/'status.json')
    assert s['host']==src and s['stage'] in ('waiting','confirmed')
    b.remote(dst,'mkdir -p results/other')
    cfg=b.config[dst]
    sp.run(['rsync','-a','--timeout=240','-e',shlex.join(cfg[:-1])]+[str(tmp/x) for x in info]+[cfg[-1]+':h1/results/other/'],check=True)
    sha=b.remote(dst,'sha256sum results/other/progress.jsonl results/other/status.json').decode().splitlines()
    assert [b.digest(tmp/x) for x in info]==[s.split()[0] for s in sha]
def run():
    rec=b.read(O/'confirmed.json')
    assert rec and b.agreement(rec['candidate'],rec['verdict'])
    winner=rec['candidate']['host']
    peer=rec['verdict']['host']
    for h in (winner,peer):
        assert b.remote(h,'test -f results/controls/STOP && cat results/confirmed.json').strip()
        assert json.loads(b.remote(h,'cat results/confirmed.json'))==rec
        job(h,'bash src/h1.sh stop && bash src/h1.sh disarm')
    ledger(peer,winner)
    for h in (winner,peer):
        print(job(h,'python src/h1delivery.py select').decode().strip(),flush=True)
    # Media can take longer than a single SSH session. The verified MP4 cache
    # makes reconnects idempotent, including a reconnect during rendering.
    cmd='python src/h1delivery.py report && bash src/h1.sh render && python src/h1delivery.py meeting'
    name='myo-h1-delivery'
    body="export H="+winner+"; source src/h1env.sh; ( "+cmd+" ) </dev/null >logs/render.log 2>&1; echo $? >logs/delivery.exit"
    start='if ! tmux has-session -t "='+name+'" 2>/dev/null; then tmux new-session -d -s '+name+' '+shlex.quote('bash -c '+shlex.quote(body))+';fi'
    if b.remote(winner,'cat logs/delivery.exit 2>/dev/null || true').strip()!=b'0':
        b.remote(winner,start)
    print('assembling on',winner,flush=True)
    with ThreadPoolExecutor(2) as pool:
        transfer=pool.submit(fetch,peer,True)
        while True:
            x=b.remote(winner,'if tmux has-session -t "='+name+'" 2>/dev/null; then echo running; else cat logs/delivery.exit;fi').strip()
            if x!=b'running':break
            time.sleep(90)
        assert x==b'0', 'inspect logs/render.log'
        fetch(winner,True)
        transfer.result()
    m=Path('Results')/winner/'delivery'
    for line in (m/'SHA256SUMS').read_text().splitlines():
        dg,name=line.split('  ',1)
        assert b.digest(m/name)==dg
    b.put(O/'delivered.json',dict(confirmed=rec,archive=b.digest(m/'Myo-NMI-H1-Meeting.zip'),at=b.stamp()))
if __name__=='__main__':
    os.umask(0o077)
    b.config=b.read(O/'connections.json')
    with (O/'delivery.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (O/'confirmed.json').exists():
            if len(sys.argv)<2 or sys.argv[1]!='watch':raise SystemExit('No signed-off development candidate')
            time.sleep(60)
        if not (O/'delivered.json').exists():run()
