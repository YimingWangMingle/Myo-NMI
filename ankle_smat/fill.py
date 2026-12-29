"""Opportunistic, low-priority diagnostic queue, separate from model selection."""
from evaluate import *
from resources import val,pressure
import subprocess
from collections import defaultdict
def descendants(pid):
    root=Path('/proc')/str(pid)
    try:
        parts=(root/'stat').read_text().rsplit(')',1)[1].split()
        stat={pid:sum(int(parts[k]) for k in (11,12,13,14))/os.sysconf('SC_CLK_TCK')}
        for child in val(root/'task'/str(pid)/'children').split():
            stat.update(descendants(int(child)))
        return stat
    except (OSError,IndexError):return {}
def branch_cpu():
    total=0
    for session in ['ankle_a1train','ankle_a1base','ankle_a1smoke','ankle_reassess']:
        p=subprocess.run(['tmux','list-panes','-t',session,'-F','#{pane_pid}'],text=True,capture_output=True)
        if p.returncode==0:
            for pid in p.stdout.split():total+=sum(descendants(int(pid)).values())
    return total
def lower_priority():
    os.nice(12)
def plan():
    # Unique H1 controls for both arms. Diagnostic crossover episodes never rank a model.
    jj=[]
    initial=SEED/'h1_selected.npz'
    def append(name,mode,policy,index,sec,feat,group,save):
        folder=STAGE/'support'/H/name/str(sec)
        if not (folder/f'{index:02}.json').exists():
            jj.append((folder,mode,policy,sha(policy),index,sec,feat,group,save))
    for group,mode,n in ([('dev','mass',24),('challenge','passive',12)] if H=='A' else [('challenge','bare',12)]):
        for i in range(n):append(f'h1-{mode}-{group}',mode,initial,i,90,.9,group,True)
    for gate in sorted(SH.glob('*/gate.json')):
        job=gate.parent.name;w=STAGE/'checkpoints'/H/job/'best_train.npz'
        if job.startswith('baseline') or not w.exists():continue
        g=read(gate)
        if sha(w)==g['weights']:continue
        for sec in [5,30]:
            for idx in read(START)['short']:append(job+'-trainbest',g['mode'],w,idx,sec,.90,'dev',False)
    return jj
def main():
    lease(600);preflight();field()
    n=capacity()['workers'];lim=capacity()['capacity'];kind=STAGE/'logs'/f'combined-{H}.jsonl'
    folder=STAGE/'support'/H;folder.mkdir(parents=True,exist_ok=True)
    pending={};allowed=0;queue=plan();done=0;last_count=0
    last=time.monotonic();b=branch_cpu();aux=sum(descendants(os.getpid()).values())
    with ProcessPoolExecutor(n,initializer=lower_priority) as pool:
        while True:
            lease(200)
            now=time.monotonic();dt=now-last
            if dt>=60:
                a=branch_cpu();s=sum(descendants(os.getpid()).values())
                base=max(0.,(a-b)/(dt*lim));spare=(s-aux)/(dt*lim);info=pressure()
                used=base+spare;queue=plan()
                if info['free_MiB']<1700:allowed=0
                elif base<.95:
                    allowed=min(n,max(1,int(math.ceil(max(.01,1-base)*lim))))
                    if used<.95:allowed=min(n,allowed+1)
                else:allowed=0
                j=read(ROOT/'ops/status.json') if (ROOT/'ops/status.json').exists() else {}
                mode=j.get('job','in progress')
                ready=len(queue)
                if mode=='training':
                    progress=STAGE/'checkpoints'/H/j['task']/'progress.json'
                    if progress.exists():main_steps=j['added']+read(progress)['additional']
                    else:main_steps=j['added']
                else:main_steps=j.get('added',0)
                rate=max(0.,(main_steps-last_count)/dt) if last_count else None
                rec=dict(t=time.time(),window_s=dt,main_frac=base,aux_frac=spare,project_frac=used,capacity=lim,
                    secondary_pending=ready,fill_limit=allowed,active=len(pending),secondary_steps=done,training_steps_s=rate,
                    phase=mode,reason=('no independent task' if not ready else 'additional diagnostic workers' if allowed else 'main queue at capacity'),**info)
                with kind.open('a') as f:f.write(json.dumps(rec)+'\n')
                print(round(100*used,1),mode,ready,allowed,flush=True)
                if mode in ['exception','A1_branch_finished','root_cause_review'] and not ready:break
                last=now;aux=s;b=a;last_count=main_steps
            for f in list(pending):
                if f.done():
                    done+=f.result()['ticks']
                    del pending[f]
            heartbeat=ROOT/'ops/cluster.json'
            if allowed and heartbeat.exists():
                hb=read(heartbeat)
                if not (hb.get('both') and 0<=time.time()-hb['at']<180 and hb['free_min']>=8 and hb['remaining']>600):
                    time.sleep(5)
                    continue
                while queue and len(pending)<allowed:
                    job=queue.pop(0);key=(job[0],job[4])
                    if key in pending.values() or (job[0]/f'{job[4]:02}.json').exists():continue
                    pending[pool.submit(evaluate_one,job)]=key
            time.sleep(1 if pending else 5)
if __name__=='__main__':
    with lock(ROOT/'ops/locks/auxiliary'):main()
