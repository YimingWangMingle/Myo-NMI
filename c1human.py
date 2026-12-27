"""Pool the pre-specified calibration scores and verify the previous leader."""
import json, hashlib, shutil, statistics
from pathlib import Path as P
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def stats(a):
 full=[r for r in a if r['completed']]
 errors=[r['abs_dy'] for r in full]
 return dict(n=len(a),bad=sum(not r['hard'] or bool(r['hinge']) or (r['completed'] and (r['gap'] or 0)>50) for r in a),
             completed=len(full),passed=sum(r['passed'] for r in a),falls=sum(r['fall'] for r in a),early=sum(r['seconds']<5 and r['fall'] for r in a),
             med=statistics.median(errors) if full else None,p90=statistics.quantiles(errors,n=10,method='inclusive')[8] if len(full)>1 else (errors[0] if full else None))
def rank(s):
 return (s['bad']==0,s['passed'],s['completed'],-(s['med'] if s['med'] is not None else 999),-(s['p90'] if s['p90'] is not None else 999))
def main():
 old=P('seed/prior.json');data={'champion':read(old)}
 assert sha(P('seed/champion.npz'))==data['champion'][0]['human']
 bank=[r['start_sha'] for r in data['champion']]
 for k in ('A0','A1','A2','A3','A4','B0','B1','B2'):
    folder=P('Results')/k[0]/'results/passive'/k
    a=read(folder/'summary.json')
    assert len(a)==24 and [r['start_sha'] for r in a]==bank
    assert all(r['mode']=='passive' and r['human']==read(folder/'recipe.json')['sha'] for r in a)
    data[k]=a
 scores={k:stats(v) for k,v in data.items()}
 win=max(scores,key=lambda k:rank(scores[k]))
 out=dict(scores=scores,winner=win,sha=data[win][0]['human'],qualified=scores[win]['bad']==0 and scores[win]['passed']>=22)
 print([(k,d['passed'],d['completed'],d['bad']) for k,d in scores.items()],win)
 f=P('seed/human.json')
 if f.exists():assert read(f)==out
 f.write_text(json.dumps(out,indent=2))
 u=P('seed/champion.npz') if win=='champion' else P('Results')/win[0]/'results/passive'/win/'human.npz'
 assert sha(u)==out['sha']
 shutil.copy2(u,'seed/human.npz')
if __name__=='__main__':main()

