"""Run only the correct-context policy on held-out moving starts."""
import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from evaluate import simulate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('human',type=Path)
    p.add_argument('exo',type=Path)
    p.add_argument('bank',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=8)
    opt = p.parse_args()
    with np.load(opt.bank,allow_pickle=False) as z:
        n = len(z['state'])
        assert n==len(set(z['source']))==30 and set(z['split'])=={'heldout'}
    jobs = [argparse.Namespace(human=opt.human,exo=opt.exo,bank=opt.bank,
            out=opt.out/f'episode-{i:02d}',seconds=90,index=i) for i in range(n)]
    with mp.get_context('fork').Pool(opt.workers) as pool:
        rows = pool.map(simulate,jobs,chunksize=1)
    keys = ('pass','completed','fall','seconds','speed_m_s','distance_m','alternate_contacts',
            'mean_activation_sq_sum','activation_integral_per_m','max_gap_mm','gap_exceed_s',
            'max_motor_Nm','max_command_rate_Nm_s','motor_positive_J','motor_negative_J')
    with (opt.out/'all.csv').open('w') as f:
        csvout = csv.writer(f)
        csvout.writerow(['index','source','tick',*keys])
        for i,r in enumerate(rows):
            csvout.writerow([i,r['origin']['frame'],r['origin']['tick'],*[r[k] for k in keys]])
    full = [r for r in rows if r['completed']]
    report = dict(n=n,model=rows[0]['source']['exo'],completed=len(full),
        falls=sum(r['fall'] for r in rows),passed=sum(r['pass'] for r in rows),
        strap_violations=sum(r['max_gap_mm']>50 for r in rows),
        mean_seconds=np.mean([r['seconds'] for r in rows]),
        speed_all_mean=np.mean([r['speed_m_s'] for r in rows]),
        speed_completed_mean=np.mean([r['speed_m_s'] for r in full]) if full else None,
        speed_completed_sd=np.std([r['speed_m_s'] for r in full],ddof=1) if len(full)>1 else None)
    (opt.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=='__main__':
    main()
