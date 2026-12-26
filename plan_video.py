"""Choose only from development trajectories, prior to the held-out outcomes."""
import json,sys
from pathlib import Path

def plan(root):
    def load(which):
        rows=[]
        for h in ['A','B']:
            for row in json.loads((root/h/which/'summary.json').read_text()):
                assert row['split']=='dev'
                row['folder']=f"{h}/{which}/{row['mode']}-{row['index']:02d}"
                rows.append(row)
        assert len({(x['mode'],x['index']) for x in rows})==len(rows)==24
        return {(x['mode'],x['index']):x for x in rows}
    old=load('baseline')
    final=load('show')
    methods=['bare','passive','nominal','context']
    order=[(m,i) for m in methods[::-1] for i in range(6)]
    shared=[k for k in order if final[k]['passed'] and old[k]['completed']]
    accepted=[k for k in order if final[k]['passed']]
    if shared or accepted:
        key=(shared or accepted)[0]
        rule='joint completion, selected passes' if shared else 'selected passes, original did not finish'
    else:
        key=max(order,key=lambda k:round(final[k]['seconds'],5))
        rule='longest actual run, none passed, ties by method then development index'
    m,i=key
    files={'old':old[key]['folder']}
    for cond in methods:
        files['chosen/'+cond]=final[cond,i]['folder']
    failures=[x for group in (final,old) for k in order if (x:=group[k])['fall']]
    if failures:files['fail']=failures[0]['folder']
    return dict(rule=rule,method=methods.index(m),index=i,passed=final[key]['passed'],files=files,
        failure_rule='first fall in selected then original, Context, Nominal, Passive, bare, ascending index')

if __name__=='__main__':
    root=Path(sys.argv[1])
    a=plan(root)
    (root/'plan.json').write_text(json.dumps(a,indent=2))
    print(a)

