"""Mac coordinator. Select frames using only verified experiment summaries and locked rule."""
from manage import *
import shutil
sys.path.insert(0,'src')
from study import select
def compact(h):
    code="""import pathlib,json
print(json.dumps([dict({k:j['result'][k] for k in ('cid','index','complete','fall','elapsed_s','speed_m_s','lateral_m','host','nsub')},sha=j['archive']) for j in (json.loads(f.read_text()) for f in pathlib.Path('out').glob('*/closed*.json'))]))"""
    return json.loads(sh(h,'python -B -c '+shlex.quote(code)))
def choose(summary):
    raw=[a for entries in summary.values() for a in entries]
    batch={(r['cid'],r['index']):r for r in raw};assert len(raw)==len(batch)==192
    selection=select(batch);chosen=selection['selected'];end,fail,i=selection['fail']
    assert len({chosen[c] for c in (4,5,6,7,8)})==1
    idx=chosen[8]
    def clip(name,title,codes,views,tag,note,start=0,seconds=12,index=idx,repeat=1):
        return dict(id=name,title=title,codes=codes,views=views,tag=tag,note=note,start=int(start*30),count=round(seconds*30),index=index,repeat=repeat)
    clips=[
     clip('passive','零指令下，脚踝仍可能拉紧绑带',[4,5],['side','side'],'片段 1 / 3  ·  原速 1×','两侧均请求 0 N',10),
     clip('pull','同样请求 40 N，观察两版的交互力',[6,7],['detail','detail'],'片段 2 / 3  ·  原速 1×','v1.1 限总力    /    v1.4 限主动分量',22),
     clip('pulse','按同侧触地事件估计步相',[8,8],['side','detail'],'片段 3 / 3  ·  原速 1×','估计步态周期 30% 至 55% 请求 40 N',34),
     clip('paired','相同起点下的恒定指令对照',[6,7],['side','side'],'同步片段  ·  原速 1×','左屏限总力    /    右屏限主动分量',10,36),
     clip('continuous','在线步相控制  /  连续 90 秒',[8,8],['side','top'],'单次初始化  ·  原速 1×','蓝线平行于前进轴，全程未纠偏',0,90),
     clip('failure','保留起步跌倒  /  终止前慢放',[fail,fail],['fall','detail'],'原始失败片段  ·  慢放 0.1×',f'跌倒终止  {end:.3f} s    /    未续接',0,((batch[fail,i]['nsub']+39)//40)*10/30,i,10)]
    wanted=sorted({(c,pos['index']) for pos in clips for c in pos['codes']})
    jobs={h:[] for h in 'AB'}
    # Throughput-weighted contiguous shards. Several independent frame ranges per worker.
    for ci,c in enumerate(clips):
        for k,x in enumerate(range(0,c['count'],72)):
            jobs['B' if (k+ci)%4==0 else 'A'].append([c,x,min(c['count'],x+72)])
    plan=dict(selection=selection,clips=clips,files={'meeting':['passive','pull','pulse'],'same-start':['paired'],'v14-full90':['continuous'],'failure':['failure']},targets=wanted,
       sources={f'{c:02}-{i:02}':batch[c,i] for c,i in wanted})
    put('logs/render-plan.json',plan);put('work/frames.json',jobs)
    print('selected',idx,fail,i,end,flush=True)
    return plan
def extract(h):
    plan=read('logs/render-plan.json')
    ids=[x for x in plan['targets'] if plan['sources']['%02d-%02d'%tuple(x)]['host']==h]
    if not ids:return
    sh(h,'python -B src/movie.py extract '+shlex.quote(json.dumps(ids)))
    copy(h,['snapshots'],True)
    for c,i in ids:
        k='%02d-%02d'%(c,i);p=root(h)/'snapshots'/(k+'.json');m=read(p)
        assert m['snapshot']==sha(p.with_suffix('.npz')) and m['archive']==plan['sources'][k]['sha']
        for ext in ('.json','.npz'):
            shutil.copy2(p.with_suffix(ext),F('snapshots')/(k+ext))
def launch(h):
    copy(h,['snapshots','work/frames.json','src/movie.py'])
    sh(h,"""test ! -e STOPPED_AFTER_A0R; if ! tmux has-session -t a0r_movie_084649 2>/dev/null && ! test -s video_jobs/done.json; then tmux new-session -d -s a0r_movie_084649 -c "$PWD" "umask 077; export H=$H PYTHONUNBUFFERED=1 LP_NUM_THREADS=1; exec $HOME/p0cpu/venv/bin/python -B src/movie.py encode work/frames.json >> logs/movie.log 2>&1";fi""")
def pull(h):
    while time.time()+600<stop:
        try:
            s=sh(h,"if test -s video_jobs/done.json;then echo done;elif tmux has-session -t a0r_movie_084649 2>/dev/null;then if test -s video_jobs/progress.json;then cat video_jobs/progress.json;else echo pending;fi;else tail -12 logs/movie.log;fi").strip()
            print(h,s[:320],flush=True)
            if s=='done':
                copy(h,['video_jobs'],True);copy(h,['logs'],True)
                assert (root(h)/'video_jobs/done.json').is_file()
                break
            if not (s=='pending' or s.startswith('{')):raise ValueError('renderer stopped')
        except RuntimeError as e:print('connection',str(e)[-140:],flush=True)
        time.sleep(30)
if __name__=='__main__':
    if not F('logs/render-plan.json').is_file():
        while time.time()+1800<stop:
            a=read('logs/cluster.json')
            if any(x['failed'] for x in a.values()):raise ValueError(a)
            if sum(x['closed'] for x in a.values())==192:break
            time.sleep(15)
        choose(both(compact))
    live();F('snapshots').mkdir(exist_ok=True)
    both(extract);both(launch);both(pull)
