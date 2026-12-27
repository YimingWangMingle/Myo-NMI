"""Short genuine PPO continuation, rollout-equivalence and isolated validation checks."""
from h1ppo import PPO,initial,resources,load_local,counter,T,S,R,H,iso,dump,get,os,time,sys,Path,sha,np
import p0
from walker import actor,forward
D=R/'smoke'
def main(k):
    D.mkdir(exist_ok=True)
    c=initial();out=D/str(k);out.mkdir(exist_ok=True)
    start=time.monotonic()
    m=PPO(c,k)
    try:
        original=[np.concatenate([z.detach().numpy().ravel() for z in net.parameters()]) for net in [m.actor,m.critic]]
        first=m.update()
        deltas=[np.linalg.norm(x-np.concatenate([z.detach().numpy().ravel() for z in net.parameters()])) for x,net in zip(original,[m.actor,m.critic])]
        assert min(deltas)>0
        m.save(out/'first.pt')
        m.inference(out/'first.npz')
        a=m.pool.export()
        assert all(len(z['live']['sim']['observation'])==c['width'] for z in a)
        old=(counter(m.pi),counter(m.vf))
    finally:m.close()
    m=PPO(c,k,out/'first.pt')
    try:
        assert m.added==4096 and (counter(m.pi),counter(m.vf))==old
        b=m.pool.export()
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x['live']['sim']['state'],y['live']['sim']['state'])
            assert x['live']['sim']['rng']==y['live']['sim']['rng']
        z=m.update()
        assert m.added==8192 and (counter(m.pi),counter(m.vf))==(old[0]+z['actor_updates'],old[1]+z['critic_updates'])
        assert z['actor_updates']>0
        m.save(out/'second.pt');m.inference(out/'second.npz')
        if k==8:
            prev=m.pool.export()
            rows=p0.batch('dev',[0],['passive'],out/'demo',out/'second.npz',{},workers=1,save='h1')
            assert rows[0]['peak_actual_torque']==0
            after=m.pool.export()
            for x,y in zip(prev,after):
                np.testing.assert_array_equal(x['live']['sim']['state'],y['live']['sim']['state'])
                assert x['live']['sim']['rng']==y['live']['sim']['rng']
    finally:m.close()
    r=dict(host=H,workers=k,resources=resources(),changed=deltas,timing=8192/(first['seconds']+z['seconds']),
        ticks=8192,counts=[old,[z['actor_total'],z['critic_total']]],pre=first,post=z,elapsed=time.monotonic()-start)
    dump(out/'proof.json',r)
    print(H,k,'sps',round(r['timing']),'change',deltas,'counts',r['counts'])
if __name__=='__main__':
    candidates=[i for i in (6,8) if i<=resources()['cpu']]
    if not candidates:candidates=[resources()['cpu']]
    for n in candidates:
        if not (D/str(n)/'proof.json').exists():main(n)
    winner=max(candidates,key=lambda n:get(D/str(n)/'proof.json')['timing'])
    dump(R/'throughput.json',dict(workers=winner,timing={str(n):get(D/str(n)/'proof.json')['timing'] for n in candidates}))
    print('selected',winner)
