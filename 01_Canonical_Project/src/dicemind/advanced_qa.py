import numpy as np
from .advanced import AdvancedEpisode, generate_splits, fingerprint, distances, encode_board, MODES
from .core import load_config

def validate(cfg,boards):
    rows=[]; pools={}; records=[]
    def check(name,ok):
        rows.append({'test':name,'passed':bool(ok)})
        if not ok: raise AssertionError(name)
    for n,b in boards.items():
        rewards=cfg['rewards']; limit=cfg['max_steps_factor']*n; counts=cfg['dynamic_board_counts']; seed=cfg['dynamic_generator_seed_base']+n
        splits=generate_splits(b,rewards,counts,seed); pools[n]=splits
        allb=[x for xs in splits.values() for x in xs]; keys=[fingerprint(x) for x in allb]
        check(f'{n} split counts',all(len(splits[k])==v for k,v in counts.items()))
        check(f'{n} disjoint splits',len(set(keys))==sum(counts.values()) and fingerprint(b) not in keys)
        again=generate_splits(b,rewards,counts,seed)
        check(f'{n} generator reproducible',all([fingerprint(x) for x in splits[k]]==[fingerprint(x) for x in again[k]] for k in splits))
        for split,xs in splits.items():
            for i,x in enumerate(xs):
                d=distances(x,rewards); enc=encode_board(x)
                check(f'{n}/{split}/{i} valid board',len(d)==n and d[1]<=limit and len(x.snakes)==len(b.snakes) and len(x.ladders)==len(b.ladders) and all(round(float(enc[s-1])*n)==t-s for s,t in {**x.snakes,**x.ladders}.items()))
                records.append(dict(board=n,split=split,board_id=f'{n}-{split}-{i:03d}',snakes=dict(x.snakes),ladders=dict(x.ladders),bfs_moves=d[1]))
        for mode in MODES:
            def new():return AdvancedEpisode(b,rewards,limit,mode,splits['train'] if mode=='dynamic' else None)
            e=new(); f=new(); x,_=e.reset(np.random.default_rng(19)); y,_=f.reset(np.random.default_rng(19)); check(f'{n}/{mode} reset',np.array_equal(x,y) and x.shape==(e.obs_size,) and x.dtype==np.float32)
            for a in range(e.action_count):
                e=new();f=new();e.reset(np.random.default_rng(42));f.reset(np.random.default_rng(42)); u=e.step(a);v=f.step(a)
                check(f'{n}/{mode}/action{a} deterministic seed',np.array_equal(u[0],v[0]) and u[1:]==v[1:] and np.all(np.abs(u[0])<=1))
            for trial in range(12):
                e=new();e.reset(np.random.default_rng(trial));rng=np.random.default_rng(900+trial)
                while not e.done:
                    a=int(rng.integers(e.action_count));obs,r,term,trunc,info=e.step(a)
                    assert obs.shape==(e.obs_size,) and obs.dtype==np.float32 and np.all(np.abs(obs)<=1) and not(term and trunc) and 1<=e.position<=n
                check(f'{n}/{mode}/episode{trial}',e.moves<=limit and (term or trunc) and (not term or info['success'] or info['loss']))
            try:e.step(0);ok=False
            except RuntimeError:ok=True
            check(f'{n}/{mode} reset required',ok)
        e=AdvancedEpisode(b,rewards,limit,'shield');e.reset(np.random.default_rng(1));s,t=next(iter(b.snakes.items()));e.position=s-1;_,r,term,trunc,info=e.step(6)
        check(f'{n} shield avoids snake',e.position==s and e.remaining==0 and r==rewards['normal'] and info['event']=='shielded')
        old=e.position;_,r,_,_,_=e.step(6);check(f'{n} depleted shield',e.position==old and r==rewards['invalid'])
        e=AdvancedEpisode(b,rewards,limit,'stochastic');e.reset(np.random.default_rng(1));e.step(1);check(f'{n} reroll consumed',e.remaining==0)
        if not e.done:
            old=e.position;_,r,_,_,_=e.step(1);check(f'{n} depleted reroll',e.position==old and r==rewards['invalid'])
        e=AdvancedEpisode(b,rewards,limit,'competitive');e.reset(np.random.default_rng(1));e.position=n-1;e.opponent=n-1;_,_,term,trunc,info=e.step(0);check(f'{n} player goal priority',term and not trunc and info['success'] and not info['loss'])
        e=AdvancedEpisode(b,rewards,limit,'competitive');e.reset(np.random.default_rng(1));e.opponent=n-1;_,r,term,trunc,info=e.step(0);check(f'{n} opponent win',term and not trunc and info['loss'] and not info['success'] and r==-100)
    return rows,pools,records
