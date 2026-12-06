"""Executable, independent reference-based QA. Reports individual assertions."""
from pathlib import Path
import csv,json,sys,importlib.util,platform
from importlib.metadata import version,PackageNotFoundError
import numpy as np
from PIL import Image
from dicemind.core import Board, Rules, Episode, load_config
from dicemind.render import render_board
ROOT=Path(__file__).resolve().parents[1]

def run():
    cfg,boards=load_config(ROOT/'configs/project_config.json'); records=[]; traces=[]; results=[]
    def check(name, condition, scope='core'):
        records.append(dict(scope=scope,test=name,status='PASS' if condition else 'FAIL'))
    def raises(fn,typ):
        try: fn()
        except typ: return True
        return False
    oracles=json.loads((ROOT/'configs/reference_oracles.json').read_text())
    for n,board in boards.items():
        r=Rules(board,cfg['rewards']); ep=Episode(r,2*n)
        # Independent reference directly uses raw configuration, not production rules.
        raw=cfg['boards'][str(n)]; sm={int(k):v for k,v in raw['snakes'].items()}; lm={int(k):v for k,v in raw['ladders'].items()}
        table={}
        for s in range(1,n):
            for d in range(1,7):
                target=s+d
                if target>n: expected=(s,-10,'invalid')
                elif target in sm: expected=(sm[target],-20,'snake')
                elif target in lm: expected=(lm[target],20,'ladder')
                else: expected=(target,-1,'normal')
                if expected[0]==n: expected=(n,100,'goal')
                t=r.transition(s,d-1); table[s,d]=expected
                check(f'{n}: transition s={s}, die={d}',(t.position,t.reward,t.event,t.terminated,t.die,t.target)==(*expected,expected[0]==n,d,target),'exhaustive')
                # test real episode step for each state/action, independent of prior trajectory
                ep.reset();ep.position=s; o,re,done,tr,info=ep.step(d-1)
                check(f'{n}: episode s={s}, die={d}',np.array_equal(o,np.eye(n,dtype=np.float32)[expected[0]-1]) and (re,done,tr,info['position'],info['moves'],info['event'],info['success'])==(expected[1],expected[0]==n,False,expected[0],1,expected[2],expected[0]==n),'episode_exhaustive')
        # Independent BFS and DP via reference table; replay Stage 01 reference paths in production episode.
        oracle=next(x for x in oracles if x['board']==n)
        from collections import deque
        q=deque([(1,0)]); seen={1}; shortest=None
        while q:
            s,m=q.popleft()
            if s==n: shortest=m;break
            for d in range(1,7):
                p=table[s,d][0]
                if p not in seen: seen.add(p);q.append((p,m+1))
        v=np.zeros(n+1)
        for _ in range(2*n):
            v=np.array([0]+[max(table[s,d][1]+(0 if table[s,d][0]==n else cfg['gamma']*v[table[s,d][0]]) for d in range(1,7)) for s in range(1,n)]+[0])
        check(f'{n}: BFS matches Stage 01',shortest==oracle['bfs_moves'])
        check(f'{n}: finite DP matches Stage 01',abs(v[1]-oracle['finite_optimal_return'])<1e-5)
        ep.reset(); path=[1]; total=0; disc=0
        for i,d in enumerate(oracle['bfs_dice']):
            _,re,done,tr,info=ep.step(d-1);path.append(info['position']);total+=re;disc+=cfg['gamma']**i*re
            traces.append(dict(board=n,step=i+1,die=d,position=info['position'],event=info['event'],reward=re,cumulative_reward=total))
        check(f'{n}: reference path replay',path==oracle['bfs_path'] and done and not tr)
        check(f'{n}: post-terminal step blocked',raises(lambda:ep.step(0),RuntimeError))
        results.append(dict(board=n,transitions=6*(n-1),bfs_moves=shortest,reference_path_reward=total,reference_path_discounted_return=disc,optimal_discounted_return=float(v[1])))
        obs,info=ep.reset();check(f'{n}: reset',obs.dtype==np.float32 and obs.shape==(n,) and obs.sum()==1 and obs[0]==1 and info['moves']==0 and not ep.terminated and not ep.truncated)
        for a in [-1,6,1.5,True,'1']:
            check(f'{n}: reject action {a!r}',raises(lambda:ep.step(a),ValueError) and ep.moves==0 and ep.position==1)
        # Force a reachable overshoot near goal and verify cap semantics.
        ep.position=n-1;ep.moves=ep.max_steps-1
        _,re,done,tr,info=ep.step(5)
        check(f'{n}: truncation on cap',re==-10 and not done and tr and info['position']==n-1 and info['moves']==2*n)
        check(f'{n}: post-truncation blocked',raises(lambda:ep.step(0),RuntimeError))
        ep.reset();ep.position=n-1;ep.moves=ep.max_steps-1
        _,re,done,tr,info=ep.step(0)
        check(f'{n}: goal overrides truncation',re==100 and done and not tr)
        ep.reset();before=(ep.position,ep.moves,ep.terminated,ep.truncated)
        im=render_board(board,ep.position);im2=render_board(board,ep.position)
        check(f'{n}: render RGB deterministic and pure',im.dtype==np.uint8 and im.ndim==3 and im.shape[2]==3 and np.array_equal(im,im2) and before==(ep.position,ep.moves,ep.terminated,ep.truncated))
        Image.fromarray(im).save(ROOT/f'artifacts/board_{n}.png')
        # same independently seeded random action traces
        def trajectory(seed):
            x=Episode(r,2*n);rng=np.random.default_rng(seed);out=[]
            while not (x.terminated or x.truncated):
                _,re,done,tr,info=x.step(int(rng.integers(6)));out.append((info['position'],re,done,tr))
            return out
        check(f'{n}: seeded random action replay',trajectory(42)==trajectory(42))
    # Synthetic edge cases outside the canonical boards.
    for name,fn in [('duplicate origins',lambda:Board(10,{5:2},{5:8})),('backward ladder',lambda:Board(10,{}, {5:2})),('forward snake',lambda:Board(10,{5:8},{})),('start jump',lambda:Board(10,{}, {1:5})),('goal jump',lambda:Board(10,{10:2},{}))]:
        check(name,raises(fn,ValueError))
    r=Rules(Board(10,{8:4},{3:8,5:10}),cfg['rewards']); t=r.transition(1,1)
    check('single jump only',t.position==8 and t.event=='ladder')
    t=r.transition(1,3);check('ladder to goal reward override',t.position==10 and t.reward==100 and t.terminated)
    for n,b in boards.items():
        if importlib.util.find_spec('gymnasium') is None:
            records.append(dict(scope='integration',test=f'{n}: Gymnasium checker and adapter tests',status='SKIP (dependency unavailable)'))
        else:
            from dicemind.env import SmartDiceEnv
            from gymnasium.utils.env_checker import check_env
            env=SmartDiceEnv(b,cfg['rewards'])
            try: check_env(env,skip_render_check=True);check(f'{n}: Gymnasium checker',True,'integration')
            except Exception as e: check(f'{n}: Gymnasium checker: {e}',False,'integration')
            o,_=env.reset(seed=42);o2,_=env.reset(seed=42)
            check(f'{n}: seeded reset and spaces',env.observation_space.contains(o) and np.array_equal(o,o2) and all(env.action_space.contains(i) for i in range(6)), 'integration')
            for mode in ['ansi','rgb_array']:
                e=SmartDiceEnv(b,cfg['rewards'],render_mode=mode);e.reset(seed=42);state=e.episode.position;out=e.render();check(f'{n}: render {mode}',(isinstance(out,str) if mode=='ansi' else isinstance(out,np.ndarray) and out.shape[-1]==3) and e.episode.position==state,'integration');e.close()
            env.close()
        if importlib.util.find_spec('stable_baselines3') is None or importlib.util.find_spec('gymnasium') is None:
            records.append(dict(scope='integration',test=f'{n}: SB3 checker',status='SKIP (dependency unavailable)'))
        else:
            from stable_baselines3.common.env_checker import check_env as sb_check
            from dicemind.env import SmartDiceEnv
            e=SmartDiceEnv(b,cfg['rewards'])
            try: sb_check(e,warn=True);check(f'{n}: SB3 checker',True,'integration')
            except Exception as exc: check(f'{n}: SB3 checker: {exc}',False,'integration')
            finally: e.close()
    for name,data in [('qa_results',records),('reference_replay',traces),('board_summary',results)]:
        with (ROOT/f'artifacts/{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    counts={k:sum(x['status'].startswith(k) for x in records) for k in ('PASS','FAIL','SKIP')}
    versions={'python':platform.python_version()}
    for pkg in ['numpy','matplotlib','gymnasium','stable-baselines3','torch']:
        try: versions[pkg]=version(pkg)
        except PackageNotFoundError: versions[pkg]=None
    report={'counts':counts,'integration_gate':'PASS' if counts['FAIL']==counts['SKIP']==0 else 'PENDING' if counts['FAIL']==0 else 'FAIL','versions':versions}
    (ROOT/'artifacts/qa_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    assert counts['FAIL']==0, 'QA failures: see artifacts/qa_results.csv'
    return report
if __name__=='__main__': run()
