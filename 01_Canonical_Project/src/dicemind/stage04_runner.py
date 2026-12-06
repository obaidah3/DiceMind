"""Run the approved core experiment matrix; write review artifacts locally."""
from pathlib import Path
import json, hashlib, platform, time, gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, gymnasium, stable_baselines3
from .core import load_config
from .env import SmartDiceEnv
from .classical import planners
from .deep import HP, train, CLASSES, policy_actions, evaluate_model

ALGORITHMS=['DQN','PPO','A2C']

def run(root,out,algorithms=ALGORITHMS):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True); (out/'models').mkdir(exist_ok=True)
    torch.set_num_threads(1)
    cfg,boards=load_config(root/'configs/project_config.json');gamma=cfg['gamma'];budget=cfg['training_interactions'];interval=cfg['checkpoint_interval'];eb=cfg['evaluation_seed_base'];qa=[]
    def check(name,ok):
        qa.append(dict(test=name,passed=bool(ok)))
        if not ok:
            pd.DataFrame(qa).to_csv(out/'qa_results.csv',index=False);raise AssertionError(name)
    mf=pd.read_csv(root/'configs/core_run_manifest.csv');mf=mf[mf.algorithm.isin(algorithms)]
    check('manifest exact combinations',set(zip(mf.board,mf.algorithm,mf.seed))=={(n,a,s) for n in boards for a in algorithms for s in cfg['training_seeds']} and len(mf)==len(boards)*len(algorithms)*len(cfg['training_seeds']) and mf.run_id.is_unique and set(mf.budget)=={budget})
    check('single environment and aligned rollout',cfg['n_envs']==1 and all(HP[a]['n_steps']==cfg['rollout_steps'][a] for a in ['PPO','A2C']))
    check('disjoint pilot seeds',not set(cfg['pilot_seeds'])&set(cfg['training_seeds']))
    refs={r['board']:r for r in json.loads((root/'configs/reference_oracles.json').read_text())};plans={}
    def factory(n):return lambda:SmartDiceEnv(boards[n],cfg['rewards'],cfg['max_steps_factor']*n)
    for n,b in boards.items():
        p=planners(b,cfg['rewards'],gamma,cfg['max_steps_factor']*n);plans[n]=p
        check(f'{n} oracle agreement',p['bfs_moves']==refs[n]['bfs_moves'] and abs(p['finite_return']-refs[n]['finite_optimal_return'])<1e-5)
    pilot=[];rows=[];episodes=[];checkpoints=[];traces={};actions={}
    # Temporary per-run recovery, never published. Key includes source, inputs and runtime.
    cache=out.parent.parent/'run_cache';cache.mkdir(exist_ok=True)
    key=hashlib.sha256(json.dumps(dict(config=cfg,hp=HP,versions=[platform.python_version(),np.__version__,torch.__version__,gymnasium.__version__,stable_baselines3.__version__],source=[hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),hashlib.sha256(Path(__file__).with_name('deep.py').read_bytes()).hexdigest()],inputs=hashlib.sha256((root/'input_manifest.json').read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()
    def execute(n,a,seed,b,model_path=None):
        rid=f'{a}-{n}-{seed}-{b}';f=cache/f'{rid}.json'
        if f.is_file():
            record=json.loads(f.read_text())
            if record.get('key')==key and (model_path is None or (model_path.is_file() and hashlib.sha256(model_path.read_bytes()).hexdigest()==record.get('model_sha256'))):
                result=record['result']
                if model_path is not None:
                    restored=CLASSES[a].load(str(model_path),device='cpu')
                    assert policy_actions(restored,n).tolist()==result[4]
                    assert evaluate_model(restored,factory(n),n,gamma,eb+1,True)['trace']==result[3]
                print('RESUMED',rid,flush=True);return result
        result=train(factory(n),n,a,seed,b,interval,gamma,plans[n]['finite_return'],eb,model_path)
        record=dict(key=key,result=result,model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest() if model_path else None)
        temp=f.with_suffix('.tmp');temp.write_text(json.dumps(record,allow_nan=False));temp.replace(f)
        return result
    for a in algorithms:
        for n in sorted(boards):
            p=plans[n]
            for seed in cfg['pilot_seeds']:
                ep,cp,r,_,_=execute(n,a,seed,2*interval)
                check(f'pilot {a}/{n}/{seed}',r['interactions']==2*interval and [c['interactions'] for c in cp]==[0,interval,2*interval])
                pilot.append(dict(board=n,algorithm=a,seed=seed,**r));print('PILOT',a,n,seed,'moves',r['moves'],flush=True)
        for row in mf[mf.algorithm==a].itertuples(index=False):
            n=int(row.board);seed=int(row.seed);rid=row.run_id;p=plans[n];meta=dict(run_id=rid,board=n,algorithm=a,seed=seed)
            ep,cp,r,path,acts=execute(n,a,seed,budget,out/'models'/f'{rid}.zip')
            check(rid+' exact budget',r['interactions']==budget and sum(e['moves'] for e in ep)+r['partial_episode_moves']==budget and len(ep)==r['completed_episodes'])
            check(rid+' checkpoints',[c['interactions'] for c in cp]==list(range(0,budget+1,interval)))
            check(rid+' final evaluation agreement',all(np.isclose(cp[-1][k],r[k]) for k in ['success','moves','reward','discounted_return']))
            check(rid+' oracle bound',r['return_gap']>=-1e-7 and (not r['success'] or r['moves']>=p['bfs_moves']))
            check(rid+' saved model replay',(out/'models'/f'{rid}.zip').is_file() and len(acts)==n and len(path)==r['moves'])
            r['moves_gap']=r['moves']-p['bfs_moves'] if r['success'] else None
            rows.append({**meta,**r});episodes.extend({**meta,**e} for e in ep);checkpoints.extend({**meta,**c} for c in cp);traces[rid]=path;actions[rid]=acts
            print('FINAL',rid,'success',r['success'],'moves',r['moves'],'return',round(r['discounted_return'],3),flush=True);gc.collect()
    s=pd.DataFrame(rows);e=pd.DataFrame(episodes);c=pd.DataFrame(checkpoints)
    check('all runs and pilots',len(s)==len(mf) and set(s.run_id)==set(mf.run_id) and len(pilot)==len(boards)*len(algorithms)*len(cfg['pilot_seeds']))
    check('all model IDs',set(p.stem for p in (out/'models').glob('*.zip'))==set(s.run_id))
    for name,df in [('final_runs',s),('pilot_runs',pd.DataFrame(pilot)),('checkpoints',c)]:df.to_csv(out/f'{name}.csv',index=False)
    e.to_csv(out/'training_episodes.csv.gz',index=False,compression='gzip')
    agg=s.groupby(['board','algorithm']).agg(seeds=('seed','count'),success_rate=('success','mean'),moves_mean=('moves','mean'),moves_sd=('moves','std'),reward_mean=('reward','mean'),reward_sd=('reward','std'),return_mean=('discounted_return','mean'),return_sd=('discounted_return','std'),return_gap_mean=('return_gap','mean'),moves_gap_mean=('moves_gap','mean'),convergence_rate=('converged','mean'),convergence_episodes_mean=('convergence_episodes','mean'),convergence_interactions_mean=('convergence_interactions','mean'),training_seconds_mean=('training_seconds','mean')).reset_index()
    agg=agg.merge(s[s.success==1].groupby(['board','algorithm']).moves.mean().rename('successful_moves_mean').reset_index(),on=['board','algorithm'],how='left');agg.to_csv(out/'aggregate.csv',index=False)
    prior=root/'artifacts/stage03';comparison=pd.concat([pd.read_csv(prior/'aggregate.csv'),agg],ignore_index=True);comparison.to_csv(out/'five_algorithm_comparison.csv',index=False)
    (out/'policy_traces.json').write_text(json.dumps(traces));(out/'policy_actions.json').write_text(json.dumps(actions))
    for kind,df,metrics in [('training_curves',e,['reward','moves','success']),('checkpoint_comparison',pd.concat([pd.read_csv(prior/'checkpoints.csv'),c],ignore_index=True),['discounted_return','moves','success'])]:
        fig,axs=plt.subplots(3,3,figsize=(15,10),squeeze=False);colors=dict(zip(['Q-Learning','SARSA','DQN','PPO','A2C'],['#2459a6','#bf5b19','#16857e','#8254a3','#a19b22']))
        for i,n in enumerate(sorted(boards)):
            for j,m in enumerate(metrics):
                ax=axs[i,j]
                if kind=='training_curves':
                    for (a,seed),g in df[df.board==n].groupby(['algorithm','seed']):ax.plot(g.episode,g[m].rolling(50,min_periods=1).mean(),color=colors[a],alpha=.45,lw=.75,label=a if seed==cfg['training_seeds'][0] else None)
                    ax.set_xlabel('Training episode')
                else:
                    for a,g in df[df.board==n].groupby('algorithm'):
                        st=g.groupby('interactions')[m].agg(['mean','std']);x=st.index.to_numpy();y=st['mean'].to_numpy();sd=st['std'].fillna(0).to_numpy();ax.plot(x,y,color=colors[a],label=a);ax.fill_between(x,y-sd,y+sd,color=colors[a],alpha=.1)
                    if m=='discounted_return':ax.axhline(plans[n]['finite_return'],ls='--',color='gray',label='Finite DP')
                    if m=='moves':ax.axhline(plans[n]['bfs_moves'],ls='--',color='gray',label='BFS')
                    ax.set_xlabel('Interactions')
                ax.set(title=f'{n} squares | {m}',ylabel=m);ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(out/f'{kind}.png',dpi=140);plt.close(fig)
    pd.DataFrame(qa).to_csv(out/'qa_results.csv',index=False)
    summary=dict(PASS=len(qa),FAIL=0,SKIP=0,gate='PASS',final_runs=len(s),pilot_runs=len(pilot),final_interactions=int(s.interactions.sum()),pilot_interactions=sum(p['interactions'] for p in pilot),checkpoints=len(c),completed_episodes=len(e),hyperparameters=HP,versions=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,gymnasium=gymnasium.__version__,stable_baselines3=stable_baselines3.__version__),checkpoint_semantics='post-update; initial before training',device='cpu',threads=1)
    (out/'qa_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print(comparison.to_string(index=False));return comparison,summary
