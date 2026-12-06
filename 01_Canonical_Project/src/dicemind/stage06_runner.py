"""Reward ablation with common original-reward evaluation and paired seeds."""
from pathlib import Path
import hashlib,json,time,platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch,gymnasium,stable_baselines3
from .core import load_config
from .env import SmartDiceEnv
from .classical import planners,evaluate
from .reward import SCHEMES,SCALE,RewardAdapter,reward_qa
from .reward_tabular import train_q
from .reward_deep import RewardWrapper,train_dqn
from .deep import CLASSES,policy_actions

def run(work,out):
    work=Path(work);out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'models').mkdir(exist_ok=True)
    torch.set_num_threads(1)
    cfg,boards=load_config(work/'configs/project_config.json');g=cfg['gamma'];budget=cfg['training_interactions'];interval=cfg['checkpoint_interval'];eb=cfg['evaluation_seed_base'];seeds=cfg['training_seeds'];algos=['Q-Learning','DQN']
    qa=reward_qa(cfg,boards)
    def check(name,ok):
        qa.append(dict(test=name,passed=bool(ok)))
        if not ok:raise AssertionError(name)
    plans={n:planners(b,cfg['rewards'],g,2*n) for n,b in boards.items()}
    def factory(n):return lambda:SmartDiceEnv(boards[n],cfg['rewards'],2*n)
    def minimum_convergence(c,n):
        for i in range(1,len(c)-2):
            group=c[i:i+3]
            if all(x['success']==1 and x['moves']==plans[n]['bfs_moves'] for x in group):return group[-1]['interactions']
        return None
    def final_meta(r,c,n):
        r=dict(r);r['minimum_move_convergence']=minimum_convergence(c,n);r['minimum_move_optimal']=int(r['success']==1 and r['moves']==plans[n]['bfs_moves']);r['moves_gap']=r['moves']-plans[n]['bfs_moves'] if r['success'] else None
        return r
    rows=[];cps=[];eps=[];tables={};acts={};traces={}
    # Original controls are the approved Stage 03/04 runs, not rerun or copied models.
    for algo,stage in [('Q-Learning',3),('DQN',4)]:
        prior=work/f'artifacts/stage{stage:02d}';f=pd.read_csv(prior/'final_runs.csv');c=pd.read_csv(prior/'checkpoints.csv')
        f=f[f.algorithm==algo];check(algo+' original controls',len(f)==15 and set(zip(f.board,f.seed))=={(n,s) for n in boards for s in seeds})
        for r in f.to_dict('records'):
            cc=c[c.run_id==r['run_id']].sort_values('interactions').to_dict('records');n=r['board'];check(r['run_id']+' control budget',r['interactions']==budget and [x['interactions'] for x in cc]==list(range(0,budget+1,interval)))
            rows.append(dict(**final_meta(r,cc,n),scheme='original',source='approved_control'));cps.extend(dict(**x,scheme='original',source='approved_control') for x in cc)
    cache=work/'reward_cache';cache.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256((work/'input_manifest.json').read_bytes()+b''.join(Path(__file__).with_name(f).read_bytes() for f in ['reward.py','reward_tabular.py','reward_deep.py','stage06_runner.py'])+str((torch.__version__,stable_baselines3.__version__,gymnasium.__version__,np.__version__)).encode()).hexdigest()
    for algo in algos:
        for scheme in SCHEMES[1:]:
            for n in sorted(boards):
                common=factory(n);oracle=plans[n]['finite_return']
                training=(lambda:RewardAdapter(common(),n,g,scheme)) if algo=='Q-Learning' else (lambda:RewardWrapper(common(),n,g,scheme))
                for seed in seeds:
                    rid=f'reward-{n}-{algo.lower()}-{scheme}-{seed}';file=cache/f'{rid}.json';mp=out/'models'/f'{rid}.zip';rec=None
                    if file.is_file():
                        x=json.loads(file.read_text())
                        if x['fingerprint']==fingerprint and (algo=='Q-Learning' or (mp.is_file() and hashlib.sha256(mp.read_bytes()).hexdigest()==x['model_sha256'])):rec=x
                    if rec is None:
                        if algo=='Q-Learning':
                            q,e,c,r,trace=train_q(training,common,n,algo,seed,budget,interval,g,oracle,eb);a=q.argmax(axis=1).tolist();table=q.tolist()
                        else:
                            e,c,r,trace,a=train_dqn(training,common,n,algo,seed,budget,interval,g,oracle,eb,mp);table=None
                        rec=dict(fingerprint=fingerprint,episodes=e,checkpoints=c,result=r,trace=trace,actions=a,q=table,model_sha256=hashlib.sha256(mp.read_bytes()).hexdigest() if algo=='DQN' else None)
                        tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(rec,allow_nan=False));tmp.replace(file)
                    e,c,r,trace,a=[rec[k] for k in ['episodes','checkpoints','result','trace','actions']]
                    if algo=='Q-Learning':
                        q=np.asarray(rec['q']);check(rid+' q-table',q.shape==(n,6) and np.isfinite(q).all() and q.argmax(axis=1).tolist()==a);tables[rid]=q
                    else:
                        model=CLASSES[algo].load(str(mp),device='cpu');check(rid+' model replay',policy_actions(model,n).tolist()==a);del model
                    replay=evaluate(common,lambda s,m,rng:a[s-1],g,eb+1,True)
                    check(rid+' common policy replay',replay.pop('trace')==trace and all(np.isclose(replay[k],r[k]) for k in replay))
                    check(rid+' exact budget',sum(x['moves'] for x in e)+r['partial_episode_moves']==budget and r['interactions']==budget and len(e)==r['completed_episodes'])
                    check(rid+' checkpoints',[x['interactions'] for x in c]==list(range(0,budget+1,interval)) and all(np.isclose(c[-1][k],r[k]) for k in ['success','moves','reward','discounted_return']))
                    check(rid+' bounds',r['return_gap']>=-1e-7 and (not r['success'] or r['moves']>=plans[n]['bfs_moves']))
                    meta=dict(run_id=rid,board=n,algorithm=algo,seed=seed,scheme=scheme,source='new_training')
                    rows.append(dict(**meta,**final_meta(r,c,n)));cps.extend(dict(**meta,**x) for x in c);eps.extend(dict(**meta,**x) for x in e);acts[rid]=a;traces[rid]=trace
                    print(rid,'success',r['success'],'moves',r['moves'],flush=True)
    f=pd.DataFrame(rows);c=pd.DataFrame(cps);e=pd.DataFrame(eps)
    check('complete paired matrix',len(f)==90 and not f.duplicated(['board','algorithm','scheme','seed']).any() and set(zip(f.board,f.algorithm,f.scheme,f.seed))=={(n,a,s,z) for n in boards for a in algos for s in SCHEMES for z in seeds})
    check('checkpoint count',len(c)==2340);check('new model and table count',len(tables)==30 and len(list((out/'models').glob('*.zip')))==30 and len(acts)==len(traces)==60)
    check('new interactions',f[f.source=='new_training'].interactions.sum()==3072000)
    f.to_csv(out/'final_runs.csv',index=False);c.to_csv(out/'checkpoints.csv',index=False);e.to_csv(out/'training_episodes.csv.gz',index=False,compression='gzip')
    np.savez_compressed(out/'q_tables.npz',**tables);(out/'policy_actions.json').write_text(json.dumps(acts));(out/'policy_traces.json').write_text(json.dumps(traces))
    agg=f.groupby(['board','algorithm','scheme']).agg(seeds=('seed','count'),success_rate=('success','mean'),moves_mean=('moves','mean'),moves_sd=('moves','std'),original_reward_mean=('reward','mean'),original_return_mean=('discounted_return','mean'),original_return_sd=('discounted_return','std'),minimum_move_optimal_rate=('minimum_move_optimal','mean'),original_convergence_rate=('converged','mean'),original_convergence_steps=('convergence_interactions','mean'),minimum_move_convergence_steps=('minimum_move_convergence','mean'),minimum_move_convergence_rate=('minimum_move_convergence',lambda x:x.notna().mean()),training_seconds_mean=('training_seconds','mean')).reset_index();agg.to_csv(out/'aggregate.csv',index=False)
    # Paired contrasts retain all seeds, with timeouts included in moves.
    measures=['success','moves','reward','discounted_return','minimum_move_optimal'];base=f[f.scheme=='original'].set_index(['board','algorithm','seed']);pairs=[]
    for r in f[f.scheme!='original'].to_dict('records'):
        b=base.loc[(r['board'],r['algorithm'],r['seed'])];pairs.append(dict(board=r['board'],algorithm=r['algorithm'],seed=r['seed'],scheme=r['scheme'],**{k+'_delta':r[k]-b[k] for k in measures}))
    pd.DataFrame(pairs).to_csv(out/'paired_deltas.csv',index=False)
    fig,axs=plt.subplots(3,3,figsize=(14,10));
    for i,n in enumerate(sorted(boards)):
        for j,m in enumerate(['discounted_return','moves','success']):
            ax=axs[i,j]
            for (a,s),group in c[c.board==n].groupby(['algorithm','scheme']):
                y=group.groupby('interactions')[m].mean();ax.plot(y.index,y.values,label=f'{a}/{s}',ls='-' if a=='DQN' else '--')
            if m=='success':ax.set_ylim(-.03,1.03)
            if m=='moves':ax.axhline(plans[n]['bfs_moves'],color='gray',ls=':')
            if m=='discounted_return':ax.axhline(plans[n]['finite_return'],color='gray',ls=':')
            ax.set(title=f'{n} | {m}',xlabel='Training interactions');ax.grid(alpha=.2)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,fontsize=8);fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out/'common_learning_curves.png',dpi=140);plt.close(fig)
    pd.DataFrame(qa).to_csv(out/'qa_results.csv',index=False)
    summary=dict(PASS=len(qa),FAIL=0,SKIP=0,gate='PASS',new_runs=60,control_runs=30,new_interactions=3072000,checkpoints=len(c),new_models=30,new_q_tables=30,completed_new_episodes=len(e),potential_scale=SCALE,versions=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,gymnasium=gymnasium.__version__,stable_baselines3=stable_baselines3.__version__))
    (out/'qa_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print(agg.to_string(index=False))
