
from pathlib import Path
import json,hashlib,platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dicemind.core import load_config,Rules,Episode
from dicemind.classical import HP,greedy,choose,update,planners,evaluate,train

def run(root,out,use_gym=True):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg,boards=load_config(root/'configs/project_config.json');refs={r['board']:r for r in json.loads((root/'configs/reference_oracles.json').read_text())}
    if use_gym:from dicemind.env import SmartDiceEnv
    gamma=cfg['gamma'];budget=cfg['training_interactions'];interval=cfg['checkpoint_interval'];eb=cfg['evaluation_seed_base'];qa=[]
    def check(name,ok):
        qa.append(dict(test=name,passed=bool(ok)))
        if not ok:
            pd.DataFrame(qa).to_csv(out/'qa_results.csv',index=False);raise AssertionError(name)
    def factory(b):
        h=cfg['max_steps_factor']*b.n
        return (lambda:SmartDiceEnv(b,cfg['rewards'],h)) if use_gym else (lambda:Episode(Rules(b,cfg['rewards']),h))
    q=np.zeros((3,6));q[1]=[1,2,3,4,5,6]
    check('Q-learning TD target',np.isclose(update(q,1,0,2,2,False,.9,.5,'Q-Learning'),7.4) and np.isclose(q[0,0],3.7))
    check('SARSA TD target',np.isclose(update(q,1,0,2,2,False,.9,.5,'SARSA',0),2.9))
    check('terminal target',update(q,1,0,100,2,True,.9,.5,'SARSA')==100)
    check('epsilon zero',all(choose(q,2,0,np.random.default_rng(i))==5 for i in range(20)))
    check('epsilon one',len({choose(q,2,1,np.random.default_rng(i)) for i in range(100)})==6)
    check('disjoint seeds',not set(cfg['pilot_seeds'])&set(cfg['training_seeds']))
    check('exact budget',budget%interval==0)
    mf=pd.read_csv(root/'configs/core_run_manifest.csv');mf=mf[mf.algorithm.isin(['Q-Learning','SARSA'])]
    check('30 manifest runs',len(mf)==30 and mf.run_id.nunique()==30 and set(mf.budget)=={budget})
    check('manifest combinations',set(zip(mf.board,mf.algorithm,mf.seed))=={(n,a,s) for n in boards for a in ['Q-Learning','SARSA'] for s in cfg['training_seeds']})
    base=[];pilots=[];plans={};paths={};summ=[];eps=[];cps=[];tables={}
    for n,b in boards.items():
        h=cfg['max_steps_factor']*n;make=factory(b);p=planners(b,cfg['rewards'],gamma,h);plans[n]=p
        check(f'{n} BFS oracle',p['bfs_moves']==refs[n]['bfs_moves']);check(f'{n} VI oracle',abs(p['vi_return']-refs[n]['stationary_optimal_return'])<1e-5);check(f'{n} DP oracle',abs(p['finite_return']-refs[n]['finite_optimal_return'])<1e-5)
        policies={'Random':lambda s,m,rng:rng.integers(6),'Heuristic':lambda s,m,rng:p['heuristic'][s-1],'BFS':lambda s,m,rng:p['bfs'][s-1],'Value Iteration':lambda s,m,rng:p['vi'][s-1],'Finite DP':lambda s,m,rng:p['finite'][h-m,s-1]}
        for name,policy in policies.items():
            for k in range(cfg['stochastic_evaluation_episodes'] if name=='Random' else 1):
                r=evaluate(make,policy,gamma,eb+10000+k,k==0)
                if k==0:paths[f'{n}-{name}']=r.pop('trace')
                base.append(dict(board=n,algorithm=name,episode=k,**r))
                if name=='BFS':check(f'{n} BFS replay',r['success'] and r['moves']==p['bfs_moves'])
                if name=='Finite DP':check(f'{n} DP replay',abs(r['discounted_return']-p['finite_return'])<1e-8)
        for a in ['Q-Learning','SARSA']:
            for seed in cfg['pilot_seeds']:
                _,_,_,r,_=train(make,n,a,seed,2*interval,interval,gamma,p['finite_return'],eb);pilots.append(dict(board=n,algorithm=a,seed=seed,**r))
        print(f'Board {n}: baselines and smoke pilots complete',flush=True)
    for row in mf.itertuples(index=False):
        n=int(row.board);a=row.algorithm;seed=int(row.seed);rid=row.run_id;p=plans[n];make=factory(boards[n]);q,ep,cp,r,path=train(make,n,a,seed,budget,interval,gamma,p['finite_return'],eb)
        meta=dict(run_id=rid,board=n,algorithm=a,seed=seed)
        check(f'{rid}: budget and checkpoints',r['interactions']==budget and len(cp)==budget//interval+1 and cp[-1]['interactions']==budget)
        check(f'{rid}: interaction accounting',sum(x['moves'] for x in ep)+r['partial_episode_moves']==budget and r['completed_episodes']==len(ep))
        check(f'{rid}: Q table validity',np.isfinite(q).all() and np.all(q[-1]==0))
        check(f'{rid}: oracle bounds',r['return_gap']>=-1e-8 and (not r['success'] or r['moves']>=p['bfs_moves']))
        check(f'{rid}: final checkpoint replay',all(np.isclose(cp[-1][k],r[k]) for k in ['success','moves','reward','discounted_return']))
        tables[rid]=q;paths[rid]=path;r['moves_gap']=r['moves']-p['bfs_moves'] if r['success'] else None
        summ.append({**meta,**r});eps.extend({**meta,**x} for x in ep);cps.extend({**meta,**x} for x in cp)
        print(rid,'success=',r['success'],'moves=',r['moves'],'return=',round(r['discounted_return'],3),flush=True)
    np.savez_compressed(out/'q_tables.npz',**tables)
    with np.load(out/'q_tables.npz',allow_pickle=False) as saved:
        check('all saved model IDs',set(saved.files)==set(mf.run_id))
        for r in summ:
            q=saved[r['run_id']];replay=evaluate(factory(boards[r['board']]),lambda s,m,rng:greedy(q,s),gamma,eb+1,True)
            check(r['run_id']+' saved replay',replay['trace']==paths[r['run_id']] and np.array_equal(q,tables[r['run_id']]))
    args=(factory(boards[30]),30,'SARSA',cfg['pilot_seeds'][0],interval,interval,gamma,plans[30]['finite_return'],eb);x=train(*args);y=train(*args)
    check('repeat seed reproducible',np.array_equal(x[0],y[0]) and x[1]==y[1] and x[2]==y[2])
    s=pd.DataFrame(summ);e=pd.DataFrame(eps);c=pd.DataFrame(cps);b=pd.DataFrame(base)
    check('all final runs',len(s)==30 and s.run_id.nunique()==30);check('all capped paths valid',all(1<=r['moves']<=2*r['board'] for r in summ))
    for name,df in [('final_runs',s),('checkpoints',c),('baseline_runs',b),('pilot_runs',pd.DataFrame(pilots))]:df.to_csv(out/(name+'.csv'),index=False)
    e.to_csv(out/'training_episodes.csv.gz',index=False,compression='gzip')
    agg=s.groupby(['board','algorithm']).agg(seeds=('seed','count'),success_rate=('success','mean'),moves_mean=('moves','mean'),moves_sd=('moves','std'),reward_mean=('reward','mean'),reward_sd=('reward','std'),return_mean=('discounted_return','mean'),return_sd=('discounted_return','std'),return_gap_mean=('return_gap','mean'),moves_gap_mean=('moves_gap','mean'),convergence_rate=('converged','mean'),convergence_episodes_mean=('convergence_episodes','mean'),convergence_interactions_mean=('convergence_interactions','mean'),training_seconds_mean=('training_seconds','mean')).reset_index()
    agg=agg.merge(s[s.success==1].groupby(['board','algorithm']).moves.mean().rename('successful_moves_mean').reset_index(),on=['board','algorithm'],how='left');agg.to_csv(out/'aggregate.csv',index=False)
    b.groupby(['board','algorithm']).agg(episodes=('episode','count'),success_rate=('success','mean'),moves_mean=('moves','mean'),reward_mean=('reward','mean'),return_mean=('discounted_return','mean')).reset_index().to_csv(out/'baseline_summary.csv',index=False)
    (out/'policy_traces.json').write_text(json.dumps(paths,indent=1))
    colors={'Q-Learning':'#2459a6','SARSA':'#bf5b19'}
    for kind,df,metrics in [('training_curves',e,['reward','moves','success']),('checkpoint_comparison',c,['discounted_return','moves','success'])]:
        fig,axs=plt.subplots(3,3,figsize=(14,10),squeeze=False)
        for i,n in enumerate(sorted(boards)):
            for j,m in enumerate(metrics):
                ax=axs[i,j]
                if kind=='training_curves':
                    for (a,seed),g in df[df.board==n].groupby(['algorithm','seed']):ax.plot(g.episode,g[m].rolling(50,min_periods=1).mean(),color=colors[a],alpha=.55,lw=.8,label=a if seed==cfg['training_seeds'][0] else None)
                    ax.set_xlabel('Training episode')
                else:
                    for a,g in df[df.board==n].groupby('algorithm'):
                        st=g.groupby('interactions')[m].agg(['mean','std']);x=st.index.to_numpy();y=st['mean'].to_numpy();sd=st['std'].to_numpy();ax.plot(x,y,color=colors[a],label=a);ax.fill_between(x,y-sd,y+sd,color=colors[a],alpha=.15)
                    if m=='discounted_return':ax.axhline(plans[n]['finite_return'],ls='--',color='gray',label='Finite DP')
                    if m=='moves':ax.axhline(plans[n]['bfs_moves'],ls='--',color='gray',label='BFS')
                    ax.set_xlabel('Interactions')
                ax.set(title=f'{n} squares | {m}',ylabel=m);ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(out/(kind+'.png'),dpi=140);plt.close(fig)
    pd.DataFrame(qa).to_csv(out/'qa_results.csv',index=False)
    summary=dict(PASS=len(qa),FAIL=0,SKIP=0,gate='PASS',runtime='Gymnasium' if use_gym else 'Episode engine (local verification)',final_runs=len(s),pilot_runs=len(pilots),final_interactions=int(s.interactions.sum()),pilot_interactions=sum(r['interactions'] for r in pilots),hyperparameters=HP,python=platform.python_version(),numpy=np.__version__,config_sha256=hashlib.sha256((root/'configs/project_config.json').read_bytes()).hexdigest())
    (out/'qa_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print(agg.to_string(index=False));return agg,summary
