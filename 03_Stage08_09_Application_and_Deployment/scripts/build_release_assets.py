from __future__ import annotations
import hashlib, io, json, zipfile, shutil
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/mnt/data/DiceMind_Stage07_Review_Final (1).zip')
MODELS = ROOT / 'models'
DATA = ROOT / 'data'
MODELS.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

needed = [
    'artifacts/advanced_final_runs.csv',
    'artifacts/advanced_pairwise_comparisons.csv',
    'artifacts/advanced_statistical_summary.csv',
    'artifacts/dynamic_test_board_results.csv',
    'artifacts/core_reanalysis.csv',
    'artifacts/reward_ablation_reanalysis.csv',
    'artifacts/qa_summary.json',
    'artifacts/analysis_provenance.json',
    'artifacts/postrun_review_checks.json',
    'artifacts/stage07_protocol.json',
    'artifacts/source/stage07_runner.py',
    'artifacts/source/stage07_analysis_runner.py',
    'candidate_lock.json',
    'Stage07_Review_Report.md',
    'stage07_candidate_status.json',
]
rows=[]
with zipfile.ZipFile(SOURCE) as z:
    assert z.testzip() is None
    names=set(z.namelist())
    for p in needed:
        assert p in names, p
        target=DATA / Path(p).name
        if p.endswith('.py') or p.endswith('.md'):
            # Retain source/readme documents under separate descriptive filenames.
            name = {
                'artifacts/source/stage07_runner.py':'stage07_training_runner_original.py',
                'artifacts/source/stage07_analysis_runner.py':'stage07_analysis_runner_corrected.py',
                'Stage07_Review_Report.md':'STAGE07_REVIEW_REPORT.md',
            }.get(p, Path(p).name)
            target=DATA / name
        target.write_bytes(z.read(p))
    for name in sorted(n for n in names if n.startswith('models/') and n.endswith('.zip')):
        raw=z.read(name)
        dest=MODELS / Path(name).name
        dest.write_bytes(raw)
        with zipfile.ZipFile(io.BytesIO(raw)) as mz:
            model_data=json.loads(mz.read('data').decode('utf-8'))
            sb3=mz.read('_stable_baselines3_version').decode('utf-8').strip()
        match=Path(name).stem.split('-')
        # adv-mode-board-algorithm-seed
        assert match[0]=='adv' and len(match)==5, name
        mode, board, alg, seed=match[1],int(match[2]),match[3].upper(),int(match[4])
        rows.append({
            'filename': dest.name,
            'mode': mode,
            'board': board,
            'algorithm': alg,
            'seed': seed,
            'observation_dim': int(model_data['observation_space']['_shape'][0]),
            'action_count': int(model_data['action_space']['n']),
            'sb3_version': sb3,
            'size_bytes': len(raw),
            'sha256': sha256(raw),
        })

assert len(rows)==180, len(rows)
registry=sorted(rows,key=lambda r:(r['mode'],r['board'],r['algorithm'],r['seed']))
(MODELS/'model_registry.json').write_text(json.dumps(registry,indent=2),encoding='utf-8')

# Summarize the selected Stage 07 data with consistent column access.
adv=pd.read_csv(DATA/'advanced_final_runs.csv')
assert len(adv)==180 and 'mode' in adv.columns
core=pd.read_csv(DATA/'core_reanalysis.csv')
qa=json.loads((DATA/'qa_summary.json').read_text())
summary={
    'stage07_candidate_status': json.loads((DATA/'stage07_candidate_status.json').read_text()),
    'advanced_runs': int(len(adv)),
    'advanced_interactions': int(adv['interactions'].sum()),
    'models': len(registry),
    'model_files_by_algorithm': {k:int(v) for k,v in pd.Series([r['algorithm'] for r in registry]).value_counts().to_dict().items()},
    'mode_count': int(adv['mode'].nunique()),
    'board_sizes': sorted(map(int,adv['board'].unique())),
    'training_seeds': sorted(map(int,adv['seed'].unique())),
    'stage07_qa': qa,
    'source_archive': SOURCE.name,
    'source_archive_sha256': sha256(SOURCE.read_bytes()),
}
(DATA/'release_data_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('Extracted models:',len(registry))
print('Model dimensions/actions:')
print(pd.DataFrame(registry).groupby(['mode','board','algorithm'])[['observation_dim','action_count']].first().to_string())
print('Stage 07 rows:',len(adv),'interactions:',int(adv['interactions'].sum()))
