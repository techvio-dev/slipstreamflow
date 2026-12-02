from pathlib import Path
import hashlib,json,sys,datetime
import numpy as np
from scripts.analyze_test import required_runs,validate_score_record
from scripts.score_test import parse_run_name,QUANTILES
from src.config import CACHE,ART
from src.data import dataset as DS
from src.models.registry import thin_by_battle
ROOT=ART.parent
D=DS.load(CACHE/'dataset/full/val');q=DS.quality_mask(D);meta=D['meta']
assert len(meta)==448003
assert all(str(x).startswith('2024_') for x in meta.race_id.unique())
thin=np.intersect1d(thin_by_battle(meta,4),np.flatnonzero(q))
assert len(thin)==112748
baseline_path=Path('/vast/users/mingming.jiang/slipstreamflow-rocm-smoke.HhfT65/data_cache/calibration-2024/predictions.npz')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
    return h.hexdigest()
basehash=digest(baseline_path)
assert basehash=='a5a9f0ddd9e4863a0d1c8c36893514513110c98fb8742993043a6e8233f0b565'
baseline=np.load(baseline_path,allow_pickle=False)
assert np.array_equal(baseline['window_idx'],thin)
for key in ('race_id','battle_id','label'):
    assert np.array_equal(baseline[key],meta.iloc[thin][key].to_numpy()),('baseline metadata identity',key)
records={}
core_refs={}
for path in sorted((ART/'test_eval/full/val').glob('*.npz')):
    name=path.stem;assert name in required_runs('val')
    status_path=ROOT/'status'/f'{name}.json'
    if not status_path.exists():continue
    assert json.loads(status_path.read_text())['exitcode']==0,(name,'scoring process exit status')
    spec=parse_run_name(name)
    with np.load(path,allow_pickle=False) as z: rec=dict(z)
    validate_score_record(name,rec)
    expected=thin
    if spec['placebo_k'] is not None:
        rival=1 if spec['direction']=='F2L' else 0
        donors=np.load(CACHE/f'dataset/full/donors_val_rival{rival}.npy',mmap_mode='r')[:,spec['placebo_k']]
        ok=donors>=0;ok &= q & q[np.where(ok,donors,0)]
        expected=thin[ok[thin]]
    elif spec['is_ghost_subset']:
        expected=thin[meta.has_ghost.to_numpy()[thin]]
    assert np.array_equal(rec['idx'],expected),(name,len(rec['idx']),len(expected))
    for field in ('q8','y8','quantiles'):
        assert field in rec and np.isfinite(rec[field]).all(),(name,field)
    assert np.array_equal(rec['quantiles'],np.asarray(QUANTILES))
    assert rec['q8'].shape==(len(expected),7) and rec['y8'].shape==(len(expected),)
    assert (np.diff(rec['q8'],axis=1)>=0).all()
    ego=0 if spec['direction']=='F2L' else 1
    assert np.array_equal(rec['y8'],D['fut'][expected,ego,-1,0].astype(np.float32)),(name,'observed target identity')
    joint=spec['family']!='kinxgb' and spec['variant']=='actual'
    assert ('vs' in rec)==joint,(name,'joint variogram availability')
    assert ('probs' in rec)==(joint or spec['family']=='kinxgb'),(name,'outcome availability')
    r={'rows':len(expected),'core_rows':len(thin),'dropped_relative_to_core':len(thin)-len(expected),'row_identity':'exact_expected','sha256':digest(path),'size':path.stat().st_size,'fields':{k:list(v.shape) for k,v in rec.items()},'es_mean':float(rec['es'].mean()),'es_quantiles':np.quantile(rec['es'],[0,.1,.5,.9,.99,1]).tolist()}
    eskey=name+'__es'
    if eskey in baseline.files:
        old=baseline[eskey].astype(np.float64);new=rec['es'].astype(np.float64);delta=new-old
        core_refs[name]=(old,new)
        r['cuda_reference_comparison']={'baseline_es_mean':float(old.mean()),'regenerated_es_mean':float(new.mean()),'mean_delta':float(delta.mean()),'mean_relative_delta_pct':float(100*delta.mean()/old.mean()),'mean_abs_delta':float(np.abs(delta).mean()),'rmse':float(np.sqrt(np.mean(delta**2))),'max_abs_delta':float(np.abs(delta).max()),'pearson_correlation':float(np.corrcoef(old,new)[0,1]),'baseline_es_quantiles':np.quantile(old,[0,.1,.5,.9,.99,1]).tolist(),'prng_note':'CUDA versus ROCm samples need not match bitwise; compare aggregate and score distributions.'}
        races=meta.iloc[thin].race_id.to_numpy()
        r['cuda_reference_comparison']['per_race']={str(race):{'baseline_mean':float(old[races==race].mean()),'regenerated_mean':float(new[races==race].mean()),'mean_delta':float(delta[races==race].mean())} for race in np.unique(races)}
    records[name]=r
core_contrasts={}
for fam in ('flow','stgnn','kinxgb'):
    for direction in ('F2L','L2F'):
        names=[f'{fam}_{variant}_{direction}_s{seed}' for variant in ('actual','summary') for seed in range(3)]
        if not all(name in core_refs for name in names):continue
        compare={}
        for j,label in enumerate(('released_cuda','regenerated_camd')):
            means={variant:float(np.mean([core_refs[f'{fam}_{variant}_{direction}_s{seed}'][j] for seed in range(3)])) for variant in ('actual','summary')}
            compare[label]={**means,'absolute_gain':means['summary']-means['actual'],'relative_gain_pct':100*(means['summary']-means['actual'])/means['summary']}
        core_contrasts[f'{fam}|{direction}']=compare
missing=sorted(required_runs('val')-records.keys())
result={'split':'val','only_year':2024,'data_rows':len(meta),'quality_rows':int(q.sum()),'expected_core_rows':len(thin),'races':int(meta.race_id.nunique()),'source_commit':'2d40a2d519413e34688532de25ac586bcf98d343','scoring':{'K':20,'stride':4,'batch_size':512,'nfe':10,'temperature':'unchanged selected value from each frozen run JSON'},'baseline_reference_sha256':basehash,'complete':not missing,'missing_runs':missing,'runs':records,'core_contrast_cuda_comparison':core_contrasts,'numerical_comparison_status':'reported_descriptively_no_equivalence_threshold_claimed','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
output=ROOT/'provenance'/('output_audit_complete.json' if not missing else 'output_audit_partial.json')
output.write_text(json.dumps(result,indent=2))
print(json.dumps({'complete':not missing,'scored':len(records),'missing':len(missing),'output':str(output)}))
for name,r in records.items():
    if 'cuda_reference_comparison' in r:print(json.dumps({'run':name,**r['cuda_reference_comparison']}))
if '--require-complete' in sys.argv:assert not missing
