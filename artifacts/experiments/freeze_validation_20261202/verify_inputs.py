from pathlib import Path
import json,hashlib,subprocess,datetime,os
root=Path('/vast/users/mingming.jiang/work/slipstreamflow-freeze-20261202')
cache=root/'data_cache';repo=root/'analysis-repo'
protocol=repo/'artifacts/freeze/proposed_protocol.json'
c=json.loads(protocol.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
    return h.hexdigest()
assert sha(protocol)=='abd0fc1fb1facc12e989357fdf7910c3b61a3976e8ce017d869f9cd3e90b51c1'
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
assert commit=='d9b2cc4f95f0f9f9fdd9fb3f308b68a40ea26035'
assert c['integrated_code_sha']=='b554bf69b1373c6a13cc0632502865950f98e2b9'
subprocess.run(['git','diff','--exit-code',c['integrated_code_sha'],'HEAD','--','src','scripts','tests'],cwd=repo,check=True)
assert not subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=no'],cwd=repo,text=True).strip()
required=set((root/'required_runs.txt').read_text().splitlines())
assert len(required)==75 and set(c['checkpoint_sha256'])==required
weights={}
for name,expected in sorted(c['checkpoint_sha256'].items()):
    p=cache/'checkpoints/full'/(name+('.pkl' if name.startswith('kinxgb_') else '.pt'))
    actual=sha(p);assert actual==expected,(name,actual,expected);weights[name]=actual
inputs={}
for section,entries in c['dataset_and_donor_sha256'].items():
    inputs[section]={}
    for name,expected in sorted(entries.items()):
        p=Path(name)
        assert not p.is_absolute() and '..' not in p.parts and not {'test','holdout'} & set(p.parts)
        path=cache/p;assert path.resolve().is_relative_to(cache.resolve())
        actual=sha(path);assert actual==expected,(name,actual,expected);inputs[section][name]=actual
assert sum(map(len,inputs.values()))==8
q=json.loads((root/'provenance/output_audit_complete.json').read_text())
assert q['complete'] and set(q['runs'])==required
scores={}
for name,record in sorted(q['runs'].items()):
    actual=sha(root/'artifacts/test_eval/full/val'/(name+'.npz'))
    assert actual==record['sha256'],name;scores[name]=actual
r={'analysis_commit':commit,'integrated_code_sha':c['integrated_code_sha'],'protocol_sha256':sha(protocol),'checkpoint_sha256':weights,'dataset_and_donor_sha256':inputs,'score_sha256_unchanged_since_full_audit':scores,'required_score_files':75,'full_output_audit_sha256':sha(root/'provenance/output_audit_complete.json'),'frozen':False,'job_id':os.environ.get('SLURM_JOB_ID'),'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(root/'provenance/final_input_attestation.json').write_text(json.dumps(r,indent=2))
print(json.dumps({'verified_checkpoints':len(weights),'verified_data_and_donor_files':8,'unchanged_validated_score_files':len(scores),'analysis_commit':commit}),flush=True)
