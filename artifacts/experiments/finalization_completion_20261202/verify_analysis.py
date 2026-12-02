"""Verify completed reports differ only in declared provenance, not results."""
import copy
import hashlib
import json
from pathlib import Path

PRIOR = Path('/vast/users/mingming.jiang/work/slipstreamflow-freeze-20261202')
CURRENT = Path('/vast/users/mingming.jiang/work/slipstreamflow-completion-20261202')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


old_path = PRIOR / 'artifacts/test_eval/full/analysis_val_protocol.json'
new_path = CURRENT / 'artifacts/test_eval/full/analysis_val_protocol.json'
old = json.loads(old_path.read_text())
new = json.loads(new_path.read_text())
normalized = copy.deepcopy(new)
changes = []
old_protocol = PRIOR / 'analysis-repo/artifacts/freeze/proposed_protocol.json'
new_protocol = CURRENT / 'repo/artifacts/freeze/proposed_protocol.json'
assert old['candidate_protocol']['sha256'] == sha(old_protocol)
assert new['candidate_protocol']['sha256'] == sha(new_protocol)
normalized['candidate_protocol']['sha256'] = old['candidate_protocol']['sha256']
changes.append({'field': 'candidate_protocol.sha256', 'before': sha(old_protocol), 'after': sha(new_protocol)})
for name in ('camd_fixed_flow', 'camd_fixed_kinxgb', 'camd_observation_gnn'):
    a = old['arena_evidence']['protocols'][name]['source']['artifact']
    b = new['arena_evidence']['protocols'][name]['source']['artifact']
    assert sha(a) == sha(b), name
    normalized['arena_evidence']['protocols'][name]['source']['artifact'] = a
    changes.append({'field': f'arena_evidence.protocols.{name}.source.artifact',
                    'before': a, 'after': b, 'same_file_sha256': sha(a)})
assert old == normalized, 'Unexpected non-provenance report changes'
preflight = json.loads((CURRENT / 'provenance/preflight.json').read_text())
assert preflight['technical_checks_passed'] and not preflight['errors']
assert preflight['input_hashes'] == {'analysis': sha(new_path), 'protocol': sha(new_protocol)}
result = {'old_analysis_sha256': sha(old_path), 'new_analysis_sha256': sha(new_path),
          'verified_provenance_changes': changes,
          'all_other_fields_identical': True, 'numerical_results_identical': True,
          'initial_wrapper_check': {'job': 581445, 'exit_code': 1,
              'reason': 'Analysis and preflight succeeded; comparison allowed only candidate_protocol and rejected relocated Arena provenance paths.',
              'analysis_or_scoring_repeated': False},
          'new_scientific_training_runs': 0, 'test_2025_accessed': False, 'frozen': False}
out = CURRENT / 'provenance/unchanged-primary-analysis.json'
with out.open('x') as stream:
    stream.write(json.dumps(result, indent=2) + '\n')
print(json.dumps({'verified': True, 'allowed_provenance_differences': len(changes), 'all_other_fields_identical': True}))
