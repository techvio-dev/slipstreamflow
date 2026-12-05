"""Synthetic provenance checks for the nine-run, validation-only topology aggregate."""
import json

import numpy as np
import pytest

from scripts.summarize_topology_validation import SAMPLING, VARIANTS, summarize
from src.eval.candidate_protocol import file_sha256, row_summary
from src.eval.scoring_contract import publish_scored_run, reserve_scoring_runs


@pytest.fixture
def inputs(tmp_path):
    scores = tmp_path / 'test_eval/full/val'
    runs = tmp_path / 'runs/full'
    checkpoints = tmp_path / 'checkpoints'
    runs.mkdir(parents=True)
    checkpoints.mkdir()
    rows = np.array([0, 4, 8])
    for variant in VARIANTS:
        for seed in range(3):
            name = f'stgnn_{variant}_F2L_s{seed}'
            reserve_scoring_runs(scores, [name], 'val')
            publish_scored_run(scores, name, {'idx': rows, 'es': np.array([.1, .2, .3]) + seed * .1},
                               None, {'data': 'full', 'split_data': 'full', 'sampling': SAMPLING,
                                      'selected_temperature': 1.0}, split='val')
            metadata = {
                'run': name, 'data': 'full', 'n_train': 10, 'n_val': 3, 'quality_filter': {},
                'args': dict(data='full', family='stgnn', variant=variant, direction='F2L',
                             seed=seed, ghost=False, placebo=-1, subset='all'),
                'temperature': {'selected': 1.0}, 'val_curve': [{'epoch': 0, 'val_es': .3}],
                'checkpoint_selection': {'mode': 'best_validation', 'epoch': 0, 'val_es': .3},
            }
            (runs / f'{name}.json').write_text(json.dumps(metadata))
            (checkpoints / f'{name}.pt').write_bytes(b'selected weights (never loaded)')
    summary, cohort = tmp_path / 'frozen_summary.json', tmp_path / 'frozen_cohort.json'
    summary.write_text(json.dumps({'split': 'val', 'data': 'full', 'seed_means': {
        f'stgnn_{v}_F2L': {'es': es, 'windows': 3} for v, es in [('actual', .298), ('summary', .285)]}}))
    cohort.write_text(json.dumps({'split': 'val', 'cohort_provenance': {'core': row_summary(rows)}}))
    return tmp_path, checkpoints, dict(reference_summary=summary, reference_cohort=cohort)


def test_matched_aggregate_has_scores_budgets_and_provenance(inputs):
    root, checkpoints, refs = inputs
    result = summarize(root, checkpoints, **refs)
    assert result['windows'] == 3
    assert result['cohort'] == row_summary([0, 4, 8])
    for variant in result['variants'].values():
        np.testing.assert_allclose(variant['seed_energy_scores'], [.2, .3, .4])
        assert variant['mean_energy_score'] == pytest.approx(.3)
        assert variant['seed_sd'] == pytest.approx(.1)
        assert [r['completed_epochs'] for r in variant['runs']] == [1, 1, 1]
        assert all(len(r['checkpoint_sha256']) == 64 for r in variant['runs'])
    assert result['frozen_full_study_references']['variants']['actual']['mean_energy_score'] == .298


@pytest.mark.parametrize('mutation,match', [
    ('incomplete', 'receipt'), ('wrong_split', 'receipt'), ('sampling', 'receipt'),
    ('tampered', 'bytes'), ('row_hash', 'cohort hash'), ('other_rows', 'rows differ'),
    ('duplicates', 'unique integer'), ('nan', 'finite'), ('shape', 'finite'),
    ('temperature', 'metadata'), ('selection', 'checkpoint'), ('reference', 'same validation cohort'),
])
def test_invalid_or_mismatched_sources_are_rejected(inputs, mutation, match):
    root, checkpoints, refs = inputs
    name = 'stgnn_directed_F2L_s1'
    receipt_path = root / 'test_eval/full/val' / f'{name}_scoring.json'
    score_path = receipt_path.with_name(f'{name}.npz')
    metadata_path = root / 'runs/full' / f'{name}.json'
    receipt = json.loads(receipt_path.read_text())
    if mutation in ('incomplete', 'wrong_split', 'sampling', 'row_hash'):
        if mutation == 'incomplete':
            receipt['status'] = 'started'
        elif mutation == 'wrong_split':
            receipt['split'] = 'test'
        elif mutation == 'sampling':
            receipt['sampling']['K'] = 10
        else:
            receipt['rows']['row_sha256'] = '0' * 64
    elif mutation == 'tampered':
        score_path.write_bytes(b'changed after scoring')
    elif mutation in ('other_rows', 'duplicates', 'nan', 'shape'):
        rows = np.array([0, 4, 9] if mutation == 'other_rows' else [0, 4, 8])
        es = np.array([.1, .2, .3])
        if mutation == 'duplicates':
            rows[2] = 4
        elif mutation == 'nan':
            es[0] = np.nan
        elif mutation == 'shape':
            es = es[:, None]
        np.savez(score_path, idx=rows, es=es)
        receipt['outputs']['scores']['sha256'] = file_sha256(score_path)
        receipt['rows'] = row_summary(rows)
    elif mutation in ('temperature', 'selection'):
        metadata = json.loads(metadata_path.read_text())
        if mutation == 'temperature':
            metadata['temperature']['selected'] = .8
        else:
            metadata['checkpoint_selection']['epoch'] = 3
        metadata_path.write_text(json.dumps(metadata))
    else:
        refs['reference_cohort'].write_text(json.dumps({
            'split': 'val', 'cohort_provenance': {'core': row_summary([1, 4, 8])}}))
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=match):
        summarize(root, checkpoints, **refs)


def test_full_budget_rejects_short_runs(inputs):
    root, checkpoints, refs = inputs
    with pytest.raises(ValueError, match='required 30-epoch budget'):
        summarize(root, checkpoints, **refs, require_epochs=30)


@pytest.mark.parametrize('mutation', [None, 'steps', 'recipe'])
def test_full_budget_requires_complete_steps_and_shared_recipe(inputs, mutation):
    root, checkpoints, refs = inputs
    for path in (root / 'runs/full').glob('*.json'):
        record = json.loads(path.read_text())
        record['args'].update(max_epochs=30, min_frac=.6, bs=2, clip=1., n_val_eval=4096, K=20)
        record['val_curve'] = [{'epoch': ep, 'val_es': .3} for ep in range(30)]
        record['train'] = {'steps': 150}
        if path.stem == 'stgnn_directed_F2L_s1':
            if mutation == 'steps':
                record['train']['steps'] = 149
            elif mutation == 'recipe':
                record['args']['clip'] = .5
        path.write_text(json.dumps(record))
    if mutation:
        with pytest.raises(ValueError, match='budget|recipe'):
            summarize(root, checkpoints, **refs, require_epochs=30)
    else:
        result = summarize(root, checkpoints, **refs, require_epochs=30)
        assert result['training_budget'] == {'required_epochs': 30, 'all_nine_runs_verified': True}
        assert 'Completed epoch budgets match' in result['limitations'][0]
