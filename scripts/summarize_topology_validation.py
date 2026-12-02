"""Validation-only matched-cohort graph ablation summary; never reads 2025 data."""
import json
from pathlib import Path
import numpy as np
from src.config import ART


def main():
    root = ART / 'test_eval/full/val'
    result = {'split': '2024 validation', 'status': 'exploratory', 'variants': {}}
    reference = None
    for variant in ('ego', 'directed', 'undirected'):
        scores = []
        for seed in range(3):
            name = f'stgnn_{variant}_F2L_s{seed}'
            receipt = json.loads((root / f'{name}_scoring.json').read_text())
            assert receipt['status'] == 'complete' and receipt['split'] == 'val'
            with np.load(root / f'{name}.npz', allow_pickle=False) as z:
                if reference is None:
                    reference = z['idx'].copy()
                np.testing.assert_array_equal(z['idx'], reference)
                es = z['es']
                assert np.isfinite(es).all()
                scores.append(float(es.mean()))
        result['variants'][variant] = {'seed_energy_scores': scores, 'mean_energy_score': float(np.mean(scores)),
                                       'seed_sd': float(np.std(scores, ddof=1))}
    result['windows'] = len(reference)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
