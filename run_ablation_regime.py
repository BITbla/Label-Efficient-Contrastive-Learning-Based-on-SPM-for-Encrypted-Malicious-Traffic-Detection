"""
Block 6: Loss Regime Ablation (M2 — Phase A)

Tests {normal, congested, adversarial, all} to determine optimal regime strategy.
Must run BEFORE Phase B experiments to lock regime.

Usage:
    python run_ablation_regime.py
"""

import json
import csv
import numpy as np
from pathlib import Path
from datetime import datetime

from pretrain_eval import pretrain_and_evaluate


def run_regime_ablation():
    output_dir = Path('results/ablations')
    output_dir.mkdir(parents=True, exist_ok=True)

    regimes = ['normal', 'congested', 'adversarial', 'all']
    train_path = 'data/processed/USTC-TFC2016/binary/train.pkl'
    test_path = 'data/processed/USTC-TFC2016/binary/test.pkl'
    k_c = 32
    seeds = [0, 1, 2]
    max_per_class = 5000  # class-balanced subsampling
    patience = 5          # tight early stopping
    all_rows = []

    for regime in regimes:
        print(f'\n{"="*60}')
        print(f'Regime: {regime}')
        print(f'{"="*60}')

        result = pretrain_and_evaluate(
            train_data_path=train_path,
            test_data_path=test_path,
            output_dir=f'checkpoints/ablation_regime_{regime}',
            run_name=f'regime_{regime}',
            num_classes=2,
            k_c_list=[k_c],
            seeds=seeds,
            regime=regime,
            max_per_class=max_per_class,
            patience=patience,
        )

        eval_kc = result['eval'][f'k_c={k_c}']
        for s_result in eval_kc['per_seed']:
            all_rows.append({
                'regime': regime,
                'seed': s_result['seed'],
                'accuracy': round(s_result['accuracy'], 6),
                'f1_macro': round(s_result['f1_macro'], 6),
            })

    # Save CSV
    csv_path = output_dir / 'loss_regime.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['regime', 'seed', 'accuracy', 'f1_macro'])
        writer.writeheader()
        writer.writerows(all_rows)

    # Save JSON
    json_path = output_dir / 'loss_regime.json'
    with open(json_path, 'w') as f:
        json.dump({
            'block': 'B6',
            'description': 'Loss regime ablation',
            'k_c': k_c,
            'seeds': seeds,
            'results': all_rows,
            'timestamp': datetime.now().isoformat(),
        }, f, indent=2)

    # Summary
    print(f'\n{"="*60}')
    print('Loss Regime Ablation Summary')
    print(f'{"="*60}')
    for regime in regimes:
        rows = [r for r in all_rows if r['regime'] == regime]
        accs = [r['accuracy'] for r in rows]
        f1s = [r['f1_macro'] for r in rows]
        print(f'  {regime:12s}: acc={np.mean(accs):.4f}+-{np.std(accs):.4f}  '
              f'F1={np.mean(f1s):.4f}+-{np.std(f1s):.4f}')

    print(f'\nSaved: {csv_path}, {json_path}')
    return all_rows


if __name__ == '__main__':
    run_regime_ablation()
