"""
Main experiment of the proposed method.

Contrastive pre-training of the encoder on unlabeled channel units with SPM
(stochastic packet masking), followed by few-shot linear-probe evaluation at
K_c labeled samples per class for each seed.

Usage:
    python run_ours.py                                    # K_c in {4,8,16,32,64}, seeds 0-4
    python run_ours.py --k_c 32 --seeds 0 1               # quick run
    python run_ours.py --epochs 50 --max-per-class 5000   # smaller budget
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from phase_config import load_config
from pretrain_eval import pretrain_and_evaluate


def resolve_data_paths(cfg: dict):
    """Return (train, test) paths of the channel-unit data for the locked window size."""
    N = int(cfg.get('N', 32))
    base = Path('data/processed/USTC-TFC2016')
    data_dir = base / 'binary' if N == 32 else base / f'binary_N{N}'
    return data_dir / 'train.pkl', data_dir / 'test.pkl'


def run_ours(args):
    cfg = load_config()
    regime = cfg.get('regime', 'all')
    train_path, test_path = resolve_data_paths(cfg)
    for path in (train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(
                f'{path} not found. Build it first with '
                f'`python preprocess.py --dataset USTC-TFC2016 --task binary '
                f'--N {cfg.get("N", 32)} --S {cfg.get("S", 16)}`.'
            )
    print(f'Using Phase A locked config: N={cfg.get("N", 32)}, regime={regime}, data={train_path}')

    result = pretrain_and_evaluate(
        train_data_path=str(train_path),
        test_data_path=str(test_path),
        output_dir=args.output_dir,
        run_name='ours_main',
        num_classes=2,
        k_c_list=args.k_c,
        seeds=args.seeds,
        regime=regime,
        epochs=args.epochs,
        patience=args.patience,
        max_per_class=args.max_per_class,
    )

    rows = []
    for k_c in args.k_c:
        for s_result in result['eval'][f'k_c={k_c}']['per_seed']:
            rows.append({
                'method': 'Ours',
                'k_c': k_c,
                'seed': s_result['seed'],
                'accuracy': round(s_result['accuracy'], 6),
                'f1_macro': round(s_result['f1_macro'], 6),
            })

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / 'ours_all_K.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['method', 'k_c', 'seed', 'accuracy', 'f1_macro'])
        writer.writeheader()
        writer.writerows(rows)

    json_path = results_dir / 'ours_all_K.json'
    with open(json_path, 'w') as f:
        json.dump({
            'description': 'SPM contrastive pre-training + few-shot linear probing',
            'phase_a_config': cfg,
            'k_c_list': args.k_c,
            'seeds': args.seeds,
            'results': rows,
            'timestamp': datetime.now().isoformat(),
        }, f, indent=2)

    print(f'\n{"=" * 70}')
    print('Few-shot Results (Ours)')
    print(f'{"=" * 70}')
    for k_c in args.k_c:
        accs = [r['accuracy'] for r in rows if r['k_c'] == k_c]
        f1s = [r['f1_macro'] for r in rows if r['k_c'] == k_c]
        print(f'K_c={k_c:<4} accuracy={np.mean(accs):.4f}+-{np.std(accs):.4f}   '
              f'F1-macro={np.mean(f1s):.4f}+-{np.std(f1s):.4f}')
    print(f'\nSaved: {csv_path}, {json_path}')
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description='Main experiment: SPM pre-training + few-shot evaluation')
    parser.add_argument('--k_c', nargs='+', type=int, default=[4, 8, 16, 32, 64],
                        help='Labeled samples per class')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--epochs', type=int, default=100, help='Max contrastive pre-training epochs')
    parser.add_argument('--patience', type=int, default=5, help='Early-stopping patience (epochs)')
    parser.add_argument('--max-per-class', type=int, default=10000,
                        help='Pre-training samples per class (0 = use all data)')
    parser.add_argument('--output-dir', default='checkpoints/main_ours')
    parser.add_argument('--results-dir', default='results/ours')
    return parser.parse_args()


if __name__ == '__main__':
    run_ours(parse_args())
