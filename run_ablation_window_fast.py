"""
Block 5: Window Size N Ablation (M2 — Phase A) - Optimized

Tests N ∈ {8, 16, 32, 64, 128} to determine optimal window size.
Uses class-balanced subsampling (5000/class) + patience=5 early stopping.

Usage:
    python run_ablation_window_fast.py
"""

import json
import csv
import pickle
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from tqdm import tqdm

from preprocess import extract_channel_units
from pretrain_eval import pretrain_and_evaluate


MAX_PER_CLASS = 5000  # class-balanced subsampling for pretraining
PATIENCE = 5          # early stopping patience


def count_samples_per_class(labels):
    counts = defaultdict(int)
    for l in labels:
        counts[int(l)] += 1
    return dict(counts)


def window_from_cache(cached_channels, N, S, train_ratio=0.8, seed=42):
    """Apply windowing to cached channels and split train/test by channel."""
    rng = np.random.RandomState(seed)
    indices = np.arange(len(cached_channels))
    rng.shuffle(indices)
    n_train = int(len(cached_channels) * train_ratio)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    def window_channels(idx_list):
        samples, labels = [], []
        for idx in idx_list:
            packets, label = cached_channels[idx]
            if len(packets) == 0:
                continue
            units = extract_channel_units({0: packets}, N, S)
            for u in units:
                samples.append(u)
                labels.append(label)
        return samples, labels

    print(f'  Windowing train (N={N}, S={S})...')
    train_samples, train_labels = window_channels(train_idx)
    print(f'  Windowing test (N={N}, S={S})...')
    test_samples, test_labels = window_channels(test_idx)
    return train_samples, train_labels, test_samples, test_labels


def run_window_ablation():
    output_dir = Path('results/ablations')
    output_dir.mkdir(parents=True, exist_ok=True)

    N_values = [8, 16, 32, 64, 128]
    k_c = 32
    seeds = [0, 1, 2]
    all_rows = []

    # Load cached channels (created by previous run)
    cache_path = Path('data/processed/USTC-TFC2016/binary_channels_cache.pkl')
    if cache_path.exists():
        print('Loading cached channels...')
        with open(cache_path, 'rb') as f:
            cached_channels = pickle.load(f)
        print(f'Loaded {len(cached_channels)} channels from cache')
    else:
        print('ERROR: Channel cache not found. Run the initial preprocessing first.')
        print('Creating cache from raw PCAPs...')
        from preprocess import parse_pcap, DATASET_PATHS, USTC_MALWARE_CLASSES, USTC_BENIGN_CLASSES, USTC_BENIGN_FILE_MAPPING
        dataset_path = DATASET_PATHS['USTC-TFC2016']
        cached_channels = []

        malware_dir = Path(dataset_path) / 'Malware'
        for pcap_file in tqdm(list(malware_dir.glob('*.pcap')), desc='Malware'):
            class_name = pcap_file.stem
            if class_name not in USTC_MALWARE_CLASSES:
                continue
            channels = parse_pcap(str(pcap_file), max_packets=500000)
            for ch_key, packets in channels.items():
                cached_channels.append((packets, 1))

        benign_dir = Path(dataset_path) / 'Benign'
        for pcap_file in tqdm(list(benign_dir.glob('*.pcap')), desc='Benign'):
            if pcap_file.name in USTC_BENIGN_FILE_MAPPING:
                class_name = USTC_BENIGN_FILE_MAPPING[pcap_file.name]
            else:
                class_name = pcap_file.stem
            if class_name not in USTC_BENIGN_CLASSES:
                continue
            channels = parse_pcap(str(pcap_file), max_packets=500000)
            for ch_key, packets in channels.items():
                cached_channels.append((packets, 0))

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(cached_channels, f)
        print(f'Cached {len(cached_channels)} channels')

    for N in N_values:
        print(f'\n{"="*60}')
        print(f'Window size N={N}')
        print(f'{"="*60}')

        S = N // 2

        # Check if already preprocessed
        output_dir_n = Path(f'data/processed/USTC-TFC2016/binary_N{N}')
        train_path = output_dir_n / 'train.pkl'
        test_path = output_dir_n / 'test.pkl'

        if N == 32:
            # Use existing default preprocessed data
            train_path = Path('data/processed/USTC-TFC2016/binary/train.pkl')
            test_path = Path('data/processed/USTC-TFC2016/binary/test.pkl')
        elif train_path.exists() and test_path.exists():
            print(f'  N={N}: already preprocessed, loading...')
        else:
            train_samples, train_labels, test_samples, test_labels = window_from_cache(
                cached_channels, N, S
            )
            train_samples = np.array(train_samples, dtype=np.float32)
            train_labels_arr = np.array(train_labels, dtype=np.int64)
            test_samples = np.array(test_samples, dtype=np.float32)
            test_labels_arr = np.array(test_labels, dtype=np.int64)

            train_data = list(zip(train_samples, train_labels_arr))
            test_data = list(zip(test_samples, test_labels_arr))

            output_dir_n.mkdir(parents=True, exist_ok=True)
            with open(train_path, 'wb') as f:
                pickle.dump(train_data, f)
            with open(test_path, 'wb') as f:
                pickle.dump(test_data, f)
            print(f'  N={N}: {len(train_data)} train, {len(test_data)} test')

        # Count samples
        with open(train_path, 'rb') as f:
            train_data = pickle.load(f)
        with open(test_path, 'rb') as f:
            test_data = pickle.load(f)
        train_labels = [x[1] for x in train_data]
        test_labels = [x[1] for x in test_data]
        train_counts = count_samples_per_class(train_labels)
        test_counts = count_samples_per_class(test_labels)
        n_benign = train_counts.get(0, 0) + test_counts.get(0, 0)
        n_malicious = train_counts.get(1, 0) + test_counts.get(1, 0)
        print(f'  Total: {n_benign} benign, {n_malicious} malicious')

        # Pretrain + eval with subsampling and tight early stopping
        result = pretrain_and_evaluate(
            train_data_path=str(train_path),
            test_data_path=str(test_path),
            output_dir=f'checkpoints/ablation_window_N{N}',
            run_name=f'window_N{N}',
            num_classes=2,
            k_c_list=[k_c],
            seeds=seeds,
            regime='all',
            patience=PATIENCE,
            max_per_class=MAX_PER_CLASS,
        )

        eval_kc = result['eval'][f'k_c={k_c}']
        for s_result in eval_kc['per_seed']:
            all_rows.append({
                'N': N,
                'seed': s_result['seed'],
                'sample_count_benign': n_benign,
                'sample_count_malicious': n_malicious,
                'accuracy': round(s_result['accuracy'], 6),
                'f1_macro': round(s_result['f1_macro'], 6),
            })

    # Save CSV
    csv_path = output_dir / 'window_size_N.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['N', 'seed', 'sample_count_benign',
                                                'sample_count_malicious', 'accuracy', 'f1_macro'])
        writer.writeheader()
        writer.writerows(all_rows)

    # Save JSON
    json_path = output_dir / 'window_size_N.json'
    with open(json_path, 'w') as f:
        json.dump({
            'block': 'B5',
            'description': 'Window size N ablation',
            'k_c': k_c,
            'seeds': seeds,
            'max_per_class': MAX_PER_CLASS,
            'patience': PATIENCE,
            'results': all_rows,
            'timestamp': datetime.now().isoformat(),
        }, f, indent=2)

    # Print summary
    print(f'\n{"="*60}')
    print('Window Size Ablation Summary')
    print(f'{"="*60}')
    for N in N_values:
        rows = [r for r in all_rows if r['N'] == N]
        accs = [r['accuracy'] for r in rows]
        f1s = [r['f1_macro'] for r in rows]
        print(f'  N={N:3d}: acc={np.mean(accs):.4f}+-{np.std(accs):.4f}  '
              f'F1={np.mean(f1s):.4f}+-{np.std(f1s):.4f}  '
              f'samples={rows[0]["sample_count_benign"]+rows[0]["sample_count_malicious"]}')

    print(f'\nSaved: {csv_path}, {json_path}')
    return all_rows


if __name__ == '__main__':
    run_window_ablation()
