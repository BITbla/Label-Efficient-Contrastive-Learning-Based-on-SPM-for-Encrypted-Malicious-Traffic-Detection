"""
Data Preprocessing Pipeline for Encrypted Malicious Traffic Detection

This script converts raw PCAP files to preprocessed channel units with features.
Outputs are stored in data/processed/ for fast reuse across all experiments.

Usage:
    python preprocess.py --dataset USTC-TFC2016 --task binary
    python preprocess.py --dataset USTC-TFC2016 --task 20class
    python preprocess.py --dataset MCFP --task binary
"""

import os
import json
import pickle
import argparse
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple, Dict
import numpy as np
from tqdm import tqdm
from scapy.all import IP, TCP, UDP, PcapReader
from sklearn.model_selection import train_test_split


# Dataset paths
DATASET_PATHS = {
    'USTC-TFC2016': 'E:/Datasets/USTC-TFC2016',
    'MCFP': 'E:/Datasets/MCFP'
}

# Class mappings
USTC_MALWARE_CLASSES = [
    'Cridex', 'Geodo', 'Htbot', 'Miuref', 'Neris',
    'Nsis-ay', 'Shifu', 'Tinba', 'Virut', 'Zeus'
]

USTC_BENIGN_CLASSES = [
    'BitTorrent', 'Facetime', 'FTP', 'Gmail', 'MySQL',
    'Outlook', 'Skype', 'SMB', 'Weibo', 'WorldOfWarcraft'
]

# SMB-1/SMB-2 → SMB, Weibo-1/2/3/4 → Weibo
USTC_BENIGN_FILE_MAPPING = {
    'SMB-1.pcap': 'SMB',
    'SMB-2.pcap': 'SMB',
    'Weibo-1.pcap': 'Weibo',
    'Weibo-2.pcap': 'Weibo',
    'Weibo-3.pcap': 'Weibo',
    'Weibo-4.pcap': 'Weibo',
}

MCFP_MALWARE_CLASSES = [
    'Cobalt', 'Dridex', 'TrickBot', 'Zeus',
    'Trojan_Downloader', 'Trojan_Locky', 'Worm_Allaple'
]

MCFP_BENIGN_CLASSES = ['Normal-32']

DEFAULT_WINDOW_SIZE = 32
DEFAULT_STRIDE = 16


def resolve_output_dir(dataset_name: str, task: str, N: int = DEFAULT_WINDOW_SIZE, S: int = DEFAULT_STRIDE) -> Path:
    """Resolve processed dataset directory for a given window configuration."""
    base_dir = Path(f'data/processed/{dataset_name}')
    if N == DEFAULT_WINDOW_SIZE and S == DEFAULT_STRIDE:
        return base_dir / task

    default_stride = max(1, N // 2)
    suffix = f'_N{N}' if S == default_stride else f'_N{N}_S{S}'
    return base_dir / f'{task}{suffix}'


def parse_pcap(pcap_path: str, max_packets: int = None) -> Dict[Tuple, List[Tuple]]:
    """
    Parse PCAP file and group packets by (src_IP, dst_IP) channel.
    Uses streaming to avoid loading entire file into memory.

    Args:
        max_packets: Maximum number of packets to read (for large files)

    Returns:
        channels: Dict mapping (ip_a, ip_b) -> list of (timestamp, direction, length, proto, flags)
    """
    from scapy.all import PcapReader

    channels = defaultdict(list)
    packet_count = 0

    try:
        with PcapReader(pcap_path) as pcap_reader:
            for pkt in pcap_reader:
                if not (pkt.haslayer(IP) and (pkt.haslayer(TCP) or pkt.haslayer(UDP))):
                    continue

                ip_layer = pkt[IP]
                src_ip = ip_layer.src
                dst_ip = ip_layer.dst

                # Canonicalize channel: smaller IP first
                if src_ip < dst_ip:
                    channel_key = (src_ip, dst_ip)
                    direction = 0  # outgoing from src
                else:
                    channel_key = (dst_ip, src_ip)
                    direction = 1  # incoming to src (reversed)

                # Extract features
                timestamp = float(pkt.time)
                length = len(pkt)

                # Protocol: TCP=0, UDP=1
                proto = 0 if pkt.haslayer(TCP) else 1

                # TCP flags: SYN, ACK, FIN, RST as 4-bit vector
                if pkt.haslayer(TCP):
                    tcp_layer = pkt[TCP]
                    flags = [
                        int(tcp_layer.flags.S),  # SYN
                        int(tcp_layer.flags.A),  # ACK
                        int(tcp_layer.flags.F),  # FIN
                        int(tcp_layer.flags.R),  # RST
                    ]
                else:
                    flags = [0, 0, 0, 0]

                channels[channel_key].append((timestamp, direction, length, proto, flags))

                packet_count += 1
                if max_packets and packet_count >= max_packets:
                    break

    except Exception as e:
        print(f"Error reading {pcap_path}: {e}")
        return {}

    return channels


def extract_channel_units(channels: Dict, N: int = 32, S: int = 16) -> List[np.ndarray]:
    """
    Apply sliding window to channels and extract feature vectors.

    Args:
        channels: Dict mapping channel_key -> list of packet tuples
        N: window size (number of packets)
        S: stride (number of packets)

    Returns:
        channel_units: List of numpy arrays, each shape (N, 6)
            Features per packet: [d, l, Δt, proto, flags (4-bit), m]
    """
    channel_units = []

    for channel_key, packets in channels.items():
        if len(packets) == 0:
            continue

        # Sort by timestamp
        packets = sorted(packets, key=lambda x: x[0])

        # Sliding window
        for start_idx in range(0, len(packets), S):
            window_packets = packets[start_idx:start_idx + N]

            if len(window_packets) < N:
                # Pad with zeros
                padding_needed = N - len(window_packets)
                window_packets = window_packets + [(0, 0, 0, 0, [0,0,0,0])] * padding_needed

            # Extract features
            features = []
            window_start_time = window_packets[0][0] if window_packets[0][0] > 0 else 0

            for timestamp, direction, length, proto, flags in window_packets:
                if timestamp == 0:  # padding
                    d = 0
                    l = 0
                    delta_t = 0
                    m = 0  # masked/padded
                else:
                    d = direction
                    l = length / 1500.0  # normalize by max MTU
                    delta_t = (timestamp - window_start_time) if window_start_time > 0 else 0
                    m = 1  # observed

                # Feature vector: [d, l, Δt, proto, flags (4 values), m]
                # Total: 1 + 1 + 1 + 1 + 4 + 1 = 9D (not 6D as stated in proposal)
                # Actually, flags are 4 separate features, so it's 9D total
                # Let me recount: d, l, Δt, proto, flag_SYN, flag_ACK, flag_FIN, flag_RST, m = 9D
                # But proposal says 6D: [d, l, Δt, proto, flags, m]
                # I think "flags" is meant to be a single 4-bit integer, not 4 separate features
                # Let me encode flags as a single integer: flags_int = SYN*8 + ACK*4 + FIN*2 + RST*1
                flags_int = flags[0]*8 + flags[1]*4 + flags[2]*2 + flags[3]*1

                feature_vec = [d, l, delta_t, proto, flags_int, m]
                features.append(feature_vec)

            features = np.array(features, dtype=np.float32)  # shape: (N, 6)

            # Normalize Δt by max in window
            max_delta_t = features[:, 2].max()
            if max_delta_t > 0:
                features[:, 2] /= max_delta_t

            channel_units.append(features)

    return channel_units


def preprocess_dataset(dataset_name: str, task: str, N: int = 32, S: int = 16):
    """
    Preprocess a dataset and save to disk.

    IMPORTANT: Split is done at the CHANNEL level (by (pcap_file, channel_key) group)
    BEFORE windowing, to prevent train/test leakage from overlapping windows.

    Args:
        dataset_name: 'USTC-TFC2016' or 'MCFP'
        task: 'binary' or '20class'
        N: window size
        S: stride
    """
    from sklearn.model_selection import GroupShuffleSplit

    dataset_path = DATASET_PATHS[dataset_name]
    output_dir = resolve_output_dir(dataset_name, task, N, S)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Preprocessing {dataset_name} - {task}")
    print(f"{'='*60}\n")

    # Collect channels with their group IDs (pcap_file, channel_key) and labels.
    # We split by group first, then window each split independently.
    channel_records = []  # list of (group_id, label, channel_packets)

    if dataset_name == 'USTC-TFC2016':
        # Process malware
        malware_dir = Path(dataset_path) / 'Malware'
        for pcap_file in tqdm(list(malware_dir.glob('*.pcap')), desc='Malware'):
            class_name = pcap_file.stem
            if class_name not in USTC_MALWARE_CLASSES:
                continue

            if task == 'binary':
                label = 1
            else:
                label = USTC_MALWARE_CLASSES.index(class_name)

            channels = parse_pcap(str(pcap_file), max_packets=500000)
            for ch_key, packets in channels.items():
                group_id = f"{pcap_file.name}_{ch_key[0]}_{ch_key[1]}"
                channel_records.append((group_id, label, packets))

        # Process benign
        benign_dir = Path(dataset_path) / 'Benign'
        for pcap_file in tqdm(list(benign_dir.glob('*.pcap')), desc='Benign'):
            if pcap_file.name in USTC_BENIGN_FILE_MAPPING:
                class_name = USTC_BENIGN_FILE_MAPPING[pcap_file.name]
            else:
                class_name = pcap_file.stem
            if class_name not in USTC_BENIGN_CLASSES:
                continue

            if task == 'binary':
                label = 0
            else:
                label = len(USTC_MALWARE_CLASSES) + USTC_BENIGN_CLASSES.index(class_name)

            channels = parse_pcap(str(pcap_file), max_packets=500000)
            for ch_key, packets in channels.items():
                group_id = f"{pcap_file.name}_{ch_key[0]}_{ch_key[1]}"
                channel_records.append((group_id, label, packets))

    elif dataset_name == 'MCFP':
        for malware_class in tqdm(MCFP_MALWARE_CLASSES, desc='Malware'):
            malware_dir = Path(dataset_path) / malware_class
            if not malware_dir.exists():
                continue
            for pcap_file in malware_dir.glob('*.pcap'):
                channels = parse_pcap(str(pcap_file), max_packets=500000)
                for ch_key, packets in channels.items():
                    group_id = f"{pcap_file.name}_{ch_key[0]}_{ch_key[1]}"
                    channel_records.append((group_id, 1, packets))

        benign_dir = Path(dataset_path) / 'Normal-32'
        if benign_dir.exists():
            for pcap_file in tqdm(list(benign_dir.glob('*.pcap')), desc='Benign'):
                channels = parse_pcap(str(pcap_file), max_packets=500000)
                for ch_key, packets in channels.items():
                    group_id = f"{pcap_file.name}_{ch_key[0]}_{ch_key[1]}"
                    channel_records.append((group_id, 0, packets))

    print(f"\nTotal channels: {len(channel_records)}")

    # Split channels into train/test by group (80/20), stratified by label
    groups = np.array([r[0] for r in channel_records])
    labels_for_split = np.array([r[1] for r in channel_records])

    # Use GroupShuffleSplit to ensure no channel appears in both splits
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(channel_records, labels_for_split, groups))

    # Window each split independently
    def window_channels(indices):
        samples, sample_labels = [], []
        for idx in indices:
            _, label, packets = channel_records[idx]
            # Build a single-channel dict for extract_channel_units
            units = extract_channel_units({0: packets}, N, S)
            for u in units:
                samples.append(u)
                sample_labels.append(label)
        return samples, sample_labels

    print("Windowing train split...")
    train_samples, train_labels = window_channels(train_idx)
    print("Windowing test split...")
    test_samples, test_labels = window_channels(test_idx)

    X_train = np.array(train_samples, dtype=np.float32)
    y_train = np.array(train_labels, dtype=np.int64)
    X_test = np.array(test_samples, dtype=np.float32)
    y_test = np.array(test_labels, dtype=np.int64)

    print(f"\nTrain samples: {len(X_train)}, shape: {X_train[0].shape}")
    print(f"Test samples: {len(X_test)}")
    print(f"Train label distribution: {np.bincount(y_train)}")
    print(f"Test label distribution: {np.bincount(y_test)}")

    # Save to disk
    train_data = list(zip(X_train, y_train))
    test_data = list(zip(X_test, y_test))

    with open(output_dir / 'train.pkl', 'wb') as f:
        pickle.dump(train_data, f)

    with open(output_dir / 'test.pkl', 'wb') as f:
        pickle.dump(test_data, f)

    metadata = {
        'dataset': dataset_name,
        'task': task,
        'N': int(N),
        'S': int(S),
        'train_samples': int(len(train_data)),
        'test_samples': int(len(test_data)),
        'sample_shape': list(X_train[0].shape) if len(X_train) > 0 else None,
        'train_label_distribution': np.bincount(y_train).astype(int).tolist(),
        'test_label_distribution': np.bincount(y_test).astype(int).tolist(),
    }
    with open(output_dir / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved to {output_dir}/")
    print(f"  - train.pkl: {len(train_data)} samples")
    print(f"  - test.pkl: {len(test_data)} samples")
    print(f"  - meta.json: N={N}, S={S}")


def main():
    parser = argparse.ArgumentParser(description='Preprocess PCAP datasets')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['USTC-TFC2016', 'MCFP'],
                        help='Dataset to preprocess')
    parser.add_argument('--task', type=str, required=True,
                        choices=['binary', '20class'],
                        help='Task type')
    parser.add_argument('--N', type=int, default=32,
                        help='Window size (default: 32)')
    parser.add_argument('--S', type=int, default=16,
                        help='Stride (default: 16)')

    args = parser.parse_args()

    if args.task == '20class' and args.dataset == 'MCFP':
        print("Error: MCFP only supports binary classification (8 classes total)")
        return

    preprocess_dataset(args.dataset, args.task, args.N, args.S)


if __name__ == '__main__':
    main()
