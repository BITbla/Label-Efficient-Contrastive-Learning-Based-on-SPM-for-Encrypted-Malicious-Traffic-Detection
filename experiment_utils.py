from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


def load_pickle_data(data_path: str | Path):
    with open(data_path, 'rb') as f:
        return pickle.load(f)


def save_pickle_data(data_path: str | Path, data) -> None:
    path = Path(data_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(data, f)


def infer_num_classes_from_data(data) -> int:
    labels = sorted({int(sample[1]) for sample in data})
    return len(labels)


def infer_num_classes_from_pickle(data_path: str | Path) -> int:
    return infer_num_classes_from_data(load_pickle_data(data_path))


def apply_feature_variant_array(x: np.ndarray, variant: str) -> np.ndarray:
    y = np.array(x, copy=True)
    if variant == 'full_6d':
        return y
    if variant == 'signal_3d':
        y[:, 3] = 0.0
        y[:, 4] = 0.0
        return y
    if variant == 'no_timing':
        y[:, 2] = 0.0
        return y
    raise ValueError(f'Unknown feature variant: {variant}')


def materialize_feature_variant(src_path: str | Path, dst_path: str | Path, variant: str) -> Path:
    dst = Path(dst_path)
    if dst.exists():
        return dst

    data = load_pickle_data(src_path)
    transformed = [(apply_feature_variant_array(x, variant), y) for x, y in data]
    save_pickle_data(dst, transformed)
    return dst


def corrupt_masked_sequence(x: np.ndarray, loss_rate: float, rng: np.random.RandomState) -> np.ndarray:
    y = np.array(x, copy=True)
    if loss_rate <= 0:
        return y

    observed = np.where(y[:, 5] > 0.5)[0]
    if len(observed) <= 1:
        return y

    n_drop = min(int(round(len(observed) * loss_rate)), len(observed) - 1)
    if n_drop <= 0:
        return y

    drop_idx = np.sort(rng.choice(observed, size=n_drop, replace=False))
    y[drop_idx, :5] = 0.0
    y[drop_idx, 5] = 0.0
    return y


def corrupt_dense_sequence(x: np.ndarray, loss_rate: float, rng: np.random.RandomState) -> np.ndarray:
    y = np.array(x, copy=True)
    if loss_rate <= 0:
        return y

    observed = np.where(np.abs(y).sum(axis=1) > 0)[0]
    if len(observed) <= 1:
        return y

    n_drop = min(int(round(len(observed) * loss_rate)), len(observed) - 1)
    if n_drop <= 0:
        return y

    keep_mask = np.ones(len(observed), dtype=bool)
    keep_mask[rng.choice(len(observed), size=n_drop, replace=False)] = False
    kept_rows = observed[keep_mask]

    out = np.zeros_like(y)
    out[:len(kept_rows)] = y[kept_rows]

    time_col = 2 if out.shape[1] >= 3 else 1
    if out.shape[1] > time_col:
        max_val = float(out[:, time_col].max())
        if max_val > 0:
            out[:, time_col] /= max_val
    return out


def corrupt_external_text(text: str, loss_rate: float, rng: np.random.RandomState, fmt: str, block_size: int = 6) -> str:
    if loss_rate <= 0 or not text.strip():
        return text

    if fmt == "etbert":
        tokens = text.split()
        blocks = [tokens[i:i + block_size] for i in range(0, len(tokens), block_size)]
        render = lambda seq: " ".join(token for block in seq for token in block)
    elif fmt == "trafficformer":
        blocks = [part.strip().split() for part in text.split("[SEP]") if part.strip()]
        render = lambda seq: " ".join(f"[SEP] {' '.join(block)}" for block in seq)
    else:
        raise ValueError(f"Unknown external text format: {fmt}")

    observed = [idx for idx, block in enumerate(blocks) if any(token != "00" for token in block)]
    if len(observed) <= 1:
        return text

    n_drop = min(int(round(len(observed) * loss_rate)), len(observed) - 1)
    if n_drop <= 0:
        return text

    drop_idx = set(rng.choice(observed, size=n_drop, replace=False).tolist())
    corrupted = []
    for idx, block in enumerate(blocks):
        if idx in drop_idx:
            corrupted.append(["00"] * len(block))
        else:
            corrupted.append(list(block))
    return render(corrupted)
