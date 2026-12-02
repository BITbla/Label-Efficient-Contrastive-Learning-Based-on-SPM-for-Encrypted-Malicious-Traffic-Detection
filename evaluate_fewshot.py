"""
Few-shot evaluation via linear probing on frozen encoder embeddings.

Shared by all experiment blocks: extracts embeddings, samples K_c per class,
trains a linear classifier, and reports accuracy + macro-F1.
"""

import pickle
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from collections import defaultdict
from tqdm import tqdm

from model import ChannelUnitEncoder, ContrastiveModel


class EmbeddingDataset(Dataset):
    """Dataset of (embedding, label) pairs."""

    def __init__(self, embeddings: np.ndarray, labels: np.ndarray):
        self.embeddings = torch.from_numpy(embeddings).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]


def extract_embeddings(encoder, data_path: str, device: torch.device, batch_size: int = 512):
    """Extract embeddings from frozen encoder for all samples in data_path."""
    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    samples = np.array([x[0] for x in data], dtype=np.float32)
    labels = np.array([x[1] for x in data], dtype=np.int64)

    encoder.eval()
    all_embs = []

    with torch.no_grad():
        for i in tqdm(range(0, len(samples), batch_size), desc=f'Embedding {Path(data_path).name}', leave=False):
            batch = torch.from_numpy(samples[i:i+batch_size]).float().to(device)
            emb = encoder(batch)  # (batch, d_model)
            all_embs.append(emb.cpu().numpy())

    embeddings = np.concatenate(all_embs, axis=0)
    return embeddings, labels


def load_labels(data_path: str) -> np.ndarray:
    """Load only labels from a pickle dataset."""
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    return np.array([x[1] for x in data], dtype=np.int64)


def extract_embeddings_subset(
    encoder,
    data_path: str,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
):
    """Extract embeddings only for a subset of samples from the dataset."""
    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    idx = np.asarray(indices, dtype=np.int64)
    samples = np.array([data[i][0] for i in idx], dtype=np.float32)
    labels = np.array([data[i][1] for i in idx], dtype=np.int64)

    encoder.eval()
    all_embs = []
    with torch.no_grad():
        for start in tqdm(range(0, len(samples), batch_size), desc=f'Support {Path(data_path).name}', leave=False):
            batch = torch.from_numpy(samples[start:start + batch_size]).float().to(device)
            emb = encoder(batch)
            all_embs.append(emb.cpu().numpy())

    embeddings = np.concatenate(all_embs, axis=0)
    return embeddings, labels


def extract_embeddings_cached(
    encoder,
    data_path: str,
    device: torch.device,
    cache_path: str | Path | None = None,
    batch_size: int = 512,
):
    """Extract embeddings and optionally cache them to disk for reuse."""
    if cache_path is not None:
        cache_file = Path(cache_path)
        if cache_file.exists():
            cached = np.load(cache_file, allow_pickle=False)
            return cached['embeddings'], cached['labels']

    embeddings, labels = extract_embeddings(encoder, data_path, device, batch_size=batch_size)

    if cache_path is not None:
        cache_file = Path(cache_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, embeddings=embeddings, labels=labels)
    return embeddings, labels


def load_encoder_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 4,
    proj_dim: int = 64,
):
    """Load contrastive encoder weights from an existing checkpoint."""
    model = ContrastiveModel(
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        proj_dim=proj_dim,
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    return model.encoder, ckpt


def sample_few_shot(labels: np.ndarray, k_c: int, seed: int):
    """Sample K_c examples per class, return indices."""
    rng = np.random.RandomState(seed)
    classes = np.unique(labels)
    indices = []
    for c in classes:
        class_idx = np.where(labels == c)[0]
        if len(class_idx) < k_c:
            chosen = class_idx  # use all if fewer than k_c
        else:
            chosen = rng.choice(class_idx, size=k_c, replace=False)
        indices.extend(chosen.tolist())
    return np.array(indices)


def train_linear_probe(
    train_embs: np.ndarray, train_labels: np.ndarray,
    test_embs: np.ndarray, test_labels: np.ndarray,
    num_classes: int, d_model: int,
    device: torch.device,
    epochs: int = 50, lr: float = 1e-3, patience: int = 10
):
    """Train linear classifier on embeddings, return test metrics."""
    classifier = nn.Linear(d_model, num_classes).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    train_x = torch.from_numpy(train_embs).float().to(device)
    train_y = torch.from_numpy(train_labels).long().to(device)
    test_x = torch.from_numpy(test_embs).float().to(device)

    best_loss = float('inf')
    wait = 0

    for epoch in range(epochs):
        classifier.train()
        logits = classifier(train_x)
        loss = criterion(logits, train_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.clone() for k, v in classifier.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Evaluate with best weights
    classifier.load_state_dict(best_state)
    classifier.eval()
    with torch.no_grad():
        preds = classifier(test_x).argmax(dim=1).cpu().numpy()

    acc = accuracy_score(test_labels, preds)
    f1_macro = f1_score(test_labels, preds, average='macro', zero_division=0)
    f1_per_class = f1_score(test_labels, preds, average=None,
                            labels=np.arange(num_classes), zero_division=0).tolist()

    return {'accuracy': acc, 'f1_macro': f1_macro, 'f1_per_class': f1_per_class}


def run_fewshot_eval(
    checkpoint_path: str,
    train_data_path: str,
    test_data_path: str,
    k_c: int,
    num_classes: int,
    seeds: list,
    device: torch.device,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 4,
    proj_dim: int = 64,
    probe_epochs: int = 50,
    probe_lr: float = 1e-3,
    probe_patience: int = 10,
    train_embedding_strategy: str = 'full',
    test_embedding_cache_path: str | Path | None = None,
    batch_size: int = 512,
):
    """
    Full few-shot evaluation pipeline:
    1. Load encoder from checkpoint
    2. Extract embeddings for train and test
    3. For each seed: sample K_c per class, train linear probe, evaluate
    4. Return aggregated results
    """
    # Load encoder
    encoder, _ = load_encoder_from_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        proj_dim=proj_dim,
    )

    print(
        f'[fewshot] checkpoint={checkpoint_path} num_classes={num_classes} '
        f'k_c={k_c} seeds={seeds} train_embedding_strategy={train_embedding_strategy}'
    )
    test_embs, test_labels = extract_embeddings_cached(
        encoder,
        test_data_path,
        device,
        cache_path=test_embedding_cache_path,
        batch_size=batch_size,
    )

    if train_embedding_strategy == 'full':
        train_embs, train_labels = extract_embeddings(
            encoder,
            train_data_path,
            device,
            batch_size=batch_size,
        )
    elif train_embedding_strategy == 'support_only':
        train_labels = load_labels(train_data_path)
        train_embs = None
    else:
        raise ValueError(f'Unknown train_embedding_strategy: {train_embedding_strategy}')

    results = []
    for seed in seeds:
        fs_idx = sample_few_shot(train_labels, k_c, seed)
        if train_embedding_strategy == 'support_only':
            fs_embs, fs_labels = extract_embeddings_subset(
                encoder,
                train_data_path,
                fs_idx,
                device,
                batch_size=batch_size,
            )
        else:
            fs_embs = train_embs[fs_idx]
            fs_labels = train_labels[fs_idx]

        metrics = train_linear_probe(
            fs_embs, fs_labels, test_embs, test_labels,
            num_classes=num_classes,
            d_model=d_model,
            device=device,
            epochs=probe_epochs,
            lr=probe_lr,
            patience=probe_patience,
        )
        metrics['seed'] = seed
        metrics['k_c'] = k_c
        results.append(metrics)

    return results


def aggregate_results(results: list):
    """Compute mean +/- std over seeds."""
    accs = [r['accuracy'] for r in results]
    f1s = [r['f1_macro'] for r in results]
    return {
        'accuracy_mean': float(np.mean(accs)),
        'accuracy_std': float(np.std(accs)),
        'f1_macro_mean': float(np.mean(f1s)),
        'f1_macro_std': float(np.std(f1s)),
        'n_seeds': len(results),
        'per_seed': results
    }
