"""
Contrastive pre-training with SPM, then few-shot linear probing evaluation.

This is the shared training+eval pipeline used by ablation and main experiment scripts.
Trains encoder on all unlabeled data, then evaluates with K_c-shot linear probing.
"""

import json
import pickle
import time
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader

from model import ContrastiveModel, info_nce_loss
from spm import SPM
from train_contrastive import ChannelUnitDataset, train_contrastive, evaluate_contrastive
from evaluate_fewshot import (
    extract_embeddings,
    extract_embeddings_cached,
    extract_embeddings_subset,
    load_labels,
    load_encoder_from_checkpoint,
    sample_few_shot,
    train_linear_probe,
    aggregate_results,
)


def subsample_balanced(data_path: str, max_per_class: int, seed: int = 42) -> list:
    """Subsample data to at most max_per_class samples per class (balanced)."""
    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    rng = np.random.RandomState(seed)
    by_class = {}
    for i, (x, y) in enumerate(data):
        by_class.setdefault(int(y), []).append(i)

    selected = []
    for cls in sorted(by_class.keys()):
        indices = by_class[cls]
        if len(indices) > max_per_class:
            indices = rng.choice(indices, size=max_per_class, replace=False).tolist()
        selected.extend(indices)

    rng.shuffle(selected)
    return [data[i] for i in selected]


def pretrain_and_evaluate(
    train_data_path: str,
    test_data_path: str,
    output_dir: str,
    run_name: str,
    num_classes: int = 2,
    k_c_list: list = None,
    seeds: list = None,
    regime: str = 'all',
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 4,
    proj_dim: int = 64,
    batch_size: int = 256,
    epochs: int = 100,
    lr: float = 1e-4,
    temperature: float = 0.07,
    patience: int = 10,
    seed: int = 42,
    max_per_class: int = 0,
    augmenter=None,
    probe_epochs: int = 50,
    probe_lr: float = 1e-3,
    probe_patience: int = 10,
    existing_checkpoint_path: str | None = None,
    train_embedding_strategy: str = 'full',
    test_embedding_cache_path: str | None = None,
    embedding_batch_size: int = 512,
):
    """
    Full pipeline: contrastive pretrain -> few-shot eval at each K_c.

    Returns dict with pretrain metrics and per-K_c eval results.
    """
    if k_c_list is None:
        k_c_list = [32]
    if seeds is None:
        seeds = [0, 1, 2]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    np.random.seed(seed)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pretrain_source = 'newly_pretrained'
    sub_path = None
    history = []
    dataset_size = None
    best_loss = None
    train_start = time.perf_counter()

    if existing_checkpoint_path:
        ckpt_path = Path(existing_checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f'Existing checkpoint not found: {ckpt_path}')
        encoder, ckpt = load_encoder_from_checkpoint(
            checkpoint_path=str(ckpt_path),
            device=device,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            proj_dim=proj_dim,
        )
        pretrain_source = 'reused_existing_checkpoint'
        print(f'[{run_name}] Reusing encoder checkpoint: {ckpt_path}')
    else:
        # --- Pretrain ---
        if max_per_class > 0:
            sub_data = subsample_balanced(train_data_path, max_per_class, seed)
            sub_path = str(Path(output_dir) / f'{run_name}_sub.pkl')
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            with open(sub_path, 'wb') as f:
                pickle.dump(sub_data, f)
            dataset = ChannelUnitDataset(sub_path)
            print(f'[{run_name}] Subsampled to {len(dataset)} samples ({max_per_class}/class)')
        else:
            dataset = ChannelUnitDataset(train_data_path)
        dataset_size = len(dataset)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                num_workers=0, pin_memory=(device.type == 'cuda'))

        model = ContrastiveModel(d_model=d_model, nhead=nhead, num_layers=num_layers,
                                 proj_dim=proj_dim).to(device)
        if augmenter is None:
            augmenter = SPM(regime=regime)
        augmenter_name = getattr(augmenter, 'name', augmenter.__class__.__name__)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

        best_loss = float('inf')
        wait = 0

        print(f'[{run_name}] Pretraining on {len(dataset)} samples, regime={regime}, device={device}')
        for epoch in range(1, epochs + 1):
            loss = train_contrastive(model, dataloader, augmenter, optimizer, device, temperature)
            history.append({'epoch': epoch, 'loss': round(loss, 6)})

            if loss < best_loss:
                best_loss = loss
                torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch, 'loss': loss},
                           out / f'{run_name}_best.pt')
                wait = 0
            else:
                wait += 1

            if epoch % 10 == 0:
                print(f'  epoch {epoch:3d}/{epochs}  loss={loss:.4f}  best={best_loss:.4f}')

            if wait >= patience:
                print(f'  Early stopping at epoch {epoch}')
                break

        # Reload best
        encoder, ckpt = load_encoder_from_checkpoint(
            checkpoint_path=str(out / f'{run_name}_best.pt'),
            device=device,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            proj_dim=proj_dim,
        )

    pretrain_elapsed_seconds = round(time.perf_counter() - train_start, 3)
    augmenter_name = getattr(augmenter, 'name', augmenter.__class__.__name__) if augmenter is not None else None

    # --- Few-shot eval ---
    print(
        f'[{run_name}] Extracting embeddings '
        f'(train_strategy={train_embedding_strategy}, test_cache={test_embedding_cache_path})...'
    )
    test_embs, test_labels = extract_embeddings_cached(
        encoder,
        test_data_path,
        device,
        cache_path=test_embedding_cache_path,
        batch_size=embedding_batch_size,
    )
    if train_embedding_strategy == 'full':
        train_embs, train_labels = extract_embeddings(
            encoder,
            train_data_path,
            device,
            batch_size=embedding_batch_size,
        )
    elif train_embedding_strategy == 'support_only':
        train_labels = load_labels(train_data_path)
        train_embs = None
    else:
        raise ValueError(f'Unknown train_embedding_strategy: {train_embedding_strategy}')

    eval_results = {}
    for k_c in k_c_list:
        seed_results = []
        for s in seeds:
            fs_idx = sample_few_shot(train_labels, k_c, s)
            if train_embedding_strategy == 'support_only':
                fs_embs, fs_labels = extract_embeddings_subset(
                    encoder,
                    train_data_path,
                    fs_idx,
                    device,
                    batch_size=embedding_batch_size,
                )
            else:
                fs_embs = train_embs[fs_idx]
                fs_labels = train_labels[fs_idx]
            metrics = train_linear_probe(
                fs_embs, fs_labels,
                test_embs, test_labels,
                num_classes=num_classes,
                d_model=d_model,
                device=device,
                epochs=probe_epochs,
                lr=probe_lr,
                patience=probe_patience,
            )
            metrics['seed'] = s
            seed_results.append(metrics)

        agg = aggregate_results(seed_results)
        eval_results[f'k_c={k_c}'] = agg
        print(f'  K_c={k_c}: acc={agg["accuracy_mean"]:.4f}±{agg["accuracy_std"]:.4f}  '
              f'F1={agg["f1_macro_mean"]:.4f}±{agg["f1_macro_std"]:.4f}')

    # Save everything
    result = {
        'run_name': run_name,
        'regime': regime,
        'pretrain': {
            'source': pretrain_source,
            'checkpoint_path': existing_checkpoint_path or str(out / f'{run_name}_best.pt'),
            'best_loss': best_loss if best_loss is not None else ckpt.get('loss'),
            'best_epoch': ckpt.get('epoch'),
            'total_epochs': len(history),
            'history': history,
            'dataset_size': dataset_size,
            'subsample_path': sub_path,
            'elapsed_seconds': pretrain_elapsed_seconds,
        },
        'eval': eval_results,
        'config': {
            'd_model': d_model, 'nhead': nhead, 'num_layers': num_layers,
            'proj_dim': proj_dim, 'batch_size': batch_size, 'lr': lr,
            'temperature': temperature, 'regime': regime, 'seed': seed,
            'augmenter': augmenter_name,
            'probe_epochs': probe_epochs,
            'probe_lr': probe_lr,
            'probe_patience': probe_patience,
            'train_embedding_strategy': train_embedding_strategy,
            'test_embedding_cache_path': test_embedding_cache_path,
            'embedding_batch_size': embedding_batch_size,
            'device': str(device),
            'max_per_class': max_per_class,
        },
        'timestamp': datetime.now().isoformat(),
    }

    with open(out / f'{run_name}_results.json', 'w') as f:
        json.dump(result, f, indent=2)

    return result
