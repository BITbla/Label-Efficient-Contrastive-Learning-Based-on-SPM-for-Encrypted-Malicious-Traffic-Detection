"""
Block 0: Sanity Check — verify model can overfit 100 samples.

Usage:
    python run_sanity.py
"""

import os
import json
import pickle
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

from model import ContrastiveModel, info_nce_loss
from spm import SPM
from train_contrastive import ChannelUnitDataset, train_contrastive
from torch.utils.data import DataLoader


def run_sanity():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    data_path = 'data/processed/USTC-TFC2016/binary/train.pkl'
    output_dir = Path('logs/sanity_check')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and subsample 100 samples (50 per class)
    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    rng = np.random.RandomState(42)
    labels = np.array([x[1] for x in data])
    idx_0 = rng.choice(np.where(labels == 0)[0], size=50, replace=False)
    idx_1 = rng.choice(np.where(labels == 1)[0], size=50, replace=False)
    subset = [data[i] for i in np.concatenate([idx_0, idx_1])]

    # Save toy split
    toy_path = Path('data/processed/USTC-TFC2016/binary/toy_split_100.pkl')
    with open(toy_path, 'wb') as f:
        pickle.dump(subset, f)
    print(f'Saved toy split: {len(subset)} samples -> {toy_path}')

    # Create dataset and loader
    dataset = ChannelUnitDataset(str(toy_path))
    dataloader = DataLoader(dataset, batch_size=100, shuffle=True, num_workers=0,
                            pin_memory=(device.type == 'cuda'))

    # Model
    model = ContrastiveModel(d_model=128, nhead=4, num_layers=4, proj_dim=64).to(device)
    spm = SPM(regime='all')
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

    # Train 300 epochs (small dataset needs more iterations to converge)
    max_epochs = 300
    history = []
    for epoch in range(1, max_epochs + 1):
        loss = train_contrastive(model, dataloader, spm, optimizer, device, temperature=0.07)
        history.append({'epoch': epoch, 'train_loss': round(loss, 6)})
        if epoch % 20 == 0 or epoch == 1:
            print(f'Epoch {epoch:3d}/{max_epochs}  loss={loss:.6f}')

    final_loss = history[-1]['train_loss']
    min_loss = min(h['train_loss'] for h in history)

    # Save results
    # For contrastive learning sanity check: loss should decrease significantly
    # from initial (~4.6 = log(100)) and reach below 1.0
    results = {
        'block': 'B0',
        'status': 'PASSED' if min_loss < 1.0 else 'FAILED',
        'final_loss': final_loss,
        'min_loss': min_loss,
        'epochs': max_epochs,
        'num_samples': 100,
        'device': str(device),
        'timestamp': datetime.now().isoformat(),
        'history': history
    }

    with open(output_dir / 'final_metrics.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Save checkpoint
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': final_loss,
    }, output_dir / 'sanity_model.pt')

    print(f'\nSanity check: {"PASSED" if min_loss < 1.0 else "FAILED"} (min_loss={min_loss:.6f}, final_loss={final_loss:.6f})')
    return results


if __name__ == '__main__':
    run_sanity()
