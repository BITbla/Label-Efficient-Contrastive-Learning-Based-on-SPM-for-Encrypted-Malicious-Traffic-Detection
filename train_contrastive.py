"""
Training script for contrastive pre-training with SPM.

Block 1: Sanity check - verify model can overfit 100 samples.
"""

import os
import pickle
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model import ContrastiveModel, info_nce_loss
from spm import SPM


class ChannelUnitDataset(Dataset):
    """Dataset for channel units."""

    def __init__(self, data_path: str):
        """
        Args:
            data_path: Path to .pkl file containing list of (channel_unit, label) tuples
        """
        with open(data_path, 'rb') as f:
            self.data = pickle.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        channel_unit, label = self.data[idx]
        return torch.from_numpy(channel_unit).float(), torch.tensor(label, dtype=torch.long)


def train_contrastive(
    model: nn.Module,
    dataloader: DataLoader,
    spm: SPM,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    temperature: float = 0.07
):
    """Train one epoch of contrastive learning."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_x, _ in tqdm(dataloader, desc='Training'):
        batch_x = batch_x.to(device)

        # Apply SPM to generate positive pair
        x_i, x_j = spm.apply_pair(batch_x)

        # Forward pass
        z_i = model(x_i)
        z_j = model(x_j)

        # Compute InfoNCE loss
        loss = info_nce_loss(z_i, z_j, temperature=temperature)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def evaluate_contrastive(
    model: nn.Module,
    dataloader: DataLoader,
    spm: SPM,
    device: torch.device,
    temperature: float = 0.07
):
    """Evaluate contrastive loss on validation set."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch_x, _ in dataloader:
            batch_x = batch_x.to(device)

            # Apply SPM
            x_i, x_j = spm.apply_pair(batch_x)

            # Forward pass
            z_i = model(x_i)
            z_j = model(x_j)

            # Compute loss
            loss = info_nce_loss(z_i, z_j, temperature=temperature)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def main():
    parser = argparse.ArgumentParser(description='Contrastive pre-training with SPM')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to preprocessed data (train.pkl)')
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                        help='Output directory for checkpoints')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--temperature', type=float, default=0.07,
                        help='Temperature for InfoNCE loss')
    parser.add_argument('--regime', type=str, default='all',
                        choices=['normal', 'congested', 'adversarial', 'all'],
                        help='SPM loss regime')
    parser.add_argument('--d_model', type=int, default=128,
                        help='Model dimension')
    parser.add_argument('--nhead', type=int, default=4,
                        help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=4,
                        help='Number of Transformer layers')
    parser.add_argument('--proj_dim', type=int, default=64,
                        help='Projection dimension')
    parser.add_argument('--sanity_check', action='store_true',
                        help='Run sanity check (overfit 100 samples)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load data
    print(f'Loading data from {args.data_path}...')
    dataset = ChannelUnitDataset(args.data_path)
    print(f'Dataset size: {len(dataset)}')

    # Sanity check: use only 100 samples
    if args.sanity_check:
        print('Sanity check mode: using only 100 samples')
        indices = np.random.choice(len(dataset), size=100, replace=False)
        dataset.data = [dataset.data[i] for i in indices]
        args.epochs = 100  # More epochs for sanity check

    # DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Windows compatibility
        pin_memory=True if device.type == 'cuda' else False
    )

    # Model
    print('Creating model...')
    model = ContrastiveModel(
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        proj_dim=args.proj_dim
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total_params:,}')

    # SPM augmentation
    spm = SPM(regime=args.regime)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Training loop
    print(f'\nTraining for {args.epochs} epochs...')
    best_loss = float('inf')
    history = []

    for epoch in range(args.epochs):
        train_loss = train_contrastive(
            model, dataloader, spm, optimizer, device, args.temperature
        )

        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss
        })

        print(f'Epoch {epoch+1}/{args.epochs} - Loss: {train_loss:.4f}')

        # Save checkpoint
        if train_loss < best_loss:
            best_loss = train_loss
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_path = output_dir / 'best_model.pt'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': train_loss,
                'args': vars(args)
            }, checkpoint_path)

    # Save training history
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history_path = output_dir / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    print(f'\nTraining complete!')
    print(f'Best loss: {best_loss:.4f}')
    print(f'Checkpoint saved to {output_dir / "best_model.pt"}')
    print(f'History saved to {history_path}')

    # Sanity check: verify model can achieve near-zero loss
    if args.sanity_check:
        if best_loss < 0.1:
            print('\n✓ Sanity check PASSED: Model can overfit small dataset (loss < 0.1)')
        else:
            print(f'\n✗ Sanity check FAILED: Loss {best_loss:.4f} is too high (expected < 0.1)')


if __name__ == '__main__':
    main()
