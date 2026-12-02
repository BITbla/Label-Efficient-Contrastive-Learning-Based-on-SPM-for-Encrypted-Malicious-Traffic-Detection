"""
SPM (Stochastic Packet Masking) augmentation module.

Loss-regime-calibrated burst masking for contrastive learning.
"""

import torch
import numpy as np
from typing import Tuple


class SPM:
    """Stochastic Packet Masking augmentation."""

    def __init__(self, regime: str = 'all'):
        """
        Args:
            regime: 'normal', 'congested', 'adversarial', or 'all' (uniform sampling)
        """
        self.regime = regime

        # Loss regime parameters (from FINAL_PROPOSAL)
        self.regime_params = {
            'normal': {
                'p_mask_range': (0.02, 0.10),
                'burst_len_choices': [1, 2]
            },
            'congested': {
                'p_mask_range': (0.10, 0.20),
                'burst_len_choices': [2, 3]
            },
            'adversarial': {
                'p_mask_range': (0.20, 0.30),
                'burst_len_choices': [3, 5]
            }
        }

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply SPM to a batch of channel units.

        Masks only currently-observed packets (m=1), generates non-overlapping
        bursts, and guarantees at least 1 observed packet remains.

        Args:
            x: Tensor of shape (batch, N, 6) where last dim is [d, l, Δt, proto, flags, m]

        Returns:
            x_masked: Tensor of same shape with m set to 0 for masked packets
        """
        batch_size, N, feat_dim = x.shape
        assert feat_dim == 6, f"Expected 6 features, got {feat_dim}"

        x_masked = x.clone()

        for i in range(batch_size):
            # Find currently observed positions
            observed = (x[i, :, 5] == 1.0).numpy() if not x.is_cuda else (x[i, :, 5] == 1.0).cpu().numpy()
            obs_idx = np.where(observed)[0]
            n_obs = len(obs_idx)
            if n_obs < 2:
                continue  # nothing to mask

            # Sample regime
            if self.regime == 'all':
                regime = np.random.choice(['normal', 'congested', 'adversarial'])
            else:
                regime = self.regime

            params = self.regime_params[regime]

            # Sample p_mask and burst_len
            p_mask = np.random.uniform(*params['p_mask_range'])
            burst_len = np.random.choice(params['burst_len_choices'])

            # Compute target number of packets to mask (based on observed count)
            n_target = max(1, round(n_obs * p_mask))
            # Guarantee at least 1 observed packet remains
            n_target = min(n_target, n_obs - 1)

            # Generate non-overlapping bursts over observed positions
            available = set(obs_idx.tolist())
            n_masked = 0

            while n_masked < n_target and available:
                # Pick a random observed position as burst start
                start_pos = np.random.choice(sorted(available))
                # Extend burst over consecutive positions that are available
                burst_positions = []
                pos = start_pos
                for _ in range(burst_len):
                    if pos < N and pos in available:
                        burst_positions.append(pos)
                        pos += 1
                    else:
                        break

                # Don't mask if it would leave 0 observed packets
                if n_masked + len(burst_positions) >= n_obs:
                    break

                for p in burst_positions:
                    x_masked[i, p, 5] = 0.0
                    available.discard(p)
                    n_masked += 1

                if n_masked >= n_target:
                    break

        return x_masked

    def apply_pair(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate a positive pair by applying SPM twice independently.

        Args:
            x: Tensor of shape (batch, N, 6)

        Returns:
            (x_prime, x_double): Two independently masked versions
        """
        x_prime = self(x)
        x_double = self(x)
        return x_prime, x_double


def test_spm():
    """Test SPM augmentation."""
    # Create dummy channel unit: (batch=2, N=32, feat=6)
    x = torch.randn(2, 32, 6)
    x[:, :, 5] = 1.0  # all packets initially observed (m=1)

    spm = SPM(regime='all')

    # Test single application
    x_masked = spm(x)
    print(f"Original: {(x[:, :, 5] == 1.0).sum().item()} / {x.numel() // 6} packets observed")
    print(f"Masked: {(x_masked[:, :, 5] == 1.0).sum().item()} / {x_masked.numel() // 6} packets observed")
    print(f"Masking rate: {1 - (x_masked[:, :, 5] == 1.0).sum().item() / (x.numel() // 6):.2%}")

    # Test positive pair generation
    x_prime, x_double = spm.apply_pair(x)
    print(f"\nPositive pair:")
    print(f"  x_prime: {(x_prime[:, :, 5] == 1.0).sum().item()} / {x_prime.numel() // 6} observed")
    print(f"  x_double: {(x_double[:, :, 5] == 1.0).sum().item()} / {x_double.numel() // 6} observed")

    # Check that masks are different
    same_mask = (x_prime[:, :, 5] == x_double[:, :, 5]).all(dim=1).sum().item()
    print(f"  Identical masks: {same_mask} / {x.shape[0]} (should be 0)")

    # Test regime-specific
    for regime in ['normal', 'congested', 'adversarial']:
        spm_regime = SPM(regime=regime)
        x_masked = spm_regime(x)
        mask_rate = 1 - (x_masked[:, :, 5] == 1.0).sum().item() / (x.numel() // 6)
        print(f"\n{regime}: masking rate = {mask_rate:.2%}")


if __name__ == '__main__':
    test_spm()
