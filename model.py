"""
Transformer encoder with attention masking for channel units.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelUnitEncoder(nn.Module):
    """Transformer encoder for channel units with attention masking."""

    def __init__(
        self,
        input_dim: int = 5,  # [d, l, Δt, proto, flags] (m is used for masking, not input)
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_dim = input_dim
        self.d_model = d_model

        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)

        # Learnable positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, 128, d_model))  # max seq len = 128

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with attention masking.

        Args:
            x: Tensor of shape (batch, N, 6) where last dim is [d, l, Δt, proto, flags, m]

        Returns:
            h: Pooled embedding of shape (batch, d_model)
        """
        batch_size, N, feat_dim = x.shape
        assert feat_dim == 6, f"Expected 6 features, got {feat_dim}"

        # Extract mask indicator (last feature)
        mask = x[:, :, -1]  # (batch, N), 1=observed, 0=masked

        # Extract features (first 5 dims)
        features = x[:, :, :-1]  # (batch, N, 5)

        # Project to d_model
        h = self.input_proj(features)  # (batch, N, d_model)

        # Add positional encoding
        h = h + self.pos_encoding[:, :N, :]

        # Create attention mask for Transformer
        # True = masked position (should be ignored)
        # False = valid position (should be attended to)
        attn_mask = (mask == 0)  # (batch, N), True where m=0

        # Transformer expects (batch, N) mask
        h = self.transformer(h, src_key_padding_mask=attn_mask)  # (batch, N, d_model)

        # Pool over observed positions only
        mask_expanded = mask.unsqueeze(-1)  # (batch, N, 1)
        h_pooled = (h * mask_expanded).sum(dim=1) / (mask_expanded.sum(dim=1) + 1e-8)  # (batch, d_model)

        return h_pooled


class ProjectionHead(nn.Module):
    """MLP projection head for contrastive learning."""

    def __init__(self, input_dim: int = 128, hidden_dim: int = 128, output_dim: int = 64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ContrastiveModel(nn.Module):
    """Full contrastive learning model: encoder + projection head."""

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        proj_dim: int = 64
    ):
        super().__init__()

        self.encoder = ChannelUnitEncoder(
            input_dim=5,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers
        )

        self.projection = ProjectionHead(
            input_dim=d_model,
            hidden_dim=d_model,
            output_dim=proj_dim
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Tensor of shape (batch, N, 6)

        Returns:
            z: Projection of shape (batch, proj_dim)
        """
        h = self.encoder(x)  # (batch, d_model)
        z = self.projection(h)  # (batch, proj_dim)
        return z


def info_nce_loss(z_i: torch.Tensor, z_j: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """
    InfoNCE loss for contrastive learning.

    Args:
        z_i: Projections of first augmentation, shape (batch, proj_dim)
        z_j: Projections of second augmentation, shape (batch, proj_dim)
        temperature: Temperature parameter

    Returns:
        loss: Scalar loss
    """
    batch_size = z_i.shape[0]

    # Normalize
    z_i = F.normalize(z_i, dim=1)
    z_j = F.normalize(z_j, dim=1)

    # Compute similarity matrix
    # Positive pairs: (z_i[k], z_j[k])
    # Negative pairs: (z_i[k], z_j[l]) for l != k

    # Concatenate z_i and z_j
    z = torch.cat([z_i, z_j], dim=0)  # (2*batch, proj_dim)

    # Compute similarity matrix
    sim_matrix = torch.mm(z, z.t()) / temperature  # (2*batch, 2*batch)

    # Mask out self-similarity
    mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    sim_matrix = sim_matrix.masked_fill(mask, -1e9)

    # Positive pairs: (i, i+batch) and (i+batch, i)
    pos_sim = torch.cat([
        sim_matrix[range(batch_size), range(batch_size, 2*batch_size)],
        sim_matrix[range(batch_size, 2*batch_size), range(batch_size)]
    ])  # (2*batch,)

    # All similarities (for denominator)
    all_sim = torch.cat([
        sim_matrix[:batch_size],
        sim_matrix[batch_size:]
    ], dim=0)  # (2*batch, 2*batch)

    # InfoNCE loss
    loss = -pos_sim + torch.logsumexp(all_sim, dim=1)
    loss = loss.mean()

    return loss


def test_model():
    """Test model forward pass and loss computation."""
    batch_size = 4
    N = 32

    # Create dummy data
    x = torch.randn(batch_size, N, 6)
    x[:, :, 5] = 1.0  # all observed initially

    # Randomly mask some packets
    mask_prob = 0.2
    mask = torch.rand(batch_size, N) > mask_prob
    x[:, :, 5] = mask.float()

    print(f"Input shape: {x.shape}")
    print(f"Observed packets: {(x[:, :, 5] == 1.0).sum().item()} / {batch_size * N}")

    # Create model
    model = ContrastiveModel(d_model=128, nhead=4, num_layers=4, proj_dim=64)

    # Forward pass
    z = model(x)
    print(f"\nOutput shape: {z.shape}")
    print(f"Output norm: {z.norm(dim=1).mean().item():.3f}")

    # Test InfoNCE loss
    x_i = x.clone()
    x_j = x.clone()

    # Apply different masks
    mask_i = torch.rand(batch_size, N) > 0.15
    mask_j = torch.rand(batch_size, N) > 0.15
    x_i[:, :, 5] = mask_i.float()
    x_j[:, :, 5] = mask_j.float()

    z_i = model(x_i)
    z_j = model(x_j)

    loss = info_nce_loss(z_i, z_j, temperature=0.07)
    print(f"\nInfoNCE loss: {loss.item():.4f}")

    # Test with identical inputs (should have low loss)
    z_same = model(x)
    loss_same = info_nce_loss(z_same, z_same, temperature=0.07)
    print(f"InfoNCE loss (same input): {loss_same.item():.4f}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")


if __name__ == '__main__':
    test_model()
