"""Transformer decoder with multi-scale skip connections."""

from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F


class SpatialTransformerBlock(nn.Module):
    """A ViT block applied to a spatial feature map."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.position = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, feature_map: Tensor) -> Tensor:
        feature_map = feature_map + self.position(feature_map)
        tokens = feature_map.flatten(2).transpose(1, 2)
        normalized = self.norm1(tokens)
        attention, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + attention
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape_as(feature_map)


class VLMHysterDecoder(nn.Module):
    """Three-stage ViT decoder described in Section 3.1.2 of the manuscript."""

    def __init__(
        self,
        feature_dims: tuple[int, int, int],
        num_classes: int,
        decoder_dim: int = 256,
        heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if decoder_dim % heads != 0:
            raise ValueError("decoder_dim must be divisible by heads")
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(dim, decoder_dim, kernel_size=1),
                    nn.BatchNorm2d(decoder_dim),
                )
                for dim in feature_dims
            ]
        )
        self.blocks = nn.ModuleList(
            [SpatialTransformerBlock(decoder_dim, heads, dropout) for _ in range(3)]
        )
        self.head = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(decoder_dim // 2, num_classes, kernel_size=1),
        )

    @staticmethod
    def _resize(feature_map: Tensor, size: tuple[int, int]) -> Tensor:
        return F.interpolate(feature_map, size=size, mode="bilinear", align_corners=False)

    def forward(
        self,
        features: tuple[Tensor, Tensor, Tensor],
        output_size: tuple[int, int],
        use_skips: bool = True,
    ) -> Tensor:
        feature_4, feature_8, feature_12 = features
        projected_12 = self.projections[2](feature_12)
        projected_4 = self.projections[0](feature_4) if use_skips else None
        projected_8 = self.projections[1](feature_8) if use_skips else None

        x = self.blocks[2](projected_12)
        x = self._resize(x, feature_8.shape[-2:])
        if projected_8 is not None:
            x = x + projected_8
        x = self.blocks[1](x)
        x = self._resize(x, feature_4.shape[-2:])
        if projected_4 is not None:
            x = x + projected_4
        x = self.blocks[0](x)
        return self._resize(self.head(x), output_size)
