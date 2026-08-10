"""MedCLIP feature extraction used by VLM-hyster.

The upstream MedCLIP ViT implementation uses a Swin-Tiny image encoder with
12 transformer blocks. We capture the outputs after blocks 4, 8 and 12, as
specified in the manuscript, rather than using only the pooled embedding.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor, nn


class MedCLIPEncoder(nn.Module):
    """Expose multi-scale image tokens and raw CLS text features from MedCLIP."""

    layer_ids = (4, 8, 12)

    def __init__(
        self,
        medclip_model: Optional[nn.Module] = None,
        checkpoint_dir: Optional[str] = None,
        pretrained: bool = True,
        local_files_only: bool = False,
        freeze: bool = False,
    ) -> None:
        super().__init__()
        if medclip_model is None:
            try:
                from medclip import MedCLIPModel, MedCLIPVisionModelViT
            except ImportError as exc:
                raise ImportError(
                    "MedCLIP is required for the paper model. Install the pinned "
                    "dependency from requirements.txt, or pass a custom encoder."
                ) from exc

            # MedCLIP's public loader does not expose local_files_only. The argument
            # is retained for callers using an already cached HuggingFace model.
            del local_files_only
            medclip_model = MedCLIPModel(vision_cls=MedCLIPVisionModelViT)
            if pretrained:
                medclip_model.from_pretrained(input_dir=checkpoint_dir)

        if not hasattr(medclip_model, "vision_model") or not hasattr(medclip_model, "text_model"):
            raise TypeError("medclip_model must expose vision_model and text_model")
        if not hasattr(medclip_model.vision_model, "model"):
            raise TypeError("VLM-hyster expects MedCLIPVisionModelViT.model")

        self.image_model = medclip_model.vision_model.model
        self.text_model = medclip_model.text_model.model
        self.tokenizer = getattr(medclip_model.text_model, "tokenizer", None)
        if self.tokenizer is None:
            raise TypeError("MedCLIP text model does not expose its tokenizer")

        self.feature_dims = self._get_feature_dims()
        if freeze:
            for parameter in self.image_model.parameters():
                parameter.requires_grad_(False)

    def _get_feature_dims(self) -> tuple[int, int, int]:
        try:
            embed_dim = int(self.image_model.config.embed_dim)
            depths = tuple(self.image_model.config.depths)
            dims = [embed_dim * (2 ** stage) for stage in range(len(depths))]
            # Blocks 4, 8 and 12 land at stages 2, 3 and 4 for Swin-Tiny.
            return (dims[1], dims[2], dims[3])
        except (AttributeError, IndexError, TypeError):
            # The public MedCLIP checkpoint is Swin-Tiny. Keeping this fallback
            # makes the adapter usable with compatible custom Swin encoders.
            return (192, 384, 768)

    @staticmethod
    def _to_feature_map(tokens: Tensor) -> Tensor:
        if tokens.ndim != 3:
            raise RuntimeError(f"expected block tokens [B, N, C], got {tuple(tokens.shape)}")
        batch, num_tokens, channels = tokens.shape
        side = int(num_tokens**0.5)
        if side * side != num_tokens:
            raise ValueError(
                "VLM-hyster currently expects square inputs so Swin token grids can "
                f"be reconstructed; got {num_tokens} tokens"
            )
        return tokens.transpose(1, 2).reshape(batch, channels, side, side)

    def forward(self, pixel_values: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        captures: dict[int, Tensor] = {}
        handles = []
        block_number = 0

        def capture(_module, _inputs, output, layer_number: int) -> None:
            captures[layer_number] = output[0] if isinstance(output, tuple) else output

        for stage in self.image_model.encoder.layers:
            for block in stage.blocks:
                block_number += 1
                if block_number in self.layer_ids:
                    handles.append(
                        block.register_forward_hook(
                            lambda module, inputs, output, layer_number=block_number: capture(
                                module, inputs, output, layer_number
                            )
                        )
                    )

        try:
            # ``interpolate_pos_encoding`` exists in newer Transformers; the
            # MedCLIP release used in the paper targets the older API.
            try:
                self.image_model(
                    pixel_values=pixel_values,
                    output_hidden_states=False,
                    interpolate_pos_encoding=True,
                )
            except TypeError as exc:
                if "interpolate_pos_encoding" not in str(exc):
                    raise
                self.image_model(pixel_values=pixel_values, output_hidden_states=False)
        finally:
            for handle in handles:
                handle.remove()

        missing = [layer for layer in self.layer_ids if layer not in captures]
        if missing:
            raise RuntimeError(f"MedCLIP image encoder did not expose blocks {missing}")
        return tuple(self._to_feature_map(captures[layer]) for layer in self.layer_ids)

    def encode_text(self, prompts: Sequence[str], device: torch.device) -> Tensor:
        """Return the final-layer BERT CLS features used for correlation filtering."""
        encoded = self.tokenizer(
            list(prompts),
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        output = self.text_model(**encoded)
        return output.last_hidden_state[:, 0]


class _ConvStage(nn.Module):
    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                    nn.BatchNorm2d(channels),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, 1),
                )
                for _ in range(blocks)
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = x + block(x)
        return x


class TinyVisionEncoder(nn.Module):
    """Small deterministic encoder used by tests and CPU smoke runs.

    It preserves the same three feature-map contracts as MedCLIP without making
    network downloads a prerequisite for checking the rest of the implementation.
    It is not the encoder used for the reported paper results.
    """

    feature_dims = (192, 384, 768)

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=4, stride=4),
            nn.BatchNorm2d(96),
            nn.GELU(),
        )
        self.stage1 = _ConvStage(96, 2)
        self.down1 = nn.Conv2d(96, 192, 2, stride=2)
        self.stage2 = _ConvStage(192, 2)
        self.down2 = nn.Conv2d(192, 384, 2, stride=2)
        self.stage3 = _ConvStage(384, 6)
        self.down3 = nn.Conv2d(384, 768, 2, stride=2)
        self.stage4 = _ConvStage(768, 2)

    def forward(self, pixel_values: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = self.stage1(self.stem(pixel_values))
        x = self.stage2(self.down1(x))
        feature_4 = x
        x = self.stage3(self.down2(x))
        feature_8 = x
        x = self.stage4(self.down3(x))
        feature_12 = x
        return feature_4, feature_8, feature_12
