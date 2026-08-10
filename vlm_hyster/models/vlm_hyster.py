"""The VLM-hyster segmentation model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..categories import CATEGORIES, NUM_CLASSES, PROMPT_TEMPLATE, category_name
from .backbone import MedCLIPEncoder
from .decoder import VLMHysterDecoder


@dataclass
class VLMHysterOutput:
    main_logits: Tensor
    distill_logits: Optional[Tensor] = None
    category_ids: Optional[Tensor] = None


class VLMHyster(nn.Module):
    """MedCLIP encoder + ViT decoder + text-guided masked distillation.

    ``main_logits`` is used for both training and inference. The distillation
    branch is only produced when the module is in training mode (or when
    ``run_distillation=True`` is explicitly requested).
    """

    model_name = "vlm-hyster"

    def __init__(
        self,
        image_encoder: nn.Module,
        text_encoder: Optional[MedCLIPEncoder] = None,
        num_classes: int = NUM_CLASSES,
        decoder_dim: int = 256,
        decoder_heads: int = 8,
        bottom_k_percent: float = 50.0,
        mask_percent: float = 25.0,
    ) -> None:
        super().__init__()
        if num_classes != NUM_CLASSES:
            raise ValueError(f"VLM-hyster has exactly {NUM_CLASSES} output classes")
        self.image_encoder = image_encoder
        # MedCLIPEncoder already owns both towers. Avoid registering the same
        # module twice, which would duplicate encoder keys in checkpoints.
        self.text_encoder = None if text_encoder is image_encoder else text_encoder
        feature_dims = tuple(image_encoder.feature_dims)
        self.decoder = VLMHysterDecoder(
            feature_dims=feature_dims,
            num_classes=num_classes,
            decoder_dim=decoder_dim,
            heads=decoder_heads,
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, feature_dims[-1]))
        nn.init.normal_(self.mask_token, std=0.02)
        if not 0.0 < bottom_k_percent <= 100.0:
            raise ValueError("bottom_k_percent must be in (0, 100]")
        if not 0.0 < mask_percent <= 100.0:
            raise ValueError("mask_percent must be in (0, 100]")
        self.bottom_k_percent = bottom_k_percent
        self.mask_percent = mask_percent

    @classmethod
    def from_medclip(
        cls,
        checkpoint_dir: Optional[str] = None,
        pretrained: bool = True,
        freeze_encoder: bool = False,
        decoder_dim: int = 256,
        decoder_heads: int = 8,
        bottom_k_percent: float = 50.0,
        mask_percent: float = 25.0,
    ) -> "VLMHyster":
        encoder = MedCLIPEncoder(
            checkpoint_dir=checkpoint_dir,
            pretrained=pretrained,
            freeze=freeze_encoder,
        )
        return cls(
            image_encoder=encoder,
            text_encoder=encoder,
            decoder_dim=decoder_dim,
            decoder_heads=decoder_heads,
            bottom_k_percent=bottom_k_percent,
            mask_percent=mask_percent,
        )

    @staticmethod
    def _replace_low_correlation_tokens(
        feature_map: Tensor,
        text_features: Tensor,
        bottom_k_percent: float,
        mask_percent: float,
        mask_token: Tensor,
    ) -> Tensor:
        batch, channels, height, width = feature_map.shape
        tokens = feature_map.flatten(2).transpose(1, 2)
        normalized_tokens = F.normalize(tokens, dim=-1)
        normalized_text = F.normalize(text_features, dim=-1)
        correlation = (normalized_tokens * normalized_text.unsqueeze(1)).sum(dim=-1)

        num_tokens = tokens.shape[1]
        num_candidates = max(1, round(num_tokens * bottom_k_percent / 100.0))
        num_to_mask = max(1, round(num_candidates * mask_percent / 100.0))
        candidates = correlation.topk(num_candidates, dim=1, largest=False).indices
        random_order = torch.rand(batch, num_candidates, device=feature_map.device).argsort(dim=1)
        selected = candidates.gather(1, random_order[:, :num_to_mask])

        masked_tokens = tokens.clone()
        masked_tokens.scatter_(
            1,
            selected.unsqueeze(-1).expand(-1, -1, channels),
            mask_token.to(dtype=tokens.dtype).expand(batch, num_to_mask, -1),
        )
        return masked_tokens.transpose(1, 2).reshape(batch, channels, height, width)

    def _encode_selected_text(self, category_ids: Tensor, device: torch.device) -> Tensor:
        encoder = self.text_encoder or self.image_encoder
        if not hasattr(encoder, "encode_text"):
            raise RuntimeError(
                "A text encoder is required for masked distillation. Pass text_features "
                "when using a custom image encoder."
            )
        prompts = [PROMPT_TEMPLATE.format(category=category_name(int(value))) for value in category_ids]
        return encoder.encode_text(prompts, device=device)

    def forward(
        self,
        pixel_values: Tensor,
        category_ids: Optional[Tensor] = None,
        text_features: Optional[Tensor] = None,
        run_distillation: Optional[bool] = None,
    ) -> VLMHysterOutput:
        if pixel_values.ndim != 4 or pixel_values.shape[-1] != pixel_values.shape[-2]:
            raise ValueError("VLM-hyster expects square image tensors shaped [B, 3, H, H]")
        should_distill = self.training if run_distillation is None else run_distillation
        features = self.image_encoder(pixel_values)
        output_size = (pixel_values.shape[-2], pixel_values.shape[-1])
        main_logits = self.decoder(features, output_size=output_size, use_skips=True)

        if not should_distill:
            return VLMHysterOutput(main_logits=main_logits)
        if category_ids is None:
            raise ValueError("category_ids are required when masked distillation is enabled")
        category_ids = category_ids.to(device=pixel_values.device, dtype=torch.long).flatten()
        if category_ids.shape[0] != pixel_values.shape[0]:
            raise ValueError("category_ids must contain one foreground class id per image")
        if torch.any((category_ids < 1) | (category_ids > len(CATEGORIES))):
            raise ValueError("category_ids must be foreground ids in [1, 15]")
        if text_features is None:
            text_features = self._encode_selected_text(category_ids, pixel_values.device)
        text_features = text_features.to(device=pixel_values.device)
        if text_features.ndim != 2 or text_features.shape[0] != pixel_values.shape[0]:
            raise ValueError("text_features must have shape [batch, text_dim]")
        if text_features.shape[-1] != features[-1].shape[1]:
            raise ValueError(
                "text feature dimension must match the final visual token dimension "
                f"({features[-1].shape[1]}), got {text_features.shape[-1]}"
            )
        masked_final = self._replace_low_correlation_tokens(
            features[-1],
            text_features,
            self.bottom_k_percent,
            self.mask_percent,
            self.mask_token,
        )
        distill_features = (features[0], features[1], masked_final)
        distill_logits = self.decoder(distill_features, output_size=output_size, use_skips=False)
        return VLMHysterOutput(
            main_logits=main_logits,
            distill_logits=distill_logits,
            category_ids=category_ids,
        )
