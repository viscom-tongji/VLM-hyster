"""Reference implementation of VLM-hyster for hysteroscopic scene segmentation."""

from .categories import CATEGORIES, NUM_CLASSES, PROMPT_TEMPLATE
from .models.vlm_hyster import VLMHyster

__all__ = ["CATEGORIES", "NUM_CLASSES", "PROMPT_TEMPLATE", "VLMHyster"]

