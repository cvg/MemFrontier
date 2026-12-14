from __future__ import annotations

import logging

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

logger = logging.getLogger(__name__)


class SigLIP2FeatureExtractor:
    """SigLIP2-based feature extraction with calibrated similarity scores.

    Text inputs use padding="max_length" and max_length=64 as required by
    SigLIP2's training configuration.

    Args:
        model_name: SigLIP2 model name (default: "google/siglip2-so400m-patch14-384")
        device: Device to run on (e.g. "cuda" or "cpu")
        normalize: Whether to L2-normalize features (default: True)
        batch_size: Batch size for feature extraction (default: 128)
    """

    def __init__(
        self,
        model_name: str = "google/siglip2-so400m-patch14-384",
        device: str = "cuda",
        normalize: bool = True,
        batch_size: int = 128,
    ):
        self.model_name = model_name
        self.device = device
        self.normalize = normalize
        self.batch_size = batch_size

        logger.debug("Loading SigLIP2 model: %s", model_name)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device)
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True, use_fast=True)
        self.model.eval()

        if hasattr(self.model, 'logit_scale') and hasattr(self.model, 'logit_bias'):
            self.logit_scale = self.model.logit_scale.exp().item()
            self.logit_bias = self.model.logit_bias.item()
        else:
            self.logit_scale = 1.0
            self.logit_bias = 0.0

        with torch.no_grad():
            dummy_img = Image.new('RGB', (224, 224))
            inputs = self.processor(images=dummy_img, return_tensors="pt").to(device)
            dummy_feat = self.model.get_image_features(**inputs)
            self.feature_dim = dummy_feat.shape[-1]

    def _forward_images(self, pil_images: list[Image.Image]) -> torch.Tensor:
        inputs = self.processor(
            images=pil_images, return_tensors="pt", padding=True,
        ).to(self.device)
        return self.model.get_image_features(**inputs)

    def _forward_text(self, text: str) -> torch.Tensor:
        inputs = self.processor(
            text=[text.lower()],
            return_tensors="pt",
            padding="max_length",
            max_length=64,
            truncation=True,
        ).to(self.device)
        return self.model.get_text_features(**inputs)

    def _normalize(self, features: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            return features / features.norm(dim=-1, keepdim=True)
        return features

    def extract_image_features(self, images: list[np.ndarray]) -> np.ndarray:
        """RGB images [H, W, 3] -> features [N, feature_dim] (L2-normalized if self.normalize)."""
        pil_images = [Image.fromarray(img) for img in images]
        all_features = []

        with torch.no_grad():
            for i in tqdm(
                range(0, len(pil_images), self.batch_size),
                desc="Extracting SigLIP2 features",
                unit="batch",
            ):
                batch = pil_images[i:i + self.batch_size]
                features = self._forward_images(batch)
                all_features.append(self._normalize(features).cpu().numpy())

        return np.vstack(all_features)

    def extract_text_features(self, text: str) -> np.ndarray:
        """Text query -> features [1, feature_dim] (L2-normalized if self.normalize)."""
        with torch.no_grad():
            features = self._forward_text(text)
            return self._normalize(features).cpu().numpy()

    def similarity_to_probability(self, similarity_scores: np.ndarray) -> np.ndarray:
        """Convert cosine similarity to calibrated probabilities via sigmoid."""
        logits = similarity_scores * self.logit_scale + self.logit_bias
        return 1.0 / (1.0 + np.exp(-logits))
