"""
Multimodal fusion: imaging (CT + temporal) + clinical.

Adapted from DigITs-AIML/MMNN_STS models/multimodal.py (GPL-3.0).

    image features    --|
                        |--> concat --> output head
    clinical features --|

Each modality's features are first projected to a common dimension, so the two
can be concatenated even when their raw sizes differ (e.g. a CT foundation model
outputs ~512 dims while the clinical MLP outputs ~12).

Output convention: `num_outputs` is the size of the final head. For the binary
progression task this is **1** (a single logit -> sigmoid + focal/BCE loss).
Set it to 2+ only if a softmax / multiclass loss is used.

Both `image_model` and `clinical_model` must expose `.backbone` and `.features`
so `BackpropagatableFeatureExtractor` can pull out feature vectors.
"""

import torch
import torch.nn as nn

from utils.utils import BackpropagatableFeatureExtractor


class MultiModalModel(nn.Module):
    def __init__(
        self,
        image_model,
        clinical_model,
        image_dim,
        clinical_dim,
        num_features,
        num_outputs,
        blend=False,
        dropout_prob=0.2,
    ):
        super().__init__()
        self.image_model = BackpropagatableFeatureExtractor(image_model)
        self.clinical_model = BackpropagatableFeatureExtractor(clinical_model)

        # Project each modality to a common normalized representation space so
        # differences in raw dimensionality or L2 scale cannot dominate fusion.
        self.image_proj = nn.Sequential(
            nn.Linear(image_dim, num_features),
            nn.LayerNorm(num_features),
            nn.ReLU(),
        )
        self.clinical_proj = nn.Sequential(
            nn.Linear(clinical_dim, num_features),
            nn.LayerNorm(num_features),
            nn.ReLU(),
        )

        # Nonlinear fusion head allows genuine cross-modal interaction
        # (e.g., imaging growth patterns conditioned on sarcoma grade/histology)
        # rather than collapsing into an additive linear score.
        self.output_head = nn.Sequential(
            nn.Linear(num_features * 2, num_features),
            nn.LayerNorm(num_features),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(num_features, num_outputs),
        )
        self.blend = blend

        # Per-modality heads are only created for gradient blending so blend=False
        # has zero unused parameters (safe for multi-GPU DistributedDataParallel).
        if blend:
            self.image_output_head = nn.Linear(num_features, num_outputs)
            self.clinical_output_head = nn.Linear(num_features, num_outputs)

    def forward(self, x):
        # x is a dict with 'image' and 'clinical' keys
        image_features = self.image_proj(self.image_model(x["image"]))
        clinical_features = self.clinical_proj(self.clinical_model(x["clinical"]))

        features = torch.cat([image_features, clinical_features], dim=1)
        out = self.output_head(features)

        if self.blend:
            # stack multimodal + per-modality predictions: (k+1, N, C)
            image_preds = self.image_output_head(image_features)
            clinical_preds = self.clinical_output_head(clinical_features)
            out = torch.stack((out, image_preds, clinical_preds), dim=0)

        return out
