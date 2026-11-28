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
    def __init__(self, image_model, clinical_model, image_dim, clinical_dim,
                 num_features, num_outputs, blend=False):
        super().__init__()
        self.image_model = BackpropagatableFeatureExtractor(image_model)
        self.clinical_model = BackpropagatableFeatureExtractor(clinical_model)

        # Project each modality to a common dimension before concatenation.
        self.image_proj = nn.Linear(image_dim, num_features)
        self.clinical_proj = nn.Linear(clinical_dim, num_features)

        self.output_head = nn.Linear(num_features * 2, num_outputs)
        self.blend = blend

        # Per-modality heads are only needed (and only created) for gradient
        # blending. Creating them unconditionally would leave unused parameters
        # when blend=False, which can break multi-GPU (DDP) training.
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
