"""
Clinical (tabular) sub-network.

Adapted from DigITs-AIML/MMNN_STS models/mlp.py (GPL-3.0), with three clean-ups:

1. Fixed a positional-argument bug: the original passed `nn.Linear(32, 16, 3)`,
   where the third argument is `bias`, not a dimension — replaced with bias=True.
2. Replaced `nn.Dropout1d` with `nn.Dropout` (the standard dropout for 2D tabular
   input of shape (batch, features)).
3. Replaced `nn.BatchNorm1d` with `nn.LayerNorm` (standard for tabular data and
   small batches; no batch-statistics instability).

The `backbone` / `features` / `output_head` structure is kept so the module stays
compatible with `BackpropagatableFeatureExtractor` and gradient blending.
"""

from collections import OrderedDict

import torch.nn as nn


class ClinicalMLP(nn.Module):
    """Maps one-hot-encoded clinical variables to class logits.

    For multimodal fusion, the feature vector is extracted from `.features`
    via `BackpropagatableFeatureExtractor` (see models/multimodal.py).
    Default `out_channels=1` matches the single-logit binary progression setup.
    """

    def __init__(self, in_channels=1, out_channels=1, feature_channels=12, dropout_prob=0.2):
        super().__init__()
        hidden_dim = max(16, feature_channels)
        self.backbone = nn.Sequential(
            OrderedDict(
                [
                    ("dense0", nn.Linear(in_channels, 32)),
                    ("ln0", nn.LayerNorm(32)),
                    ("relu0", nn.ReLU()),
                    ("drop0", nn.Dropout(dropout_prob)),
                    ("dense1", nn.Linear(32, 24)),
                    ("ln1", nn.LayerNorm(24)),
                    ("relu1", nn.ReLU()),
                    ("drop1", nn.Dropout(dropout_prob)),
                    ("dense2", nn.Linear(24, hidden_dim)),
                    ("ln2", nn.LayerNorm(hidden_dim)),
                    ("relu2", nn.ReLU()),
                    ("drop2", nn.Dropout(dropout_prob)),
                ]
            )
        )
        self.features = nn.Sequential(
            OrderedDict(
                [
                    ("dense3", nn.Linear(hidden_dim, feature_channels)),
                    ("ln3", nn.LayerNorm(feature_channels)),
                    ("relu3", nn.ReLU()),
                    ("drop3", nn.Dropout(dropout_prob)),
                ]
            )
        )
        self.output_head = nn.Sequential(
            OrderedDict([("dense4", nn.Linear(feature_channels, out_channels))])
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.features(x)
        return self.output_head(x)
