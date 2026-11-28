"""
Time-aware aggregation for irregular serial CTs.

Handles the fact that patients have a variable number of scans at irregular
intervals. Supported modes (see config.yaml -> Temporal.strategy):

  - variable_length  : (Option a / Strategy 1) encode irregular time deltas across all
                       available scans and aggregate with masked attention / continuous-time SSM.
  - two_timepoint    : (Option b / Strategy 2) baseline + one follow-up; pass [emb0, emb1, delta_t] -> MLP.
  - single_timepoint : (Option b fallback / cross-sectional baseline status) T = 1 passthrough.

This is the *novel* piece for the longitudinal micronodule task. The reference
MMNN_STS repo is single-timepoint and has no equivalent module.
"""

import torch.nn as nn


class TemporalAggregator(nn.Module):
    def __init__(self, num_features: int, strategy: str = "two_timepoint"):
        super().__init__()
        self.strategy = strategy
        # TODO: build the time encoding (delta_t) and the aggregation module.

    def forward(self, embeddings, time_deltas, mask=None):
        # embeddings: (B, T, F) — per-timepoint features
        # time_deltas: (B, T)   — days since baseline (or between consecutive scans)
        # mask: optional (B, T) — boolean/0-1 mask (1 = real scan, 0 = padding)
        raise NotImplementedError("TODO: implement temporal aggregation")
