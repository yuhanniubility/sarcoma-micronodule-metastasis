"""
Time-aware aggregation for irregular serial CTs.

Handles the fact that patients have a variable number of scans at irregular
intervals. Two modes (see config.yaml -> Temporal.strategy):

  - two_timepoint   : baseline + one follow-up; pass [emb0, emb1, delta_t] -> MLP.
  - variable_length : encode time deltas and aggregate with attention / a
                      continuous-time state-space model (e.g. Delta-t-Mamba).

This is the *novel* piece for the longitudinal micronodule task. The reference
MMNN_STS repo is single-timepoint and has no equivalent module.
"""

import torch.nn as nn


class TemporalAggregator(nn.Module):
    def __init__(self, num_features: int, strategy: str = "two_timepoint"):
        super().__init__()
        self.strategy = strategy
        # TODO: build the time encoding (delta_t) and the aggregation module.

    def forward(self, embeddings, time_deltas):
        # embeddings: (B, T, F) — per-timepoint features
        # time_deltas: (B, T)   — days since baseline (or between consecutive scans)
        raise NotImplementedError("TODO: implement temporal aggregation")
