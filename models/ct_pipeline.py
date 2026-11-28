"""
CT image pipeline: per-timepoint encoder + temporal aggregation.

This is the "adapter" that connects the raw inputs (a stack of nodule crops
across timepoints + their time deltas) to the multimodal fusion model.

Why it exists:
    - MultiModalModel passes ONE object to the image model and expects a feature
      vector back.
    - The temporal aggregator needs TWO inputs (per-timepoint embeddings and the
      time deltas between scans).
    - This pipeline wraps both into one module with a single `forward(x)`.

It exposes `.backbone` and `.features` so `BackpropagatableFeatureExtractor`
(see utils/utils.py) can pull features out while keeping the graph:

    x = {"crops": (B, T, C, D, H, W), "time_deltas": (B, T)}
    embeddings = backbone(x)      # dict -> {"embeddings": (B,T,F), "time_deltas": (B,T)}
    features   = features(embeddings)   # dict -> (B, F_agg)

`T` may be 1 (single timepoint) or larger. The pipeline is independent of which
concrete encoder is used (foundation model, DenseNet3D, ...).
"""

import torch.nn as nn


class _EncoderStage(nn.Module):
    """Encode every timepoint crop into an embedding. dict -> dict."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        crops = x["crops"]                 # (B, T, C, D, H, W)
        b, t = crops.shape[0], crops.shape[1]
        flat = crops.reshape(b * t, *crops.shape[2:])   # (B*T, C, D, H, W)
        emb = self.encoder(flat)            # (B*T, F)
        emb = emb.reshape(b, t, emb.shape[-1])          # (B, T, F)
        return {"embeddings": emb, "time_deltas": x["time_deltas"]}


class _AggregatorStage(nn.Module):
    """Aggregate per-timepoint embeddings into one vector. dict -> tensor."""

    def __init__(self, aggregator):
        super().__init__()
        self.aggregator = aggregator

    def forward(self, d):
        return self.aggregator(d["embeddings"], d["time_deltas"])


class CTImagePipeline(nn.Module):
    """Encoder + temporal aggregator, exposed as a single image model."""

    def __init__(self, encoder, aggregator):
        super().__init__()
        self.backbone = _EncoderStage(encoder)
        self.features = _AggregatorStage(aggregator)

    def forward(self, x):
        return self.features(self.backbone(x))
