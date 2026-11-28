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

    x = {
        "crops": (B, T, C, D, H, W),
        "time_deltas": (B, T),
        "mask": (B, T),  # optional boolean/0-1 mask for padded variable-length sequences
    }
    embeddings = backbone(x)      # dict -> {"embeddings": (B,T,F), "time_deltas": (B,T), "mask": ...}
    features   = features(embeddings)   # dict -> (B, F_agg)

`T` may be 1 (single-timepoint baseline / cross-sectional status, where 5D crops
`(B, C, D, H, W)` or omitted `time_deltas` are also accepted and default to `delta_t = 0`),
2 (two-timepoint baseline + 1 follow-up), or variable-length (`T >= 1` with `mask`).
The pipeline is independent of which concrete encoder is used.
"""

import inspect

import torch
import torch.nn as nn


class _EncoderStage(nn.Module):
    """Encode every timepoint crop into an embedding. dict/tensor -> dict."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        if isinstance(x, torch.Tensor):
            x = {"crops": x}

        crops = x["crops"]
        if crops.ndim == 5:
            # Single-timepoint convenience: (B, C, D, H, W) -> (B, 1, C, D, H, W)
            crops = crops.unsqueeze(1)
        elif crops.ndim != 6:
            raise ValueError(
                f"Expected 'crops' to have 6 dims (B, T, C, D, H, W) or 5 dims (B, C, D, H, W), "
                f"got {tuple(crops.shape)}"
            )

        b, t = crops.shape[0], crops.shape[1]
        time_deltas = x.get("time_deltas")
        if time_deltas is None:
            if t == 1:
                time_deltas = torch.zeros((b, 1), dtype=crops.dtype, device=crops.device)
            else:
                raise ValueError("'time_deltas' is required when T > 1.")
        elif time_deltas.shape != (b, t):
            raise ValueError(
                f"Expected 'time_deltas' to match (B, T) = {(b, t)}, got {tuple(time_deltas.shape)}"
            )
        mask = x.get("mask")
        if mask is not None and mask.shape != (b, t):
            raise ValueError(
                f"Expected 'mask' to match (B, T) = {(b, t)}, got {tuple(mask.shape)}"
            )

        flat = crops.reshape(b * t, *crops.shape[2:])   # (B*T, C, D, H, W)
        emb = self.encoder(flat)                        # (B*T, F)
        emb = emb.reshape(b, t, emb.shape[-1])          # (B, T, F)
        if mask is not None:
            emb = emb * mask.to(dtype=emb.dtype, device=emb.device).unsqueeze(-1)
        return {"embeddings": emb, "time_deltas": time_deltas, "mask": mask}


class _AggregatorStage(nn.Module):
    """Aggregate per-timepoint embeddings into one vector. dict -> tensor."""

    def __init__(self, aggregator):
        super().__init__()
        self.aggregator = aggregator
        sig = inspect.signature(aggregator.forward)
        self._accepts_mask = "mask" in sig.parameters or any(
            p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            for p in sig.parameters.values()
        )

    def forward(self, d):
        mask = d.get("mask")
        if mask is not None and self._accepts_mask:
            return self.aggregator(d["embeddings"], d["time_deltas"], mask=mask)
        return self.aggregator(d["embeddings"], d["time_deltas"])


class CTImagePipeline(nn.Module):
    """Encoder + temporal aggregator, exposed as a single image model."""

    def __init__(self, encoder, aggregator):
        super().__init__()
        self.backbone = _EncoderStage(encoder)
        self.features = _AggregatorStage(aggregator)

    def forward(self, x):
        return self.features(self.backbone(x))
