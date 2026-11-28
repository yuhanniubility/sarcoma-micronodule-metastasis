"""
Loss functions.

Adapted from DigITs-AIML/MMNN_STS losses/losses.py (GPL-3.0), cleaned:

- focal_binary_cross_entropy : for class imbalance; expects a SINGLE output logit (N, 1) or (N,).
- MultilabelBCEWithLogitsLoss: thin wrapper over torch's numerically stable BCE-with-logits.
- cox_ph_loss                : Cox partial-likelihood for survival; pycox is imported lazily.

All losses accept integer targets (labels stored as 0/1 ints) and optional
`pos_weight` for class imbalance. `pos_weight` up-weights the positive class and
can be combined with focal's focusing term.
"""

import torch
import torch.nn.functional as F


def _prepare_targets(logits, targets):
    """Cast targets to the logits' dtype/device and align their shape if possible."""
    targets = torch.as_tensor(targets, dtype=logits.dtype, device=logits.device)
    if targets.shape != logits.shape and targets.numel() == logits.numel():
        targets = targets.reshape(logits.shape)
    return targets


def focal_binary_cross_entropy(logits, targets, gamma=2.0, reduction="mean", pos_weight=None):
    """Focal loss for binary classification given raw logits.

    logits : (N, 1) or (N,) raw logits (single output)
    targets: same shape, values 0/1 (int or float)
    gamma  : focusing parameter; 0 recovers plain (weighted) BCE.
    reduction: 'mean' (default), 'sum', or 'none'. Pass 'none' when using the
        loss together with GradientBlender, which reduces per-head itself.
    pos_weight: optional weight for the positive class (Tensor, e.g. torch.tensor([5.])).
    """
    targets = _prepare_targets(logits, targets)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pos_weight)
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)  # probability of the correct class
    focal_weight = (1 - p_t) ** gamma
    loss = focal_weight * bce
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Unrecognized reduction: {reduction}")


def MultilabelBCEWithLogitsLoss(logits, targets, reduction="mean", pos_weight=None):
    """Multilabel binary cross-entropy (numerically stable).

    Thin wrapper over torch's `binary_cross_entropy_with_logits`, which uses a
    stable log-sum-exp formulation (no manual log/clamp floors).

    logits : (N, C) (or any shape) raw logits
    targets: same shape, values 0/1 (int or float)
    pos_weight: optional weight for the positive class.
    """
    targets = _prepare_targets(logits, targets)
    return F.binary_cross_entropy_with_logits(
        logits, targets, reduction=reduction, pos_weight=pos_weight
    )


def cox_ph_loss(log_h, events, durations):
    """Cox partial-likelihood loss for survival data.

    pycox is an optional dependency and is imported lazily so the rest of the
    module still imports without it.
    """
    from pycox.models.loss import CoxPHLoss  # lazy import (optional dependency)

    return CoxPHLoss()(log_h, events, durations)
