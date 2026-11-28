"""
Gradient Blending for multimodal training.

Adapted from DigITs-AIML/MMNN_STS losses/GradientBlender.py (GPL-3.0), implementing
Wang et al., "What Makes Training Multi-modal Classification Networks Hard?"
(CVPR 2020, https://arxiv.org/abs/1905.12681), with key mathematical and PyTorch fixes:

1. Scale-invariant L1 normalization with non-negativity clamping (`normalize`) instead of
   `softmax`, which saturates to one-hot weights when `delta_O^2` is small and varies
   with loss reduction scale.
2. Proper weighted sum across heads (`sum_i w_i * L_i`) instead of dividing by `k + 1`
   a second time when `reduction='mean'`.
3. Detached checkpoint losses (`lvn`, `ltn`) so autograd graphs are never leaked across
   epochs, consistent device placement on CPU/CUDA, flexible `(k+1, N, ...)` shapes,
   and weight history logging for both classification and survival modes.
"""

import numpy as np
import torch


class GradientBlender:
    """Wraps a per-element loss function to dynamically weight multimodal and unimodal heads.

    Note: for classification, `loss_function` must return unreduced per-sample losses
    (e.g. `reduction='none'`) so `GradientBlender` can reduce per head first.
    """

    def __init__(self, loss_function, survival=False, reduction="mean", device="cpu", surv_criterion=None):
        self.loss_function = loss_function
        self.weights = None
        self.reduction = "none" if reduction is None else reduction.lower()
        self.survival = survival
        self.lvn = None
        self.ltn = None
        self.device = device
        self.surv_criterion = surv_criterion
        self.history = []

    def _estimate_weights(self, train_loss, val_loss, num_heads, target_device):
        train_loss = train_loss.detach()
        val_loss = val_loss.detach()

        if self.lvn is None or self.ltn is None:
            weights = self.normalize(torch.ones(num_heads, device=target_device))
        else:
            o_n = self.lvn - self.ltn          # overfitting at previous checkpoint N
            o_npn = val_loss - train_loss      # overfitting at current checkpoint N + n
            delta_g = self.lvn - val_loss      # generalization gain (positive = val loss decreased)
            delta_o = o_npn - o_n              # change in overfitting

            gb_estimate = delta_g / (torch.pow(delta_o, 2) + 1e-8)
            weights = self.normalize(gb_estimate)

        self.lvn = val_loss
        self.ltn = train_loss
        self.weights = weights.to(target_device)
        self.history.append(self.weights.detach().cpu().numpy())

    def updateWeightsSurv(self, train_preds, train_events, train_durations, val_preds, val_events, val_durations):
        """Update modality weights using survival loss checkpoints."""
        if self.surv_criterion is None:
            raise ValueError("surv_criterion must be provided when survival=True.")

        train_preds = train_preds.to(self.device)
        train_events = train_events.to(self.device)
        train_durations = train_durations.to(self.device)
        val_preds = val_preds.to(self.device)
        val_events = val_events.to(self.device)
        val_durations = val_durations.to(self.device)

        with torch.no_grad():
            train_loss = self.computeLossSurv(train_preds, train_events, train_durations, reduceToHeads=True)
            val_loss = self.computeLossSurv(val_preds, val_events, val_durations, reduceToHeads=True)
            self._estimate_weights(train_loss, val_loss, train_preds.shape[0], self.device)

    def updateWeightsClass(self, train_preds, train_targs, val_preds, val_targs):
        """Update modality weights using classification loss checkpoints."""
        train_preds = train_preds.to(self.device)
        train_targs = train_targs.to(self.device)
        val_preds = val_preds.to(self.device)
        val_targs = val_targs.to(self.device)

        with torch.no_grad():
            train_loss = self.computeLossClassification(train_preds, train_targs, reduceToHeads=True)
            val_loss = self.computeLossClassification(val_preds, val_targs, reduceToHeads=True)
            self._estimate_weights(train_loss, val_loss, train_preds.shape[0], self.device)

    def updateWeights(self, *args, **kwargs):
        if self.survival:
            self.updateWeightsSurv(*args, **kwargs)
        else:
            self.updateWeightsClass(*args, **kwargs)

    def computeLoss(self, *args, **kwargs):
        if self.survival:
            return self.computeLossSurv(*args, **kwargs)
        return self.computeLossClassification(*args, **kwargs)

    def _ensure_weights(self, num_heads, target_device):
        if self.weights is None:
            self.weights = self.normalize(torch.ones(num_heads, device=target_device))
            self.history.append(self.weights.detach().cpu().numpy())
        elif self.weights.device != target_device:
            self.weights = self.weights.to(target_device)

    def computeLossClassification(self, preds, targets, reduceToHeads=False, no_reduce=False):
        """Compute weighted multimodal + unimodal classification loss.

        preds   : (k + 1, N, C) or (k + 1, N) stacked head logits
        targets : (N, C) or (N,) ground-truth labels
        """
        target_device = preds.device
        targets = torch.as_tensor(targets, device=target_device)
        stacked_targets = torch.stack([targets for _ in range(preds.shape[0])], dim=0)

        loss = self.loss_function(preds, stacked_targets)
        self._ensure_weights(preds.shape[0], target_device)

        if no_reduce:
            return loss
        head_losses = self.reduceToHeads(loss)
        if reduceToHeads:
            return head_losses

        return self.combineHeads(head_losses)

    def computeLossSurv(self, preds, events, durations, reduceToHeads=False):
        """Compute weighted multimodal + unimodal survival loss."""
        if self.surv_criterion is None:
            raise ValueError("surv_criterion must be provided when survival=True.")

        target_device = preds.device
        events = torch.as_tensor(events, device=target_device)
        durations = torch.as_tensor(durations, device=target_device)

        head_losses = torch.stack(
            [
                self.surv_criterion(self.loss_function, preds[i, ...], events, durations, target_device)
                for i in range(preds.shape[0])
            ],
            dim=0,
        )
        self._ensure_weights(preds.shape[0], target_device)

        if reduceToHeads:
            return head_losses

        return self.combineHeads(head_losses), head_losses[0]

    def reduceToHeads(self, loss):
        """Reduce per-sample losses along all dimensions except the leading head dimension."""
        if self.reduction.startswith("none"):
            return loss
        if loss.ndim <= 1:
            return loss
        reduce_dims = tuple(range(1, loss.ndim))
        if self.reduction.startswith("sum"):
            return torch.sum(loss, dim=reduce_dims)
        if self.reduction.startswith("mean"):
            return torch.mean(loss, dim=reduce_dims)
        raise ValueError(f"Unable to reduce loss, unrecognized reduction: {self.reduction}")

    def combineHeads(self, head_losses):
        """Combine per-head losses with normalized head weights (which already sum to 1)."""
        weighted = self.weights * head_losses
        if self.reduction.startswith("none"):
            return weighted
        if self.reduction.startswith("sum") or self.reduction.startswith("mean"):
            return torch.sum(weighted)
        raise ValueError(f"Unable to combine head losses, unrecognized reduction: {self.reduction}")

    def reduce(self, loss):
        """Backward-compatible helper to reduce an arbitrary tensor according to `self.reduction`."""
        if self.reduction.startswith("sum"):
            return torch.sum(loss)
        if self.reduction.startswith("mean"):
            return torch.mean(loss)
        if self.reduction.startswith("none"):
            return loss
        raise ValueError(f"Unable to reduce loss, unrecognized reduction: {self.reduction}")

    def normalize(self, weights):
        """Clip negative G/O^2 estimates to zero and L1-normalize so weights sum to 1.

        If all estimates are <= 0 (or non-finite), falls back to uniform weights across heads.
        """
        if isinstance(weights, torch.Tensor):
            weights = weights.to(dtype=torch.float32)
        else:
            weights = torch.as_tensor(weights, dtype=torch.float32)
        clamped = torch.clamp(weights, min=0.0)
        total = clamped.sum()
        if not torch.isfinite(total) or total <= 0:
            return torch.full_like(clamped, 1.0 / clamped.numel())
        return clamped / total

    def saveHistory(self, path="gblend_weights_history.csv"):
        history = np.array(self.history)
        np.savetxt(path, history, delimiter=",")
