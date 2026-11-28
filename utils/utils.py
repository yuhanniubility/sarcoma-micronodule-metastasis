"""
Utilities.

Adapted from DigITs-AIML/MMNN_STS utils/utils.py (GPL-3.0).

Provides:
    - load_config, save_model, load_uids
    - criterion, surv_criterion (loss wrappers)
    - stratified_split (patient-level; sklearn single-label; writes uid files)
    - BackpropagatableFeatureExtractor

Not ported (still available in ../reference/MMNN_STS/utils/utils.py if needed):
    - S3Open, loadWeights, LossTracker, MultiModalGradCAM, add_gradcam, Normalize,
      FeatureExtractor (hook-based), and the collate_fn* helpers.
"""

import logging
import os

import numpy as np
import torch
import torch.nn as nn
import yaml

logger = logging.getLogger(__name__)


def load_config(path):
    """Load a YAML config file into a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def criterion(loss_func, preds, labels, device):
    return loss_func(preds, labels).to(device)


def surv_criterion(loss_func, preds, events, durations, device):
    """Sum a per-target survival loss over the target dimension.

    Accepts both (N,) single-target and (N, C) multi-target predictions.
    """
    if preds.dim() == 1:
        return loss_func(preds, events, durations).to(device)
    losses = 0
    for i in range(preds.shape[1]):
        losses += loss_func(preds[:, i], events[:, i], durations[:, i]).to(device)
    return losses


def save_model(model, model_dir):
    """Save model weights without mutating the model's device.

    Weights are copied to CPU for saving, so a GPU-resident model stays on the
    GPU and training can continue normally afterwards.
    """
    logger.info("Saving the model.")
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, "model.pth")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, path)


def load_uids(path):
    """Load patient UIDs from a text file, one UID per line (returned as strings).

    Kept as strings because patient IDs (MRN / accession numbers) are identifiers,
    not numbers, and may be alphanumeric.
    """
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def stratified_split(patient_ids, labels, val_frac=0.15, test_frac=0.15, seed=42, save_dir=None):
    """Patient-level stratified split on a single binary label.

    Splitting by *patient* (not scan or nodule) prevents leakage. Falls back to a
    random split when a class has too few samples to stratify.

    If `save_dir` is given, the three splits are written as
    train_uids.txt / val_uids.txt / test_uids.txt (the paths used in config.yaml).
    """
    from sklearn.model_selection import train_test_split

    patient_ids = np.asarray(patient_ids)
    labels = np.asarray(labels)

    def _split(a, b, test_size, stratify):
        try:
            return train_test_split(a, b, test_size=test_size, stratify=stratify, random_state=seed)
        except ValueError:
            # not enough samples in a class to stratify -> fall back to random
            return train_test_split(a, b, test_size=test_size, random_state=seed)

    # 1) hold out the test set
    train_ids, test_ids, train_lab, _ = _split(patient_ids, labels, test_frac, labels)
    # 2) split the remainder into train / val
    val_frac_of_train = val_frac / (1 - test_frac)
    train_ids, val_ids, _, _ = _split(train_ids, train_lab, val_frac_of_train, train_lab)

    train_ids, val_ids, test_ids = train_ids.tolist(), val_ids.tolist(), test_ids.tolist()

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        for name, ids in (("train_uids.txt", train_ids),
                          ("val_uids.txt", val_ids),
                          ("test_uids.txt", test_ids)):
            with open(os.path.join(save_dir, name), "w") as f:
                f.write("\n".join(str(x) for x in ids))

    return train_ids, val_ids, test_ids


class BackpropagatableFeatureExtractor(nn.Module):
    """Extract a module's `.features` output while keeping the graph for training.

    Assumes the wrapped model exposes `.backbone` and `.features` (as in MMNN_STS).
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        x = self.model.backbone(x)
        return self.model.features(x)
