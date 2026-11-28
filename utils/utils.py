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
import math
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


def criterion(loss_func, preds, labels, device=None):
    target_device = preds.device if device is None else device
    labels = torch.as_tensor(labels, device=preds.device)
    return loss_func(preds, labels).to(target_device)


def surv_criterion(loss_func, preds, events, durations, device=None):
    """Sum a per-target survival loss over the target dimension.

    Accepts (N,) single-target, (N, 1) single-logit network output paired with
    1D (N,) or 2D (N, 1) survival targets, and (N, C) multi-target predictions.
    """
    target_device = preds.device if device is None else device
    events = torch.as_tensor(events, device=preds.device)
    durations = torch.as_tensor(durations, device=preds.device)

    if preds.dim() == 1:
        return loss_func(preds, events.reshape(-1), durations.reshape(-1)).to(target_device)
    if preds.dim() == 2 and preds.shape[1] == 1 and events.dim() == 1:
        return loss_func(preds[:, 0], events, durations).to(target_device)
    if preds.shape[1] == 0:
        raise ValueError("preds must have at least one target column.")

    losses = None
    for i in range(preds.shape[1]):
        col_loss = loss_func(preds[:, i], events[:, i], durations[:, i]).to(target_device)
        losses = col_loss if losses is None else losses + col_loss
    return losses


def save_model(model, model_dir, filename="model.pth"):
    """Save model weights without mutating the model's device.

    `model_dir` may be either a target directory (weights saved to `<model_dir>/<filename>`)
    or a full file path ending in `.pth` / `.pt` (e.g. `checkpoints/best_model.pth`).
    Weights are copied to CPU for saving so GPU training can continue uninterrupted.
    """
    logger.info("Saving the model.")
    if str(model_dir).endswith((".pth", ".pt")):
        path = str(model_dir)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
    else:
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, filename)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, path)


def load_uids(path):
    """Load patient UIDs from a text file, one UID per line (returned as strings).

    Kept as strings because patient IDs (MRN / accession numbers) are identifiers,
    not numbers, and may be alphanumeric.
    """
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def aggregate_patient_labels(patient_ids, nodule_labels):
    """Aggregate nodule-level binary labels to unique patient-level labels (max/any).

    Because one patient may contribute multiple micronodules with different outcomes,
    patient-level stratified splitting requires one label per unique patient
    (1 if the patient has at least one progressed micronodule, else 0).
    """
    if len(patient_ids) != len(nodule_labels):
        raise ValueError("patient_ids and nodule_labels must have the same length.")
    key_to_orig_id = {}
    key_to_label = {}
    for pid, lab in zip(patient_ids, nodule_labels):
        if isinstance(lab, torch.Tensor):
            lab = lab.item()
        if lab is None or (isinstance(lab, float) and math.isnan(lab)):
            raise ValueError("nodule_labels contains missing/NaN values; resolve or filter before splitting.")
        if lab not in (0, 1, False, True):
            raise ValueError(f"Binary nodule_labels must be 0 or 1, got {lab!r}.")
        key = str(pid).strip()
        if not key:
            raise ValueError("patient_ids must not contain empty identifiers.")
        if key not in key_to_orig_id:
            key_to_orig_id[key] = pid.strip() if isinstance(pid, str) else pid
        key_to_label[key] = max(key_to_label.get(key, 0), int(lab))
    unique_ids = [key_to_orig_id[k] for k in key_to_orig_id]
    unique_labels = [key_to_label[k] for k in key_to_orig_id]
    return unique_ids, unique_labels


def stratified_split(patient_ids, labels, val_frac=0.15, test_frac=0.15, seed=42, save_dir=None):
    """Patient-level stratified split on a single binary label.

    Splitting by *patient* (not scan or nodule) prevents leakage. Requires unique
    `patient_ids` (use `aggregate_patient_labels` first if starting from a nodule table).
    Falls back to a random split when a class has too few samples to stratify.

    If `save_dir` is given, the three splits are written as
    train_uids.txt / val_uids.txt / test_uids.txt (the paths used in config.yaml).
    """
    from sklearn.model_selection import train_test_split

    if len(patient_ids) != len(labels):
        raise ValueError("patient_ids and labels must have the same length.")
    if len(patient_ids) == 0:
        raise ValueError("patient_ids must not be empty.")
    if not (0.0 < val_frac < 1.0 and 0.0 < test_frac < 1.0 and (val_frac + test_frac) < 1.0):
        raise ValueError(
            f"val_frac ({val_frac}) and test_frac ({test_frac}) must be in (0, 1) and sum to < 1."
        )

    id_strings = [str(x) for x in patient_ids]
    if len(set(id_strings)) != len(id_strings):
        raise ValueError(
            "Duplicate patient_ids detected in stratified_split. Aggregate nodule-level "
            "records to one entry per patient (see aggregate_patient_labels) before splitting "
            "to prevent patient-level data leakage."
        )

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
        for name, ids in (
            ("train_uids.txt", train_ids),
            ("val_uids.txt", val_ids),
            ("test_uids.txt", test_ids),
        ):
            with open(os.path.join(save_dir, name), "w", encoding="utf-8") as f:
                f.write("\n".join(str(x) for x in ids) + ("\n" if ids else ""))

    return train_ids, val_ids, test_ids


class BackpropagatableFeatureExtractor(nn.Module):
    """Extract a module's `.features` output while keeping the graph for training.

    Registers ONLY `.backbone` and `.features` (and NOT any standalone `.output_head`
    on the unimodal model), so `MultiModalModel` carries zero unused parameters and
    is safe under multi-GPU `DistributedDataParallel`.
    """

    def __init__(self, model):
        super().__init__()
        if not hasattr(model, "backbone") or not hasattr(model, "features"):
            raise ValueError(
                f"{type(model).__name__} must expose both `.backbone` and `.features` attributes."
            )
        self.backbone = model.backbone
        self.features = model.features

    def forward(self, x):
        x = self.backbone(x)
        return self.features(x)
