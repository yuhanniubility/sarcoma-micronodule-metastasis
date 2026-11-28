"""
Smoke tests for the sarcoma-micronodule-metastasis scaffold.

Run from the repository root:
    python -m unittest discover -s tests -v

These tests use tiny random tensors and a dummy encoder/aggregator, so they do
not need patient data. They guard against regressions in the reusable pieces
(losses, fusion, pipeline, splitting, config).
"""

import os
import sys
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

# make the repo root importable when running from tests/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.constants import CLINICAL_PREDICTORS, NUM_OUTPUTS  # noqa: E402
from losses.gradient_blender import GradientBlender  # noqa: E402
from losses.losses import (  # noqa: E402
    MultilabelBCEWithLogitsLoss,
    focal_binary_cross_entropy,
)
from models.ct_pipeline import CTImagePipeline  # noqa: E402
from models.mlp import ClinicalMLP  # noqa: E402
from models.multimodal import MultiModalModel  # noqa: E402
from utils.utils import (  # noqa: E402
    load_config,
    load_uids,
    save_model,
    stratified_split,
)


class _DummyEncoder(nn.Module):
    """Stand-in for the CT encoder: (N, C, D, H, W) -> (N, F)."""

    def __init__(self, out_dim=16):
        super().__init__()
        self.out_dim = out_dim
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(2 * 2 * 2, out_dim))

    def forward(self, x):
        return self.net(x)


class _DummyAggregator(nn.Module):
    """Stand-in for temporal aggregation: (B,T,F) + (B,T) -> (B,F)."""

    def __init__(self, out_dim=16):
        super().__init__()
        self.out_dim = out_dim
        self.proj = nn.Linear(out_dim + 1, out_dim)

    def forward(self, embeddings, time_deltas):
        b, t, f = embeddings.shape
        delta = time_deltas.unsqueeze(-1).expand(b, t, 1)
        z = torch.cat([embeddings, delta], dim=-1)
        z = self.proj(z)
        return z.mean(dim=1)


class TestLosses(unittest.TestCase):
    def test_multilabel_matches_torch(self):
        x = torch.randn(6, 2)
        y = (torch.rand(6, 2) > 0.5).float()
        self.assertAlmostEqual(
            float(F.binary_cross_entropy_with_logits(x, y)),
            float(MultilabelBCEWithLogitsLoss(x, y)),
            places=6,
        )

    def test_focal_gamma0_equals_bce(self):
        x = torch.randn(6, 1)
        y = (torch.rand(6, 1) > 0.5).float()
        self.assertAlmostEqual(
            float(F.binary_cross_entropy_with_logits(x, y)),
            float(focal_binary_cross_entropy(x, y, gamma=0.0)),
            places=6,
        )

    def test_integer_labels_accepted(self):
        x = torch.randn(4, 1)
        y = torch.tensor([[1], [0], [1], [0]], dtype=torch.long)
        val = focal_binary_cross_entropy(x, y)
        self.assertTrue(torch.isfinite(val))

    def test_pos_weight_accepted(self):
        x = torch.randn(4, 1)
        y = torch.tensor([[1], [0], [1], [0]], dtype=torch.float)
        w = torch.tensor([5.0])
        val = focal_binary_cross_entropy(x, y, pos_weight=w)
        self.assertTrue(torch.isfinite(val))

    def test_reductions(self):
        x = torch.randn(4, 2)
        y = (torch.rand(4, 2) > 0.5).float()
        for r in ("mean", "sum"):
            self.assertEqual(MultilabelBCEWithLogitsLoss(x, y, reduction=r).dim(), 0)
        self.assertEqual(MultilabelBCEWithLogitsLoss(x, y, reduction="none").shape, (4, 2))


class TestModels(unittest.TestCase):
    def test_clinical_mlp_batches(self):
        m = ClinicalMLP(in_channels=len(CLINICAL_PREDICTORS), out_channels=2, feature_channels=12)
        for b in (1, 4, 8):
            out = m(torch.randn(b, len(CLINICAL_PREDICTORS)))
            self.assertEqual(tuple(out.shape), (b, 2))

    def test_multimodal_train_step(self):
        torch.manual_seed(0)
        image_model = CTImagePipeline(_DummyEncoder(16), _DummyAggregator(16))
        model = MultiModalModel(
            image_model, ClinicalMLP(len(CLINICAL_PREDICTORS), 2, 12),
            image_dim=16, clinical_dim=12, num_features=32, num_outputs=NUM_OUTPUTS,
        )
        b = 8
        x = {
            "image": {"crops": torch.randn(b, 3, 1, 2, 2, 2), "time_deltas": torch.rand(b, 3)},
            "clinical": torch.randn(b, len(CLINICAL_PREDICTORS)),
        }
        y = (torch.rand(b, 1) > 0.5).float()
        out = model(x)
        self.assertEqual(tuple(out.shape), (b, NUM_OUTPUTS))
        loss = focal_binary_cross_entropy(out, y)
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_multimodal_blend_heads(self):
        image_model = CTImagePipeline(_DummyEncoder(16), _DummyAggregator(16))
        clin = ClinicalMLP(len(CLINICAL_PREDICTORS), 2, 12)
        m_no_blend = MultiModalModel(image_model, clin, 16, 12, 32, 1, blend=False)
        m_blend = MultiModalModel(image_model, clin, 16, 12, 32, 1, blend=True)
        self.assertFalse(hasattr(m_no_blend, "image_output_head"))
        self.assertTrue(hasattr(m_blend, "image_output_head"))


class TestPipeline(unittest.TestCase):
    def test_pipeline_shapes(self):
        pipe = CTImagePipeline(_DummyEncoder(16), _DummyAggregator(16))
        x = {"crops": torch.randn(4, 3, 1, 2, 2, 2), "time_deltas": torch.rand(4, 3)}
        emb = pipe.backbone(x)
        self.assertEqual(tuple(emb["embeddings"].shape), (4, 3, 16))
        feats = pipe.features(emb)
        self.assertEqual(tuple(feats.shape), (4, 16))

    def test_pipeline_single_timepoint(self):
        pipe = CTImagePipeline(_DummyEncoder(16), _DummyAggregator(16))
        x = {"crops": torch.randn(2, 1, 1, 2, 2, 2), "time_deltas": torch.zeros(2, 1)}
        self.assertEqual(tuple(pipe(x).shape), (2, 16))


class TestUtility(unittest.TestCase):
    def test_stratified_split_balanced(self):
        tr, va, te = stratified_split(list(range(100)), [i % 2 for i in range(100)])
        self.assertEqual(len(tr) + len(va) + len(te), 100)

    def test_stratified_split_imbalanced_falls_back(self):
        tr, va, te = stratified_split(list(range(50)), [0] * 48 + [1, 1])
        self.assertEqual(len(tr) + len(va) + len(te), 50)

    def test_stratified_split_string_ids_and_save(self):
        with tempfile.TemporaryDirectory() as d:
            tr, va, te = stratified_split(
                [f"MRN{i}" for i in range(40)], [i % 2 for i in range(40)], save_dir=d
            )
            self.assertEqual(len(tr) + len(va) + len(te), 40)
            self.assertEqual(sorted(os.listdir(d)), ["test_uids.txt", "train_uids.txt", "val_uids.txt"])

    def test_load_uids(self):
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as f:
            f.write("A-1\n\n  B-2  \n")
            name = f.name
        try:
            self.assertEqual(load_uids(name), ["A-1", "B-2"])
        finally:
            os.remove(name)

    def test_save_model_creates_dir(self):
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "a", "b", "c")
            save_model(ClinicalMLP(len(CLINICAL_PREDICTORS), 2, 12), target)
            self.assertTrue(os.path.exists(os.path.join(target, "model.pth")))

    def test_load_config(self):
        path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
        cfg = load_config(path)
        self.assertIn("Targets", cfg)
        self.assertEqual(cfg["Targets"]["num_outputs"], 1)


class TestGradientBlender(unittest.TestCase):
    def test_compute_loss(self):
        gb = GradientBlender(
            lambda p, t: focal_binary_cross_entropy(p, t, reduction="none"),
            survival=False, reduction="mean",
        )
        preds = torch.randn(3, 8, 1)
        targets = (torch.rand(8, 1) > 0.5).float()
        loss = gb.computeLoss(preds, targets)
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main(verbosity=2)
