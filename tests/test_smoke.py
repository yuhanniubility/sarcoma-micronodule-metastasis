"""
Smoke and regression tests for the sarcoma-micronodule-metastasis scaffold.

Run from the repository root:
    python -m unittest discover -s tests -v

These tests use tiny random tensors and dummy encoder/aggregator stand-ins, so they
do not need patient data. They verify mathematical correctness and guard against
regressions in losses, gradient blending, multimodal fusion, CT pipeline masking,
patient-level splitting, and config loading.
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
    aggregate_patient_labels,
    load_config,
    load_uids,
    save_model,
    stratified_split,
    surv_criterion,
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
    """2-arg stand-in for temporal aggregation: (B,T,F) + (B,T) -> (B,F)."""

    def __init__(self, out_dim=16):
        super().__init__()
        self.out_dim = out_dim
        self.proj = nn.Linear(out_dim + 1, out_dim)

    def forward(self, embeddings, time_deltas):
        b, t, _ = embeddings.shape
        delta = time_deltas.unsqueeze(-1).expand(b, t, 1)
        z = torch.cat([embeddings, delta], dim=-1)
        z = self.proj(z)
        return z.mean(dim=1)


class _MaskedDummyAggregator(nn.Module):
    """Mask-aware stand-in for variable-length temporal aggregation."""

    def __init__(self, out_dim=16):
        super().__init__()
        self.proj = nn.Linear(out_dim + 1, out_dim)

    def forward(self, embeddings, time_deltas, mask=None):
        z = self.proj(torch.cat([embeddings, time_deltas.unsqueeze(-1)], dim=-1))
        if mask is None:
            return z.mean(dim=1)
        weights = mask.to(z.dtype).unsqueeze(-1)
        return (z * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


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

    def test_integer_and_1d_labels_accepted(self):
        x = torch.randn(4, 1)
        y_2d = torch.tensor([[1], [0], [1], [0]], dtype=torch.long)
        y_1d = torch.tensor([1, 0, 1, 0], dtype=torch.long)
        val_2d = focal_binary_cross_entropy(x, y_2d)
        val_1d = focal_binary_cross_entropy(x, y_1d)
        self.assertTrue(torch.isfinite(val_2d))
        self.assertAlmostEqual(float(val_2d), float(val_1d), places=6)

    def test_incompatible_shapes_same_numel_rejected(self):
        logits = torch.randn(4, 3)
        scrambled_targets = torch.zeros(3, 4)
        with self.assertRaises(ValueError):
            MultilabelBCEWithLogitsLoss(logits, scrambled_targets)

    def test_negative_gamma_rejected(self):
        with self.assertRaises(ValueError):
            focal_binary_cross_entropy(torch.randn(4, 1), torch.zeros(4, 1), gamma=-1.0)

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
    def test_clinical_mlp_batches_and_default_single_logit(self):
        m_default = ClinicalMLP(in_channels=len(CLINICAL_PREDICTORS), feature_channels=12)
        self.assertEqual(tuple(m_default(torch.randn(4, len(CLINICAL_PREDICTORS))).shape), (4, 1))

        m = ClinicalMLP(in_channels=len(CLINICAL_PREDICTORS), out_channels=2, feature_channels=12)
        for b in (1, 4, 8):
            out = m(torch.randn(b, len(CLINICAL_PREDICTORS)))
            self.assertEqual(tuple(out.shape), (b, 2))

    def test_multimodal_train_step_no_unused_parameters(self):
        torch.manual_seed(0)
        image_model = CTImagePipeline(_DummyEncoder(16), _DummyAggregator(16))
        model = MultiModalModel(
            image_model,
            ClinicalMLP(len(CLINICAL_PREDICTORS), 1, 12),
            image_dim=16,
            clinical_dim=12,
            num_features=32,
            num_outputs=NUM_OUTPUTS,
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
        # Every trainable parameter must receive a gradient (DDP safety).
        self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))

    def test_multimodal_blend_heads(self):
        image_model = CTImagePipeline(_DummyEncoder(16), _DummyAggregator(16))
        clin = ClinicalMLP(len(CLINICAL_PREDICTORS), 1, 12)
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

    def test_pipeline_single_timepoint_and_5d_shortcut(self):
        pipe = CTImagePipeline(_DummyEncoder(16), _DummyAggregator(16))
        x_6d = {"crops": torch.randn(2, 1, 1, 2, 2, 2), "time_deltas": torch.zeros(2, 1)}
        self.assertEqual(tuple(pipe(x_6d).shape), (2, 16))
        # Option b fallback / baseline status (T=1): 5D crops and omitted time_deltas
        raw_5d = torch.randn(2, 1, 2, 2, 2)
        self.assertTrue(torch.allclose(pipe({"crops": raw_5d}), pipe(raw_5d), atol=1e-6))

    def test_pipeline_variable_length_masking(self):
        torch.manual_seed(7)
        pipe = CTImagePipeline(_DummyEncoder(16), _MaskedDummyAggregator(16))
        pipe.eval()
        real_crops = torch.randn(2, 2, 1, 2, 2, 2)
        pad_a = torch.zeros(2, 1, 1, 2, 2, 2)
        pad_b = torch.full((2, 1, 1, 2, 2, 2), 999.0)
        deltas = torch.tensor([[0.0, 90.0, 0.0], [0.0, 180.0, 0.0]])
        mask = torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=torch.bool)

        out_a = pipe({"crops": torch.cat([real_crops, pad_a], dim=1), "time_deltas": deltas, "mask": mask})
        out_b = pipe({"crops": torch.cat([real_crops, pad_b], dim=1), "time_deltas": deltas, "mask": mask})
        # Arbitrary garbage in masked-out padded scan slots must not affect aggregated features.
        self.assertTrue(torch.allclose(out_a, out_b, atol=1e-6))

    def test_pipeline_rejects_bad_shapes(self):
        pipe = CTImagePipeline(_DummyEncoder(16), _DummyAggregator(16))
        with self.assertRaises(ValueError):
            pipe({"crops": torch.randn(2, 2, 2, 2), "time_deltas": torch.zeros(2, 1)})
        with self.assertRaises(ValueError):
            pipe({"crops": torch.randn(2, 2, 1, 2, 2, 2)})  # T > 1 without time_deltas
        with self.assertRaises(ValueError):
            pipe({"crops": torch.randn(2, 3, 1, 2, 2, 2), "time_deltas": torch.zeros(2, 2)})


class TestUtility(unittest.TestCase):
    def test_stratified_split_balanced(self):
        tr, va, te = stratified_split(list(range(100)), [i % 2 for i in range(100)])
        self.assertEqual(len(tr) + len(va) + len(te), 100)
        self.assertTrue(set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te))

    def test_stratified_split_imbalanced_falls_back(self):
        tr, va, te = stratified_split(list(range(50)), [0] * 48 + [1, 1])
        self.assertEqual(len(tr) + len(va) + len(te), 50)

    def test_stratified_split_rejects_duplicate_patient_ids_until_aggregated(self):
        nodule_pids = ["MRN1", "MRN1", "MRN2", "MRN3", "MRN4", "MRN5", "MRN6", "MRN7", "MRN8", "MRN9"]
        nodule_labels = [0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
        with self.assertRaises(ValueError):
            stratified_split(nodule_pids, nodule_labels)

        unique_pids, unique_labels = aggregate_patient_labels(nodule_pids, nodule_labels)
        self.assertEqual(unique_pids[0], "MRN1")
        self.assertEqual(unique_labels[0], 1)  # MRN1 had one benign (0) and one progressed (1) nodule
        tr, va, te = stratified_split(unique_pids, unique_labels)
        self.assertEqual(len(tr) + len(va) + len(te), len(unique_pids))

        with self.assertRaises(ValueError):
            aggregate_patient_labels(["MRN1", "MRN2"], [0, float("nan")])

    def test_stratified_split_string_ids_and_save(self):
        with tempfile.TemporaryDirectory() as d:
            tr, va, te = stratified_split(
                [f"MRN{i}" for i in range(40)], [i % 2 for i in range(40)], save_dir=d
            )
            self.assertEqual(len(tr) + len(va) + len(te), 40)
            self.assertEqual(sorted(os.listdir(d)), ["test_uids.txt", "train_uids.txt", "val_uids.txt"])

    def test_load_uids(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt") as f:
            f.write("A-1\n\n  B-2  \n")
            name = f.name
        try:
            self.assertEqual(load_uids(name), ["A-1", "B-2"])
        finally:
            os.remove(name)

    def test_save_model_supports_dir_and_pth_file(self):
        model = ClinicalMLP(len(CLINICAL_PREDICTORS), 1, 12)
        with tempfile.TemporaryDirectory() as d:
            target_dir = os.path.join(d, "a", "b", "c")
            save_model(model, target_dir)
            self.assertTrue(os.path.isfile(os.path.join(target_dir, "model.pth")))

            file_path = os.path.join(d, "checkpoints", "best_model.pth")
            save_model(model, file_path)
            self.assertTrue(os.path.isfile(file_path))

    def test_surv_criterion_single_logit_2d_with_1d_targets(self):
        def dummy_surv_loss(log_h, events, durations):
            self.assertEqual(log_h.shape, events.shape)
            self.assertEqual(log_h.shape, durations.shape)
            return (log_h.pow(2) + events.float() + durations.float()).mean()

        preds_2d = torch.randn(6, 1)
        events_1d = torch.tensor([1, 0, 1, 0, 0, 1])
        durations_1d = torch.tensor([100.0, 200.0, 150.0, 365.0, 180.0, 90.0])
        loss = surv_criterion(dummy_surv_loss, preds_2d, events_1d, durations_1d, preds_2d.device)
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_load_config(self):
        path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
        cfg = load_config(path)
        self.assertIn("Targets", cfg)
        self.assertEqual(cfg["Targets"]["num_outputs"], 1)


class TestGradientBlender(unittest.TestCase):
    def test_compute_loss_weighted_sum_not_divided_by_num_heads(self):
        gb = GradientBlender(
            lambda p, t: focal_binary_cross_entropy(p, t, reduction="none"),
            survival=False,
            reduction="mean",
        )
        # All 3 heads output identical predictions -> combined loss with uniform weights
        # [1/3, 1/3, 1/3] must equal the single-head mean loss (not 1/3 of it!).
        single_head = torch.randn(8, 1)
        preds = torch.stack([single_head, single_head.clone(), single_head.clone()], dim=0)
        targets = (torch.rand(8, 1) > 0.5).float()
        blended = gb.computeLoss(preds, targets)
        expected = focal_binary_cross_entropy(single_head, targets, reduction="mean")
        self.assertAlmostEqual(float(blended), float(expected), places=6)

    def test_normalize_scale_invariant_and_clamps_negatives(self):
        gb = GradientBlender(lambda p, t: (p - t).pow(2), survival=False)
        w = gb.normalize(torch.tensor([300.0, 100.0, -50.0]))
        self.assertTrue(torch.allclose(w, torch.tensor([0.75, 0.25, 0.0]), atol=1e-6))

        w_all_neg = gb.normalize(torch.tensor([-10.0, -2.0, 0.0]))
        self.assertTrue(torch.allclose(w_all_neg, torch.tensor([1 / 3, 1 / 3, 1 / 3]), atol=1e-6))

    def test_update_weights_records_history_and_detaches_graph(self):
        gb = GradientBlender(
            lambda p, t: focal_binary_cross_entropy(p, t, reduction="none"),
            survival=False,
            reduction="mean",
        )
        train_p1 = torch.randn(3, 8, 1, requires_grad=True)
        val_p1 = torch.randn(3, 6, 1, requires_grad=True)
        train_y = torch.randint(0, 2, (8, 1)).float()
        val_y = torch.randint(0, 2, (6, 1)).float()

        gb.updateWeights(train_p1, train_y, val_p1, val_y)
        self.assertFalse(gb.lvn.requires_grad)
        self.assertFalse(gb.ltn.requires_grad)

        train_p2 = (train_p1 * 0.8).detach().requires_grad_(True)
        val_p2 = (val_p1 * 0.5).detach().requires_grad_(True)
        gb.updateWeights(train_p2, train_y, val_p2, val_y)
        self.assertGreaterEqual(len(gb.history), 2)
        self.assertAlmostEqual(float(gb.weights.sum()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
