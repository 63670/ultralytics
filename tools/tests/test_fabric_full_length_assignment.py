"""Verify full-length assignment across feature scales and unchanged inference layers."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG_DICT, YAML
from ultralytics.utils.tal import FullLengthTaskAlignedAssigner, TaskAlignedAssigner

CONFIGS = Path(__file__).resolve().parents[2] / "ultralytics/cfg/models/v8"
BASELINE = CONFIGS / "yolov8n-fabric-cell-detail.yaml"
CANDIDATE = CONFIGS / "yolov8n-fabric-full-length-cell-detail.yaml"


class FabricFullLengthAssignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_long_box_uses_centers_at_scales_that_can_reach_both_ends(self):
        assigner = FullLengthTaskAlignedAssigner(topk=3, num_classes=1, reg_max=16)
        points = torch.tensor([[200.0, 10.0], [200.0, 10.0], [120.0, 10.0], [80.0, 10.0], [300.0, 10.0]])
        strides = torch.tensor([[8.0], [16.0], [16.0], [32.0], [32.0]])
        labels = torch.zeros(1, 1, 1)
        valid = torch.ones_like(labels, dtype=torch.bool)
        scores = torch.tensor([0.99, 0.8, 0.98, 0.97, 0.7]).reshape(1, -1, 1)
        expected = torch.tensor([[False, True, False, False, True]])
        truth = torch.tensor([[[0.0, 5.0, 400.0, 15.0]]])

        for point_order, box_order in (([0, 1], [0, 1, 2, 3]), ([1, 0], [1, 0, 3, 2])):
            gt = truth[..., box_order]
            predictions = gt.expand(-1, len(points), -1)
            positives = assigner(scores, predictions, points[:, point_order], labels, gt, valid, anchor_strides=strides)[3]
            torch.testing.assert_close(positives, expected)

    def test_fallback_when_the_grid_has_no_suitable_center(self):
        assigner = FullLengthTaskAlignedAssigner(topk=2, num_classes=1, reg_max=16)
        native = TaskAlignedAssigner(topk=2, num_classes=1)
        points = torch.tensor([[80.0, 10.0], [200.0, 10.0]])
        valid = torch.ones(1, 1, 1, dtype=torch.bool)
        long_box = torch.tensor([[[0.0, 5.0, 400.0, 15.0]]])
        short_box = torch.tensor([[[60.0, 0.0, 100.0, 30.0]]])
        p3_only = torch.full((2, 1), 8.0)

        for box in (long_box, short_box):
            expected = native.select_candidates_in_gts(points, box, valid)
            actual = assigner.select_candidates_in_gts(points, box, valid, anchor_strides=p3_only)
            torch.testing.assert_close(actual, expected)

        strides = torch.tensor([[32.0], [8.0]])
        actual = assigner.select_candidates_in_gts(points, long_box, valid, anchor_strides=strides)
        torch.testing.assert_close(actual, torch.tensor([[[True, False]]]))

    def test_config_changes_assignment_only_and_trains(self):
        candidate_cfg = YAML.load(CANDIDATE)
        self.assertIs(candidate_cfg.pop("full_length_assignment"), True)
        self.assertEqual(candidate_cfg, YAML.load(BASELINE))
        reference = DetectionModel(str(BASELINE), verbose=False).eval()
        model = DetectionModel(str(CANDIDATE), verbose=False).eval()
        model.load(reference, verbose=False)
        image = torch.rand(2, 3, 128, 160)
        with torch.no_grad():
            torch.testing.assert_close(model(image)[0], reference(image)[0], rtol=0, atol=0)

        model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
        model.train()
        batch = {
            "img": image,
            "batch_idx": torch.tensor([0.0, 1.0]),
            "cls": torch.tensor([[0.0], [1.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.8, 0.07], [0.5, 0.5, 0.06, 0.8]]),
        }
        loss, _ = model(batch)
        self.assertIsInstance(model.criterion.assigner, FullLengthTaskAlignedAssigner)
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        gradient = model.model[0].conv.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
