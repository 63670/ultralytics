"""Check QDU interpolation, trainability, and its DCC detector integration."""

import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from ultralytics.nn.modules import QuadrantDifferenceUpsample
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import YAML

CONFIGS = Path(__file__).resolve().parents[2] / "ultralytics/cfg/models/v8"
DCC = CONFIGS / "yolov8n-fabric-directional-contrast.yaml"
COMBINATION = CONFIGS / "yolov8n-fabric-directional-contrast-qdu.yaml"


class FabricQuadrantDifferenceUpsampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_interpolation_and_boundary_replication(self):
        module = QuadrantDifferenceUpsample(2).double()
        coarse = torch.arange(30, dtype=torch.double).reshape(1, 2, 3, 5)
        torch.testing.assert_close(module(coarse), F.interpolate(coarse, scale_factor=2, mode="nearest"), atol=0, rtol=0)

        with torch.no_grad():
            module.edge_weight.fill_(3 / 16)
            module.diagonal_weight.fill_(1 / 16)
        expected = F.interpolate(coarse, scale_factor=2, mode="bilinear", align_corners=False)
        torch.testing.assert_close(module(coarse), expected)

        with torch.no_grad():
            module.edge_weight.copy_(torch.tensor([-0.125, 0.25], dtype=torch.double))
            module.diagonal_weight.copy_(torch.tensor([0.25, -0.125], dtype=torch.double))
        constant = torch.tensor([3, -2], dtype=torch.double).view(1, 2, 1, 1).expand_as(coarse)
        torch.testing.assert_close(module(constant), F.interpolate(constant, scale_factor=2, mode="nearest"))

    def test_both_coefficients_receive_gradients_at_initialization(self):
        module = QuadrantDifferenceUpsample(1)
        coarse = torch.arange(1.0, 10).reshape(1, 1, 3, 3)
        module(coarse)[0, 0, 3, 3].backward()
        torch.testing.assert_close(module.edge_weight.grad, torch.tensor([4.0]))
        torch.testing.assert_close(module.diagonal_weight.grad, torch.tensor([4.0]))

    def test_combination_replaces_only_upsampling_and_preserves_initial_predictions(self):
        reference_cfg, target_cfg = YAML.load(DCC), YAML.load(COMBINATION)
        for index in (0, 3):
            target_cfg["head"][index] = reference_cfg["head"][index]
        self.assertEqual(target_cfg, reference_cfg)

        reference = DetectionModel(str(DCC), verbose=False).eval()
        model = DetectionModel(str(COMBINATION), verbose=False).eval()
        layers = [(i, layer.channels) for i, layer in enumerate(model.model) if isinstance(layer, QuadrantDifferenceUpsample)]
        self.assertEqual(layers, [(10, 256), (13, 128)])
        self.assertEqual(sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in reference.parameters()), 768)

        torch.manual_seed(0)
        with torch.no_grad():
            for index in (4, 6):
                reference.model[index].project.weight.normal_(0, 0.1)
            model.load(reference, verbose=False)
            image = torch.rand(1, 3, 128, 160)
            torch.testing.assert_close(model(image)[0], reference(image)[0], atol=0, rtol=0)
