"""Check boundary-guided upsampling and its two top-down connections to DCC."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from ultralytics.nn.modules import BoundaryGuidedUpsample
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG_DICT

CONFIGS = Path(__file__).resolve().parents[2] / "ultralytics/cfg/models/v8"
DCC = CONFIGS / "yolov8n-fabric-directional-contrast.yaml"
DCC_BGU = CONFIGS / "yolov8n-fabric-directional-contrast-bgu.yaml"


class BoundaryGuidedUpsampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_constant_guide_and_local_contrast(self):
        module = BoundaryGuidedUpsample(2, 1).double()
        with torch.no_grad():
            module.score.weight.fill_(1.0)
        coarse = torch.arange(1, 13, dtype=torch.double).reshape(1, 2, 2, 3)
        lateral = torch.ones(1, 1, 4, 6, dtype=torch.double)
        base = F.interpolate(coarse, scale_factor=2, mode="nearest")
        torch.testing.assert_close(module([coarse, lateral]), base, atol=0, rtol=0)

        # At the corner the mean uses four valid samples, and at the adjacent interior site it uses nine.
        lateral[0, 0, 0, 0] += 1
        gain = module([coarse, lateral]) / base
        diff = torch.tensor([0.75, -1 / 6, -1 / 9], dtype=torch.double)
        torch.testing.assert_close(gain[0, :, [0, 0, 1], [0, 1, 1]], (1 + diff.tanh()).expand(2, 3))
        torch.testing.assert_close(gain[..., 2:, :], torch.ones_like(gain[..., 2:, :]))

    def test_dcc_checkpoint_and_both_gate_gradients(self):
        torch.manual_seed(0)
        base = DetectionModel(str(DCC), verbose=False).eval()
        model = DetectionModel(str(DCC_BGU), verbose=False).eval()
        layers = [(i, m.f) for i, m in enumerate(model.model) if isinstance(m, BoundaryGuidedUpsample)]
        self.assertEqual(layers, [(10, [-1, 6]), (13, [-1, 4])])
        self.assertEqual(sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters()), 192)
        model.load(base, verbose=False)
        images = torch.rand(2, 3, 128, 160)
        with torch.no_grad():
            torch.testing.assert_close(model(images)[0], base(images)[0], atol=0, rtol=0)

        model.train()
        model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
        batch = {
            "img": images,
            "batch_idx": torch.tensor([0.0, 1.0]),
            "cls": torch.tensor([[0.0], [1.0]]),
            "bboxes": torch.tensor([[0.5, 0.4, 0.6, 0.05], [0.4, 0.5, 0.05, 0.6]]),
        }
        loss, _ = model(batch)
        loss.sum().backward()
        for index in (10, 13):
            grad = model.model[index].score.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)
