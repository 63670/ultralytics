"""Check timing accounting and input validation without requiring CUDA or model downloads."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.benchmark_torch_fps import count_forward_flops, digest, image_files, measure, parse_args


class FakeCuda:
    def __init__(self):
        self.clock = 0.0
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1

    def Event(self, enable_timing):
        assert enable_timing
        cuda = self

        class Event:
            def record(self):
                self.value = cuda.clock

            def elapsed_time(self, other):
                return other.value - self.value

        return Event()


class FakeTorch:
    def __init__(self):
        self.cuda = FakeCuda()
        self.inference = False

    @contextlib.contextmanager
    def inference_mode(self):
        self.inference = True
        try:
            yield
        finally:
            self.inference = False


class TorchFpsTests(unittest.TestCase):
    def test_warmup_excluded_and_inputs_cycled_in_inference_mode(self):
        torch = FakeTorch()
        seen = []

        def forward(duration):
            self.assertTrue(torch.inference)
            seen.append(duration)
            torch.cuda.clock += duration

        result = measure(forward, [2.0, 4.0], warmup=5, iterations=4, repeat=3, torch=torch)
        self.assertEqual(seen, [2.0, 4.0] * 8 + [2.0])
        self.assertEqual(result["timed_forwards"], 12)
        self.assertEqual(result["round_mean_ms"], [3.0, 3.0, 3.0])
        self.assertAlmostEqual(result["fps"], 1000 / 3)
        self.assertEqual(torch.cuda.syncs, 4)
        self.assertFalse(torch.inference)

    def test_nonpositive_or_nonfinite_timing_rejected(self):
        for duration in (0, float("nan"), float("inf")):
            torch = FakeTorch()

            def forward(_):
                torch.cuda.clock += duration

            with self.subTest(duration=duration), self.assertRaises(RuntimeError):
                measure(forward, [0], 0, 1, 1, torch)

    def test_missing_inputs_or_invalid_counts_rejected(self):
        for batches, warmup, iterations, repeat in (([], 1, 1, 1), ([0], -1, 1, 1), ([0], 0, 0, 1)):
            with self.assertRaises(ValueError):
                measure(lambda _: None, batches, warmup, iterations, repeat, FakeTorch())

    def test_cpu_timing_uses_wall_clock_without_cuda(self):
        torch = FakeTorch()
        with patch("scripts.benchmark_torch_fps.perf_counter", side_effect=[0.0, 0.004]):
            result = measure(lambda _: None, [0], 1, 2, 1, torch, cuda=False)
        self.assertEqual(result["mean_ms"], 2.0)
        self.assertEqual(result["fps"], 500.0)
        self.assertEqual(torch.cuda.syncs, 0)

    def test_flops_average_counts_across_inputs(self):
        try:
            import torch
            from torch.utils.flop_counter import FlopCounterMode  # noqa: F401
        except ImportError:
            self.skipTest("Requires PyTorch's FLOP counter")
        layer = torch.nn.Conv2d(3, 2, 1, bias=False).eval()
        batches = [torch.ones(1, 3, 4, 4), torch.ones(1, 3, 8, 8)]
        expected = 2 * 3 * 2 * (4 * 4 + 8 * 8) / 2
        self.assertEqual(count_forward_flops(layer, layer, batches, torch), expected)

    def test_unregistered_convolution_is_counted_from_executed_layer(self):
        try:
            import torch
            from torch.utils.flop_counter import flop_registry
        except ImportError:
            self.skipTest("Requires PyTorch's FLOP counter")
        layer = torch.nn.Conv2d(4, 8, 3, groups=2, bias=False).eval()
        image = torch.ones(1, 4, 10, 10)
        expected = 2 * 8 * 8 * 8 * 2 * 3 * 3
        with patch.dict(flop_registry, {}, clear=True):
            self.assertEqual(count_forward_flops(layer, layer, [image], torch), expected)
        self.assertTrue(layer.weight.requires_grad)
        self.assertFalse(layer._forward_hooks)

    def test_attention_counts_projections_and_both_attention_products(self):
        try:
            import torch
            from torch.utils.flop_counter import FlopCounterMode  # noqa: F401
        except ImportError:
            self.skipTest("Requires PyTorch's FLOP counter")
        layer = torch.nn.MultiheadAttention(16, 2, batch_first=True).eval()
        tokens = torch.ones(1, 8, 16)
        expected = 4 * 2 * 8 * 16 * 16 + 2 * 2 * 8 * 8 * 16
        fastpath = torch.backends.mha.get_fastpath_enabled()

        def forward(x):
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertFalse(layer.in_proj_weight.requires_grad)
            return layer(x, x, x, need_weights=False)

        self.assertEqual(count_forward_flops(layer, forward, [tokens], torch), expected)
        self.assertEqual(torch.backends.mha.get_fastpath_enabled(), fastpath)
        self.assertTrue(layer.in_proj_weight.requires_grad)

    def test_images_have_deterministic_order_and_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("b.jpg", "a.png", "c.JPG", "labels.txt"):
                (root / name).write_bytes(b"test")
            self.assertEqual([p.name for p in image_files(root, 2)], ["a.png", "b.jpg"])
            self.assertEqual(digest(root / "a.png"), digest(root / "b.jpg"))

    def test_protocol_defaults_and_argument_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "weights.pt"
            checkpoint.touch()
            base = ["--weights", str(checkpoint), "--images", str(root)]
            args = parse_args(base)
            self.assertEqual((args.imgsz, args.warmup, args.iterations, args.repeat), (640, 50, 200, 5))
            self.assertTrue(args.fuse)
            self.assertFalse(parse_args(base + ["--no-fuse"]).fuse)
            for extra in (["--warmup", "-1"], ["--backend", "mmdet"], ["--output", str(checkpoint)]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(base + extra)


if __name__ == "__main__":
    unittest.main()
