"""Forward timing and FLOP counting for the detector evaluator."""
from __future__ import annotations

import math
import statistics
import sys
from contextlib import ExitStack, nullcontext
from time import perf_counter

IMAGE_LIMIT = 32
WARMUP = 50
ITERATIONS = 200
REPEAT = 5


def build_backend(args, torch, device):
    """Return an eval-mode model, a preprocessing callable, and its timed forward callable."""
    if args.backend == "ultralytics":
        from ultralytics import YOLO

        model = YOLO(str(args.weights)).model.float().to(device).eval()
        if args.fuse:
            model.fuse(verbose=False)
        return model, lambda image: image, lambda image: model(image)

    if args.backend == "mmdet":
        from mmdet.apis import init_detector
        from mmdet.structures import DetDataSample

        model = init_detector(str(args.config), str(args.weights), device=str(device)).float().eval()
        if args.fuse:
            from mmcv.cnn import fuse_conv_bn

            model = fuse_conv_bn(model)

        def prepare(image):
            # MMDetection's image loader normally supplies BGR values on the 0..255 scale.
            sample = DetDataSample(metainfo={
                "img_shape": (args.imgsz, args.imgsz), "ori_shape": (args.imgsz, args.imgsz),
                "batch_input_shape": (args.imgsz, args.imgsz), "scale_factor": (1.0, 1.0),
            })
            batch = model.data_preprocessor({"inputs": [image[0, [2, 1, 0]] * 255.0],
                                             "data_samples": [sample]}, training=False)
            return batch["inputs"], batch["data_samples"]

        # For Faster R-CNN this includes RPN proposal selection required by the RoI head.
        return model, prepare, lambda batch: model(batch[0], batch[1], mode="tensor")

    sys.path.insert(0, str(args.repo.resolve()))
    from src.core import YAMLConfig

    num_classes = getattr(args, "num_classes", None)
    overrides = {"num_classes": num_classes} if num_classes is not None else {}
    cfg = YAMLConfig(str(args.config), resume=str(args.weights), **overrides)
    # The full checkpoint supplies backbone weights; avoid a separate ImageNet download.
    for value in cfg.yaml_cfg.values():
        if isinstance(value, dict) and "pretrained" in value:
            value["pretrained"] = False
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    state = checkpoint["ema"]["module"] if checkpoint.get("ema") is not None else checkpoint["model"]
    model = cfg.model
    model.load_state_dict(state, strict=True)
    model = model.float().to(device).eval()
    if args.fuse:
        model.deploy()
        model.to(device).eval()
    # Match the repository's deployment reference: Resize + RGB ToTensor, no postprocessor.
    return model, lambda image: image, lambda image: model(image)


def cache_images(paths, size, device, prepare, torch):
    import numpy as np
    from PIL import Image

    batches = []
    for path in paths:
        with Image.open(path) as image:
            array = np.array(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR),
                             dtype=np.float32, copy=True)
        rgb = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device).div_(255.0)
        batch = prepare(rgb)
        tensor = batch[0] if isinstance(batch, tuple) else batch
        if tuple(tensor.shape) != (1, 3, size, size):
            raise ValueError(f"Preprocessed input shape {tuple(tensor.shape)} does not match batch=1, 3x{size}x{size}.")
        batches.append(batch)
    return batches


def measure(forward, batches, warmup, iterations, repeat, torch, *, cuda=True):
    """Time complete forward calls with cached inputs and a device-appropriate timer."""
    if not batches or min(iterations, repeat) < 1 or warmup < 0:
        raise ValueError("Need inputs, positive iterations/repeat and non-negative warmup.")
    means = []
    cursor = 0
    with torch.inference_mode():
        for _ in range(warmup):
            forward(batches[cursor % len(batches)])
            cursor += 1
        if cuda:
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(repeat):
            if cuda:
                start.record()
            else:
                start_time = perf_counter()
            for _ in range(iterations):
                forward(batches[cursor % len(batches)])
                cursor += 1
            if cuda:
                end.record()
                torch.cuda.synchronize()
                elapsed_ms = start.elapsed_time(end)
            else:
                elapsed_ms = (perf_counter() - start_time) * 1000
            means.append(elapsed_ms / iterations)
    if not all(math.isfinite(value) and value > 0 for value in means):
        raise RuntimeError(f"Invalid timing report: {means}")
    mean = statistics.mean(means)
    return {"round_mean_ms": means, "mean_ms": mean, "std_of_round_means_ms": statistics.pstdev(means),
            "fps": 1000.0 / mean, "timed_forwards": iterations * repeat}


def count_forward_flops(model, forward, batches, torch):
    """Profile arithmetic separately from the optimized forwards timed for FPS."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    module_conv_flops = 0

    def count_convolution(module, _inputs, output):
        nonlocal module_conv_flops
        module_conv_flops += 2 * output.numel() * (module.weight.numel() // module.out_channels)

    mha = torch.backends.mha
    with torch.inference_mode(False), torch.no_grad(), sdpa_kernel(SDPBackend.MATH), ExitStack() as restore:
        restore.callback(mha.set_fastpath_enabled, mha.get_fastpath_enabled())
        mha.set_fastpath_enabled(False)
        # PyTorch 2.4's ModuleTracker tries to attach backward hooks to grad-enabled parameter views.
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.requires_grad_(False)
                restore.callback(parameter.requires_grad_, True)
        for module in model.modules():
            if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
                restore.callback(module.register_forward_hook(count_convolution).remove)

        with FlopCounterMode(display=False) as counter:
            for batch in batches:
                forward(batch)

    # Some fused backend convolution ops are missing from older PyTorch registries.
    conv_names = {
        "convolution", "_convolution", "cudnn_convolution", "convolution_overrideable",
        "conv1d", "conv2d", "conv3d", "mkldnn_convolution", "_slow_conv2d_forward",
    }
    operations = counter.get_flop_counts().get("Global", {})
    counted_conv_flops = sum(flops for op, flops in operations.items() if op.__name__ in conv_names)
    total = counter.get_total_flops() + max(0, module_conv_flops - counted_conv_flops)
    if total <= 0:
        raise ValueError("The profiler did not count any forward FLOPs.")
    return total / len(batches)


def benchmark_forward(args, paths, *, count_flops=False):
    """Benchmark fused or deployed FP32 forwards on a fixed image sample."""
    import torch

    cuda = args.device != "cpu"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("This protocol requires CUDA. Run it in the RTX 3090 environment.")
    device = torch.device("cuda", int(args.device)) if cuda else torch.device("cpu")
    backends = torch.backends
    with torch.cuda.device(device) if cuda else nullcontext():
        if cuda:
            previous = (backends.cuda.matmul.allow_tf32, backends.cudnn.allow_tf32, backends.cudnn.benchmark)
            backends.cuda.matmul.allow_tf32 = backends.cudnn.allow_tf32 = backends.cudnn.benchmark = False
        try:
            model, prepare, forward = build_backend(args, torch, device)
            # Ordinary tensors keep dispatcher operators visible during the separate FLOP pass.
            with torch.no_grad():
                batches = cache_images(paths, args.imgsz, device, prepare, torch)
            result = measure(forward, batches, args.warmup, args.iterations, args.repeat, torch, cuda=cuda)
            result["parameters_after_conversion"] = sum(parameter.numel() for parameter in model.parameters())
            result["device_name"] = (
                torch.cuda.get_device_name(device) if cuda else f"CPU ({torch.get_num_threads()} threads)"
            )
            if count_flops:
                try:
                    result["forward_flops"] = count_forward_flops(model, forward, batches, torch)
                except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as error:
                    result["flops_error"] = str(error)
        finally:
            if cuda:
                backends.cuda.matmul.allow_tf32, backends.cudnn.allow_tf32, backends.cudnn.benchmark = previous
    return result
