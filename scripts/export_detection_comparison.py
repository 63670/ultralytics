#!/usr/bin/env python3
"""Export original YOLO annotations and native detector predictions with one drawing style."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
COLORS = ("#ff4444", "#0099ff", "#00bb66", "#b455e8", "#ff9500", "#e837ab", "#19b8b8", "#859b00", "#6d541d")
ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "runs" / "detection-results"
SPLITS = ("train", "val", "test")
BACKENDS = ("ultralytics", "mmdet", "rtdetrv2")


def model_backend(weights: Path, config: Path | None, repo: Path | None) -> str:
    """Infer the framework using the checkpoint format and its run files."""
    if config:
        if config.suffix.lower() == ".py":
            return "mmdet"
        if config.suffix.lower() in (".yml", ".yaml"):
            return "rtdetrv2"
    if weights.suffix.lower() == ".pt":
        return "ultralytics"
    if weights.suffix.lower() == ".pth":
        parts = {part.casefold() for part in weights.absolute().parts}
        if weights.name.startswith("best_coco_bbox_mAP_") or "work_dirs" in parts:
            return "mmdet"
        if repo or "rtdetrv2_pytorch" in parts or any(part.startswith("rtdetrv2_") for part in parts):
            return "rtdetrv2"
        candidates = {path.suffix for path in weights.parent.iterdir() if path.is_file()}
        if ".py" in candidates and not candidates.intersection({".yml", ".yaml"}):
            return "mmdet"
        if ".py" not in candidates and candidates.intersection({".yml", ".yaml"}):
            return "rtdetrv2"
    raise ValueError(f"Cannot identify the model backend for {weights}. Pass --backend or --config.")


def model_config(weights: Path, backend: str, repo: Path | None) -> Path:
    """Prefer the configuration stored with the training checkpoint."""
    suffixes = (".py",) if backend == "mmdet" else (".yaml", ".yml")
    candidates = sorted(path for path in weights.parent.iterdir() if path.is_file() and path.suffix in suffixes)
    matching = [path for path in candidates if path.stem == weights.stem]
    if len(matching) == 1:
        return matching[0]
    if len(candidates) == 1:
        return candidates[0]
    # These R18 experiments were trained with the same model config and dataset overrides.
    if not candidates and backend == "rtdetrv2" and any(
        part.casefold().startswith("rtdetrv2_r18vd_") for part in weights.absolute().parts
    ):
        config = repo / "configs/rtdetrv2/rtdetrv2_r18vd_pingwen.yml"
        if config.is_file():
            return config
    if candidates:
        raise ValueError(f"Multiple model configs in {weights.parent}. Select one with --config.")
    raise ValueError(f"No model config found beside {weights}. Pass the training --config.")


def resolve_checkpoint(weights, backend=None, config=None, repo=None):
    """Resolve the framework and any native configuration needed to load a checkpoint."""
    if not weights.is_file():
        raise ValueError(f"Model checkpoint not found: {weights}")
    backend = backend or model_backend(weights, config, repo)
    if backend == "rtdetrv2":
        repo = repo.expanduser().resolve() if repo else ROOT.parent / "RT-DETR/rtdetrv2_pytorch"
        if not (repo / "src").is_dir():
            raise ValueError("RT-DETRv2 repository not found. Pass --repo pointing to rtdetrv2_pytorch.")
    if backend != "ultralytics":
        config = config.expanduser() if config else model_config(weights, backend, repo)
        if not config.is_file():
            raise ValueError(f"Training config not found: {config}")
    return backend, config, repo


def result_model_name(source, name=None):
    """Use an explicit model directory name or derive one from the input path."""
    if name is not None:
        if (not name or name in {".", ".."} or name.casefold() in {"gt", "comparison"}
                or any(char in name for char in '<>:"/\\|?*')):
            raise ValueError("--name must be a single model directory name other than GT or comparison.")
        return name
    run = source.parent.parent if source.parent.name == "weights" else source.parent
    suffix = hashlib.sha256(os.fsencode(source.resolve())).hexdigest()[:8]
    return f"{run.name}-{source.stem}-{suffix}"


def dataset_key(name):
    """Normalize built-in aliases and keep custom dataset directory names."""
    aliases = {"pingwen": "pingwen", "pingwen_yolo": "pingwen", "pingwen_coco": "pingwen",
               "pingwen_coco_rtdetr": "pingwen", "bdfd9_v3": "bdfd9_v3"}
    return aliases.get(name.casefold(), name)


def results_directory(dataset):
    """Place GT and model folders directly in the selected dataset's results directory."""
    return (RESULTS_ROOT / dataset).resolve()


def drawing_dataset(value):
    """Resolve a built-in YOLO dataset name or an explicit root directory."""
    root = Path(value).expanduser()
    if root.is_dir():
        root = root.resolve()
        return dataset_key(root.name), root
    names = {"pingwen": "pingwen_yolo", "bdfd9_v3": "BDFD9_v3"}
    key = value.casefold()
    if key in names:
        return key, Path.home() / "datasets" / names[key]
    return dataset_key(root.name), root.resolve()


def split_folders(dataset, split):
    """Find paired image and label directories for either YOLO split layout."""
    for folder in ("val", "valid") if split == "val" else (split,):
        images = dataset / "images" / folder
        if images.is_dir():
            return images, dataset / "labels" / folder
        images = dataset / folder / "images"
        if images.is_dir():
            return images, dataset / folder / "labels"
    raise FileNotFoundError(f"No image folder for {split!r} in {dataset}")


def dataset_class_names(dataset):
    """Load YOLO class names in numeric class order."""
    data_file = dataset / "data.yaml"
    data = yaml.safe_load(data_file.read_text(encoding="utf-8-sig"))
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, dict):
        indexed = {int(key): value for key, value in names.items()}
        if set(indexed) != set(range(len(indexed))):
            raise ValueError(f"Expected consecutive class IDs in {data_file}")
        names = [indexed[index] for index in range(len(indexed))]
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError(f"Expected class names in {data_file}")
    return names


def files(root):
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError(f"No images: {root}")
    return paths


def gt_boxes(path, size, names):
    """Read detection labels, failing on missing annotations rather than silently inventing empty GT."""
    width, height = size
    records = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"Expected five finite YOLO detection values: {path}: {line}")
        cls, x, y, w, h = values
        if (cls != int(cls) or not 0 <= cls < len(names) or min(w, h) <= 0
                or not all(0 <= v <= 1 for v in (x, y, w, h))):
            raise ValueError(f"Invalid YOLO class or box: {path}: {line}")
        records.append({"class_id": int(cls), "xyxy": [(x-w/2)*width, (y-h/2)*height,
                                                         (x+w/2)*width, (y+h/2)*height], "score": None})
    return records


def class_mapping(source, target):
    if isinstance(source, dict):
        source = [source[i] for i in range(len(source))]
    if len(source) != len(target) or set(source) != set(target):
        raise ValueError(f"Checkpoint classes {source} do not match dataset classes {target}")
    return [target.index(name) for name in source]


def predictions(boxes, scores, labels, mapping, threshold, max_det):
    rows = []
    for box, score, label in zip(boxes, scores, labels):
        label = int(label)
        if not 0 <= label < len(mapping):
            raise ValueError(f"Invalid predicted class {label}")
        if not math.isfinite(float(score)) or not all(math.isfinite(float(v)) for v in box):
            raise ValueError("Non-finite predicted box/score")
        if float(score) >= threshold:
            rows.append({"class_id": mapping[label], "xyxy": list(map(float, box)), "score": float(score)})
    return sorted(rows, key=lambda row: row["score"], reverse=True)[:max_det]


def font(size):
    for name in ("DejaVuSans.ttf", "Arial.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw(image, records, names, args):
    result = image.copy()
    painter = ImageDraw.Draw(result)
    text_font = font(args.font_size)
    for row in records:
        color = COLORS[row["class_id"] % len(COLORS)]
        x1, y1, x2, y2 = row["xyxy"]
        x1, x2 = (max(0, min(image.width-1, v)) for v in (x1, x2))
        y1, y2 = (max(0, min(image.height-1, v)) for v in (y1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        painter.rectangle((x1, y1, x2, y2), outline=color, width=args.line_width)
        if not args.hide_labels:
            label = names[row["class_id"]]
            if args.show_conf and row["score"] is not None:
                label += f" {row['score']:.2f}"
            bounds = painter.textbbox((0, 0), label, font=text_font)
            tw, th = bounds[2]-bounds[0]+6, bounds[3]-bounds[1]+6
            tx, ty = min(x1, max(0, image.width-tw)), max(0, y1-th)
            painter.rectangle((tx, ty, tx+tw, ty+th), fill=color)
            painter.text((tx+3-bounds[0], ty+3-bounds[1]), label, font=text_font, fill="white")
    return result


def build_ultralytics_predictor(weights, args, names=None):
    """Build a predictor and use checkpoint class names when no target order is supplied."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    source = model.names
    if names is None:
        names = [source[i] for i in range(len(source))]
    mapping = class_mapping(source, names)

    def predict(path):
        result = model.predict(
            str(path), imgsz=args.imgsz, device=args.device, conf=args.conf, iou=args.iou,
            max_det=args.max_det, rect=False, quantize=None, save=False, save_txt=False,
            save_crop=False, verbose=False,
        )[0]
        boxes = result.boxes.cpu()
        return predictions(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(),
                           mapping, args.conf, args.max_det)
    return predict, names


def build_predictor(spec, names, args):
    device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
    if spec["backend"] == "ultralytics":
        predict, _ = build_ultralytics_predictor(spec["weights"], args, names)
        return predict, "Ultralytics native prediction; square letterbox input"

    if spec["backend"] == "mmdet":
        from mmdet.apis import init_detector, inference_detector
        from mmdet.utils import get_test_pipeline_cfg
        from mmengine.dataset import Compose

        model = init_detector(spec["config"], spec["weights"], device=device)
        mapping = class_mapping(model.dataset_meta["classes"], names)
        # Standalone images have no dataset annotation metadata. Keep native resize/normalization.
        pipeline_cfg = [t for t in copy.deepcopy(get_test_pipeline_cfg(model.cfg))
                        if str(t["type"]).split(".")[-1] != "LoadAnnotations"]
        pipeline = Compose(pipeline_cfg)

        def predict(path):
            result = inference_detector(model, str(path), test_pipeline=pipeline).pred_instances.cpu()
            return predictions(result.bboxes.tolist(), result.scores.tolist(), result.labels.tolist(),
                               mapping, args.conf, args.max_det)
        return predict, repr(pipeline_cfg)

    import numpy as np
    import torch
    sys.path.insert(0, spec["repo"])
    from src.core import YAMLConfig

    cfg = YAMLConfig(spec["config"], resume=spec["weights"], num_classes=len(names))
    for value in cfg.yaml_cfg.values():
        if isinstance(value, dict) and "pretrained" in value:
            value["pretrained"] = False
    if cfg.yaml_cfg.get("remap_mscoco_category", False):
        raise ValueError("RT-DETRv2 drawing requires custom contiguous class IDs. Set remap_mscoco_category: False.")
    mapping = class_mapping(spec.get("class_names", names), names)
    checkpoint = torch.load(spec["weights"], map_location="cpu", weights_only=False)
    state = checkpoint["ema"]["module"] if checkpoint.get("ema") is not None else checkpoint["model"]
    model = cfg.model
    model.load_state_dict(state, strict=True)
    model = model.deploy().float().to(device).eval()
    postprocessor = cfg.postprocessor.deploy().to(device).eval()

    def predict(path):
        with Image.open(path) as original:
            original = original.convert("RGB")
            size = torch.tensor([original.size], device=device)  # RT-DETR expects [width, height].
            array = np.array(original.resize((args.imgsz, args.imgsz), Image.Resampling.BILINEAR), copy=True)
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().to(device)/255
        with torch.inference_mode():
            labels, boxes, scores = postprocessor(model(tensor), size)
        return predictions(boxes[0].cpu().tolist(), scores[0].cpu().tolist(), labels[0].cpu().tolist(),
                           mapping, args.conf, args.max_det)
    return predict, "RT-DETRv2 native deploy postprocessor; EMA when present; RGB square resize, values 0..1"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            value.update(chunk)
    return value.hexdigest()


def export(spec, names, args):
    name = spec["name"]
    predict, preprocessing = (None, "Original YOLO annotations") if name == "GT" else build_predictor(spec, names, args)
    root = args.output / name
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"model": spec, "classes": names, "arguments": {k: str(v) for k, v in vars(args).items()},
                "preprocessing": preprocessing, "weights_sha256": digest(spec["weights"]) if predict else None,
                "config_sha256": digest(spec["config"]) if spec.get("config") else None, "images": []}
    for split in args.splits:
        image_root, label_root = split_folders(args.dataset, split)
        for path in files(image_root):
            relative = path.relative_to(image_root)
            with Image.open(path) as original:
                image = original.convert("RGB")
            records = predict(path) if predict else gt_boxes(
                label_root / relative.with_suffix(".txt"), image.size, names)
            output = root / split / relative.parent / (relative.name + ".png")
            output.parent.mkdir(parents=True, exist_ok=True)
            draw(image, records, names, args).save(output)
            source_hash = digest(path)
            output.with_suffix(".json").write_text(json.dumps({"image": str(path.resolve()), "size": image.size,
                                                              "image_sha256": source_hash,
                                                              "overlay_sha256": digest(output),
                                                              "detections": records}, indent=2), encoding="utf-8")
            manifest["images"].append({"split": split, "file": relative.as_posix(), "sha256": source_hash,
                                       "detections": len(records)})
            print(f"{name}/{split}: {relative} ({len(records)} boxes)", flush=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def compose(names, args):
    """One labeled comparison strip per image, with a strict check that every model used that image."""
    title_font = font(22)
    for split in args.splits:
        image_root, _ = split_folders(args.dataset, split)
        for source in files(image_root):
            relative = source.relative_to(image_root)
            panels = []
            for name in names:
                path = args.output / name / split / relative.parent / (relative.name + ".png")
                if not path.is_file():
                    raise FileNotFoundError(f"Export this model first: {path}")
                metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                if metadata["image"] != str(source.resolve()) or metadata["image_sha256"] != digest(source):
                    raise ValueError(f"Source image mismatch: {path}")
                if metadata.get("overlay_sha256") and metadata["overlay_sha256"] != digest(path):
                    raise ValueError(f"Overlay changed after export. Run compare for this model again: {path}")
                with Image.open(path) as image:
                    h = round(image.height * args.panel_width / image.width)
                    panels.append(image.convert("RGB").resize((args.panel_width, h), Image.Resampling.LANCZOS))
            if len({p.size for p in panels}) != 1:
                raise ValueError(f"Panel sizes differ: {source}")
            width, height = panels[0].size
            canvas = Image.new("RGB", (len(panels)*width, height+40), "white")
            painter = ImageDraw.Draw(canvas)
            for index, (name, panel) in enumerate(zip(names, panels)):
                canvas.paste(panel, (index*width, 40))
                painter.text((index*width+8, 8), name, fill="black", font=title_font)
            output = args.output / "comparison" / split / relative.parent / (relative.name+".png")
            output.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(output)
            print(f"Saved {output}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("gt", *BACKENDS, "compose"))
    parser.add_argument("--weights", type=Path, help="Trained checkpoint for this model.")
    parser.add_argument("--config", type=Path, help="Training config for MMDetection or RT-DETRv2.")
    parser.add_argument("--repo", type=Path, help="RT-DETRv2 PyTorch checkout.")
    parser.add_argument("--name", help="Model directory name.")
    parser.add_argument("--dataset", default="pingwen", help="pingwen, bdfd9_v3, or a YOLO dataset directory.")
    parser.add_argument("--output", type=Path, help="Override the destination directory.")
    parser.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    parser.add_argument("--models", nargs="+", help="Ordered model directory names for compose, including GT if desired.")
    parser.add_argument("--device", default="0", help="CUDA index or cpu")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO and RT-DETR input size; MMDet uses its test config")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7, help="Ultralytics NMS only; other models keep native postprocessing")
    parser.add_argument("--max-det", type=int, default=100, help="Display at most this many detections above --conf")
    parser.add_argument("--line-width", type=int, default=3)
    parser.add_argument("--font-size", type=int, default=22)
    parser.add_argument("--show-conf", action="store_true")
    parser.add_argument("--hide-labels", action="store_true")
    parser.add_argument("--panel-width", type=int, default=480)
    args = parser.parse_args(argv)
    if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1 or min(
            args.imgsz, args.max_det, args.line_width, args.font_size, args.panel_width) <= 0:
        parser.error("Invalid threshold or non-positive size/count")
    dataset, args.dataset = drawing_dataset(args.dataset)
    args.output = args.output.expanduser().resolve() if args.output else results_directory(dataset)
    if args.backend in BACKENDS and args.weights is None:
        parser.error("--weights is required when exporting a model.")
    if args.backend not in BACKENDS and any(value is not None for value in (args.weights, args.config, args.repo, args.name)):
        parser.error("--weights, --config, --repo and --name are for model exports.")
    if args.backend == "compose" and not args.models:
        parser.error("Pass --models to select comparison columns.")
    if args.backend != "compose" and args.models:
        parser.error("--models is for compose. Use --name to name a model export.")
    spec = {"name": "GT"}
    try:
        names = dataset_class_names(args.dataset) if args.backend != "compose" else None
        if args.backend == "compose":
            if len({name.casefold() for name in args.models}) != len(args.models):
                raise ValueError("Comparison columns must be unique.")
            for name in args.models:
                if name != "GT":
                    result_model_name(None, name)
        if args.backend in BACKENDS:
            weights = args.weights.expanduser().resolve()
            backend, config, repo = resolve_checkpoint(weights, args.backend, args.config, args.repo)
            spec = {"name": result_model_name(weights, args.name), "backend": backend, "weights": str(weights)}
            if config is not None:
                spec["config"] = str(config)
            if repo is not None:
                spec["repo"] = str(repo)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    if args.backend == "compose":
        compose(args.models, args)
    else:
        export(spec, names, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
