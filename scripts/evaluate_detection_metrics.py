#!/usr/bin/env python3
"""Evaluate detector accuracy and efficiency and draw prediction or ground-truth PNGs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.export_detection_comparison import (  # noqa: E402
    RESULTS_ROOT,
    SPLITS,
    build_predictor,
    build_ultralytics_predictor,
    class_mapping,
    dataset_class_names,
    dataset_key,
    draw,
    drawing_dataset,
    files,
    gt_boxes,
    split_folders,
)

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


def dataset_paths(dataset: str, backend: str | None, ann_file: Path | None) -> tuple[str, Path, Path]:
    """Resolve a named dataset or a directory containing COCO test annotations."""
    name = dataset.casefold()
    if name == "pingwen":
        directory = "pingwen_coco_rtdetr" if backend == "rtdetrv2" else "pingwen_coco"
        root = Path.home() / "datasets" / directory
    elif name == "bdfd9_v3":
        root = Path.home() / "datasets/BDFD9_v3"
    else:
        root = Path(dataset).expanduser().resolve()
        name = dataset_key(root.name)

    if ann_file is None:
        folders = ("annotations_rtdetr", "annotations") if backend == "rtdetrv2" else ("annotations",)
        choices = [root / folder / "instances_test2017.json" for folder in folders]
        ann_file = next((path for path in choices if path.is_file()), choices[0])
    return name, root, ann_file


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


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use 'draw --help' for PNG-only, all-split drawing or 'compare --help' for side-by-side exports.",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--weights", "--checkpoint", dest="checkpoint", type=Path,
                        help="Trained model checkpoint.")
    inputs.add_argument("--predictions", type=Path, help="Existing COCO detection-results JSON.")
    inputs.add_argument("--yolo-val-json", type=Path, help="Existing Ultralytics validation predictions.json.")
    parser.add_argument("--dataset", help="pingwen, bdfd9_v3, or an existing COCO dataset directory.")
    parser.add_argument("--ann-file", type=Path, help="Override the COCO annotation file or select another split.")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, help="Override the metrics TSV path.")
    destination.add_argument("--results-dir", type=Path, default=RESULTS_ROOT, help="Shared results root.")
    parser.add_argument("--name", help="Model directory name within the shared results root.")
    parser.add_argument("--backend", choices=BACKENDS, help="Override framework detection.")
    parser.add_argument("--config", type=Path, help="Model config for RT-DETRv2 or MMDetection.")
    parser.add_argument("--repo", type=Path, help="RT-DETRv2 PyTorch checkout.")
    parser.add_argument("--img-folder", type=Path, help="Root of the image paths listed in the COCO ground truth.")
    parser.add_argument("--device", default="0", help="Visible CUDA device index or cpu (default: 0).")
    parser.add_argument("--imgsz", type=int, default=640, help="Ultralytics validation and all benchmark inputs (default: 640).")
    parser.add_argument("--batch", type=int, default=16, help="Ultralytics validation batch size (default: 16).")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip Params, GFLOPs, and FPS with --weights.")
    parser.add_argument("--confidence", type=float, help="Fixed P/R threshold; default selects the best macro-F1.")
    parser.add_argument("--draw", action="store_true", help="Save boxed images beside the metrics TSV.")
    parser.add_argument("--draw-dir", type=Path, help="Also save boxed images to this directory.")
    parser.add_argument("--gt", action="store_true", help="Also render ground truth when drawing.")
    parser.add_argument("--draw-conf", type=float, default=0.25, help="Display threshold (default: 0.25).")
    parser.add_argument("--draw-max-det", type=int, default=16, help="Maximum boxes drawn per image (default: 16).")
    args = parser.parse_args(argv)
    if args.yolo_val_json:
        args.predictions = args.yolo_val_json
    try:
        if args.checkpoint:
            args.checkpoint = args.checkpoint.expanduser()
            if not args.checkpoint.is_file():
                raise ValueError(f"Model checkpoint not found: {args.checkpoint}")
            args.backend = args.backend or model_backend(args.checkpoint, args.config, args.repo)
            if args.backend == "rtdetrv2":
                args.repo = args.repo or ROOT.parent / "RT-DETR/rtdetrv2_pytorch"
                if not (args.repo / "src").is_dir():
                    raise ValueError("RT-DETRv2 repository not found. Pass --repo pointing to rtdetrv2_pytorch.")
            if args.backend != "ultralytics":
                args.config = args.config or model_config(args.checkpoint, args.backend, args.repo)
        if args.dataset:
            dataset, images, args.ann_file = dataset_paths(args.dataset, args.backend, args.ann_file)
            args.img_folder = args.img_folder or images
        if args.ann_file is None:
            raise ValueError("Specify --dataset or --ann-file.")
        if args.output is None:
            if not args.dataset:
                dataset = dataset_key((args.img_folder or args.ann_file.parent.parent).resolve().name)
            source = args.checkpoint or args.predictions
            name = result_model_name(source, args.name)
            metrics = "metrics.tsv" if args.ann_file.stem == "instances_test2017" else f"metrics-{args.ann_file.stem}.tsv"
            args.output = args.results_dir.expanduser().resolve() / dataset / name / metrics
            if args.draw and args.draw_dir is None and metrics != "metrics.tsv":
                args.draw_dir = args.output.with_name(f"overlays-{args.ann_file.stem}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.draw and args.draw_dir is None:
        args.draw_dir = args.output.parent / "overlays"
    if args.gt and args.draw_dir is None:
        parser.error("--gt requires --draw or --draw-dir in evaluation mode.")
    if args.draw_dir:
        if args.img_folder is None or not args.img_folder.is_dir():
            parser.error("--draw-dir requires an existing --img-folder.")
        if not 0 <= args.draw_conf <= 1 or args.draw_max_det < 1:
            parser.error("--draw-conf must be in [0, 1] and --draw-max-det must be positive.")
    if args.confidence is not None and not 0 <= args.confidence <= 1:
        parser.error("--confidence must be in [0, 1].")
    if args.imgsz < 1 or args.batch < 1 or (args.device != "cpu" and not args.device.isdecimal()):
        parser.error("--imgsz and --batch must be positive and --device must be a CUDA index or cpu.")
    if args.checkpoint and (args.img_folder is None or not args.img_folder.is_dir()):
        parser.error("Native inference requires an existing image directory. Check --dataset or --img-folder.")
    inputs = (args.ann_file, args.predictions, args.checkpoint, args.config)
    for path in (path for path in inputs if path is not None):
        if not path.is_file() or args.output.resolve() == path.resolve():
            parser.error(f"Input must be an existing file different from --output: {path}")
    return args


def ultralytics_predictions(args: argparse.Namespace, ground_truth) -> list[dict]:
    """Use official validation candidates for the exact split defined by the COCO annotations."""
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator

    model = YOLO(str(args.checkpoint))
    if model.task != "detect":
        raise ValueError("Checkpoint must be an Ultralytics bounding-box detector.")
    category_ids = sorted(ground_truth.cats)
    target_names = [ground_truth.cats[category_id]["name"] for category_id in category_ids]
    category_by_index = [category_ids[index] for index in class_mapping(model.names, target_names)]
    image_ids = {
        Path(os.path.abspath(args.img_folder / image["file_name"])): image_id
        for image_id, image in ground_truth.imgs.items()
    }
    if len(image_ids) != len(ground_truth.imgs):
        raise ValueError("COCO split assigns multiple image IDs to the same image path.")
    for path in image_ids:
        if not path.is_file():
            raise FileNotFoundError(f"COCO image not found: {path}")

    class PredictionValidator(DetectionValidator):
        def get_dataloader(self, dataset_path, batch_size):
            loader = super().get_dataloader(dataset_path, batch_size)
            loaded_paths = {Path(path) for path in loader.dataset.im_files}
            if loaded_paths != image_ids.keys():
                missing = sorted(image_ids.keys() - loaded_paths)
                raise ValueError(f"Ultralytics validation did not load the entire COCO split. Missing: {missing[:5]}")
            return loader

        def pred_to_json(self, predn, pbatch):
            start = len(self.jdict)
            super().pred_to_json(predn, pbatch)
            image_id = image_ids[Path(pbatch["im_file"])]
            for row in self.jdict[start:]:
                row["image_id"] = image_id
                row["category_id"] = category_by_index[row["category_id"] - 1]

        def print_results(self):
            """The report uses only the shared COCO evaluator."""

        def get_desc(self):
            return "Collecting Ultralytics validation predictions"

        def eval_json(self, stats):
            """Leave COCO scoring to the shared evaluator."""
            return stats

    with TemporaryDirectory(prefix="detector-val-") as temporary:
        work = Path(temporary)
        images = work / "eval_images.txt"
        images.write_text("\n".join(map(str, image_ids)) + "\n", encoding="utf-8")
        data = work / "data.yaml"
        data.write_text(
            yaml.safe_dump({"train": None, "val": images.name, "test": images.name, "names": model.names}),
            encoding="utf-8",
        )
        print(f"Ultralytics validation: FP32, imgsz={args.imgsz}, batch={args.batch}, "
              "rect=True, conf=0.001, iou=0.7, max_det=300.")
        model.val(
            validator=PredictionValidator, data=str(data), split="test", device=args.device,
            imgsz=args.imgsz, batch=args.batch, rect=True, conf=0.001, iou=0.7, max_det=300,
            quantize=32, plots=False, save_json=True, project=str(work), name="val",
        )
        predictions = work / "val" / "predictions.json"
        return json.loads(predictions.read_text(encoding="utf-8")) if predictions.is_file() else []


def native_predictions(args: argparse.Namespace, ground_truth) -> list[dict]:
    if args.backend == "ultralytics":
        return ultralytics_predictions(args, ground_truth)

    category_ids = sorted(ground_truth.cats)
    if args.backend == "rtdetrv2":
        from scripts.export_rtdetr_predictions import collect_predictions

        if category_ids != list(range(len(category_ids))):
            raise ValueError("For native RT-DETRv2 inference, use custom COCO annotations with IDs 0 to K-1.")
        export_args = argparse.Namespace(**{
            **vars(args), "repo": args.repo.resolve(),
            "device": "cpu" if args.device == "cpu" else f"cuda:{args.device}", "score_threshold": 0.0,
        })
        return collect_predictions(export_args, {
            "num_classes": len(category_ids),
            "remap_mscoco_category": False,
            "val_dataloader": {"dataset": {"img_folder": str(args.img_folder.resolve())}},
            "output_dir": str(args.output.parent.resolve()),
        })

    # MMDetection has already applied its configured score and detection limits.
    args.conf, args.max_det = 0.0, None
    names = [ground_truth.cats[category_id]["name"] for category_id in category_ids]
    predict, _ = build_predictor({
        "backend": args.backend,
        "weights": str(args.checkpoint),
        "config": str(args.config),
    }, names, args)
    predictions = []
    for image_id, image in ground_truth.imgs.items():
        for row in predict(args.img_folder / image["file_name"]):
            x1, y1, x2, y2 = row["xyxy"]
            predictions.append({
                "image_id": image_id,
                "category_id": category_ids[row["class_id"]],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": row["score"],
            })
    return predictions


def run_coco(ground_truth, predictions: list[dict]):
    """Evaluate the same candidates for both AP and the thresholded P/R report."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not isinstance(predictions, list):
        raise ValueError("--predictions must contain a COCO detection-results list.")
    for prediction in predictions:
        if prediction["image_id"] not in ground_truth.imgs or prediction["category_id"] not in ground_truth.cats:
            raise ValueError(f"Prediction image/category ID does not match the ground truth: {prediction}")
        if not 0 <= prediction["score"] <= 1:
            raise ValueError(f"Prediction score must be in [0, 1]: {prediction}")
    ground_truth.dataset.setdefault("info", {})
    if predictions:
        detections = ground_truth.loadRes(predictions)
    else:
        detections = COCO()
        detections.dataset = {**ground_truth.dataset, "annotations": []}
        detections.createIndex()
    evaluator = COCOeval(ground_truth, detections, "bbox")
    evaluator.params.maxDets = [1, 10, 100]
    evaluator.evaluate()
    evaluator.accumulate()
    return evaluator


def align_yolo_val_predictions(ground_truth, predictions: list[dict]) -> list[dict]:
    """Resolve validator filenames to COCO IDs without trusting filename stems as numeric IDs."""
    if not isinstance(predictions, list):
        raise ValueError("--yolo-val-json must contain an Ultralytics detection-results list.")
    if 0 in ground_truth.cats:
        raise ValueError("Ultralytics validation JSON requires one-based custom COCO category IDs.")
    ids_by_filename = defaultdict(list)
    for image_id, image in ground_truth.imgs.items():
        ids_by_filename[PureWindowsPath(image["file_name"]).name].append(image_id)

    aligned = []
    for row in predictions:
        filename = row.get("file_name")
        if not isinstance(filename, str) or not filename:
            raise ValueError("Ultralytics validation predictions must include file_name in each record.")
        ids = ids_by_filename.get(PureWindowsPath(filename).name, [])
        if len(ids) != 1:
            raise ValueError(f"Prediction filename must identify one image in the selected split: {filename}")
        aligned.append({**row, "image_id": ids[0]})
    return aligned


def operating_point(evaluator, iou50: int, area: int, confidence: float | None):
    """Sweep shared score thresholds using COCO matches before precision interpolation."""
    params = evaluator.params
    category_ids = list(params.catIds)
    area_range = params.areaRng[area]
    # evalImgs has one entry per category, area range and image at maxDets[-1].
    matches = defaultdict(list)
    gt_counts = defaultdict(int)
    for image in evaluator.evalImgs:
        if image is None or list(image["aRng"]) != list(area_range):
            continue
        category_id = image["category_id"]
        gt_counts[category_id] += np.count_nonzero(~np.asarray(image["gtIgnore"], dtype=bool))
        valid = ~np.asarray(image["dtIgnore"][iou50], dtype=bool)
        scores = np.asarray(image["dtScores"])[valid]
        is_true_positive = np.asarray(image["dtMatches"][iou50])[valid] > 0
        matches[category_id].append((scores, is_true_positive))

    present = [category for category in category_ids if gt_counts[category]]
    if not present:
        raise ValueError("The selected split has no evaluable ground-truth boxes.")
    if confidence is None:
        all_scores = [scores for category in present for scores, _ in matches[category]]
        # Highest threshold wins ties, with all detections at that score included together.
        thresholds = np.unique(np.concatenate([np.array([1.0]), *all_scores]))[::-1]
    else:
        thresholds = np.array([confidence])

    precision_sum = np.zeros(len(thresholds))
    recall_sum = np.zeros_like(precision_sum)
    f1_sum = np.zeros_like(precision_sum)
    for category in present:
        scores = np.concatenate([entry[0] for entry in matches[category]])
        true_positives = np.concatenate([entry[1] for entry in matches[category]])
        order = np.argsort(scores)
        first = np.searchsorted(scores[order], thresholds)
        tp_suffix = np.r_[np.cumsum(true_positives[order][::-1])[::-1], 0]
        kept = len(scores) - first
        tp = tp_suffix[first]
        precision = np.divide(tp, kept, out=np.zeros(len(thresholds)), where=kept > 0)
        recall = tp / gt_counts[category]
        f1 = 2 * tp / (kept + gt_counts[category])
        precision_sum += precision
        recall_sum += recall
        f1_sum += f1

    best = int(f1_sum.argmax())
    count = len(present)
    return thresholds[best], precision_sum[best] / count, recall_sum[best] / count, f1_sum[best] / count, gt_counts


def report(evaluator, ground_truth, confidence: float | None) -> list[list[str]]:
    """Build a single table with aggregate and per-category COCO AP."""
    params = evaluator.params
    iou50 = int(np.flatnonzero(np.isclose(params.iouThrs, 0.50))[0])
    area = params.areaRngLbl.index("all")
    limit = params.maxDets.index(100)
    ap = evaluator.eval["precision"][:, :, :, area, limit]
    threshold, p, r, f1, gt_counts = operating_point(evaluator, iou50, area, confidence)

    def ap_percent(values):
        valid = values[values >= 0]
        return f"{100 * valid.mean():.2f}" if valid.size else "N/A"

    rows = [["Class", "Category ID", "GT", "AP@50 (%)", "AP@50:95 (%)",
             "P (%)", "R (%)", "Macro F1 (%)", "Confidence"]]
    rows.append(["Overall", "", str(sum(gt_counts.values())), ap_percent(ap[iou50]), ap_percent(ap),
                 f"{100 * p:.2f}", f"{100 * r:.2f}", f"{100 * f1:.2f}", f"{threshold:.9g}"])
    for index, category in enumerate(params.catIds):
        rows.append([ground_truth.cats[category]["name"], str(category), str(gt_counts[category]),
                     ap_percent(ap[iou50, :, index]), ap_percent(ap[:, :, index]), "", "", "", ""])
    return rows


def append_efficiency_metrics(rows: list[list[str]], args: argparse.Namespace, ground_truth) -> None:
    from scripts._forward_benchmark import IMAGE_LIMIT, ITERATIONS, REPEAT, WARMUP, benchmark_forward

    images = sorted(image["file_name"] for image in ground_truth.imgs.values())[:IMAGE_LIMIT]
    paths = [args.img_folder / image for image in images]
    benchmark_args = argparse.Namespace(
        backend=args.backend, weights=args.checkpoint, config=args.config, repo=args.repo,
        device=args.device, imgsz=args.imgsz, num_classes=len(ground_truth.cats), fuse=True,
        warmup=WARMUP, iterations=ITERATIONS, repeat=REPEAT,
    )
    columns = ["Params (M)", "GFLOPs", "FPS", "FPS Device"]
    try:
        result = benchmark_forward(benchmark_args, paths, count_flops=True)
    except (OSError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"Efficiency benchmark unavailable: {error}", file=sys.stderr)
        values = ["N/A"] * len(columns)
    else:
        flops = result.get("forward_flops")
        if flops is None:
            print(f"GFLOPs unavailable: {result['flops_error']}", file=sys.stderr)
        values = [
            f"{result['parameters_after_conversion'] / 1e6:.6f}",
            f"{flops / 1e9:.3f}" if flops is not None else "N/A",
            f"{result['fps']:.2f}",
            result["device_name"],
        ]
        print(
            f"Efficiency: fused/deployed FP32 forward, batch=1, {args.imgsz}x{args.imgsz}, "
            f"{len(paths)} images, {WARMUP} warmup, {REPEAT}x{ITERATIONS} timed forwards. "
            "GFLOPs use a separate math-attention pass with convolution coverage checked against executed layers."
        )
    rows[0].extend(columns)
    rows[1].extend(values)
    for row in rows[2:]:
        row.extend([""] * len(columns))


def evaluate_main(argv) -> int:
    args = parse_args(argv)
    from pycocotools.coco import COCO

    print(f"Annotations: {args.ann_file}")
    if args.checkpoint:
        print(f"Model: {args.checkpoint} ({args.backend})")
        if args.config:
            print(f"Config: {args.config}")
    ground_truth = COCO(str(args.ann_file))
    if args.predictions:
        print(f"Predictions: {args.predictions}")
        predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
        if args.yolo_val_json:
            predictions = align_yolo_val_predictions(ground_truth, predictions)
    else:
        predictions = native_predictions(args, ground_truth)
    rows = report(run_coco(ground_truth, predictions), ground_truth, args.confidence)
    print("COCO bbox AP: area=all, maxDets=100. Overall AP values are mAP.")
    mode = "fixed confidence" if args.confidence is not None else "best macro-F1 on the evaluated split"
    print(f"P/R: macro average at IoU=0.50, {mode}.")
    if args.checkpoint and not args.skip_benchmark:
        append_efficiency_metrics(rows, args, ground_truth)
    csv.writer(sys.stdout, delimiter="\t", lineterminator="\n").writerows(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        csv.writer(output, delimiter="\t", lineterminator="\n").writerows(rows)
    print(f"Saved metrics to {args.output}")
    if args.draw_dir:
        draw_coco(ground_truth, predictions, args)
    return 0


def image_jobs(dataset: Path, output: Path, splits=SPLITS) -> list[tuple[Path, Path]]:
    """Keep the split, nested path, and original suffix to avoid filename collisions."""
    jobs = []
    for split in splits:
        root, _ = split_folders(dataset, split)
        for source in files(root):
            relative = source.relative_to(root)
            jobs.append((source, output / split / relative.parent / f"{relative.name}.png"))
    return jobs


def draw_images(jobs, read_records, names, args):
    """Commit each PNG atomically so an interrupted baseline run can be resumed."""
    for source, destination in jobs:
        with Image.open(source) as image:
            records = read_records(source, image.size)
            result = draw(image.convert("RGB"), records, names, args)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with NamedTemporaryFile(dir=destination.parent, prefix=".draw-", delete=False) as tmp:
                temp_path = Path(tmp.name)
                result.save(tmp, format="PNG")
            temp_path.replace(destination)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


def draw_coco(ground_truth, predictions, args):
    """Draw original-resolution overlays from the exact detections used for AP."""
    category_ids = sorted(ground_truth.cats)
    class_index = {category: index for index, category in enumerate(category_ids)}
    names = [ground_truth.cats[category]["name"] for category in category_ids]

    def render_record(row, score=None):
        x, y, width, height = row["bbox"]
        return {"class_id": class_index[row["category_id"]],
                "xyxy": [x, y, x + width, y + height], "score": score}

    detections = defaultdict(list)
    for row in predictions:
        if row["score"] >= args.draw_conf:
            detections[row["image_id"]].append(render_record(row, row["score"]))

    image_ids = {}
    for image_id, image in ground_truth.imgs.items():
        name = image["file_name"]
        relative = Path(name.replace("\\", "/"))
        if relative.is_absolute() or PureWindowsPath(name).drive or ".." in relative.parts or not relative.name:
            raise ValueError(f"Expected an image path relative to --img-folder: {name}")
        if relative in image_ids:
            raise ValueError(f"Duplicate image path in COCO ground truth: {name}")
        image_ids[relative] = image_id

    def jobs(directory):
        return [(args.img_folder / relative, args.draw_dir / directory / relative.with_name(relative.name + ".png"))
                for relative in image_ids]

    def read_predictions(source, _size):
        image_id = image_ids[source.relative_to(args.img_folder)]
        return sorted(detections[image_id], key=lambda row: row["score"], reverse=True)[:args.draw_max_det]

    def read_labels(source, _size):
        image_id = image_ids[source.relative_to(args.img_folder)]
        return [render_record(row) for row in ground_truth.imgToAnns.get(image_id, [])]

    style = argparse.Namespace(line_width=3, font_size=22, hide_labels=False, show_conf=True)
    draw_images(jobs("predictions"), read_predictions, names, style)
    if args.gt:
        draw_images(jobs("GT"), read_labels, names, style)
    print(f"Saved detection overlays for {len(image_ids)} images to {args.draw_dir}", flush=True)


def draw_ground_truth(args):
    output = args.output / "GT"
    jobs = image_jobs(args.dataset, output, args.splits)
    pending = jobs if args.overwrite else [(src, dest) for src, dest in jobs if not dest.is_file()]
    if pending:
        names = dataset_class_names(args.dataset)
        folders = [split_folders(args.dataset, split) for split in args.splits]

        def read_labels(source, size):
            for images, labels in folders:
                if source.is_relative_to(images):
                    return gt_boxes(labels / source.relative_to(images).with_suffix(".txt"), size, names)
            raise ValueError(f"Image is outside the selected splits: {source}")

        print(f"GT: drawing {len(pending)} images", flush=True)
        draw_images(pending, read_labels, names, args)
    print(f"GT: {len(jobs)} images in {output}", flush=True)


def draw_baseline(spec, names, args):
    output = args.output / spec["name"]
    jobs = image_jobs(args.dataset, output, args.splits)
    pending = jobs if args.overwrite else [(src, dest) for src, dest in jobs if not dest.is_file()]
    if pending:
        for key in ("weights", "config"):
            if key in spec and not Path(spec[key]).is_file():
                raise FileNotFoundError(f"{key}: {spec[key]}")
        print(f"{spec['name']}: drawing {len(pending)} images", flush=True)
        predictor, _ = build_predictor(spec, names, args)
        draw_images(pending, lambda source, _size: predictor(source), names, args)
    print(f"{spec['name']}: {len(jobs)} images in {output}", flush=True)


def draw_in_environment(backend, environment, args):
    command = [
        os.environ.get("CONDA_EXE") or "conda", "run", "--no-capture-output", "-n", environment, "python",
        str(Path(__file__).resolve()), "draw", "--baselines", "--backend", backend,
        "--dataset", str(args.dataset), "--output", str(args.output), "--manifest", str(args.manifest),
        "--device", args.device, "--imgsz", str(args.imgsz), "--conf", str(args.conf),
        "--iou", str(args.iou), "--max-det", str(args.max_det),
        "--splits", *args.splits,
    ]
    if args.overwrite:
        command.append("--overwrite")
    return subprocess.run(command, check=False).returncode


def run_baselines(args, environments, parser):
    if args.manifest is None:
        parser.error("Pass --manifest with checkpoints trained on the selected dataset.")
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        class_names = dataset_class_names(args.dataset, manifest.get("classes"))
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    specs = [spec for spec in manifest["models"] if spec.get("baseline", True)]
    if args.backend:
        specs = [spec for spec in specs if spec["backend"] == args.backend]
    names = [spec["name"] for spec in specs]
    if not specs or len(set(names)) != len(names) or any(Path(n).name != n or n.lower() in {".", "..", "gt"} for n in names):
        parser.error("Expected at least one baseline with a unique model directory name other than GT.")
    if any(spec["backend"] not in BACKENDS for spec in specs):
        parser.error("A baseline uses an unsupported backend.")

    failed = []
    for backend in BACKENDS:
        group = [spec for spec in specs if spec["backend"] == backend]
        if not group:
            continue
        if backend in environments:
            try:
                if draw_in_environment(backend, environments[backend], args):
                    failed.append(backend)
            except OSError as exc:
                print(f"{backend}: {exc}", file=sys.stderr)
                failed.append(backend)
            continue
        for spec in group:
            try:
                draw_baseline(spec, class_names, args)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                print(f"{spec['name']}: {exc}", file=sys.stderr)
                failed.append(spec["name"])
    return failed


def draw_main(argv=None):
    parser = argparse.ArgumentParser(description="Draw PNGs for YOLO weights, public baselines, or ground truth.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--weights", type=Path, help="Draw all train/val/test images using this local YOLO .pt file.")
    mode.add_argument("--baselines", action="store_true", help="Draw the public baseline models, reusing completed PNGs.")
    parser.add_argument("--gt", action="store_true", help="Draw ground truth alongside model results.")
    parser.add_argument("--dataset", default="pingwen", help="pingwen, bdfd9_v3, or a YOLO dataset directory.")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, help="Exact destination for the rendered PNGs.")
    destination.add_argument("--results-dir", type=Path, default=RESULTS_ROOT, help="Shared results root.")
    parser.add_argument("--name", help="Model directory name when drawing --weights.")
    parser.add_argument("--device", default="0", help="CUDA index or cpu.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=16)
    parser.add_argument("--manifest", type=Path, help="Dataset-specific JSON model list for --baselines.")
    parser.add_argument("--backend", choices=BACKENDS, help="Limit baseline drawing to this framework.")
    parser.add_argument("--backend-env", action="append", default=[], metavar="BACKEND=ENV",
                        help="Run a baseline framework in this Conda environment. Repeat as needed.")
    parser.add_argument("--overwrite", action="store_true", help="Redraw existing baseline or ground-truth PNGs.")
    parser.set_defaults(line_width=3, font_size=22, hide_labels=False, show_conf=True)
    args = parser.parse_args(argv)
    if args.weights is None and not (args.baselines or args.gt):
        parser.error("Choose --weights, --baselines, or --gt.")
    if not args.baselines and (args.backend or args.backend_env):
        parser.error("--backend and --backend-env require --baselines.")
    if args.baselines and (args.manifest is None or not args.manifest.is_file()):
        parser.error("--baselines requires an existing --manifest for the selected dataset.")
    if args.name is not None and args.weights is None:
        parser.error("--name requires --weights.")
    if min(args.imgsz, args.max_det) <= 0 or not (0 <= args.conf <= 1 and 0 <= args.iou <= 1):
        parser.error("Image size and max detections must be positive, and thresholds must be in [0, 1].")

    dataset, args.dataset = drawing_dataset(args.dataset)
    if not args.dataset.is_dir():
        parser.error(f"YOLO dataset directory not found: {args.dataset}")
    default_output = args.results_dir.expanduser().resolve() / dataset
    explicit_output = args.output
    args.output = (args.output or default_output).expanduser().resolve()
    if args.weights is not None:
        args.weights = args.weights.resolve()
        if args.weights.suffix.lower() != ".pt" or not args.weights.is_file():
            parser.error(f"Expected a local .pt checkpoint: {args.weights}")
        try:
            name = result_model_name(args.weights, args.name)
        except ValueError as error:
            parser.error(str(error))
        output = args.output if explicit_output else args.output / name
        jobs = image_jobs(args.dataset, output, args.splits)
        target_names = dataset_class_names(args.dataset) if (args.dataset / "data.yaml").is_file() else None
        predictor, names = build_ultralytics_predictor(args.weights, args, target_names)
        print(f"Drawing {len(jobs)} images to {output}", flush=True)
        draw_images(jobs, lambda source, _size: predictor(source), names, args)
        print(f"Saved {len(jobs)} images to {output}", flush=True)

    environments = {}
    for entry in args.backend_env:
        backend, _, environment = entry.partition("=")
        if backend not in BACKENDS or not environment or backend in environments:
            parser.error(f"Expected one BACKEND=ENV entry per framework: {entry}")
        environments[backend] = environment
    failed = []
    if args.gt:
        try:
            draw_ground_truth(args)
        except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
            print(f"GT: {exc}", file=sys.stderr)
            failed.append("GT")
    if args.baselines:
        failed.extend(run_baselines(args, environments, parser))
    if failed:
        print(f"Drawing incomplete: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "draw":
        return draw_main(argv[1:])
    if argv and argv[0] == "compare":
        from scripts.export_detection_comparison import main as compare_main

        return compare_main(argv[1:])
    return evaluate_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
