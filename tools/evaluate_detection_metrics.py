#!/usr/bin/env python3
"""Report COCO box AP and macro precision/recall for a detector on a chosen split."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--checkpoint", type=Path, help="Weight file for native inference.")
    inputs.add_argument("--predictions", type=Path, help="Existing COCO detection-results JSON.")
    parser.add_argument("--ann-file", type=Path, required=True, help="COCO ground truth for the split to evaluate.")
    parser.add_argument("--output", type=Path, required=True, help="Path for the metrics TSV.")
    parser.add_argument("--backend", choices=("rtdetrv2", "ultralytics", "mmdet"), default="rtdetrv2")
    parser.add_argument("--config", type=Path, help="Model config for RT-DETRv2 or MMDetection.")
    parser.add_argument("--repo", type=Path, help="RT-DETRv2 PyTorch checkout.")
    parser.add_argument("--img-folder", type=Path, help="Root of the image paths listed in the COCO ground truth.")
    parser.add_argument("--device", default="0", help="Visible CUDA device index or cpu (default: 0).")
    parser.add_argument("--imgsz", type=int, default=640, help="Input size for Ultralytics (default: 640).")
    parser.add_argument("--confidence", type=float, help="Fixed P/R threshold; default selects the best macro-F1.")
    args = parser.parse_args()
    if args.confidence is not None and not 0 <= args.confidence <= 1:
        parser.error("--confidence must be in [0, 1].")
    if args.imgsz < 1 or (args.device != "cpu" and not args.device.isdecimal()):
        parser.error("--imgsz must be positive and --device must be a CUDA index or cpu.")
    if args.checkpoint:
        if args.img_folder is None or not args.img_folder.is_dir():
            parser.error("Native inference requires an existing --img-folder.")
        if args.backend != "ultralytics" and args.config is None:
            parser.error(f"--backend {args.backend} requires --config.")
        if args.backend == "rtdetrv2" and (args.repo is None or not (args.repo / "src").is_dir()):
            parser.error("RT-DETRv2 inference requires --repo pointing to rtdetrv2_pytorch.")
    inputs = (args.ann_file, args.predictions, args.checkpoint, args.config)
    for path in (path for path in inputs if path is not None):
        if not path.is_file() or args.output.resolve() == path.resolve():
            parser.error(f"Input must be an existing file different from --output: {path}")
    return args


def native_predictions(args: argparse.Namespace, ground_truth) -> list[dict]:
    category_ids = sorted(ground_truth.cats)
    if args.backend == "rtdetrv2":
        from export_rtdetr_predictions import collect_predictions

        if category_ids != list(range(len(category_ids))):
            raise ValueError("For native RT-DETRv2 inference, use custom COCO annotations with IDs 0 to K-1.")
        args.repo = args.repo.resolve()
        args.device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
        args.score_threshold = 0.0
        return collect_predictions(args, {
            "num_classes": len(category_ids),
            "remap_mscoco_category": False,
            "val_dataloader": {"dataset": {"img_folder": str(args.img_folder.resolve())}},
            "output_dir": str(args.output.parent.resolve()),
        })

    from export_detection_comparison import build_predictor

    # Use the repository's existing native decoding and name-to-class mapping.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    args.conf, args.iou, args.max_det = 0.001, 0.7, 100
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
    evaluator.evaluate()
    evaluator.accumulate()
    return evaluator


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


def main() -> None:
    args = parse_args()
    from pycocotools.coco import COCO

    ground_truth = COCO(str(args.ann_file))
    if args.predictions:
        predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    else:
        predictions = native_predictions(args, ground_truth)
    rows = report(run_coco(ground_truth, predictions), ground_truth, args.confidence)
    print("COCO bbox AP: area=all, maxDets=100. Overall AP values are mAP.")
    mode = "fixed confidence" if args.confidence is not None else "best macro-F1 on the evaluated split"
    print(f"P/R: macro average at IoU=0.50, {mode}.")
    csv.writer(sys.stdout, delimiter="\t", lineterminator="\n").writerows(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        csv.writer(output, delimiter="\t", lineterminator="\n").writerows(rows)
    print(f"Saved metrics to {args.output}")


if __name__ == "__main__":
    main()
