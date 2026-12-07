#!/usr/bin/env python3
"""Export RT-DETR predictions to COCO JSON for a configured validation dataset."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="RT-DETR PyTorch repository root.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--ann-file", type=Path,
                        help="Override val_dataloader.dataset.ann_file (for a subset).")
    return parser.parse_args()


def collect_predictions(args: argparse.Namespace, overrides: dict | None = None) -> list[dict]:
    """Collect the configured RT-DETRv2 validation predictions in COCO format."""
    sys.path.insert(0, str(args.repo))
    import torch
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver import TASKS

    dist_utils.setup_distributed(0, "builtin")
    overrides = {**(overrides or {}), "resume": str(args.checkpoint), "device": args.device}
    if args.ann_file:
        overrides.setdefault("val_dataloader", {}).setdefault("dataset", {})["ann_file"] = str(args.ann_file)
    cfg = YAMLConfig(str(args.config), **overrides)
    # The full evaluation checkpoint supplies the backbone weights.
    for section in cfg.yaml_cfg.values():
        if isinstance(section, dict) and section.get("pretrained") is True:
            section["pretrained"] = False
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.eval()
    model = solver.ema.module if solver.ema else solver.model
    model.eval()
    solver.postprocessor.eval()
    records = []
    with torch.no_grad():
        for samples, targets in solver.val_dataloader:
            samples = samples.to(solver.device)
            outputs = model(samples)
            sizes = torch.stack([target["orig_size"] for target in targets]).to(solver.device)
            results = solver.postprocessor(outputs, sizes)
            for target, result in zip(targets, results):
                image_id = int(target["image_id"].item())
                labels = result["labels"].tolist()
                boxes = result["boxes"].tolist()
                scores = result["scores"].tolist()
                for label, (x1, y1, x2, y2), score in zip(labels, boxes, scores):
                    if score < args.score_threshold:
                        continue
                    records.append({
                        "image_id": image_id,
                        "category_id": label,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": score,
                    })
    dist_utils.cleanup()
    return records


def main() -> None:
    args = parse_args()
    records = collect_predictions(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records), encoding="utf-8")
    print(f"Saved {len(records)} predictions to {args.output}")


if __name__ == "__main__":
    main()
