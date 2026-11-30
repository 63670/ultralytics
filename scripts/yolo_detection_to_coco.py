"""Convert split-first YOLO bounding-box labels to COCO JSON without copying images."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def read_classes(root: Path) -> list[str]:
    config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("data.yaml must contain a mapping")
    names = config.get("names")
    if names is None:
        names = (root / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
    if isinstance(names, dict):
        by_id = {str(index): name for index, name in names.items()}
        if set(by_id) != {str(index) for index in range(len(names))}:
            raise ValueError("data.yaml names must use consecutive class IDs starting at 0")
        names = [by_id[str(index)] for index in range(len(names))]
    if not isinstance(names, list) or not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Expected a nonempty list of class names in data.yaml or classes.txt")
    if len(set(names)) != len(names):
        raise ValueError("Class names must be unique")
    if "nc" in config and config["nc"] != len(names):
        raise ValueError("data.yaml nc does not match the number of class names")
    return names


def read_boxes(label: Path, width: int, height: int, category_ids: list[int]) -> list[dict]:
    boxes = []
    for line_number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        location = f"{label}:{line_number}"
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{location}: expected class_id cx cy width height for a YOLO detection box")
        try:
            class_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
        except ValueError as error:
            raise ValueError(f"{location}: invalid class ID or box coordinates") from error
        if not 0 <= class_id < len(category_ids):
            raise ValueError(f"{location}: class ID {class_id} is outside the class list")
        if not all(math.isfinite(value) for value in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
            raise ValueError(f"{location}: coordinates must be finite and box dimensions positive")
        left = max(0, (cx - bw / 2) * width)
        top = max(0, (cy - bh / 2) * height)
        right = min(width, (cx + bw / 2) * width)
        bottom = min(height, (cy + bh / 2) * height)
        if right <= left or bottom <= top:
            raise ValueError(f"{location}: box has no area inside its image")
        box_width, box_height = right - left, bottom - top
        boxes.append(
            {
                "category_id": category_ids[class_id],
                "bbox": [left, top, box_width, box_height],
                "area": box_width * box_height,
                "iscrowd": 0,
            }
        )
    return boxes


def convert_split(root: Path, split_dir: str, categories: list[dict]) -> tuple[dict, int, int]:
    images_dir, labels_dir = root / split_dir / "images", root / split_dir / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise ValueError(f"Expected both images/ and labels/ inside {root / split_dir}")
    paths = sorted(path for path in images_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"No images found in {images_dir}")

    category_ids = [category["id"] for category in categories]
    images, annotations = [], []
    backgrounds, missing_labels = 0, 0
    for image_id, path in enumerate(paths, start=1):
        with Image.open(path) as image:
            width, height = image.size
            if image.format == "JPEG" and image.getexif().get(274) in {6, 8}:
                width, height = height, width  # Match the dimensions used for rotated JPEGs in YOLO.
        images.append(
            {"id": image_id, "file_name": path.relative_to(root).as_posix(), "width": width, "height": height}
        )
        label = labels_dir / path.relative_to(images_dir).with_suffix(".txt")
        if label.is_file():
            boxes = read_boxes(label, width, height, category_ids)
        else:
            missing_labels += 1
            boxes = []  # YOLO also treats missing labels as background images.
        if not boxes:
            backgrounds += 1
        for box in boxes:
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, **box})
    coco = {"info": {}, "licenses": [], "images": images, "annotations": annotations, "categories": categories}
    return coco, backgrounds, missing_labels


def main(*, for_rtdetr: bool = False) -> None:
    default_output = "annotations_rtdetr" if for_rtdetr else "annotations"
    description = "Convert YOLO boxes to COCO JSON with zero-based class IDs for RT-DETR." if for_rtdetr else __doc__
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, required=True, help="YOLO root with data.yaml and train/valid/test")
    parser.add_argument("--output", type=Path, help=f"New annotation directory (default: DATA_ROOT/{default_output})")
    args = parser.parse_args()
    root = args.data_root.expanduser().resolve()
    output = args.output.expanduser().absolute() if args.output else root / default_output
    if output.exists() or output.is_symlink():
        parser.error(f"output directory already exists: {output}. Choose a new directory with --output.")
    try:
        names = read_classes(root)
        categories = [{"id": index, "name": name} for index, name in enumerate(names, start=0 if for_rtdetr else 1)]
        val_dir = "valid" if (root / "valid").is_dir() else "val"
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".yolo-coco-", dir=output.parent) as temporary:
            staged = Path(temporary) / "annotations"
            staged.mkdir()
            for split, source in (("train", "train"), ("val", val_dir), ("test", "test")):
                dataset, backgrounds, missing = convert_split(root, source, categories)
                name = f"instances_{split}2017.json"
                with (staged / name).open("w", encoding="utf-8") as file:
                    json.dump(dataset, file, ensure_ascii=False, allow_nan=False)
                    file.write("\n")
                print(
                    f"{source} -> {name}: {len(dataset['images'])} images, "
                    f"{len(dataset['annotations'])} boxes, {backgrounds} backgrounds "
                    f"(missing label files: {missing})."
                )
            staged.rename(output)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"COCO annotations: {output}")
    if for_rtdetr:
        print(f"num_classes: {len(names)}")
        print("remap_mscoco_category: False")
    else:
        print(f"metainfo = dict(classes={tuple(names)!r})")
        print(f"num_classes = {len(names)}")


if __name__ == "__main__":
    main()
