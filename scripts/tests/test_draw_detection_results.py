"""Verify full-dataset PNG-only drawing and one-time baseline reuse."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml
from PIL import Image

from scripts.evaluate_detection_metrics import align_yolo_val_predictions, append_efficiency_metrics
from scripts.evaluate_detection_metrics import draw_main as main
from scripts.evaluate_detection_metrics import main as evaluate
from scripts.evaluate_detection_metrics import native_predictions, parse_args
from scripts.export_detection_comparison import draw


class DrawDetectionResultsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset = self.root / "data"
        for split in ("train", "val", "test"):
            images = self.dataset / "images" / split / "nested"
            images.mkdir(parents=True)
            Image.new("RGB", (120, 80), "white").save(images / "one.jpg")
        self.common = ["--dataset", str(self.dataset), "--device", "cpu"]

    def write_ground_truth(self):
        (self.dataset / "data.yaml").write_text("names:\n  1: hole\n  0: row\n", encoding="utf-8")
        for split in ("train", "val", "test"):
            labels = self.dataset / "labels" / split / "nested"
            labels.mkdir(parents=True)
            label = "1 0.5 0.5 0.5 0.5\n" if split == "train" else ""
            (labels / "one.txt").write_text(label, encoding="utf-8")

    def test_own_weights_draw_every_split_without_a_manifest(self):
        weights = self.root / "run" / "weights" / "best.pt"
        weights.parent.mkdir(parents=True)
        weights.touch()
        extra = self.dataset / "images" / "train" / "nested" / "one.png"
        Image.new("RGB", (120, 80), "white").save(extra)
        records = [{"class_id": 0, "xyxy": [15, 25, 65, 55], "score": 0.8}]
        predictor = Mock(return_value=records)
        with contextlib.redirect_stdout(io.StringIO()):
            with patch("scripts.evaluate_detection_metrics.build_ultralytics_predictor", return_value=(predictor, ["defect"])):
                self.assertEqual(main(["--weights", str(weights), "--name", "Own",
                                       "--results-dir", str(self.root / "results"), *self.common]), 0)
        output = self.root / "results" / "Own"
        rendered = sorted(path for path in output.rglob("*") if path.is_file())
        self.assertEqual(len(rendered), 4)
        self.assertEqual({path.suffix for path in rendered}, {".png"})
        self.assertTrue((output / "train" / "nested" / "one.png.png").is_file())
        with Image.open(output / "test" / "nested" / "one.jpg.png") as image:
            self.assertEqual(image.size, (120, 80))
            self.assertEqual(image.getpixel((15, 55)), (255, 68, 68))
        self.assertEqual(predictor.call_count, 4)

    def test_baselines_resume_missing_images_and_exclude_experimental_entries(self):
        weights = self.root / "baseline.pt"
        weights.touch()
        manifest = self.root / "models.json"
        manifest.write_text(json.dumps({
            "classes": ["row", "col", "hole"],
            "models": [
                {"name": "Public", "backend": "ultralytics", "weights": str(weights)},
                {"name": "Proposed", "backend": "ultralytics", "baseline": False},
            ],
        }), encoding="utf-8")
        output = self.root / "baselines"
        args = ["--baselines", "--manifest", str(manifest), "--output", str(output), *self.common]
        predictor = Mock(return_value=[])
        with contextlib.redirect_stdout(io.StringIO()):
            with patch("scripts.evaluate_detection_metrics.build_predictor", return_value=(predictor, "mock")) as build:
                self.assertEqual(main(args), 0)
                self.assertEqual(main(args), 0)
                build.assert_called_once()
                self.assertEqual(predictor.call_count, 3)

                missing = output / "Public" / "val" / "nested" / "one.jpg.png"
                missing.unlink()
                self.assertEqual(main(args), 0)
                self.assertEqual(predictor.call_count, 4)
                self.assertEqual(main([*args, "--overwrite"]), 0)
                self.assertEqual(predictor.call_count, 7)
        rendered = sorted(path for path in output.rglob("*") if path.is_file())
        self.assertEqual(len(rendered), 3)
        self.assertEqual({path.suffix for path in rendered}, {".png"})
        self.assertTrue(missing.is_file())
        self.assertFalse((output / "Proposed").exists())

    def test_baseline_backends_can_run_in_separate_environments(self):
        self.write_ground_truth()
        manifest = self.root / "models.json"
        manifest.write_text(json.dumps({
            "classes": ["row"],
            "models": [{"name": "DETR", "backend": "mmdet"}, {"name": "RT-DETR", "backend": "rtdetrv2"}],
        }), encoding="utf-8")
        output = self.root / "results"
        with contextlib.redirect_stdout(io.StringIO()):
            with patch("scripts.evaluate_detection_metrics.subprocess.run", return_value=Mock(returncode=0)) as run:
                self.assertEqual(main([
                    "--baselines", "--gt", "--manifest", str(manifest), "--output", str(output),
                    "--backend-env", "mmdet=mmdet", "--backend-env", "rtdetrv2=rtdetr", "--overwrite",
                    *self.common,
                ]), 0)
        self.assertEqual(run.call_count, 2)
        for call, backend, environment in zip(run.call_args_list, ("mmdet", "rtdetrv2"), ("mmdet", "rtdetr")):
            command = call.args[0]
            self.assertEqual(command[1:6], ["run", "--no-capture-output", "-n", environment, "python"])
            self.assertEqual(command[command.index("--backend") + 1], backend)
            self.assertIn("--overwrite", command)
            self.assertNotIn("--backend-env", command)
            self.assertNotIn("--gt", command)
        self.assertTrue((output / "GT" / "test" / "nested" / "one.jpg.png").is_file())

    def test_ground_truth_uses_dataset_classes_and_only_outputs_pngs(self):
        self.write_ground_truth()
        output = self.root / "results"
        args = ["--gt", "--output", str(output), "--manifest", str(self.root / "unused.json"), *self.common]
        with contextlib.redirect_stdout(io.StringIO()):
            with patch("scripts.evaluate_detection_metrics.draw", wraps=draw) as renderer:
                self.assertEqual(main(args), 0)
                self.assertEqual(main(args), 0)
        self.assertEqual(renderer.call_count, 3)
        _, records, names, _ = renderer.call_args_list[0].args
        self.assertEqual(names, ["row", "hole"])
        self.assertEqual(records, [{"class_id": 1, "xyxy": [30, 20, 90, 60], "score": None}])
        self.assertEqual(len([path for path in output.rglob("*") if path.is_file()]), 3)
        self.assertEqual(len(list(output.rglob("*.png"))), 3)
        with Image.open(output / "GT" / "train" / "nested" / "one.jpg.png") as image:
            self.assertEqual(image.size, (120, 80))
            self.assertEqual(image.getpixel((30, 60)), (0, 153, 255))
        with Image.open(output / "GT" / "test" / "nested" / "one.jpg.png") as image:
            self.assertEqual(image.getpixel((30, 60)), (255, 255, 255))

    def test_missing_ground_truth_label_is_reported(self):
        self.write_ground_truth()
        label = self.dataset / "labels" / "train" / "nested" / "one.txt"
        label.unlink()
        output = self.root / "results"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(main(["--gt", "--output", str(output), *self.common]), 1)
        self.assertIn(repr(str(label.parent.resolve() / label.name)), errors.getvalue())
        self.assertFalse((output / "GT" / "train" / "nested" / "one.jpg.png").exists())

    def test_draw_mode_accepts_bdfd_alias_and_draws_weights_and_gt_together(self):
        dataset = self.root / "datasets" / "BDFD9_v3"
        images = dataset / "valid" / "images"
        labels = dataset / "valid" / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        Image.new("RGB", (120, 80), "white").save(images / "one.jpg")
        (labels / "one.txt").write_text("", encoding="utf-8")
        (dataset / "data.yaml").write_text("names: [defect]\n", encoding="utf-8")
        output = self.root / "results"
        weights = self.root / "best.pt"
        weights.touch()
        with contextlib.redirect_stdout(io.StringIO()), patch("pathlib.Path.home", return_value=self.root):
            with patch("scripts.evaluate_detection_metrics.build_ultralytics_predictor",
                       return_value=(lambda _: [], ["defect"])):
                self.assertEqual(evaluate(["draw", "--gt", "--dataset", "bdfd9_v3", "--weights", str(weights),
                                           "--name", "Ours", "--results-dir", str(output), "--splits", "val"]), 0)
        self.assertTrue((output / "GT" / "val" / "one.jpg.png").is_file())
        self.assertTrue((output / "Ours" / "val" / "one.jpg.png").is_file())

    def test_named_datasets_select_separate_annotations_configs_and_outputs(self):
        annotations = {}
        for name, folder in (("bdfd9_v3", "BDFD9_v3"), ("pingwen", "pingwen_coco")):
            annotation = self.root / "datasets" / folder / "annotations" / "instances_test2017.json"
            annotation.parent.mkdir(parents=True)
            annotation.touch()
            annotations[name] = annotation

        test_cases = (
            ("bdfd9_v3", "work_dirs/bdfd9_v3/detr_r50/seed_0", 278),
            ("pingwen", "work_dirs/detr_r50", 280),
        )
        for dataset, run, epoch in test_cases:
            with self.subTest(dataset=dataset), patch("pathlib.Path.home", return_value=self.root):
                run = self.root / run
                run.mkdir(parents=True)
                weights = run / f"best_coco_bbox_mAP_epoch_{epoch}.pth"
                config = run / "detr_r50.py"
                weights.touch()
                config.touch()
                args = parse_args(["--dataset", dataset, "--weights", str(weights), "--draw", "--gt",
                                   "--results-dir", str(self.root / "results"), "--name", "DETR"])
                self.assertEqual(args.backend, "mmdet")
                self.assertEqual(args.config, config)
                self.assertEqual(args.ann_file, annotations[dataset])
                self.assertEqual(args.img_folder, annotations[dataset].parent.parent)
                self.assertEqual(args.output, self.root / "results" / "DETR" / "metrics.tsv")
                default = parse_args(["--dataset", dataset, "--weights", str(weights), "--name", "DETR"])
                directory = "detection-results" if dataset == "pingwen" else "detection-results-bdfd9_v3"
                self.assertEqual(default.output.parent.parent.name, directory)
                self.assertEqual(args.draw_dir, args.output.parent / "overlays")

    def test_rtdetr_r18_uses_zero_based_annotations_and_shared_config(self):
        repo = self.root / "rtdetrv2_pytorch"
        (repo / "src").mkdir(parents=True)
        config = repo / "configs/rtdetrv2/rtdetrv2_r18vd_pingwen.yml"
        config.parent.mkdir(parents=True)
        config.touch()
        weights = repo / "output/rtdetrv2_r18vd_bdfd9_v3_seed0/best.pth"
        weights.parent.mkdir(parents=True)
        weights.touch()
        annotation = self.root / "datasets/BDFD9_v3/annotations_rtdetr/instances_test2017.json"
        annotation.parent.mkdir(parents=True)
        annotation.touch()
        with patch("pathlib.Path.home", return_value=self.root):
            args = parse_args(["--weights", str(weights), "--dataset", "BDFD9_v3", "--repo", str(repo)])
        self.assertEqual(args.backend, "rtdetrv2")
        self.assertEqual(args.ann_file, annotation)
        self.assertEqual(args.config, config)

    def test_yolo_val_json_uses_filenames_even_when_numeric_ids_exist(self):
        ground_truth = SimpleNamespace(cats={1: {"name": "hole"}},
                                      imgs={1: {"file_name": "test/images/two.jpg"},
                                            2: {"file_name": "test/images/1.jpg"}})
        source = [{"file_name": "1.jpg", "image_id": 1, "category_id": 1, "score": 0.8}]
        self.assertEqual(align_yolo_val_predictions(ground_truth, source)[0]["image_id"], 2)
        self.assertEqual(source[0]["image_id"], 1)
        ground_truth.imgs[3] = {"file_name": "test/images/nested/1.jpg"}
        with self.assertRaisesRegex(ValueError, "must identify one image"):
            align_yolo_val_predictions(ground_truth, source)
        ground_truth.cats = {0: {"name": "hole"}}
        with self.assertRaisesRegex(ValueError, "one-based"):
            align_yolo_val_predictions(ground_truth, source)

    def test_efficiency_columns_apply_to_overall_row_and_use_sorted_test_images(self):
        args = SimpleNamespace(
            backend="rtdetrv2", checkpoint=self.root / "best.pth", config=None, repo=None,
            img_folder=self.dataset, device="0", imgsz=640,
        )
        truth = SimpleNamespace(cats={0: {}, 1: {}}, imgs={3: {"file_name": "z.jpg"}, 2: {"file_name": "a.jpg"}})
        rows = [["Class"], ["Overall"], ["hole"]]
        result = {
            "parameters_after_conversion": 3023329, "forward_flops": 8200000000, "fps": 454.0, "device_name": "GPU",
        }
        with contextlib.redirect_stdout(io.StringIO()):
            with patch("scripts._forward_benchmark.benchmark_forward", return_value=result) as benchmark:
                append_efficiency_metrics(rows, args, truth)
        benchmark_args, paths = benchmark.call_args.args
        self.assertEqual((benchmark_args.device, benchmark_args.imgsz, benchmark_args.num_classes), ("0", 640, 2))
        self.assertEqual(paths, [self.dataset / "a.jpg", self.dataset / "z.jpg"])
        self.assertEqual(rows[0], ["Class", "Params (M)", "GFLOPs", "FPS", "FPS Device"])
        self.assertEqual(rows[1], ["Overall", "3.023329", "8.200", "454.00", "GPU"])
        self.assertEqual(rows[2], ["hole", "", "", "", ""])

    def test_yolo_weights_use_validator_export_with_exact_coco_split(self):
        weights = self.root / "best.pt"
        weights.touch()
        ground_truth = SimpleNamespace(
            cats={3: {"name": "hole"}, 7: {"name": "row"}},
            imgs={
                11: {"file_name": "images/test/nested/one.jpg"},
                29: {"file_name": "images/val/nested/one.jpg"},
            },
        )
        args = SimpleNamespace(
            backend="ultralytics", checkpoint=weights, img_folder=self.dataset,
            device="cpu", imgsz=640, batch=16,
        )

        class DetectionValidator:
            def get_dataloader(self, dataset_path, batch_size):
                image_paths = Path(dataset_path).read_text(encoding="utf-8").splitlines()
                return SimpleNamespace(dataset=SimpleNamespace(im_files=image_paths))

            def pred_to_json(self, predn, pbatch):
                self.jdict.append({
                    "image_id": "one", "file_name": "one.jpg", "category_id": 2,
                    "bbox": [20.125, 30, 50, 25], "score": 0.41534,
                })

        def val(**kwargs):
            self.assertEqual(
                {key: kwargs[key] for key in ("split", "device", "imgsz", "batch", "rect", "conf", "iou",
                                              "max_det", "quantize", "save_json")},
                {"split": "test", "device": "cpu", "imgsz": 640, "batch": 16, "rect": True,
                 "conf": 0.001, "iou": 0.7, "max_det": 300, "quantize": 32, "save_json": True},
            )
            validator = kwargs["validator"]()
            validator.jdict = []
            work = Path(kwargs["project"])
            data = yaml.safe_load(Path(kwargs["data"]).read_text(encoding="utf-8"))
            self.assertEqual(data["names"], {0: "row", 1: "hole"})
            loader = validator.get_dataloader(work / data["test"], kwargs["batch"])
            for path in loader.dataset.im_files:
                validator.pred_to_json({}, {"im_file": path})
            destination = work / kwargs["name"]
            destination.mkdir()
            (destination / "predictions.json").write_text(json.dumps(validator.jdict), encoding="utf-8")
            self.assertIs(validator.eval_json(kwargs), kwargs)

        model = SimpleNamespace(task="detect", names={0: "row", 1: "hole"}, val=Mock(side_effect=val))
        with patch.dict(sys.modules, {
            "ultralytics": SimpleNamespace(YOLO=Mock(return_value=model)),
            "ultralytics.models.yolo.detect": SimpleNamespace(DetectionValidator=DetectionValidator),
        }):
            predictions = native_predictions(args, ground_truth)
        self.assertTrue(model.val.called)
        self.assertFalse(Path(model.val.call_args.kwargs["project"]).exists())
        self.assertEqual(
            [(row["image_id"], row["category_id"], row["score"]) for row in predictions],
            [(11, 3, 0.41534), (29, 3, 0.41534)],
        )

    @unittest.skipUnless(importlib.util.find_spec("pycocotools"), "COCO evaluation dependency is missing")
    def test_metrics_and_drawing_share_predictions_and_keep_separate_thresholds(self):
        annotation = self.root / "test.json"
        annotation.write_text(json.dumps({
            "images": [
                {"id": 1, "file_name": "images/test/nested/one.jpg", "width": 120, "height": 80},
                {"id": 2, "file_name": "images/val/nested/one.jpg", "width": 120, "height": 80},
            ],
            "categories": [{"id": 3, "name": "defect"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "bbox": [20, 30, 50, 25],
                             "area": 1250, "iscrowd": 0}],
        }), encoding="utf-8")
        weights = self.root / "best.pt"
        weights.touch()
        predictions = [{"image_id": 1, "category_id": 3, "bbox": [20, 30, 50, 25], "score": 0.1}]
        output = self.root / "overlays"
        metrics = self.root / "metrics.tsv"
        with contextlib.redirect_stdout(io.StringIO()):
            with patch("scripts.evaluate_detection_metrics.ultralytics_predictions", return_value=predictions) as predict:
                self.assertEqual(evaluate([
                    "--backend", "ultralytics", "--checkpoint", str(weights), "--ann-file", str(annotation),
                    "--img-folder", str(self.dataset), "--device", "cpu", "--output", str(metrics),
                    "--draw-dir", str(output), "--gt", "--skip-benchmark",
                ]), 0)
        predict.assert_called_once()
        self.assertEqual(metrics.read_text(encoding="utf-8").splitlines()[1].split("\t")[3:7], ["100.00"] * 4)
        self.assertEqual(len(list(output.rglob("*.png"))), 4)
        self.assertEqual(len([path for path in output.rglob("*") if path.is_file()]), 4)
        relative = Path("images/test/nested/one.jpg.png")
        with Image.open(output / "predictions" / relative) as image, Image.open(output / "GT" / relative) as gt:
            self.assertEqual(image.size, gt.size)
            self.assertEqual(image.getpixel((20, 55)), (255, 255, 255))
            self.assertEqual(gt.getpixel((20, 55)), (255, 68, 68))
