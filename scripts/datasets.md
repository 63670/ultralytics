# 数据准备

从 Ultralytics 仓库根目录运行。训练和评估应选用同一套已确定的图像划分。

## BDFD9_v3 的 YOLO 转 COCO

输入为数据集根目录，包含 `data.yaml` 和 `train/`、`val/` 或 `valid/`、`test/`。每个划分应含 `images/` 和 `labels/`。

```bash
DATASET="$HOME/datasets/BDFD9_v3"
python scripts/yolo_detection_to_coco.py --data-root "$DATASET"
python scripts/yolo_detection_to_rtdetr.py --data-root "$DATASET"
```

| 下游框架 | 输出目录 | 类别 ID |
| --- | --- | --- |
| MMDetection、统一评估的 YOLO 入口 | `$DATASET/annotations/` | 从 1 开始 |
| 本仓库对接的 RT-DETRv2 自定义数据流程 | `$DATASET/annotations_rtdetr/` | 从 0 开始，`remap_mscoco_category: False` |

两条命令都保留数据集现有划分，分别生成 `instances_train2017.json`、`instances_val2017.json` 和 `instances_test2017.json`。目标目录已存在时，用 `--output` 指向新目录，再在训练配置或评估命令中显式指定新标注路径。

## X-AnyLabeling 标注转 COCO

```bash
python scripts/prepare_xanylabeling_coco.py \
  --source /path/to/images-and-labelme-json \
  --classes /path/to/classes.txt --output /path/to/coco-dataset --seed 42
```

图片和同名 LabelMe JSON 放在同一输入目录，类别顺序取自 `classes.txt`。默认 7:1:2 划分。使用 `--reference-yolo /path/to/yolo-dataset` 可沿用已有 YOLO 的 train/val/test 划分。`--overwrite-generated` 会替换目标目录里由该脚本生成的标注和三套图片，重复导出时也可直接换新路径。

## 同步划分 YOLO 和 COCO

```powershell
python scripts/split_hybrid_dataset.py --source "C:\Users\tankz\Desktop\pingwen_hybrid" --output "datasets/pingwen_hybrid_split" --seed 42
```

输入布局、双格式输出结构和核验规则见 [同步划分说明](split_hybrid_dataset.md)。

## COCO 子集和预测格式转换

```bash
python scripts/make_coco_subset.py --annotations /path/to/instances_test2017.json \
  --images-file /path/to/selected-images.txt --output /path/to/instances_subset.json

python scripts/coco_predictions_to_yolo.py --annotations /path/to/instances_test2017.json \
  --predictions /path/to/predictions.json --output-dir /path/to/yolo-predictions
```

`--images-file` 每行一个图片名，与 COCO 标注的 `file_name` 对应。预测转 YOLO 可用 `--score-threshold` 筛选置信度，类别 ID 从 0 开始的预测需传 `--category-offset 0`。

本仓库的 `qualitative_7.txt`、`qualitative_8.txt` 和 `qualitative_9.txt` 是早期定性评估的选图名单。标注中的 `file_name` 与名单一致时，可将其传给 `--images-file`。
