# evaluate_detection_metrics.py 用法

同一个脚本负责测试集评估、GPU FPS 和检测图。`--results-dir` 指向直接存放 `GT/` 和各模型文件夹的目录。用 `--name` 让同一个模型的指标和预测图归入同一个子目录。数据集名可写 `pingwen`、`bdfd9_v3`，也可传对应格式的数据集根目录。

省略 `--results-dir` 时，自采集数据用 `runs/detection-results/`，BDFD9_v3 用 `runs/detection-results-bdfd9_v3/`。为不同数据集指定各自的结果目录，可以避免同名模型和图片相互覆盖。

## 同时计算指标和绘图

在对应框架的环境中运行。权重模式一次输出总体和逐类 AP、总体 P/R、Macro F1、参数量、GFLOPs 和 FPS。

```bash
conda activate tkz-yolo
cd ~/code/github/ultralytics

python scripts/evaluate_detection_metrics.py --dataset bdfd9_v3 \
  --weights runs/detect/BDFD9_v3/mcgi/14/weights/best.pt \
  --name MCGI --device 0 --results-dir runs/detection-results-bdfd9_v3
```

MMDetection 和 RT-DETRv2 同样用数据集加权重。在对应仓库和环境里用绝对路径调用本脚本。

```bash
# 在 MMDetection 仓库根目录
EVAL="$HOME/code/github/ultralytics/scripts/evaluate_detection_metrics.py"
python "$EVAL" --dataset bdfd9_v3 \
  --weights work_dirs/bdfd9_v3/faster_rcnn_r50/seed_0/best_coco_bbox_mAP_epoch_22.pth \
  --name Faster-R-CNN-R50

# 在 RT-DETR/rtdetrv2_pytorch 仓库根目录
EVAL="$HOME/code/github/ultralytics/scripts/evaluate_detection_metrics.py"
python "$EVAL" --dataset pingwen --backend rtdetrv2 --repo "$PWD" \
  --config configs/rtdetrv2/rtdetrv2_r18vd_pingwen.yml \
  --weights output/rtdetrv2_r18vd_pingwen/best.pth --name RT-DETR-R18
```

MMDetection 默认为权重旁的训练配置，也可显式使用 `--config`。复测 RT-DETRv2 的 BDFD9_v3 权重时，将数据集、权重和配置一并换成对应版本。BDFD9_v3 默认读取 `~/datasets/BDFD9_v3/annotations/instances_test2017.json`，RT-DETRv2 优先使用 `annotations_rtdetr/`。自采集数据的 COCO 根目录是 `~/datasets/pingwen_coco`，RT-DETRv2 使用 `~/datasets/pingwen_coco_rtdetr`。可用 `--ann-file` 和 `--img-folder` 覆盖路径。

### 论文统一评估口径

COCO bbox AP 使用 `area=all`、`maxDets=100`。默认在 IoU 0.50 下选择宏平均 F1 最大的阈值来报告 P 和 R，`--confidence` 可以固定该阈值。`--draw-conf` 和 `--draw-max-det` 只控制图片上的预测框。FPS 是融合或部署后的 FP32、batch 1 模型前向。最多使用 32 张测试图，预热 50 次，计时 5 轮，每轮 200 次前向。评估时的 `--batch` 不影响测速的 batch 1。只要准确率时可加 `--skip-benchmark`。

已有 COCO 预测可传 `--predictions`。已有 Ultralytics 的 `predictions.json` 则用下列命令按文件名对齐后计算 COCO 指标。

```bash
python scripts/evaluate_detection_metrics.py --dataset bdfd9_v3 \
  --yolo-val-json runs/detect/val/predictions.json --name MCGI-json
```

## 只绘图

`draw` 从 YOLO 数据读取类别名与图片，支持 `images/train` 和 `train/images` 两种布局。BDFD9_v3 的 `valid` 在输出中统一为 `val`。默认遍历训练、验证和测试集，可加 `--splits test` 只画测试集。每个样本保存一张原分辨率 PNG。

```bash
RESULTS=runs/detection-results-bdfd9_v3

# 自己的模型
python scripts/evaluate_detection_metrics.py draw --dataset bdfd9_v3 \
  --weights runs/detect/BDFD9_v3/mcgi/14/weights/best.pt --name MCGI --results-dir "$RESULTS"

# 批量绘制指定基线，按需附加 --backend-env mmdet=mmdet --backend-env rtdetrv2=rtdetr
python scripts/evaluate_detection_metrics.py draw --dataset bdfd9_v3 \
  --baselines --manifest /path/to/bdfd9_baselines.json --gt --device 0 --results-dir "$RESULTS"

# 也可单独画 GT
python scripts/evaluate_detection_metrics.py draw --dataset bdfd9_v3 +  --gt --results-dir "$RESULTS"
```

`--manifest` 中填该数据集上训练好的模型。示例：

```json
{
  "models": [
    {"name": "YOLOv8n", "backend": "ultralytics", "weights": "/path/to/yolov8n/weights/best.pt"},
    {"name": "DETR-R50", "backend": "mmdet", "weights": "/path/to/best.pth", "config": "/path/to/detr.py"}
  ]
}
```

RT-DETRv2 项另填 `repo` 和 `config`。其类顺序与数据集不同时填 `class_names`。可用 `--backend` 只处理一个框架。基线和 GT 会复用已有 PNG；换权重或绘图设置后使用新名称、结果根目录或 `--overwrite`。

## 标注与预测并排出图

`compare` 在同一结果目录中保存 PNG 和坐标 JSON，校验源图和导出图后再拼接。GT 导出可直接读取 `data.yaml`，模型导出需要对应数据集的 `--manifest`。直接用 `draw` 即可得到仅包含 PNG 的检测框结果。

```bash
python scripts/evaluate_detection_metrics.py compare --dataset bdfd9_v3 \
  --backend gt --splits test

python scripts/evaluate_detection_metrics.py compare --dataset bdfd9_v3 \
  --backend ultralytics --manifest /path/to/bdfd9_baselines.json --splits test

python scripts/evaluate_detection_metrics.py compare --dataset bdfd9_v3 \
  --backend compose --models GT YOLOv8n --splits test
```

## 输出位置

```text
runs/detection-results-bdfd9_v3/
  GT/{train,val,test}/
  MCGI/
    metrics.tsv
    {train,val,test}/
  YOLOv8n/{train,val,test}/
  DETR-R50/{train,val,test}/
```

以上目录按实际运行模式生成。加 `--gt` 只需一次，即可将 GT 画到与模型并列的目录。评估加 `--draw` 时会把用于计算 AP 的候选框另存到对应模型的 `overlays/`。运行 `compare --backend compose` 后，拼图在 `comparison/`。`--output` 可覆盖单次操作的精确目标，评估时传 TSV 文件，`draw` 和 `compare` 时传目录。

如果只需本地整理已经绘制的样例，见[复制脚本用法](copy_selected_detection_results.md)。
