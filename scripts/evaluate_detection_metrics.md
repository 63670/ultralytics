# evaluate_detection_metrics.py 用法

同一个脚本负责测试集评估、GPU FPS 和检测图。默认在 `runs/detection-results/<数据集名>/` 下直接创建 `GT/` 和各模型目录。用 `--name` 给模型目录命名，评估和绘图使用同一个名字，就会写到同一个模型目录。

## 同时计算指标和绘图

在对应框架的环境中运行。权重模式一次输出总体和逐类 AP、总体 P/R、Macro F1、参数量、GFLOPs 和 FPS。

```bash
conda activate tkz-yolo
cd ~/code/github/ultralytics

python scripts/evaluate_detection_metrics.py --dataset bdfd9_v3 \
  --weights runs/detect/BDFD9_v3/mcgi/14/weights/best.pt \
  --name MCGI --device 0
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
# 只画 GT，执行一次即可
python scripts/evaluate_detection_metrics.py draw --dataset bdfd9_v3 --gt

# 绘制自己的 YOLO 模型，基线也用同样的命令，换权重和名字
python scripts/evaluate_detection_metrics.py draw --dataset bdfd9_v3 \
  --backend ultralytics --weights runs/detect/BDFD9_v3/mcgi/14/weights/best.pt --name MCGI
```

MMDetection 和 RT-DETRv2 在对应的环境中运行。如果从各自的仓库调用，使用评估脚本的绝对路径。

```bash
# 在 MMDetection 仓库根目录
EVAL="$HOME/code/github/ultralytics/scripts/evaluate_detection_metrics.py"
python "$EVAL" draw --dataset bdfd9_v3 --backend mmdet \
  --weights work_dirs/bdfd9_v3/detr_r50/seed_0/best_coco_bbox_mAP_epoch_278.pth --name DETR-R50

# 在 RT-DETR/rtdetrv2_pytorch 仓库根目录
EVAL="$HOME/code/github/ultralytics/scripts/evaluate_detection_metrics.py"
python "$EVAL" draw --dataset pingwen --backend rtdetrv2 \
  --weights output/rtdetrv2_r18vd_pingwen/best.pth --name RT-DETR-R18
```

复测 BDFD9_v3 的 RT-DETRv2 时，换成 BDFD9_v3 的权重并用 `--dataset bdfd9_v3`。若找不到训练配置，补上 `--config /path/to/train.yml` 或 `--config /path/to/train.py`。RT-DETRv2 仓库不在默认位置时补上 `--repo /path/to/rtdetrv2_pytorch`。

脚本会跳过已经存在的 PNG，方便续画。更换权重或绘制阈值后，使用新 `--name`，或加 `--overwrite` 重新绘制。也可把 `--gt` 加到任意一条模型命令，同时绘制 GT。

## 标注与预测并排出图

`compare` 在同一结果目录中保存 PNG 和坐标 JSON，校验源图和导出图后再拼接。GT 导出可直接读取 `data.yaml`，导出模型时传权重和后端。直接用 `draw` 即可得到仅包含 PNG 的检测框结果。

```bash
python scripts/evaluate_detection_metrics.py compare --dataset bdfd9_v3 \
  --backend gt --splits test

python scripts/evaluate_detection_metrics.py compare --dataset bdfd9_v3 \
  --backend ultralytics --weights /path/to/yolov8n-best.pt --name YOLOv8n --splits test

python scripts/evaluate_detection_metrics.py compare --dataset bdfd9_v3 \
  --backend compose --models GT YOLOv8n --splits test
```

## 输出位置

```text
runs/detection-results/
  bdfd9_v3/
    GT/{train,val,test}/
    MCGI/
      metrics.tsv
      {train,val,test}/
    YOLOv8n/{train,val,test}/
    DETR-R50/{train,val,test}/
```

以上目录按实际运行模式生成。加 `--gt` 只需一次，即可将 GT 画到与模型并列的目录。评估加 `--draw` 时会把用于计算 AP 的候选框另存到对应模型的 `overlays/`。运行 `compare --backend compose` 后，拼图在 `comparison/`。`--output` 可覆盖单次操作的精确目标，评估时传 TSV 文件，`draw` 和 `compare` 时传目录。

如果只需本地整理已经绘制的样例，见[复制脚本用法](copy_selected_detection_results.md)。
