# 训练与消融

## Ultralytics

在服务器的 Ultralytics 仓库根目录执行 [run_experiment.sh](run_experiment.sh)。`--data` 传训练数据集 YAML，`--device 0` 选第一张可见 GPU。用 `--seed 0` 跑一个种子，或用 `--seeds 0,6,14` 依次跑三个独立种子。

```bash
conda activate tkz-yolo
cd ~/code/github/ultralytics

DATA="$HOME/datasets/pingwen_yolo/data.yaml"
# BDFD9_v3 使用 DATA="$HOME/datasets/BDFD9_v3/data.yaml"

bash scripts/run_experiment.sh --device 0 --data "$DATA" --seeds 0,6,14 \
  yolov8n.pt jiot-dcc-ablation/yolov8n
```

同样的命令可以训练其他 YOLO 基线。替换权重名，并给不同数据集及模型分别指定实验目录。

| 模型 | MODEL 参数 |
| --- | --- |
| YOLOv8n | `yolov8n.pt` |
| YOLOv9t | `yolov9t.pt` |
| YOLOv10n | `yolov10n.pt` |
| YOLO11n | `yolo11n.pt` |
| YOLO12n | `yolo12n.pt` |
| YOLO26n | `yolo26n.pt` |

自定义 YAML 显式传 `pretrained=yolov8n.pt`，要从头训练可传 `pretrained=False`。DCC 与 QDU 实验先选择一个配置运行，沿用基线的权重、数据划分和种子。

```bash
CFG=ultralytics/cfg/models/v8

# QDU-only：保留原生 YOLOv8n 主干，两处上采样使用 QDU
bash scripts/run_experiment.sh --device 0 --data "$DATA" --seeds 0,6,14 \
  "$CFG/yolov8n-fabric-qdu.yaml" \
  jiot-dcc-ablation/qdu-only pretrained=yolov8n.pt

# DCC + BGU
bash scripts/run_experiment.sh --device 0 --data "$DATA" --seeds 0,6,14 \
  "$CFG/yolov8n-fabric-directional-contrast-bgu.yaml" \
  jiot-dcc-ablation/dcc-bgu pretrained=yolov8n.pt

# DCC + QDU
bash scripts/run_experiment.sh --device 0 --data "$DATA" --seeds 0,6,14 \
  "$CFG/yolov8n-fabric-directional-contrast-qdu.yaml" \
  jiot-dcc-ablation/dcc-qdu pretrained=yolov8n.pt
```

| 变体 | 配置文件（目录为 `ultralytics/cfg/models/v8`） | 实验目录示例 |
| --- | --- | --- |
| DCC-only | `yolov8n-fabric-directional-contrast.yaml` | `jiot-dcc-ablation/dcc-only` |
| QDU-only | `yolov8n-fabric-qdu.yaml` | `jiot-dcc-ablation/qdu-only` |
| MPU-only | `yolov8n-fabric-cell-detail.yaml` | `jiot-dcc-ablation/mpu-only` |
| DCC + MPU | `yolov8n-fabric-directional-contrast-cell-detail.yaml` | `jiot-dcc-ablation/dcc-mpu` |
| DCC + BGU | `yolov8n-fabric-directional-contrast-bgu.yaml` | `jiot-dcc-ablation/dcc-bgu` |
| DCC + QDU | `yolov8n-fabric-directional-contrast-qdu.yaml` | `jiot-dcc-ablation/dcc-qdu` |
| ISA + MPU | `yolov8n-fabric-ribbon-cell-detail.yaml` | `jiot-ribbon-attention/cell-detail-upsample` |
| MCGI-YOLO | `yolov8n-fabric-axis-interp.yaml` | `mcgi/full` |

默认训练输入为 640、batch 16、最多 300 轮、早停 patience 80。需要覆盖时，在实验名后追加 `imgsz=640 batch=16 epochs=300` 等训练参数。`DATA_YAML` 可设置默认数据集，`RUNS_DIR` 可覆盖输出根目录。

指定种子时，每次训练写入 `runs/detect/<实验名>/<种子>/`。脚本在训练结束后用验证集选择的 `weights/best.pt` 跑 `split=test`，并写入 `test_metrics.log` 和 `test/`。测试成功后，仅保留本次训练的 `best.pt`。同一个实验目录已存在时，脚本会拒绝覆盖。论文跨框架对比请用 [统一 COCO 评估](evaluate_detection_metrics.md#论文统一评估口径) 重新统计。

### 已训练权重单独测试

```bash
yolo detect val model="runs/detect/jiot-dcc-ablation/dcc-qdu/6/weights/best.pt" \
  data="$DATA" split=test device=0 imgsz=640 batch=16 conf=0.001 iou=0.7 max_det=16
```

## MMDetection

在 MMDetection 仓库根目录运行 `tools/run_experiment.py`。以下示例用第一张显卡、单种子。任选一条模型命令。

```bash
conda activate mmdet
cd ~/code/github/mmdetection

python tools/run_experiment.py configs/pingwen/detr_r50_300e.py \
  --work-dir work_dirs/pingwen/detr_r50/seed_0 --device 0 --seed 0

python tools/run_experiment.py configs/pingwen/deformable_detr_r50_300e.py \
  --work-dir work_dirs/pingwen/deformable_detr_r50/seed_0 --device 0 --seed 0

python tools/run_experiment.py configs/pingwen/faster_rcnn_r50_300e.py \
  --work-dir work_dirs/pingwen/faster_rcnn_r50/seed_0 --device 0 --seed 0
```

训练 BDFD9_v3 时，传入已经配置好该数据集的对应 `.py` 文件，并使用 `work_dirs/bdfd9_v3/<模型>/seed_0`。该配置需同时指定训练、验证、测试路径、类别及类别数。训练入口的 `--cfg-options` 只传给训练过程，自动测试仍从传入的配置文件读取测试数据。

自动测试使用 `best_coco_bbox_mAP_*.pth` 等最佳权重，结果写入 `test_metrics.log`，权重路径写入 `test_checkpoint.txt`。测试成功后运行器会清理其他检查点。断电后，可用下面的命令从原工作目录剩余的最近检查点恢复训练。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs/pingwen/faster_rcnn_r50_300e.py \
  --work-dir work_dirs/pingwen/faster_rcnn_r50/seed_0 --resume
```

只复测已有权重时，可直接运行 `tools/test.py <配置.py> <权重.pth>`，或用 [统一评估脚本](evaluate_detection_metrics.md#同时计算指标和绘图) 生成逐类和总体 TSV。

## RT-DETRv2

在 RT-DETR 的 `rtdetrv2_pytorch` 目录运行。把 `PRETRAINED` 改成实际 R18vd 预训练权重。

```bash
conda activate rtdetr
cd ~/code/github/RT-DETR/rtdetrv2_pytorch

PRETRAINED=/path/to/rtdetrv2_r18vd_pretrained.pth
TRAIN=configs/rtdetrv2/rtdetrv2_r18vd_pingwen.yml
TEST=configs/rtdetrv2/rtdetrv2_r18vd_pingwen_test.yml
RUN=output/rtdetrv2_r18vd_pingwen/seed_0

python tools/run_experiment.py "$TRAIN" --test-config "$TEST" \
  --pretrained "$PRETRAINED" --output-dir "$RUN" --device 0 --seed 0
```

训练 BDFD9_v3 时，换成对应的训练和测试 YAML，设置 `num_classes: 9`、`remap_mscoco_category: False`，并指向 BDFD9_v3 的三份 `annotations_rtdetr/instances_*2017.json`。测试配置中的 `val_dataloader` 指向测试标注。选择新输出目录，便于区分两套数据集。

如果已有 `best.pth`，可用同一测试配置单独复测：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py -c "$TEST" -r "$RUN/best.pth" --test-only
```

查看逐类 AP 和统一的总体 P/R 时，使用[统一评估脚本](evaluate_detection_metrics.md#同时计算指标和绘图)。

## MCGI 专用复现工具

新训练沿用 [run_experiment.sh](run_experiment.sh)。历史 CA、双线性和 CARAFE 对照实验可用 `python scripts/run_mcgi_targeted.py --variant ca --seeds 0 1 2 --device 0`。将 `ca` 换成 `bilinear` 或 `carafe` 可运行对应变体，`references` 复评历史权重，`summarize` 汇总结果。默认输出到 `runs/detect/targeted-mcgi-isolated`。`python scripts/run_mcgi_targeted_queue.py` 是历史双 GPU 固定队列，默认调度 GPU 0 和 1。

CA、双线性、CARAFE 及其他参考模块的复跑命令见 [MCGI 模块对照](mcgi-targeted-comparisons.md)。

## 复跑早期消融配置

以下配置均位于 `ultralytics/cfg/models/v8/`。将表中的文件名和运行目录代入 [Ultralytics 训练命令](#ultralytics)。

| 实验 | 配置文件 | 运行目录示例 |
| --- | --- | --- |
| YOLOv8n 基线 | `yolov8n.yaml` | `ablation-axis-gate/baseline` |
| MCE 单模块 | `yolov8n-fabric-axis-residual.yaml` | `ablation-axis-gate/axis-only` |
| GIU 单模块 | `yolov8n-fabric-interp.yaml` | `ablation-axis-gate/gate-only` |
| MCE + GIU | `yolov8n-fabric-axis-interp.yaml` | `ablation-axis-gate/axis-gate` |
| 双处 CAFR-Lite | `yolov8n-fabric-axis-cafr-lite.yaml` | `fabric-stability/lite` |
| 仅 P5→P4 CAFR-Lite | `yolov8n-fabric-axis-cafr-lite-p4.yaml` | `fabric-stability/lite-p4` |
| 有界轴向 + CAFR-Lite | `yolov8n-fabric-axis-bounded-cafr-lite.yaml` | `fabric-stability/bounded-cafr` |
| 有界轴向 + GIU | `yolov8n-fabric-axis-bounded-interp.yaml` | `fabric-stability/bounded-interp` |
| Phase + 融合后 Sobel | `yolov8n-fabric-phase-sobel-neck.yaml` | `phase-sobel-neck-v2` |
| Phase + 主干 P3 Sobel | `yolov8n-fabric-sobel-p3-phase.yaml` | `sobel-p3-phase-control-v2` |

复现 MCE/GIU 的五种子设置时使用 `--seeds 0,1,2,3,4`，并在训练命令后追加 `pretrained=yolov8n.pt optimizer=auto deterministic=True mosaic=1.0 scale=0.5 close_mosaic=10`。Phase/Sobel v2 同样用五个种子，并指定 `workers=4`。

单独复跑 CAFR-Lite 的训练配方时，可将 `cfg` 换成 `fabric-stability-schedule.yaml` 或 `fabric-stability-geometry.yaml`，并给各配方使用独立的 `name`。

```bash
yolo detect train \
  cfg=ultralytics/cfg/experiments/fabric-stability-geometry.yaml \
  model=ultralytics/cfg/models/v8/yolov8n-fabric-axis-cafr-lite.yaml \
  pretrained=yolov8n.pt data="$DATA" seed=0 device=0 \
  project="$PWD/runs/fabric-stability" name=lite-geometry-s0
```

需要查看已完成消融的测试日志时，可运行下列命令。

```bash
find runs/detect/ablation-axis-gate -name test_metrics.log -print -exec cat {} \;
```
