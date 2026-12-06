# 检测指标与结果图

## 同时计算指标和绘图

统一入口为 `tools/evaluate_detection_metrics.py`。常用实验传入 `--dataset` 和 `--weights` 即可评估测试集。默认使用可见的第一张显卡。对于 MMDetection，脚本读取权重所在实验目录的训练配置。存在多个候选配置时可用 `--config` 指定。

### Ultralytics

```bash
conda activate tkz-yolo
cd ~/code/github/ultralytics

python tools/evaluate_detection_metrics.py --dataset pingwen \
  --weights runs/detect/jiot-dcc-ablation/dcc-qdu/6/weights/best.pt --device 0
```

复测 YOLO 基线时，把 `--weights` 换成在所选数据集训练得到的 `best.pt`。

### MMDetection

```bash
conda activate mmdet
cd ~/code/github/mmdetection
EVAL="$HOME/code/github/ultralytics/tools/evaluate_detection_metrics.py"

python "$EVAL" --dataset bdfd9_v3 \
  --weights work_dirs/bdfd9_v3/faster_rcnn_r50/seed_0/best_coco_bbox_mAP_epoch_22.pth

python "$EVAL" --dataset pingwen \
  --weights work_dirs/faster_rcnn_r50/best_coco_bbox_mAP_epoch_49.pth --draw --gt
```

同样可将 `--weights` 换成对应数据集下 DETR-R50 或 Deformable DETR-R50 的最佳权重。配置无法自动选出时，传入该权重对应的 `--config /path/to/training_config.py`。

### RT-DETRv2

```bash
conda activate rtdetr
cd ~/code/github/RT-DETR/rtdetrv2_pytorch
EVAL="$HOME/code/github/ultralytics/tools/evaluate_detection_metrics.py"

python "$EVAL" --dataset pingwen --backend rtdetrv2 --repo "$PWD" \
  --config configs/rtdetrv2/rtdetrv2_r18vd_pingwen.yml \
  --weights output/rtdetrv2_r18vd_pingwen/best.pth --device 0
```

复测 BDFD9_v3 时使用 `--dataset bdfd9_v3`，同时换成该数据集训练使用的 YAML 和权重。

### 数据路径和输出

数据集名 `bdfd9_v3` 对应 `~/datasets/BDFD9_v3`。对 RT-DETRv2 优先读取 `annotations_rtdetr/`，其他模型读取 `annotations/`。数据集名 `pingwen` 对应 `~/datasets/pingwen_coco`，对 RT-DETRv2 使用 `~/datasets/pingwen_coco_rtdetr`。也可直接传入 COCO 数据集目录。默认读取 `instances_test2017.json`，图像路径须与 JSON 中的 `file_name` 对应。`--ann-file` 和 `--img-folder` 可覆盖这些路径。

指标默认写入实验目录的 `evaluation/<数据集名>/<权重文件名去掉扩展名>/metrics.tsv`。加 `--draw` 时输出 `overlays/predictions/`，再加 `--gt` 时同时输出 `overlays/GT/`。原尺寸预测框图标注类别和置信度。用 `--draw-conf` 或 `--draw-max-det` 修改显示阈值和最大框数，默认 0.25 和 16。P/R 使用 `--confidence` 指定的阈值，或默认采用宏平均 F1 最大的阈值。AP 使用同次推理得到的候选框，显示阈值只作用于 PNG。

原生推理支持 Ultralytics、MMDetection 和 RT-DETRv2。RT-DETRv2 R18 的已知训练目录可自动使用共享 R18 配置，其他运行可通过 `--repo` 和 `--config` 指定。已有 COCO 预测文件时，将 `--weights` 换为 `--predictions /path/to/predictions.json`。需要完全指定输入时，也可沿用 `--checkpoint`、`--backend`、`--config`、`--ann-file`、`--img-folder` 和 `--output`。

### 论文统一评估口径

论文对比表统一使用脚本输出的 COCO bbox 指标。所有模型使用同一测试划分和等价的标注框，使用 `area=all`、`maxDets=100` 报告总体及逐类别 AP。mAP@50:95 覆盖 IoU 0.50 到 0.95，间隔 0.05。P、R 和 Macro F1 在 IoU 0.50 下计算。默认对每个模型扫描测试集的预测分数，选取使宏平均 F1 最大的全类别共用阈值。也可用 `--confidence` 固定阈值，该选项只影响 P、R 和 F1。

YOLO 的 `--weights` 从所选 COCO 标注取出全部测试图像，用 Ultralytics 官方验证器生成候选框。默认 FP32、输入 640、batch 16、矩形 batch、候选分数下限 0.001、NMS IoU 0.7，验证的候选上限默认为 300 框/图，再由 COCOeval 应用 `maxDets=100`。MMDetection 和 RT-DETRv2 使用各自配置的后处理。

```bash
python tools/evaluate_detection_metrics.py --dataset bdfd9_v3 \
  --weights runs/detect/BDFD9_v3/mcgi/14/weights/best.pt \
  --device 0 --imgsz 640 --batch 16
```

使用 `--weights` 时，同一个 `metrics.tsv` 的 Overall 行还会报告参数量（M）、GFLOPs、FPS 和测速设备。参数量按同一份权重经推理融合或部署转换后的模型计算。运算量和帧率沿用 [前向测速协议](torch-fps-comparison.md) 的固定方形输入、FP32、batch 1 和缓存图像，从测试划分按文件名取最多 32 张。FPS 在 50 次预热后测 5 轮，每轮 200 次前向，不计读图、预处理、数据传输和模型外的后处理。CUDA 版本使用 CUDA Event，`--device cpu` 使用 CPU 时钟。指标评估的 `--batch` 不改变测速的 batch 1。

GFLOPs 在独立的无梯度前向中统计，乘加按 2 FLOPs 计。计数时关闭 PyTorch 的融合注意力路径，让计数器看到投影和注意力矩阵乘法，并用实际执行的卷积层输出尺寸补足可能漏计的卷积。FPS 在正常推理设置下单独计时。未注册的自定义算子（例如 MMCV 的可变形注意力采样和 RoIAlign）仍可能漏计。比较运算量时使用同一输入尺寸、PyTorch 版本和统计方式。只需要精度时可以加 `--skip-benchmark`，已有预测文件的入口直接复评精度。

已有 `yolo detect val ... save_json=True` 的输出时，可直接用 `--yolo-val-json` 复评。对齐时，图像用文件名匹配，类别 ID 按数据集的 YOLO 类别顺序从 1 开始。使用同一权重、图像划分、评估配置和 COCO 标注时，两种入口可直接比较。论文统一使用脚本的 TSV，验证器原生打印的 Class 表采用 Ultralytics 自己的匹配和 AP 计算。

```bash
python tools/evaluate_detection_metrics.py --dataset bdfd9_v3 \
  --yolo-val-json runs/detect/val/predictions.json \
  --output runs/detect/val/coco_metrics.tsv
```

## 只绘图

`tools/evaluate_detection_metrics.py draw` 默认遍历训练、验证和测试集。两种 YOLO 图像目录布局均可用，包括 `images/train` 和 `train/images` 风格。可传 `--splits test` 只画测试集。每张图只输出一张原分辨率的带框 PNG。将下面示例的权重路径换成自己模型的 `best.pt`，脚本会从权重读取类别名。

```bash
python tools/evaluate_detection_metrics.py draw --weights runs/detect/jiot-ribbon-attention/backbone-p3-p4/0/weights/best.pt
```

标准训练权重的结果放在对应实验的 `detection-results/{train,val,test}/`。可用 `--output` 指定其他路径。

标注框用 `--gt` 绘制，读取数据集的 `data.yaml` 类别和 `labels/{train,val,test}/`，输出 `runs/detection-baselines/GT/{train,val,test}/`。空标注文件对应无缺陷图，缺失标注文件会报错。

```bash
python tools/evaluate_detection_metrics.py draw --gt

# BDFD9_v3 全量 GT，使用独立输出目录
python tools/evaluate_detection_metrics.py draw --gt \
  --dataset "$HOME/datasets/BDFD9_v3" --output runs/detection-baselines/BDFD9_v3
```

公开基线复用仓库中的权重清单，结果放在 `runs/detection-baselines/<模型名>/{train,val,test}/`。在 YOLO 环境中运行下方命令，各框架环境名可按服务器配置调整。

```bash
python tools/evaluate_detection_metrics.py draw --baselines --gt \
  --backend-env mmdet=mmdet --backend-env rtdetrv2=rtdetr
```

基线和标注模式会复用已有 PNG，失败后可直接重跑同一命令补齐。更换权重、数据或绘制设置后，可指定新 `--output` 或加 `--overwrite`。预测默认使用 `--conf 0.25 --iou 0.7 --max-det 16`。用 `--backend` 可以单独跑当前环境中的一个框架。

## 标注与预测并排出图

`tools/evaluate_detection_metrics.py compare` 对同一批原图导出 GT 和预测框。所有列使用相同的类别颜色、线宽、字体，并保存原图分辨率 PNG 和坐标 JSON。标签使用与检测框同色的背景和无描边的白色文字。无检出也保存图片。此脚本不生成热力图，不修改论文原有图片，也不重新训练模型。

旧命令 `python tools/export_detection_comparison.py` 仍可用，参数与统一入口的 `compare` 子命令一致。

## 权重清单

`tools/detection_comparison_models.json` 包含论文主表的11个检测器。2026-10-18只读核对服务器日志后，以下 YOLO 运行的测试 AP50/AP 与论文表中的数字逐项匹配；使用这些对应 checkpoint，而不是自动选择分数最高的 seed。

| 模型 | runs/detect 下的实验 | AP50 / AP (%) |
| --- | --- | --- |
| YOLOv8n | yolov8n/yolov8n14 | 90.5 / 58.4 |
| YOLOv9t | yolov9t/yolov9t6 | 90.1 / 53.3 |
| YOLOv10n | yolov10n | 88.2 / 58.5 |
| YOLO11n | yolo11n/yolo11n20 | 93.3 / 60.8 |
| YOLO12n | yolo12n/yolo12n4 | 89.0 / 56.8 |
| YOLO26n | yolo26n/2 | 90.5 / 58.2 |
| PAGI-YOLO | axis-interp/1 | 97.2 / 65.5 |

RT-DETR 和 MMDetection 使用前次核对的训练配置与最佳权重路径，尚未通过本出图脚本重算 AP。若论文使用的 checkpoint 变更，先修改清单。不要使用 COCO 预训练模型替代纺织数据集训练后的权重。

## 运行

先将新增脚本与清单同步到服务器，在训练时的各框架环境中分别执行。统一使用同一绝对输出目录，默认遍历 train、val、test，可用 `--splits test` 缩小范围。

```bash
conda activate tkz-yolo
cd /home/tkz/code/github/ultralytics
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python tools/evaluate_detection_metrics.py compare --backend gt \
  --output /home/tkz/code/github/ultralytics/runs/detection_comparison

python tools/evaluate_detection_metrics.py compare --backend ultralytics --device 0 \
  --output /home/tkz/code/github/ultralytics/runs/detection_comparison
```

激活 MMDetection 的训练环境（本项目通常为 `mmdet`）：

```bash
conda activate mmdet
cd /home/tkz/code/github/mmdetection

python /home/tkz/code/github/ultralytics/tools/evaluate_detection_metrics.py compare \
  --backend mmdet --device 0 \
  --output /home/tkz/code/github/ultralytics/runs/detection_comparison
```

激活 RT-DETRv2 训练环境后：

```bash
cd /home/tkz/code/github/RT-DETR/rtdetrv2_pytorch

python /home/tkz/code/github/ultralytics/tools/evaluate_detection_metrics.py compare \
  --backend rtdetrv2 --device 0 \
  --output /home/tkz/code/github/ultralytics/runs/detection_comparison
```

全部模型导出后，在具有 Pillow 的环境中拼接。默认每张图片生成一行含 GT 和11个检测器的预览，文件名保持对应关系。

```bash
conda activate tkz-yolo
cd /home/tkz/code/github/ultralytics

python tools/evaluate_detection_metrics.py compare --backend compose \
  --output /home/tkz/code/github/ultralytics/runs/detection_comparison
```

若论文只展示部分模型，可指定列顺序并提高每个面板宽度：

```bash
python tools/evaluate_detection_metrics.py compare --backend compose --splits test \
  --models GT YOLOv8n YOLO11n YOLO26n RT-DETR-R18 Faster-R-CNN-R50 PAGI-YOLO \
  --panel-width 1280 \
  --output /home/tkz/code/github/ultralytics/runs/detection_comparison
```

同一路径的预览会被重写；各模型原尺寸图片不受此拼接操作影响。

## 输出与口径

```text
runs/detection_comparison/
  GT/{train,val,test}/原文件名.jpg.png
  YOLOv8n/{train,val,test}/原文件名.jpg.png
  ...
  PAGI-YOLO/{train,val,test}/原文件名.jpg.png
  comparison/{train,val,test}/原文件名.jpg.png
```

- 每个原尺寸 PNG 配套 `.json`，记录原图路径、像素尺寸、图像哈希和原图坐标。模型目录的 `manifest.json` 记录参数、图像清单、checkpoint/config哈希。类别按名称对齐，不凭框架的默认颜色猜类别。
- 默认显示阈值统一为0.25，最多100框；默认只显示类别名称，可对所有导出命令同时加 `--show-conf` 显示置信度，或 `--hide-labels` 只画框。统一样式须对 GT 和全部模型使用同样的绘图选项。
- YOLO 沿用原生预测接口，640方形 letterbox，NMS IoU默认0.7；RT-DETRv2 沿用其部署参考的640方形缩放、RGB 0–1输入和原生后处理，优先使用 EMA；RT-DETR类别顺序在清单中明确为row/col/hole。
- MMDetection 保留训练配置的测试预处理与原生后处理，仅移除需要标注元数据的 `LoadAnnotations`。已核对的三个配置使用保留宽高比的1333×800 Resize，而非640输入；`--imgsz` 不覆盖这些配置。此处是检测定性结果，不能将它等同于另行统一640输入的纯前向 FPS 测量。
- 不给 DETR 额外添加 YOLO NMS，不人为合并预测框。显示阈值用于定性图，不代表 AP 计算时的置信度阈值。
- GT 从 `images/<split>/` 对应的 `labels/<split>/` 读取 YOLO 检测标注；空文本表示正常样本。缺失标注直接报错，避免把漏文件当成正常样本。
- 所有划分均可用于内部查看，论文主检测对比图建议选择测试集同一批图片，图注明确数据划分和显示阈值。训练集案例如展示，应明确标为训练集。图片选择兼顾类别、困难场景和典型失败案例。

本地4项测试覆盖标注坐标、类别映射、无检出保存、三个数据划分的导出拼接和源图一致性检查；另以临时随机初始化的 PAC+GIU checkpoint 做过一次真实 Ultralytics CPU predict 接口验证。服务器清单中的全部权重和配置已确认存在。实际训练 checkpoint 的 GPU 批量推理，以及 MMDetection/RT-DETRv2 的运行验证，需要在对应服务器环境执行。

## 在 Windows 本地收集检测对比图

[复制脚本](../tools/copy_selected_detection_results.py)以手选目录中的完整文件名为准，例如 `frame.jpg.png`。它在全量结果目录下按模型查找同名图片，支持分散在 `train`、`val`、`test` 等子目录的结果。每个模型的匹配图片复制到输出目录下的同名子目录。全量结果中有 `GT` 目录时，标注图也一并复制。

在仓库根目录打开 PowerShell，先预览当前 MCGI-YOLO 对比图的匹配结果。确认后去掉末尾的 `--dry-run` 执行复制。

```powershell
python tools/copy_selected_detection_results.py `
  --selected "C:\Users\tankz\Desktop\MCGI-compare\ours" `
  --results "C:\Users\tankz\Desktop\detection-results" `
  --exclude MCGI ISU-YOLO `
  --dry-run
```

| 参数 | 用法 |
| --- | --- |
| `--selected` | 手选图片目录。图片直接放在该目录下，目录名可以自定。 |
| `--results` | 全量结果目录，其一级子目录为模型名或 `GT`。旧参数名 `--source` 仍可用。 |
| `--output` | 可选。指定对比图的输出根目录，省略时用 `--selected` 的上一级。旧参数名 `--compare` 仍可用。 |
| `--exclude` | 可选。用空格分隔要跳过的结果目录名，例如 `--exclude MCGI ISU-YOLO`。显式传入 `--selected` 时，可省略此参数以处理所有可写入的模型及 GT 目录。 |
| `--dry-run` | 可选。只列出匹配、已存在和异常情况。 |

换模型时修改 `--selected`，并按需修改 `--results` 和 `--exclude`。默认输出下，示例图片会分别存到 `MCGI-compare/GT/`、`MCGI-compare/YOLOv8n/` 等目录。重复运行时，已有的相同文件会跳过，已有的不同文件会保留并报告。如果某个模型的不同子目录中有同名图片且内容不同，脚本会列出冲突位置，供人工确认。
