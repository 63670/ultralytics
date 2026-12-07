# RK3566 上评估 RKNN 模型精度

本文记录 MCGI-YOLO 和 YOLOv8n 在 RK3566 Linux 板端的评估流程：在训练服务器上把 `.pt` 导出为 RKOPT ONNX，再用 RKNN-Toolkit2 转成 INT8，最后直接在板端跑测试集。输出 P、R、mAP@50 和 mAP@50:95。

| 评估项 | 论文测试设置 |
| --- | --- |
| MCGI-YOLO 权重 | `runs/detect/axis-interp/1/weights/best.pt` |
| YOLOv8n 权重 | `runs/detect/yolov8n/yolov8n14/weights/best.pt` |
| 测试集 | `pingwen_yolo` 的 `images/test` 和 `labels/test`，81 张图、91 个标注框 |
| 类别顺序 | `0=row, 1=col, 2=hole` |
| 模型输入 | Batch 1、640×640、RGB、方形 LetterBox（填充值 114） |
| 评估参数 | `conf=0.001`、按类别 NMS、`IoU=0.7`、`max_det=16`、开启 multi-label |

## 1. 在服务器导出 RKOPT ONNX

在训练权重所在的 Ultralytics 仓库中运行。[RKOPT 导出脚本](export_rkopt_onnx.py)保留自定义模块，并导出板端评估器需要的原始检测头输出。

```bash
conda activate tkz-yolo
cd /home/tkz/code/github/ultralytics

DATA=/home/tkz/datasets/pingwen_yolo
OUT="$PWD/exports/rk3566_eval"
mkdir -p "$OUT"

python scripts/export_rkopt_onnx.py \
  --weights runs/detect/axis-interp/1/weights/best.pt \
  --output "$OUT/mcgi-yolo.onnx" --imgsz 640 --opset 12

python scripts/export_rkopt_onnx.py \
  --weights runs/detect/yolov8n/yolov8n14/weights/best.pt \
  --output "$OUT/yolov8n.onnx" --imgsz 640 --opset 12
```

两个 ONNX 都应有 9 个输出：P3、P4、P5 各一组 `box`（原始 DFL logits）、`class` 和 `score_sum`。旁边的 `.rkopt.json` 记录输出形状、类别名及权重哈希。板端程序兼容 6 个或 9 个原始输出，不支持标准 Ultralytics ONNX 的已解码单输出。

## 2. 转换 INT8 RKNN

在同一个服务器终端中操作。使用与板端运行库和驱动兼容的 [RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2)，两模型共用一份训练图片校准清单。复现时优先复用原校准清单和 Toolkit 版本；历史结果文件没有记录校准清单的内容。如果已有旧清单，将 `CALIB` 指向它；否则从 `images/train` 生成，不使用测试图片校准。

```bash
conda activate tkz-rknn2
CALIB="$OUT/calibration.txt"

if [ ! -s "$CALIB" ]; then
  find "$DATA/images/train" -type f \
    \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' \) \
    | LC_ALL=C sort > "$CALIB"
fi
wc -l "$CALIB"

python - "$OUT" "$CALIB" <<'PY'
import sys
from pathlib import Path

from rknn.api import RKNN

output, calibration = map(Path, sys.argv[1:])
if not calibration.read_text().strip():
    raise RuntimeError("Calibration image list is empty")


def check(step, result):
    if result not in (0, None):
        raise RuntimeError(f"{step} failed: {result}")


for name in ("mcgi-yolo", "yolov8n"):
    rknn = RKNN(verbose=True)
    try:
        check("config", rknn.config(
            target_platform="rk3566",
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
        ))
        check("load_onnx", rknn.load_onnx(model=str(output / f"{name}.onnx")))
        check("build", rknn.build(do_quantization=True, dataset=str(calibration)))
        check("export_rknn", rknn.export_rknn(str(output / f"{name}.rknn")))
    finally:
        rknn.release()
PY
```

板端程序输入 RGB `uint8`；`/255` 已由转换时的归一化配置处理。RKNN Model Zoo 的转换示例默认使用 COCO 校准清单；复现此实验时应使用布匹训练图像。

## 3. 传输模型和测试集

在服务器运行。将 `BOARD` 换成板端 SSH 地址，确认板端目录中的 `images/test`、`labels/test` 没有其他测试留下的文件。测试图片保持原始尺寸；标注为同名 YOLO `.txt`，正常图保留空标注文件。

```bash
BOARD='用户名@板子IP'

tar -C "$DATA" -czf "$OUT/pingwen-test.tar.gz" images/test labels/test
ssh "$BOARD" 'mkdir -p "$HOME/yolov8_eval/model"'
scp "$OUT/mcgi-yolo.rknn" "$OUT/yolov8n.rknn" "$BOARD:yolov8_eval/model/"
scp "$OUT/pingwen-test.tar.gz" "$BOARD:yolov8_eval/"
```

如果板上的 `~/rknn_model_zoo` 只有[官方原版 YOLOv8 示例](https://github.com/airockchip/rknn_model_zoo/tree/main/examples/yolov8)，先从 Windows PowerShell 同步我们添加的三个评估源码：

```powershell
$board = '用户名@板子IP'
$cpp = 'C:/Users/tankz/code/github/rknn_model_zoo/examples/yolov8/cpp'

scp "$cpp/eval_main.cc" "$cpp/eval_core.cc" "$cpp/eval_core.h" "${board}:rknn_model_zoo/examples/yolov8/cpp/"
```

修改版 RKNN Model Zoo 中的 `examples/yolov8/cpp/EVALUATION.zh-CN.md` 也记录了其他目录布局、交叉编译方式和评估器选项。

## 4. 在 RK3566 Linux 上编译和运行

以下命令在 64 位 RK3566 Linux 板端执行，直接使用 `g++`，无需 CMake。若板上已有同版本的 `rknn_yolov8_eval`，可以跳过编译。将 `ZOO` 改成板上实际的 Model Zoo 路径；如果使用已经验证可用的 SDK 运行库，可把 `RKNN_LIB` 指向该 `librknnrt.so` 所在的目录。

```bash
ZOO="$HOME/rknn_model_zoo"
EVAL="$HOME/yolov8_eval"
RKNN_LIB="$ZOO/3rdparty/rknpu2/Linux/aarch64"

cd "$ZOO"
g++ -O3 -std=c++11 \
  examples/yolov8/cpp/eval_main.cc examples/yolov8/cpp/eval_core.cc \
  -Iexamples/yolov8/cpp -I3rdparty/rknpu2/include -I3rdparty/stb_image \
  -L"$RKNN_LIB" -lrknnrt -ldl -pthread \
  -o "$EVAL/rknn_yolov8_eval"

cd "$EVAL"
tar -xzf pingwen-test.tar.gz
export LD_LIBRARY_PATH="$RKNN_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

./rknn_yolov8_eval \
  --models model/mcgi-yolo.rknn model/yolov8n.rknn \
  --images images/test --labels labels/test \
  --names row,col,hole --preprocess ultralytics \
  --conf 0.001 --nms 0.7 --max-det 16 \
  --output eval_results

cat eval_results/comparison.csv
```

按此流程导出的两个模型启动时应打印 `Input: 1x640x640x3 RGB; classes=3; outputs=9`。只测一个模型时，`--models` 后只留它的路径。评估器按原图坐标统计 AP，使用 CPU 预处理和后处理，不依赖 RGA。

## 5. 解读和复核结果

- `comparison.csv`：整体 P、R、mAP 和 P/R 工作阈值。CSV 数值为 0 到 1，终端打印百分数。
- `<model>.json`：运行参数、逐类结果和各 IoU 阈值下的 AP。复现时核对 `max_det=16`、`multi_label=true`、`clip_boxes=false`，以及 81 张图片均有标注文件。
- `<model>.predictions.csv`：每张图的预测类别、置信度和浮点检测框，用于排查精度差异。

`--conf 0.001` 是收集 AP 候选框的最低分数。复现论文时不加 `--pr-conf`：默认在 IoU 0.50 下选择各模型最佳类别平均 F1 对应的置信度位置，再报告宏平均 P 和 R。mAP@50:95 是十个 IoU 阈值（0.50 到 0.95，步长 0.05）上 mAP 的均值。与量化前权重对比时，PyTorch 测试应使用相同图片、固定 640×640 LetterBox（`rect=False`）和一致的候选框筛选设置。

历史 INT8 实测值可从仓库读取：

```bash
git show b3a58b41b:paper/eval_results_pr/comparison.csv
```

## 6. 排查 ISU-YOLO 的 `Not` 算子错误

如果评估器已经打印 9 个输出，但 `rknn_run` 在 `/model.4/Not` 报 `fallback cpu failed`，故障发生在 RKNN 图执行阶段。`Not` 来自 P3 的 ISA 注意力填充掩码。固定 640×640 输入时，P3 和 P4 的特征图分别为 80×80 和 40×40，两个方向都满足条带分组的尺寸要求，RKOPT 导出会省去全有效的掩码。

复用原训练权重，重新导出 ONNX 并检查算子：

```bash
conda activate tkz-yolo
cd /home/tkz/code/github/ultralytics
DATA=/home/tkz/datasets/pingwen_yolo
OUT="$PWD/exports/rk3566_eval"

python scripts/export_rkopt_onnx.py \
  --weights runs/detect/jiot-ribbon-attention/cell-detail-upsample/6/weights/best.pt \
  --output "$OUT/isu-yolo-rkopt.onnx" --imgsz 640 --opset 12

python -c 'import onnx, sys; g = onnx.load(sys.argv[1]).graph; print("Outputs:", len(g.output)); print("Not nodes:", [n.name for n in g.node if n.op_type == "Not"])' \
  "$OUT/isu-yolo-rkopt.onnx"
```

应看到 `Outputs: 9` 和 `Not nodes: []`。用第 2 节的相同流程转换，模型循环改为 `for name in ("isu-yolo-rkopt",):`，复用训练图片校准清单。将新生成的 `isu-yolo-rkopt.rknn` 放到板端评估目录，在现有 `~/yolov8/cpp` 布局下执行：

```bash
./rknn_yolov8_eval \
  --models isu-yolo-rkopt.rknn --images ../images/test --labels ../labels/test \
  --names row,col,hole --preprocess ultralytics \
  --conf 0.001 --nms 0.7 --max-det 16 --output eval_results_isu_rkopt
```

如果新模型仍然失败，用同一评估器和环境运行已验证可用的模型作为对照。记录新日志中第一个失败的算子、服务器 `python -m pip show rknn-toolkit2` 的版本和板端 `ldd ./rknn_yolov8_eval | grep -F librknnrt` 的实际运行库路径。

| 模型 | P | R | mAP@50 | mAP@50:95 |
| --- | ---: | ---: | ---: | ---: |
| MCGI-YOLO | 97.599% | 93.001% | 96.685% | 64.020% |
| YOLOv8n | 88.323% | 81.316% | 90.193% | 57.290% |

精度评估包含读图、预处理、推理、后处理和指标计算。需要复测论文中的 23 / 33 FPS 时，另用[纯模型推理测速流程](benchmark_rknn.md)测同一批 RKNN 文件。

可在仓库根目录运行 RKOPT 导出回归测试。

```bash
python -m unittest discover -s scripts/tests -p test_rkopt_export.py -v
```
