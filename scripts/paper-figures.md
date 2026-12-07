# 论文图表

检测框全量导出和指标见 [评估脚本用法](../tools/evaluate_detection_metrics.md)，本地筛图见 [复制脚本用法](../tools/copy_selected_detection_results.md)。以下命令从 Ultralytics 仓库根目录运行，路径按实际实验替换。

## 检测案例

RT-DETRv2 预测另存为 COCO JSON 时，选择与权重匹配的测试配置。示例在 RT-DETRv2 的 Python 环境运行。

```bash
RT="$HOME/code/github/RT-DETR/rtdetrv2_pytorch"
python tools/export_rtdetr_predictions.py --repo "$RT" \
  --config "$RT/configs/rtdetrv2/rtdetrv2_r18vd_pingwen_test.yml" \
  --checkpoint "$RT/output/rtdetrv2_r18vd_pingwen/best.pth" \
  --device cuda:0 --output runs/rtdetr_test_predictions.json
```

使用已经导出或复制好的图片拼图。列名对应输入下的目录名，图片按显式列表确定行序。

```powershell
python paper/compose_detection_figure.py --input "C:\Users\tankz\Desktop\MCGI-compare" --columns GT YOLOv8n RT-DETR-R18 Faster-R-CNN-R50 ours --output runs/figures/qualitative_preview.png
```

- [重绘框和字号](redraw-detection-labels.md)记录 `paper/redraw_detection_labels.py` 的输入、布局和输出。
- 已有一张拼图时，`node tools/relabel_qualitative_grid.cjs input.png output.png` 可重排旧版拼图上的显示标签。脚本依赖 Node.js 和 Sharp。

## 热力图

以下三个脚本根据权重和图像输出热力图，按需要选一个。`--source` 支持图片或图片目录。

```bash
WEIGHTS=/path/to/best.pt
IMAGES=/path/to/test/images

python tools/export_fpn_heatmaps.py --model "$WEIGHTS" --source "$IMAGES" \
  --output runs/heatmaps/fpn --device 0

python tools/export_head_heatmaps.py --model "$WEIGHTS" --source "$IMAGES" \
  --output runs/heatmaps/head --device 0 --level fuse

python tools/export_module_heatmaps.py --model "$WEIGHTS" --source "$IMAGES" \
  --output runs/heatmaps/module --list-layers

python tools/export_module_heatmaps.py --model "$WEIGHTS" --source "$IMAGES" \
  --layer model.4 --output runs/heatmaps/module --device 0
```

已有 `src/`、`yolov8n/` 和 `ours/` 三列图片时，可用下列命令生成本地预览。

```powershell
python paper/compose_heatmap_figure.py --input "C:\Users\tankz\Desktop\heat" --output runs/figures/heatmap_preview.png
```

## 标注分布与效率散点图

```powershell
python paper/plot_annotation_shapes.py --labels "C:\path\to\dataset\labels" --font "C:\Windows\Fonts\timesbd.ttf" --output runs/figures/annotation_shapes.png

python paper/plot_fps_accuracy.py --unlabeled --output runs/figures/fps_accuracy_unlabeled

python tools/plot_efficiency_tradeoff.py --input tools/efficiency_results.csv --output runs/figures/efficiency_tradeoff.svg
```

`plot_fps_accuracy.py` 从稿件表格取值，`--manuscript` 可指定数据来源。`--unlabeled` 便于手工标注，使用新的 `--output` 路径可保留稿件中的现有原图。`plot_efficiency_tradeoff.py` 从 CSV 生成精度、参数量、运算量和速度的对比图，`--model-labels` 可显示模型名。

## 固定输出的历史制图脚本

| 用法 | 用途 |
| --- | --- |
| `python paper/make_figures.py` | 生成 `paper/figures/tradeoff.*` |
| `python paper/make_bubble_figure.py` | 生成 `paper/figures/efficiency_bubble.*` |
| `python paper/make_efficiency_3d.py` | 生成 `paper/figures/efficiency_3d.*` |
| `python paper/draw_axis_gate_modules.py` | 重绘 MCE/GIU 结构图，见 [结构图说明](axis-gate-module-figures.md) |
| `python paper/JIOT_draft/scripts/draw_ribbon_cell_detail.py` | 重绘 ISA/MPU 模块图 |
| `python paper/JIOT_draft/scripts/draw_v3_modules.py` | 重绘 JIOT 第三版模块图 |

这些脚本的输出位置预先写在代码中。需要保留现有同名图时，在独立的工作副本中执行。

需要重新生成 MCE/GIU 的可编辑 PPT 时，把 `paper/create_mce_giu_ppt.mjs` 或 `paper/create_mce_giu_reference_ppt.mjs` 放在能加载 `@oai/artifact-tool` 的私有构建目录。按脚本头部说明配置 `PRESENTATIONS_SKILL_DIR`、`CODEX_RUNTIME_PYTHON` 和适用的 `RUNTIME_NODE_MODULES`，运行 `node create_mce_giu_ppt.mjs <输出目录>` 或 `node create_mce_giu_reference_ppt.mjs <新输出目录>`。

## 编译稿件

在 PowerShell 中任选目标稿件的编译命令。MiKTeX 已在 PATH 时可省略 `-TeXBin`。`paper/build.ps1` 是根目录旧稿的构建入口，会先重绘该版本的图。

```powershell
& ./paper/Elsevier/build.ps1 -TeXBin "C:/Users/tankz/application/MiKTex/miktex/bin/x64"
& ./paper/JIOT_draft/build.ps1 -TeXBin "C:/Users/tankz/application/MiKTex/miktex/bin/x64"
& ./paper/TIE_submission/build.ps1 -TeXBin "C:/Users/tankz/application/MiKTex/miktex/bin/x64"
```
