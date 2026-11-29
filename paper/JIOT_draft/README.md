# JIOT 草稿

主文件为 `manuscript.tex`，编译结果为同目录的 `manuscript.pdf`。

本稿采用 `../templates/bare_jrnl_new_sample4.tex` 的 `lettersize,journal` 文档选项，使用本目录的 `IEEEtran.cls` 和 `IEEEtran.bst`。

当前检测器 **ISU-YOLO** 配置为 `ultralytics/cfg/models/v8/yolov8n-fabric-ribbon-cell-detail.yaml`。P3/P4 骨干的交错条带注意力（ISA）对应 `C2fRibbonAttention`，两处颈部的单元细节上采样（CDU）对应 `CellDetailUpsample`。

用户提供的结果对应 `runs/detect/jiot-ribbon-attention/cell-detail-upsample/6/weights/best.pt`。测试集共 81 张图、91 个实例，Precision 为 91.0%，Recall 为 97.7%，mAP50 为 96.8%，mAP50–95 为 66.8%。融合后参数量为 3,023,329，计算量为 8.2 GFLOPs。RTX 3090 的独立测速结果为 454 FPS，论文使用 FP32、batch=1、640×640 的模型前向口径。验证日志的 1.7 ms 属于验证阶段计时。

对比表中 Ultralytics 模型的 P、R、mAP50 和 mAP50–95 来自各自的 `test_metrics.log`。YOLO26n 使用 `runs/detect/yolo26n/2/test_metrics.log`，对应 90.3%、86.2%、90.5%、58.2%。RT-DETR-R18、DETR-R50、Deformable DETR-R50 和 Faster R-CNN-R50 的 P、R 沿用 JMS 主对比表中同名、同组 mAP 的记录。

## 本轮改稿说明

- 全文以生产线织物疵点检测为主线。引言分别交代方向性证据的长程关联和细尺度边界恢复，相关工作按织物检测、分组注意力和上采样组织。方法节依次介绍瑕疵与网络、ISA 和 CDU。原系统节压缩到实验的数据采集小节，停机和云端上报在原型流程段交代。实验节合并了数据、协议、检测器对比、消融和误差分析。
- 正文沿用四张用户原图。Fig. 1 为 `typical.png`，Fig. 2 为 `fig3.png`，Fig. 4 为 `fig1.png`，Fig. 6 为 `compare.png`。Fig. 3 单独展示注意力分组和四位置零和校正，Fig. 5 沿用 `fig2.png` 的产线安装照片。原对比图中的测试图分布在第 1、3、4、5 行。
- 根据 `pingwen_coco/split_summary.json` 和 YOLO 目录核对分割及实例数。COCO 版沿用 YOLO 图像划分。文件名时间戳显示训练图 `VFDS66RK26040002_20260730_105957760.jpg` 和测试图 `VFDS66RK26040002_20260730_105958125.jpg` 相差 0.365 s。现有记录只有图像级划分和采集时间，布卷与采集时段分组待核实。
- 协议来自 `scripts/run_experiment.sh`、`tools/detection_comparison_models.json`，以及 RT-DETRv2 和 MMDetection 的 `pingwen` 配置。ISU-YOLO 为 seed 6。其余基线使用各自已记录的训练和评价流程。RT-DETRv2 和 MMDetection 的原始 P/R 计算点、实际种子及历史检查点记录需要归档复核，尤其是主表中 RT-DETR-R18 与 DETR-R50 相同的 P/R 数值。Fig. 6 使用已有叠图，实际绘图阈值需从原命令补录。

### 原检测对比图与误差案例

Fig. 6 沿用用户的 `compare.png`。按数据集文件匹配，图中的 9 行包括 5 张训练图和 4 张测试图。

| 测试图行号 | 图像文件名 |
| --- | --- |
| 1 | `VFDS66RK26040002_20260801_195949765.jpg` |
| 3 | `VFDS66RK26040002_20260727_124042979.jpg` |
| 4 | `VFDS66RK26040002_20260727_193808156.jpg` |
| 5 | `VFDS66RK26040002_20260805_002859637.jpg` |

正文另根据本地测试集导出结果描述两个 ISU-YOLO 误差案例。布边孔洞定位偏差对应 `VFDS66RK26040002_20260808_231818397.jpg.png`，布面内部孔洞漏检对应 `VFDS66RK26040002_20260809_093503159.jpg.png`。可在 `detection-results/GT/test` 和 `detection-results/ours/test` 核对。

### 待补实验

- 先在至少三个匹配种子下核对 YOLOv8n 与 ISU-YOLO。确认完整模型提升可重复后，以同一划分和种子补齐 `+ISA` 与 `+CDU`，同时报告四组总体 AP 的均值和标准差。ISA 补横向和纵向的分项 AP。CDU 补 AP75、AP50–95 及同图定位案例。
- 根据布卷编号或采集时段建立分组测试，并核对相邻帧隔离。现有图像均含瑕疵，生产背景误报分析需要补充正常布面图像。
- RK3588 的 ISU-YOLO 板端吞吐量待实测。实际部署阈值和端侧 P/R 如需报告，应使用独立记录。

### 历史结果

此前的 GESR-YOLO 对应 `sobel-bottleneck-phase-v3`，实测为 97.4% mAP50、65.5% mAP50–95 和 RTX 3090 491 FPS。Sobel-Guide 单独版为 94.3% / 61.5%，SARU 单独版为 93.4% / 61.6%。旧结构图由 `scripts/draw_v3_modules.py` 生成。旧 TIE 检测对比图与热力图属于 MCGI-YOLO；旧 22 FPS 属于此前的 RK3566 部署记录。

## 编译

在仓库根目录执行：

```powershell
& ./paper/JIOT_draft/build.ps1 -TeXBin 'C:/Users/tankz/application/MiKTex/miktex/bin/x64'
```

脚本在 `build/` 中完成多轮编译，并将最新 PDF 复制到草稿目录。以本目录打开 VS Code 时，随附设置让 LaTeX Workshop 将 PDF 输出到 `.tex` 同目录。

TIE 投稿原件和旧 DMFR 草稿保持独立；后续 JIOT 修改以本目录为准。
