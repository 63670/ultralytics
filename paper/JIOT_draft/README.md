# JIOT 草稿

主文件为 `manuscript.tex`，编译结果为同目录的 `manuscript.pdf`。

本稿采用 `../templates/bare_jrnl_new_sample4.tex` 的 `lettersize,journal` 文档选项，使用本目录的 `IEEEtran.cls` 和 `IEEEtran.bst`。

## DCQD-YOLO

DCQD-YOLO 使用 `yolov8n-fabric-directional-contrast-qdu.yaml`，主干 P3、P4 使用 DCC，特征金字塔两处上采样使用 QDU。新结果待填入 [对比实验表](comparison.md)。

## 历史 DCC+MPU 结果

SAMP-YOLO 使用 `ultralytics/cfg/models/v8/yolov8n-fabric-directional-contrast-cell-detail.yaml`。本次结果为自采集测试集 81 张图、91 个实例。GPU COCO 结果使用同一测试划分的基线记录（JMS 稿件提交 `165147987`）。旧 GPU 基线帧率属于较早测速记录，现表单独在正文报告当前模型的 RTX 3090 前向帧率。

| GPU 结果 | P (%) | R (%) | mAP@50 (%) | mAP@50:95 (%) | Macro F1 (%) | Confidence | 参数 | GFLOPs | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SAMP-YOLO | 97.44 | 95.94 | 97.41 | 65.52 | 96.53 | 0.61655 | 3,013,585 | 8.123 | 495.38 |

| RK3588 RKNN | P (%) | R (%) | mAP@50 (%) | mAP@50:95 (%) | Confidence | rknn_run (ms) | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 88.317 | 81.317 | 90.193 | 57.290 | 0.588589 | 21.259 | 47.038 |
| SAMP-YOLO | 98.454 | 89.994 | 95.469 | 64.435 | 0.681682 | 25.572 | 39.106 |

板端预热 10 次。日志中 row、col、hole 的预测框数量依次为 YOLOv8n 478/414/404、SAMP-YOLO 122/33/51。逐类 AP 和板端 P/R 见正文。以下章节为 ISA+MPU 参考版本的历史记录。

## ISA+MPU 参考版本记录

参考检测器 **ISU-YOLO** 配置为 `ultralytics/cfg/models/v8/yolov8n-fabric-ribbon-cell-detail.yaml`。P3/P4 骨干的交错条带注意力（ISA）对应 `C2fRibbonAttention`，两处颈部的单元细节上采样（CDU）对应 `CellDetailUpsample`。

用户提供的结果对应 `runs/detect/jiot-ribbon-attention/cell-detail-upsample/6/weights/best.pt`。测试集共 81 张图、91 个实例，Precision 为 91.0%，Recall 为 97.7%，mAP50 为 96.8%，mAP50–95 为 66.8%。融合后参数量为 3,023,329，计算量为 8.2 GFLOPs，模型前向 454 FPS（RTX 3090、FP32、batch=1、640×640，不含前后处理）。对比表 `tab:comparison` 新增 FPS 列，基线速度沿用同一口径的实测值。

对比表中 Ultralytics 模型的 P、R、mAP50 和 mAP50–95 来自各自的 `test_metrics.log`。YOLO26n 使用 `runs/detect/yolo26n/2/test_metrics.log`，对应 90.3%、86.2%、90.5%、58.2%。RT-DETR-R18、DETR-R50、Deformable DETR-R50 和 Faster R-CNN-R50 的 P、R 沿用 JMS 主对比表中同名、同组 mAP 的记录。

## 本轮改稿说明

- 引言从织针故障持续产生疵布写起。行业背景引用 Çelik 等（2022）第 345 页基于企业访谈和行业外推的疵布降等损失估算。摘要和引言依次说明织造过程中观察瑕疵的价值、机上系统集成和检测问题。
- 独立系统章放在 ISU-YOLO 之前，按机上采集、边缘检测和异常事件复核组织。长宽比、短边和触边统计写在检测器章开头。实验表保留检测指标、参数量和 FLOPs。
- 系统章的 Fig. 1–2 展示工作流程与实物。检测器章的 Fig. 3–5 依次对应网络总览、两个模块和交错分组。检测结果对比图 Fig. 6 的行序与划分见下表。
- 由全部 468 个标注框核对形态。横向、纵向、孔洞的长短边比中位数依次为 5.65、8.82、1.42，短边中位数为 30.5、30.6、27.8 像素。正文用一个理想化的 3 像素横移例子说明细框 IoU 对短边方向的偏移敏感。
- 根据 `pingwen_coco/split_summary.json` 和 YOLO 目录核对分割及实例数。COCO 版沿用 YOLO 图像划分。本文评估基于图像级留出，按布卷或采集时段分组的评估待补。
- 协议来自 `scripts/run_experiment.sh`、`scripts/detection_comparison_models.json`，以及 RT-DETRv2 和 MMDetection 的 `pingwen` 配置。ISU-YOLO 为 seed 6。其余基线使用各自已记录的训练和评价流程。RT-DETRv2 和 MMDetection 的原始 P/R 计算点、实际种子及历史检查点记录需要归档复核，尤其是主表中 RT-DETR-R18 与 DETR-R50 相同的 P/R 数值。Fig. 6 使用已有叠图，实际绘图阈值需从原命令补录。

### 原检测对比图与误差案例

Fig. 6 的 `compare.png` 为六行七列。按第一列标注图与导出图像匹配，并核对 YOLO 数据集的图像划分。第 3 行可以比较纵向框宽，第 4 行可以比较重复框。第 5、6 行为训练图，仅说明布边开口的外观。

| 行 | 划分 | 图像文件名 |
| --- | --- | --- |
| 1 | test | `VFDS66RK26040002_20260801_195949765.jpg` |
| 2 | test | `VFDS66RK26040002_20260727_124042979.jpg` |
| 3 | test | `VFDS66RK26040002_20260727_193808156.jpg` |
| 4 | test | `VFDS66RK26040002_20260805_002859637.jpg` |
| 5 | train | `VFDS66RK26040002_20260727_193643660.jpg` |
| 6 | train | `VFDS66RK26040002_20260727_200936881.jpg` |

正文另据 `detection-results/GT/test` 和 `detection-results/ISU-YOLO/test` 的同名导出图描述两个未列入 Fig. 6 的测试案例。布边孔洞出现重复框且超出标注范围，对应 `VFDS66RK26040002_20260808_231818397.jpg.png`。暗色内部孔洞在叠图中漏检，对应 `VFDS66RK26040002_20260809_093503159.jpg.png`。

### 待补实验

- 已在同一测试划分上补齐 `+ISA` 与 `+CDU` 单模块结果，合并写入 `tab:ablation`：一张双栏表，列为参数量、FLOPs、总体 mAP50/mAP50–95 以及横向、纵向、孔洞各自的 AP50/AP50–95，最优与次优加粗、下划线。基线 YOLOv8n 为 3.01 M / 8.1 G，mAP50 90.5、mAP50–95 58.4（横向 98.2/62.7、纵向 82.8/52.7、孔洞 90.4/59.7）；`+ISA` 为 3.02/8.2、93.0/64.1（98.4/64.6、98.4/72.3、82.2/55.2）；`+CDU` 为 3.01/8.1、94.0/62.5（97.2/62.6、93.3/63.3、91.6/61.5）；完整模型为 3.02/8.2、96.8/66.8（99.4/64.8、99.5/71.4、91.6/64.3）。基线数据来自 `runs/detect/yolov8n/yolov8n14/test_metrics.log`，`+ISA` 来自 `ISU-ablation/ISA/6`，`+CDU` 来自 `ISU-ablation/CDU/4`。
- 三档训练的 seed 分别为 14（基线）、6（`+ISA`）、4（`+CDU`），完整模型为 seed 6，种子并不匹配；后续应用同一 seed 或多种子均值复核。仍需在至少三个匹配种子下报告四组总体 AP 的均值和标准差。AP75 及同图定位案例待补。
- 根据布卷编号或采集时段建立分组测试，并核对相邻帧隔离。现有图像均含瑕疵，生产背景误报分析需要补充正常布面图像。

### 历史结果

当前 ISU-YOLO 的 454 FPS 已写入主对比表 `tab:comparison` 和实验协议，口径为 RTX 3090、FP32、batch=1、640×640 纯前向。验证日志的 1.7 ms 属于验证阶段计时。

此前的 GESR-YOLO 对应 `sobel-bottleneck-phase-v3`，实测为 97.4% mAP50、65.5% mAP50–95 和 RTX 3090 491 FPS。Sobel-Guide 单独版为 94.3% / 61.5%，SARU 单独版为 93.4% / 61.6%。旧结构图由 `scripts/draw_v3_modules.py` 生成。旧 TIE 检测对比图与热力图属于 MCGI-YOLO；旧 22 FPS 属于此前的 RK3566 部署记录。

## 编译

在仓库根目录执行：

```powershell
& ./paper/JIOT_draft/build.ps1 -TeXBin 'C:/Users/tankz/application/MiKTex/miktex/bin/x64'
```

以本目录打开 VS Code 时，LaTeX Workshop 使用 `Build and publish PDF` 配方调用同一脚本，预览 `build/manuscript.pdf`。脚本在 `build/` 中完成多轮编译，再更新草稿目录中的发布版 `manuscript.pdf`。发布版被占用时，新预览仍可在 `build/` 中查看。编译日志位于 `build/manuscript.log`。

TIE 投稿原件和旧 DMFR 草稿保持独立；后续 JIOT 修改以本目录为准。
