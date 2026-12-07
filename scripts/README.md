# 项目脚本用法

项目自用的实验和论文脚本从这里查找。按任务查找入口，评估和筛图的用法与各自脚本放在同一目录。服务器示例用 Bash，本地 Windows 示例用 PowerShell。各页标出了需要进入其他仓库执行的命令。

| 要做什么 | 查阅 |
| --- | --- |
| 划分数据集、转换 YOLO / COCO / RT-DETRv2 格式、提取测试子集 | [数据准备](datasets.md) |
| 训练 YOLO 基线、自研模型和消融，训练 MMDetection 与 RT-DETRv2 | [训练与消融](training.md) |
| 已有权重跑测试集，输出总体和逐类 AP、P/R、参数量、GFLOPs 和 FPS | [测试集指标](../tools/evaluate_detection_metrics.md#同时计算指标和绘图) |
| 用权重画全量检测框、基线结果及 GT | [只绘图](../tools/evaluate_detection_metrics.md#只绘图) |
| 本地按手选样例复制其他模型的同名图片 | [Windows 本地收集检测对比图](../tools/copy_selected_detection_results.md) |
| 导出预测 JSON、拼接论文检测案例、绘制热力图、散点图和结构图 | [论文图表](paper-figures.md) |
| 单独复测 GPU 模型前向 FPS | [RTX 3090 测速](torch-fps-comparison.md) |
| 导出 RKOPT ONNX、转换 INT8 RKNN、在板端评估精度 | [RKNN 转换与测试流程](rk3566-rknn-accuracy.md) |
| 使用 Toolkit2 连板测纯推理耗时或分层耗时 | [RKNN 测速](benchmark-rknn.md) |

## 历史实验和复现记录

- [MCE/GIU 消融](axis-gate-ablation.md)、[MCGI 模块对照](mcgi-targeted-comparisons.md)和[结构图](axis-gate-module-figures.md)
- [DME 相位](dme-phase-candidate.md)、[CAFR Lite](cafr-lite-experiment.md)、[CAFR 多种子稳定性](axis-cafr-lite-stability.md)、[CAFR 4D 部署](cafr-4d-deployment.md)和 [RKOPT 导出核查](rkopt-export-audit.md)
- [Sobel v1](sobel-phase-candidate.md)、[Sobel v2](sobel-phase-v2.md)和[逐 Bottleneck Sobel](sobel-bottleneck-p3-p4.md)
- [Axis Detail v1](fabric-axis-detail-v1.md)、[Axis Detail v2](fabric-axis-detail-v2.md)和[布疵模型感受野设计](fabric-bounded-architecture.md)
