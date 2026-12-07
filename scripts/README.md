# 项目脚本用法

本仓库的训练、测试、测速、数据准备和检测结果工具集中在 `scripts/`。从仓库根目录运行本目录中的命令，服务器用 Bash，Windows 用 PowerShell。需要切换仓库或环境的命令在对应页标出。

| 要做什么 | 查阅 |
| --- | --- |
| 划分数据集、转换 YOLO / COCO / RT-DETRv2 格式、提取测试子集 | [数据准备](datasets.md) |
| 训练 YOLO 基线、自研模型和消融，训练 MMDetection 与 RT-DETRv2 | [训练与消融](training.md) |
| 已有权重跑测试集，输出总体和逐类 AP、P/R、参数量、GFLOPs 和 FPS | [测试集指标](evaluate_detection_metrics.md#同时计算指标和绘图) |
| 用权重画全量检测框、基线结果及 GT | [只绘图](evaluate_detection_metrics.md#只绘图) |
| 本地按手选样例复制其他模型的同名图片 | [Windows 本地收集检测对比图](copy_selected_detection_results.md) |
| 导出预测 JSON、拼接论文检测案例、绘制热力图、散点图和结构图 | [论文图表](paper-figures.md) |
| 单独复测 GPU 模型前向 FPS | [GPU 前向测速](benchmark_torch_fps.md) |
| 导出 RKOPT ONNX、转换 INT8 RKNN、在板端评估精度 | [RKNN 转换与测试流程](rk3566-rknn-accuracy.md) |
| 使用 Toolkit2 连板测纯推理耗时或分层耗时 | [RKNN 测速](benchmark_rknn.md) |

## 常用命令

```bash
bash scripts/run_experiment.sh --help
python scripts/evaluate_detection_metrics.py --help
python scripts/evaluate_detection_metrics.py draw --help
python scripts/copy_selected_detection_results.py --help
```
