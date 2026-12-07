# benchmark_torch_fps.py 用法

用已经训练好的模型、同一目录的真实测试图像和同一张 GPU 测模型前向 FPS。该脚本使用 FP32、batch 1，并在计时前缓存图像。读图、预处理和模型外的后处理不计入前向时间。

在对应模型的 Python 环境中，从 Ultralytics 仓库根目录运行。以下示例给出 YOLO 的常用参数。

```bash
python scripts/benchmark_torch_fps.py --weights /path/to/best.pt \
  --images /path/to/test/images --device 0 --imgsz 640 \
  --output runs/benchmarks/yolo-forward.json
```

| 参数 | 用法 |
| --- | --- |
| `--weights`、`--images` | 已训练的权重和测试图像目录。 |
| `--backend` | 默认为 `ultralytics`。MMDetection 用 `mmdet`，RT-DETRv2 用 `rtdetrv2`。 |
| `--config`、`--repo` | MMDetection 和 RT-DETRv2 需提供对应配置。RT-DETRv2 还需传 `--repo /path/to/RT-DETR/rtdetrv2_pytorch`。 |
| `--limit`、`--warmup`、`--iterations`、`--repeat` | 默认最多 32 张图、50 次预热和 5 轮计时，每轮 200 次前向。 |
| `--output` | 可选，将测量结果和计时设置存为 JSON。 |

若需要同一次运行输出 AP、P/R、参数量、GFLOPs 和 FPS，见 [测试集统一评估](evaluate_detection_metrics.md#同时计算指标和绘图)。
