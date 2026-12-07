# copy_selected_detection_results.py 用法

[复制脚本](copy_selected_detection_results.py)以手选目录中的完整文件名为准，例如 `frame.jpg.png`。它在全量结果目录下按模型查找同名图片，支持分散在 `train`、`val`、`test` 等子目录的结果。每个模型的匹配图片复制到输出目录下的同名子目录。全量结果中有 `GT` 目录时，标注图也一并复制。

在仓库根目录打开 PowerShell，先预览当前 MCGI-YOLO 对比图的匹配结果。确认后去掉末尾的 `--dry-run` 执行复制。

```powershell
python scripts/copy_selected_detection_results.py `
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
