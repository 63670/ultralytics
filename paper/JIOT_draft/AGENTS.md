# JIOT 草稿维护入口

- 后续 JIOT 论文修改使用本目录的 `manuscript.tex`，图片和参考文献均从本目录读取。
- 模板来源为 `../templates/`，使用标准 `IEEEtran` 类和参考文献样式；不要修改模板原件、TIE 投稿归档或旧 DMFR 草稿。
- 当前检测器 ISU-YOLO 使用 `yolov8n-fabric-ribbon-cell-detail.yaml`。ISA（`C2fRibbonAttention`）位于骨干 P3/P4，CDU（`CellDetailUpsample`）位于自顶向下 P5→P4 和 P4→P3 两处。
- 当前结果对应 seed 6。测试集 81 图、91 个实例，mAP50 为 96.8%，mAP50–95 为 66.8%。配对消融待验证。测速记录留在 `README.md` 的历史结果中。
- 正文以机上视觉巡检原型和 ISU-YOLO 为主线。独立系统章位于检测器章之前，交代 RK3588、STM32、RJ45 链路及巡检流程。Fig. 1–9 依次使用 `figures/fig1.png`、`figures/fig2.png`、`figures/typical.png`、`figures/fig3.png`、`figures/ISA+CDU.png`、`figures/ISG.png`、`figures/isu-yolo-grouping-and-cell.pdf`、`figures/fps_vs_mAP.png` 和 `figures/compare.png`。原检测对比图的行号及划分见 `README.md`。
- VS Code 的 LaTeX Workshop 和命令行共用 `build.ps1`。编译与预览使用 `build/manuscript.pdf`，编译成功后脚本尝试更新同目录的发布版 `manuscript.pdf`。
- 每次修改后创建对应 Git commit，遵循仓库根目录要求。
