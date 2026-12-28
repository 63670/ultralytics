# JIOT 草稿维护入口

- 后续 JIOT 论文修改使用本目录的 `manuscript.tex`，图片和参考文献均从本目录读取。
- 模板来源为 `../templates/`，使用标准 `IEEEtran` 类和参考文献样式；不要修改模板原件、TIE 投稿归档或旧 DMFR 草稿。
- 当前检测器 DCQD-YOLO 使用 `yolov8n-fabric-directional-contrast-qdu.yaml`。DCC（`C2fDirectionalContrast`）位于主干 P3/P4 的 C2f 输出后，QDU（`QuadrantDifferenceUpsample`）位于 P5→P4 和 P4→P3。
- 自采集测试集为 81 图、91 个实例。旧版 DCC+MPU 的 GPU 结果与 RK3588 上 SAMP-YOLO 和 YOLOv8n 的对比记录见 `README.md`。BDFD9_v3 和 ISA 消融表沿用 ISA+MPU 参考版本的结果。
- Fig. 1–2 描述 RK3588 机上系统及实物。Fig. 3–6 依次沿用 `figures/fig3.png`、`figures/ISA+CDU.png`、`figures/isg2.png` 和 `figures/compare.png`，图注按原始 ISA+MPU 版本归属。
- VS Code 的 LaTeX Workshop 和命令行共用 `build.ps1`。编译与预览使用 `build/manuscript.pdf`，编译成功后脚本尝试更新同目录的发布版 `manuscript.pdf`。
- 每次修改后创建对应 Git commit，遵循仓库根目录要求。
