# 面向圆纬机的 MCGI-YOLO 布匹瑕疵检测系统

**作者**　Kangzhao Tan（1）、Jiarui Zhang（1）、Junjie Yu（1）、Heng Wu（2）、Jing Lin（3，\*）、Diyu Li（4，\*）、Chunhua He（1，\*）

1. 广东工业大学计算机学院，中国广州 510006
2. 广东工业大学自动化学院，中国广州 510006
3. 广东工业大学教室管理中心，中国广州 510006
4. 广州威辰自动化技术有限公司，中国广州

**通讯作者**　Jing Lin、Diyu Li 和 Chunhua He。

**电子邮箱**　Kangzhao Tan（tankangzhao@mails.gdut.edu.cn）、Jiarui Zhang（zhangjiarui1@mails.gdut.edu.cn）、Junjie Yu（yujunjie2@mails.gdut.edu.cn）、Heng Wu（heng.wu@gdut.edu.cn）、Jing Lin（lj@gdut.edu.cn）、Diyu Li（lidiyu@vinsome.cn）、Chunhua He（hechunhua@pku.edu.cn）。

## 摘要

传统验布通常在织造完成后进行。持续的织针或纱线异常往往在被发现之前就已造成大量布料浪费。为此，本文提出一套将实时检测直接嵌入圆纬机织造过程的瑕疵检测系统。系统结合旋转激活检测、图像采集、边缘推理和本地停机控制，以减少瑕疵布料的持续产生。为在计算资源有限的边缘设备上实现高效推理，本文根据对织造瑕疵形态的系统观察，设计了轻量化检测器 MCGI-YOLO。该模型采用形态感知上下文编码（MCE）模块捕捉横向和竖向细长瑕疵的空间连续性，并采用门控插值上采样（GIU）模块对不同尺度的瑕疵进行内容自适应的特征重建。在自行采集的圆纬机生产线布匹瑕疵数据集（Circular Knitting Fabric Defect，CKFD）上，MCGI-YOLO 的 mAP@50 和 mAP@50:95 分别为 97.3% 和 65.5%，较 YOLOv8n 分别提高 6.8 和 7.1 个百分点。在公开数据集 BDFD9 v3 上，两项指标分别为 89.8% 和 45.5%，较 YOLOv8n 分别提高 2.3 和 2.2 个百分点。INT8 模型在 CKFD 上的 mAP@50 为 96.7%，在边缘设备上的模型推理帧率为 23 FPS。实验结果表明，该系统具备在纺织行业圆纬机上规模化应用于实时瑕疵检测的潜力。

**关键词**　圆纬机、边缘计算、布匹瑕疵检测、形态感知上下文编码（MCE）、门控插值上采样（GIU）、YOLO

## 1. 引言

圆纬机是大批量生产纬编针织面料的关键设备，此类面料广泛用于 T 恤、运动服等日常服装 [1–3]。据国际纺织制造商联合会统计，2025 年全球圆纬机出货量约为 24,500 台 [4]。全球每年约产生 9,200 万吨纺织废弃物，减少可避免的材料损失具有重要意义 [5]。在圆纬机织造过程中，持续的织针或纱线异常会反复引发瑕疵，在异常被发现之前便可能造成大量布料浪费和经济损失 [6–8]。

传统验布通常将生产与质量检查分开。如图 1 所示，织造完成的布卷被送至专用验布机，操作人员在照明条件下目视检查移动的布面 [9]。长时间目视检查容易引起视觉疲劳，增加漏检风险。人工判断具有主观性，难以维持一致的验布标准，也容易造成漏检或误报 [10]。此外，人工验布效率相对较低，难以跟上高速织造的节奏。

![图 1　传统的织造后验布流程。](figures/fig1.png)

**图 1　传统的织造后验布流程。**

为缓解这些问题，已有工作提出基于机器视觉的验布系统，在验布机上安装相机和处理单元以代替人工目视检查 [9, 11]。这类系统可以改善人工验布的不足，但依然在织造完成后才识别瑕疵。到这一阶段，生产过程中可能已累积大量瑕疵布料，造成经济损失。因此，需要在织造过程中实时检测正在形成的瑕疵，并结合停机控制及时干预。

本文为此开发了一套直接嵌入圆纬机织造过程的瑕疵检测系统。在硬件层面，系统集成全局快门相机、LED 照明、同轴串行器与解串器（SerDes）传输、用于旋转激活检测的霍尔传感器和边缘计算设备，并提供本地停机和远程告警接口。在算法层面，基于对织造过程瑕疵形态的系统观察，本文提出轻量化布匹瑕疵检测器 MCGI-YOLO。该检测器采用形态感知上下文编码（MCE）模块捕捉横向和竖向细长瑕疵在较大空间范围内的连续性，并采用门控插值上采样（GIU）模块对形状和尺度各异的瑕疵进行内容自适应的特征重建。专用硬件和轻量化检测器共同支持纺织行业圆纬机实时瑕疵检测的规模化应用。

本文的主要贡献如下。

- 设计并实现面向圆纬机的专用检测硬件，集成电源、全局快门相机、可控 LED 照明、SerDes 传输、旋转感知和带停机接口的边缘处理板。
- 提出轻量化布匹瑕疵检测器 MCGI-YOLO，针对织造瑕疵的形态特点设计了 MCE 和 GIU 模块。
- 从检测精度和推理帧率两方面评估边缘设备上的 INT8 部署，为圆纬机实时瑕疵检测的规模化应用提供实验依据。

第 2 节回顾布匹验布系统与瑕疵检测算法。第 3 节介绍硬件设计和系统运行流程。第 4 节分析瑕疵形态并介绍 MCGI-YOLO。第 5 节给出两个数据集上的检测器对比、组件消融和端侧评估结果。第 6 节总结全文。

## 2. 相关工作

### 2.1 布匹验布系统

离线验布将采图、照明和瑕疵识别集成到验布机或卷布机上，对已织成的布匹进行检查。Barman 等人在运行速度为 30 m/min 的验布机上安装了基于 Haar 小波处理和随机森林分类的系统 [12]。Kuo 等人将 CMOS 相机、前后照明和支持向量机（SVM）分类结合起来，在速度为 20 m/min 的卷布机上检测八类机织物瑕疵 [13]。较新的系统将深度学习引入离线验布。Machado 等人在卷布生产线上方安装相机，并在 Jetson Orin Nano 上部署 YOLO11n 检测纯色棉织物和亚麻织物 [11]。Zhao 等人在验布机上部署了边云协同系统，由边缘设备执行实时检测，云端负责数据管理，并利用迁移学习对算法进行适配 [14]。

自动化验布缓解了人工检查中的视觉疲劳、主观判断和效率偏低等问题。不过，离线验布需要对整幅布匹的全宽和全长进行成像，通常依赖线阵相机、高分辨率面阵相机，或多相机拼接。此类配置会提高成像硬件成本，并产生大量图像数据，对处理资源提出更高要求，从而增加整套设备的成本。更重要的是，离线验布发生在织造完成后，织造环节产生的瑕疵可能在被发现之前持续累积。

织机端瑕疵检测将识别环节前移至布料形成的位置，使早期干预成为可能。Saeidi 等人在圆纬机上使用 Gabor 小波分析和神经网络进行瑕疵分类 [15]。Çelik 等人将图像采集、照明和基于编码器的同步相结合，通过以太网连接台式计算机，在圆纬机织造过程中使用卷积神经网络进行瑕疵分类 [16]。这些研究验证了织机端检测的可行性。然而，基于台式计算机的方案依赖通用计算平台。此类平台硬件成本较高，集成图像采集、照明控制、数据传输和停机接口还需要额外的接口硬件与布线，增加了安装工作量和单机成本，给规模化部署带来困难。因此，纺织行业需要面向圆纬机的低成本、高集成度专用设备，将图像采集、边缘推理和停机控制集成在一起。

### 2.2 布匹瑕疵检测算法

布匹瑕疵检测需要从规律且具有方向性的织物纹理中辨识局部异常。早期方法依赖统计分析、频谱变换或解析模型提取的手工特征 [9, 17]。这些方法在相对可控的条件下有效，但通常依赖预先设定的纹理表示，对织物花纹和瑕疵形态变化的适应能力有限。基于深度学习的检测器通过学习特征表示缓解了部分限制。其中，YOLO 系列方法兼具瑕疵定位和高效推理能力，适合用于织机端瑕疵检测 [18]。

近年来，相关研究改进特征提取和多尺度融合以提高检测性能。FA-YOLO 将感受野增强、注意力机制和自适应空间特征融合相结合 [19]。DGHR-YOLO 引入可变形卷积和高层筛选特征金字塔 [20]。基于注意力的多尺度特征融合通过层内增强和跨层交互强化微弱的瑕疵响应 [21]。JDCBL 将基于 Transformer 的上下文特征与平衡对比学习相结合，以处理尺度变化和长尾类别分布 [22]。面向细长及倾斜布面瑕疵，RRNet 采用位置引导融合和多尺度旋转引导条带耦合 [23]。这些方法能够改善特征表示和检测性能，但引入注意力、可变形卷积、Transformer 或复杂的多尺度融合可能增加计算量及内存开销。这对资源受限的边缘处理器持续执行瑕疵检测尤其重要。因此，织机端检测需要在形态感知特征提取、多尺度特征重建和计算效率之间取得平衡。

## 3. 布匹瑕疵检测系统

### 3.1 系统概览

![图 2　所提布匹瑕疵检测系统概览。](figures/fig2.png)

**图 2　所提布匹瑕疵检测系统概览。**

如图 2 所示，本文为圆纬机设计并实现了一套专用瑕疵检测系统。操作人员启动圆纬机后，霍尔传感器检测到机器旋转，边缘设备据此开启相机和 LED 照明，开始连续采集图像并执行瑕疵检测。检测到瑕疵时，边缘设备立即向织机控制器发出停机命令，以阻止瑕疵继续蔓延，同时将瑕疵图像及记录上传至云端，并向操作人员推送告警。操作人员核查瑕疵、排除生产故障并重新开机后，旋转信号再次激活检测，形成完整的生产、检测与控制闭环。系统由电源、图像采集与传输、处理器三个功能子系统组成。下文依次介绍各子系统及其硬件实现。

### 3.2 电源子系统

为适应不同国家和地区的工业供电电压，本文设计了一款电源适配器，输入范围为 100–500 V 交流，额定输出为 24 V 直流、3 A。适配器先向设备供电，再由设备向 LED 照明供电。设备通过调节 LED 电流控制亮度，以适应采图条件。该设计将 LED 供电和亮度调节集成在设备内部。

### 3.3 图像采集与传输子系统

圆纬机高速旋转，要求成像能够保留瑕疵的几何形状和空间细节。因此，系统选用思特威电子（中国上海）的 SmartSens SC130GS 全局快门传感器，图像分辨率为 $1280\times1024$。全局快门使各像素同时曝光，可避免逐行曝光导致的运动畸变。相机距布面约 10 cm 时，视场约为 $16\times12$ cm，其中 16 cm 的水平宽度 $w$ 与布面运动方向一致。已有验布系统采用工业面阵相机、线阵相机或双相机配置 [11, 13, 14, 16]，参考成本通常超过 500 美元。本文所用的相机组件成本低于 200 美元。

工厂机械会造成电磁干扰，而且现场安装时相机与边缘设备之间需要布设一定长度的线缆。为适应分离安装和现场电磁环境，系统通过屏蔽同轴电缆进行 SerDes 传输。具体采用日本东京 THine Electronics 公司的 THCV241A 串行器和 THCV242A 解串器，在相机端与处理器端的 MIPI CSI-2 接口之间建立连接。如图 3 所示，串行器将相机输出转换为串行数据流，数据经同轴电缆传输后由解串器还原并送入 RK3566。同轴供电（PoC）通过同一根线缆向相机端供电，将图像传输和供电整合到同一连接上。该链路的单通道最大串行线速率为 4.0 Gb/s，对应的额定有效速率为 3.2 Gb/s [24, 25]。

![图 3　采用同轴供电的 SerDes 图像传输链路。](figures/fig3.png)

**图 3　采用同轴供电的 SerDes 图像传输链路。**

相机配置为以 30 帧/s 传输 $1280\times1024$ 的 RAW10 图像。当每像素位数 $b=10$ 时，有效图像载荷的数据速率由式（1）给出。

$$
\begin{aligned}
R_{\mathrm{img}} &= W \cdot H \cdot b \cdot f_{\mathrm{cam}} \\
&=1280\times1024\times10\times30 \\
&=393.216\ \mathrm{Mb/s},
\end{aligned}
\tag{1}
$$

其中，$W$ 和 $H$ 分别为图像宽度和高度，$f_{\mathrm{cam}}$ 为相机采集帧率。该载荷速率占单通道额定有效带宽的 12.3%，可为检测系统提供稳定的图像输入。

### 3.4 处理器子系统

在选定处理器之前，先根据圆纬机运行工况和相机视场确定处理器的吞吐量目标。取圆纬机的标称直径 $D=1.016$ m（40 英寸），旋转周期 $T=2$ s。

圆纬机每转一圈，经过相机视场的布面周向长度为 $\pi D$。每张处理图像覆盖的水平宽度为 $w=0.16$ m，因而覆盖一圈布面约需 $\pi D/w$ 张图像。用所需图像数除以转一圈所需时间 $T$，得到最低处理帧率。

$$
f_{\min}=\frac{\pi D}{wT}
=\frac{\pi\times1.016}{0.16\times2}
\approx9.97\ \mathrm{frames/s},
\tag{2}
$$

据此，选择硬件时将处理器的吞吐量目标设为 10 帧/s。瑞芯微官方 RKNN Model Zoo 基准测试显示，输入尺寸为 $640\times640$ 时，INT8 YOLOv8n 在 RK3566 上的模型推理帧率为 35.1 FPS [26]。因此，本系统选择 YOLOv8n 作为基线检测器，选用瑞芯微电子（中国福州）的 RK3566 作为处理器。已有布匹检测系统采用台式计算机 [16]，参考成本通常超过 300 美元。本文设计的 RK3566 处理板成本低于 200 美元。RK3566 集成四核 Cortex-A55 CPU 和 INT8 算力为 1 TOPS 的 NPU [27]。

### 3.5 硬件实现

![图 4　系统硬件。（a）带 LED 照明的相机，（b）相机接口板，（c）RK3566 边缘处理板。](figures/fig4.png)

**图 4　系统硬件。（a）带 LED 照明的相机，（b）相机接口板，（c）RK3566 边缘处理板。**

根据上述各子系统的设计需求，本文开发了图 4 所示的硬件。图 4（a）的相机组件集成图像传感器和 LED 照明。图 4（b）的相机侧接口板集成串行器和同轴连接器。图 4（c）的主板以 RK3566 为核心，集成内存、闪存、相机解串器和同轴连接器、带 SIM 卡与天线接口的 4G 模块、输入输出接口以及电源管理电路。上述板级集成将图像接收、本地推理、网络通信、停机控制和照明控制集中在一台专用边缘设备上。图 5 展示了系统在实际生产线圆纬机上的安装情况。

![图 5　系统在东莞明海纺织有限公司圆纬机上的安装。](figures/fig5.png)

**图 5　系统在东莞明海纺织有限公司圆纬机上的安装。**

## 4. 检测算法

### 4.1 瑕疵形态分析

图 6 展示了在圆纬机生产线上自行采集的 CKFD 数据集中的典型瑕疵。图 7 汇总了 468 个标注框的形态与尺度分布。横向和竖向瑕疵沿各自方向延伸，可见长度差异较大。破洞既可能是局部的小开口，也可能形成大面积破损。绘制图 7 时，将每个标注框平移到公共中心 $(0.5,0.5)$，并保留按图像尺寸归一化后的宽度与高度。横向和竖向瑕疵分别呈现出明显的细长分布，破洞的尺寸则跨度较大。这些观察表明，在边缘部署的计算约束下，检测器既需要关联细长瑕疵上空间分离的响应，也需要保留不同形状和尺度瑕疵的空间结构。

![图 6　CKFD 数据集中带标注的典型瑕疵。](figures/fig6.png)

**图 6　CKFD 数据集中带标注的典型瑕疵。**

![图 7　CKFD 中各类瑕疵及全部瑕疵的标注框中心对齐分布。](figures/fig7.png)

**图 7　CKFD 中各类瑕疵及全部瑕疵的标注框中心对齐分布。**

### 4.2 MCGI-YOLO 架构

根据第 4.1 节的布匹瑕疵形态分析和第 3.4 节确定的处理器吞吐量要求，本文基于 YOLOv8n [28] 设计了图 8 所示的 MCGI-YOLO。为关联横向和竖向细长瑕疵中空间分离的响应，MCE 嵌入骨干网络 P3 和 P4 层的 C2f 模块。为适应特征重建中瑕疵形状和尺度的差异，GIU 替换自顶向下路径中从 P5 到 P4、从 P4 到 P3 的两处上采样，在与横向连接特征融合前，根据局部特征内容调整高层上下文的重建方式。其余骨干结构、自底向上路径和检测头沿用原设计 [29, 30]。

![图 8　MCGI-YOLO 整体架构。](figures/fig8.png)

**图 8　MCGI-YOLO 整体架构。**

### 4.3 形态感知上下文编码

MCE 面向圆纬机织造过程中产生的横向和竖向细长瑕疵。这类瑕疵的长边与短边之比大，空间连续性跨越较大范围，仅靠局部感受野难以建立长程关联。捕捉这一连续性需要利用超出单个局部感受野的上下文，同时 RK3566 的部署条件要求特征处理保持轻量。为此，MCE 在较小的计算预算下引入覆盖较大空间范围的上下文，以融入细长瑕疵的形态先验。如图 9（a）所示，MCE 插入选定 C2f 模块的最后一个瓶颈块之后、分支拼接与融合之前。原有的分流分支及中间瓶颈块输出仍分别参与拼接，最后一个瓶颈块的输出由 MCE 处理后再参与拼接。

![图 9　模块结构。（a）集成 MCE 的 C2f，（b）GIU，（c）瓶颈块，（d）MCE。](figures/fig9.png)

**图 9　模块结构。（a）集成 MCE 的 C2f，（b）GIU，（c）瓶颈块，（d）MCE。**

**1) 通道分配**

如图 9（d）所示，输入特征为 $F\in\mathbb{R}^{B\times C\times H\times W}$。沿通道维将其分为两组。四分之一的通道记为 $U$，用于形态感知上下文聚合和残差调制。其余四分之三记为 $V$，原样通过。仅对部分通道聚合上下文，可以控制计算开销。调制后将两组通道拼接，使后续融合兼顾形态上下文与保留的局部特征。令 $q=C/4$，则两组特征分别为 $U\in\mathbb{R}^{B\times q\times H\times W}$ 和 $V\in\mathbb{R}^{B\times(C-q)\times H\times W}$。拆分沿通道维进行，批量维和空间维保持不变。

**2) 形态感知上下文聚合**

将四分之一通道组成的特征 $U$ 送入两条池化路径。$b$、$a$、$h$ 和 $w$ 分别索引批次中的样本、通道、行和列。借鉴坐标注意力的池化设计 [31]，对每个样本的各通道独立求均值，计算如下。

$$
R_h(b,a,h,1) = \frac{1}{W}\sum_{w=1}^{W}U(b,a,h,w),
\tag{3}
$$

$$
R_w(b,a,1,w) = \frac{1}{H}\sum_{h=1}^{H}U(b,a,h,w),
\tag{4}
$$

沿宽度 $W$ 求均值时保留行位置，沿高度 $H$ 求均值时保留列位置。随后分别使用步长为 1 的逐通道卷积细化两个方向描述，利用填充保持空间尺寸。

$$
\begin{aligned}
D_h&=\operatorname{DW}_{3\times1}(R_h),\\
D_w&=\operatorname{DW}_{1\times3}(R_w),
\end{aligned}
\tag{5}
$$

其中，$D_h$ 和 $D_w$ 的尺寸分别为 $B\times q\times H\times1$ 和 $B\times q\times1\times W$。相加之前，沿宽度 $W$ 复制 $D_h$ 的单列，沿高度 $H$ 复制 $D_w$ 的单行，这两项广播操作使扩展后的 $\widetilde D_h$ 和 $\widetilde D_w$ 均具有 $B\times q\times H\times W$ 的尺寸，可进行逐元素相加。

$$
T=\widetilde D_h+\widetilde D_w.
\tag{6}
$$

池化用于获取长程上下文，逐通道卷积用于建模压缩后方向描述中邻近位置的关系。

**3) 残差上下文调制**

对聚合后的上下文 $T$ 施加 Hardsigmoid，并对响应做中心化，得到带缩放的残差修正。

$$
G = \operatorname{HS}(T),
\tag{7}
$$

$$
U' = U+\gamma\odot U\odot(2G-1),
\tag{8}
$$

其中，$\operatorname{HS}$ 表示 Hardsigmoid，$\odot$ 表示支持广播的逐元素相乘，$\gamma\in\mathbb{R}^{1\times q\times1\times1}$ 为可学习的逐通道参数。上下文响应 $G\in[0,1]^{B\times q\times H\times W}$ 通过 $2G-1$ 做中心化，以产生可正可负的调制，$\gamma$ 控制各通道的调制强度。残差连接保留原有 $U$。修正后的四分之一通道特征 $U'$ 与其余不变的四分之三通道特征 $V$ 拼接。$U'$ 的尺寸为 $B\times q\times H\times W$，拼接后得到 $B\times C\times H\times W$ 的输出，再送入 C2f 原有的融合环节。将 $\gamma$ 初始化为零，使模块在初始化时执行恒等映射。

### 4.4 门控插值上采样

圆纬机织造瑕疵的形态和尺度差异较大，既有狭长的横向和竖向瑕疵，也有大小不一的破洞。这些瑕疵对特征的空间连续性、响应集中程度和边界范围提出不同要求。在自顶向下的特征金字塔中，高层上下文须先重建到更高的空间分辨率，再与横向连接特征融合。最近邻插值通过复制保留局部区域的响应，双线性插值则融合邻域响应，使空间过渡更平滑。固定插值规则对所有位置执行相同的重建操作，难以适应多样的瑕疵形态。GIU 根据输入特征调整响应复制和邻域平滑的相对权重，如图 9（b）所示。为以较小计算开销实现自适应重建，GIU 结合两条无参数的插值路径，仅在低分辨率下预测一张跨通道共享的空间权重图。重建后的高层上下文随后与保留了局部纹理和定位线索的浅层横向连接特征融合。

**1) 两条固定插值路径**

对于 $X\in\mathbb{R}^{B\times C\times H\times W}$，最近邻和双线性上采样分别得到下列结果。

$$
N = \operatorname{Nearest}_{2}(X),
\tag{9}
$$

$$
L = \operatorname{Bilinear}_{2}(X),
\tag{10}
$$

其中，$N,L\in\mathbb{R}^{B\times C\times2H\times2W}$。两种操作均使用固定插值权重，不引入可学习参数。

**2) 共享空间门控**

使用 $3\times3$ 卷积与 Hardsigmoid 预测低分辨率空间权重图，再使用最近邻插值对权重图进行上采样。

$$
g = \operatorname{HS}(\operatorname{Conv}_{3\times3}(X)),
\tag{11}
$$

$$
G = \operatorname{Nearest}_{2}(g),
\tag{12}
$$

其中，$\operatorname{Conv}_{3\times3}$ 表示带偏置的卷积，其输入通道数为 $C$，输出通道数为 1，填充为 1。$g\in[0,1]^{B\times1\times H\times W}$ 为低分辨率权重图。上采样后的 $G\in[0,1]^{B\times1\times2H\times2W}$ 为每个空间位置分配一个内容自适应的插值权重，并将其广播至各特征通道。在 $H\times W$ 分辨率下预测权重图可控制可学习卷积的空间计算开销，跨通道共享则使每个空间位置只需输出一个权重。

**3) 门控重建**

输出 $Y\in\mathbb{R}^{B\times C\times2H\times2W}$ 由两路插值结果的凸组合得到。

$$
Y=(1-G)\odot N+G\odot L,
\tag{13}
$$

$G$ 较小时更倾向于复制响应，$G$ 较大时则加强邻域平滑。混合权重随空间位置变化，使重建方式能够适应不同形态和尺度瑕疵对应的局部特征。初始化时取下列值。

$$
G_{\mathrm{init}}=0.05,\qquad Y_{\mathrm{init}}=0.95N+0.05L,
\tag{14}
$$

因此，模块初始时以最近邻重建为主，与基线的自顶向下路径一致。

## 5. 实验与结果

### 5.1 实验设置

#### 5.1.1 数据集

CKFD 包含 403 张图像和 468 个瑕疵标注实例。横向瑕疵标为 *row*，竖向瑕疵标为 *col*，破洞标为 *hole*。训练集、验证集和测试集分别包含 282、40 和 81 张图像，对应 329、48 和 91 个标注实例。

BDFD9 v3 [32] 是公开数据集，包含 1,088 张针织面料和机织面料图像。图像来自孟加拉国四家服装工厂，在环境光下使用智能手机采集。数据集共含 1,388 个标注实例，分为九类。类别分别为漏针（DropStitch）、小破洞（Hole）、横向条痕（Horizontal LineMark）、纱结（Knot）、油斑（Oil Spot）、大破洞（Setup）、粗节（Slub）、竖向条痕（Vertical LineMark）和纱尘（Yarn Dust）。该数据集同时提供边界框和分割多边形。本文使用边界框标注，并沿用公开划分，其中训练集、验证集和测试集分别包含 726、220 和 142 张图像，测试集有 162 个标注实例。较丰富的瑕疵类别和不同的成像条件为检测器评估提供了补充基准。

图 10 展示了 BDFD9 v3 的九类典型瑕疵。其中，横向条痕和竖向条痕分别与 CKFD 的 *row* 和 *col* 形态相近（图 6）。BDFD9 v3 将较小的破洞标为 Hole，较大的破洞标为 Setup。CKFD 则将两种大小的破洞统一标注为 *hole*。

![图 10　BDFD9 v3 数据集中九类瑕疵的典型样本 [32]。](figures/bdfd9_v3.png)

**图 10　BDFD9 v3 数据集中九类瑕疵的典型样本 [32]。**

**表 1　训练与边缘部署设置。**

| 类别 | 项目 | 规格 |
| --- | --- | --- |
| 训练环境 | 硬件 | Intel i7-13700KF、NVIDIA RTX 3090（24 GB） |
| 训练环境 | 软件 | Ubuntu 24.04、Python 3.10.20、PyTorch 2.4.1+cu124 和 Ultralytics 8.4.140 |
| 部署环境 | 硬件 | Rockchip RK3566 |
| 部署环境 | 系统 | Android 13 |
| 部署环境 | 量化精度 | INT8 |
| 模型输入 | 输入分辨率 | $640\times640$ |
| 训练设置 | 批量大小 | 16 |
| 训练设置 | 训练轮数 | 300 |
| 训练设置 | 早停等待轮数 | 80 |
| 训练设置 | 优化器 | AdamW |

#### 5.1.2 实现细节

表 1 汇总了训练和部署设置。MCGI-YOLO 及其各组件变体与 YOLOv8n 基线使用相同的训练设置。消融模型和基线均以 yolov8n.pt 初始化。其他对比模型使用各自实现中可用的预训练权重。

#### 5.1.3 评价指标

交并比（IoU）定义为预测框和真实框的交集面积与并集面积之比，用于衡量两个框的重叠程度。精确率（P）、召回率（R）、平均精度（AP）和平均精度均值（mAP）的定义如下。

$$
P = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},
\tag{15}
$$

$$
R = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}},
\tag{16}
$$

$$
\mathrm{AP} = \int_0^1 P(R)\,\mathrm{d}R,
\tag{17}
$$

$$
\mathrm{mAP} = \frac{1}{N_c}\sum_{c=1}^{N_c}\mathrm{AP}_c,
\tag{18}
$$

其中，TP、FP 和 FN 分别为真正例、假正例和假负例的数量。$\mathrm{AP}_c$ 为第 $c$ 类的 AP，$N_c$ 为参与评估的类别数。mAP@50 使用 0.5 的 IoU 阈值。mAP@50:95 则对 0.50 至 0.95、步长为 0.05 的各个 IoU 阈值下的 mAP 取平均。

P、R、AP 和 mAP 以百分数表示。表 2 至表 8 中，各列最优值用粗体标出，次优值用下划线标出。参数量和浮点运算量分别以百万（M）和十亿（G）为单位，在 $640\times640$ 输入分辨率下使用各模型对应的框架测量。FPS 表示模型推理帧率，测量时批量大小为 1，输入尺寸为 $640\times640$。检测器对比使用 RTX 3090 上的 FP32 模型，部署对比使用 RK3566 上的 INT8 RKNN 模型。

### 5.2 与其他检测器的对比

#### 5.2.1 CKFD

**表 2　CKFD 测试集上的检测器对比。**

| 模型 | 参数量 | FLOPs | P | R | mAP@50 | mAP@50:95 | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv9t [33] | **1.97** | 7.6 | 90.6 | 84.1 | 90.3 | 53.5 | 291 |
| YOLOv10n [34] | <u>2.27</u> | 6.6 | 79.6 | 83.5 | 88.0 | 58.5 | <u>526</u> |
| YOLO11n [28] | 2.58 | <u>6.4</u> | 78.0 | 94.2 | 92.0 | 56.2 | 464 |
| YOLO12n [35] | 2.56 | 7.3 | 94.9 | 78.5 | 90.0 | 57.1 | 306 |
| YOLO26n [28] | 2.38 | **5.3** | 90.9 | 90.9 | 94.1 | 61.3 | 422 |
| RT-DETR-R18 [36] | 21.86 | 60.2 | 94.3 | 93.2 | 95.2 | **67.7** | 147 |
| DETR-R50 [37] | 41.53 | 77.3 | <u>96.4</u> | 91.6 | 96.4 | 53.6 | 101 |
| Deformable DETR-R50 [38] | 40.07 | 158.6 | 91.5 | <u>95.5</u> | <u>96.8</u> | 64.3 | 49 |
| Faster R-CNN-R50 [39] | 41.33 | 181.4 | 94.6 | **97.7** | 96.1 | 64.8 | 66 |
| YOLOv8n（基线） [28] | 3.01 | 8.1 | 91.0 | 82.5 | 90.5 | 58.4 | **553** |
| MCGI-YOLO | 3.01 | 8.1 | **97.0** | 94.3 | **97.3** | <u>65.5</u> | 485 |

**表 3　CKFD 测试集上各类别的 AP@50:95。**

| 模型 | 横向瑕疵 | 竖向瑕疵 | 破洞 |
| --- | ---: | ---: | ---: |
| YOLOv9t | 64.9 | 46.2 | 49.3 |
| YOLOv10n | 57.5 | 56.2 | 61.7 |
| YOLO11n | 60.6 | 50.4 | 57.8 |
| YOLO12n | 60.3 | 55.6 | 55.3 |
| YOLO26n | 64.6 | 65.0 | 54.2 |
| RT-DETR-R18 | **71.5** | **72.0** | 59.6 |
| DETR-R50 | 56.9 | 60.2 | 43.7 |
| Deformable DETR-R50 | 64.4 | <u>69.3</u> | 59.2 |
| Faster R-CNN-R50 | <u>65.7</u> | 64.6 | <u>64.0</u> |
| YOLOv8n（基线） | 62.7 | 52.8 | 59.5 |
| MCGI-YOLO | 64.3 | 67.1 | **65.0** |

![图 11　各检测器在 CKFD 上的检测结果对比。](figures/fig10.png)

**图 11　各检测器在 CKFD 上的检测结果对比。**

![图 12　CKFD 上的检测精度与推理帧率对比。](figures/fig11.png)

**图 12　CKFD 上的检测精度与推理帧率对比。**

在 CKFD 上（表 2），MCGI-YOLO 的精确率为 97.0%、mAP@50 为 97.3%，两者均排名第一，mAP@50:95 为 65.5%，排名第二。相较于 YOLOv8n，两项 mAP 分别提高 6.8 和 7.1 个百分点，召回率从 82.5% 提高到 94.3%。两种模型报告的参数量和运算量均为 3.01 M 和 8.1 GFLOPs，MCGI-YOLO 与 YOLOv8n 的推理帧率分别为 485 FPS 和 553 FPS。在其余轻量化检测器中，YOLO26n 的两项 mAP 与 MCGI-YOLO 最接近。MCGI-YOLO 的两项 mAP 分别高出 3.2 和 4.2 个百分点，推理帧率亦高于 YOLO26n（485 FPS 对 422 FPS）。RT-DETR-R18 的 mAP@50:95 更高，为 67.7%，其参数量和运算量分别为 21.86 M 和 60.2 GFLOPs，推理帧率为 147 FPS。结合图 12 所示的精度与推理帧率对比，这些结果表明，在本文所面向的应用中，MCGI-YOLO 在所比较的检测器中取得了最好的检测精度与推理效率综合平衡。

相较于 YOLOv8n，竖向瑕疵的改善最明显，AP@50:95 从 52.8% 提升至 67.1%（表 3）。在图 11 第四行，MCGI-YOLO 给出的检测框更窄，与标注的竖向瑕疵更贴合，基线框则覆盖了更多周围布面。随后两行中，MCGI-YOLO 用一个完整检测框覆盖每条细长瑕疵，YOLOv8n 则沿同一瑕疵输出多个相互重叠的检测框。检测框在宽度和连续性上的差异，有助于解释竖向瑕疵在较严格的重叠阈值下为何提升最明显。破洞类别的 AP@50:95 达到 65.0%，为各模型中的最高值。最后一例中，MCGI-YOLO 用一个检测框圈定破洞，YOLOv8n 则输出多个重叠框。横向瑕疵的基线 AP@50:95 已相对较高，为 62.7%，使用 MCGI-YOLO 后达到 64.3%。

#### 5.2.2 BDFD9 v3

本文在 BDFD9 v3 的数据划分上训练并评估 MCGI-YOLO，以考察检测器设计对更广泛面料类型、纹理及成像条件的泛化能力。由表 4 可知，MCGI-YOLO 的 mAP@50 为 89.8%，排名第一，mAP@50:95 为 45.5%，分别比 YOLOv8n 高 2.3 和 2.2 个百分点。精确率由 85.1% 提升至 91.2%，召回率为 82.0%，基线的召回率为 85.0%。在较严格的重叠阈值下，RT-DETR-R18 以 48.3% 的 mAP@50:95 居首。

**表 4　BDFD9 v3 上的总体检测精度。**

| 模型 | P | R | mAP@50 | mAP@50:95 |
| --- | ---: | ---: | ---: | ---: |
| YOLOv9t | 86.5 | 80.7 | 85.4 | 44.6 |
| YOLOv10n | 82.2 | 76.3 | 82.5 | 43.0 |
| YOLO11n | 87.0 | 84.0 | 87.2 | 44.4 |
| YOLO12n | 81.7 | 81.7 | 83.9 | 43.5 |
| YOLO26n | 83.7 | 85.0 | 86.9 | 44.4 |
| RT-DETR-R18 [36] | 88.2 | 86.3 | 87.9 | **48.3** |
| DETR-R50 | **91.4** | <u>90.6</u> | 89.1 | 45.3 |
| Deformable DETR-R50 | 90.7 | **91.7** | <u>89.5</u> | <u>46.4</u> |
| Faster R-CNN-R50 | 89.8 | 86.7 | 88.6 | 40.2 |
| YOLOv8n（基线） | 85.1 | 85.0 | 87.5 | 43.4 |
| MCGI-YOLO | <u>91.2</u> | 82.0 | **89.8** | 45.5 |

BDFD9 v3 上，形态与 CKFD 横向和竖向瑕疵相近的条痕提升最明显。表 5 显示，MCGI-YOLO 的横向条痕和竖向条痕 AP@50:95 分别比 YOLOv8n 高 8.2 和 5.5 个百分点，其中竖向条痕达到 36.4%，排名第一。小破洞和大破洞分别提升 3.1 和 0.4 个百分点。MCGI-YOLO 的纱尘 AP@50:95 为 38.2%，排名第二。

**表 5　BDFD9 v3 上各瑕疵类别的 AP@50:95。**

| 模型 | 漏针 | 破洞 | 横向条痕 | 纱结 | 油斑 | 大破洞 | 粗节 | 竖向条痕 | 纱尘 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv9t | 54.7 | 26.3 | 46.1 | **25.3** | 72.8 | 58.5 | 47.0 | 29.9 | 34.1 |
| YOLOv10n | **57.1** | 27.1 | 39.8 | 21.7 | 67.4 | 60.9 | 43.6 | 28.8 | 31.3 |
| YOLO11n | 48.7 | **34.1** | 44.5 | 22.4 | 69.8 | 61.2 | **54.3** | 30.3 | 34.1 |
| YOLO12n | 51.8 | 31.4 | 44.5 | 20.4 | 70.9 | <u>63.5</u> | 50.4 | <u>35.3</u> | 31.1 |
| YOLO26n | 48.5 | 28.7 | 51.2 | <u>25.0</u> | 75.8 | 60.3 | 42.2 | 35.2 | 32.4 |
| DETR-R50 | <u>55.3</u> | 21.9 | 53.8 | 24.7 | <u>90.0</u> | 55.9 | <u>52.3</u> | 32.8 | 17.1 |
| Deformable DETR-R50 | 54.2 | 29.8 | <u>58.5</u> | 22.0 | 88.3 | **65.2** | 48.8 | 24.3 | 26.2 |
| Faster R-CNN-R50 | 47.7 | 31.5 | 35.3 | 18.8 | 73.3 | 57.3 | 40.9 | 28.5 | 28.6 |
| RT-DETR-R18 | 48.7 | <u>33.5</u> | **68.3** | 18.3 | **90.2** | 59.9 | 40.8 | 33.7 | **41.1** |
| YOLOv8n（基线） | 45.5 | 28.4 | 45.9 | 23.0 | 71.0 | 62.1 | 49.2 | 30.8 | 34.3 |
| MCGI-YOLO | 46.9 | 31.5 | 54.2 | 23.2 | 70.0 | 62.4 | 47.2 | **36.4** | <u>38.2</u> |

在图 13 中，MCGI-YOLO 检出了第一行中 YOLOv8n 漏检的轻微横纹。第五行有两条平行的竖向条痕，MCGI-YOLO 均检出，基线只检出一条。第七行中，MCGI-YOLO 分别检出了三处漏针，包括基线漏检的中间一处。这些例子体现了检测器需要保留细长条痕的延伸范围，并在织物纹理背景下区分相邻的小范围瑕疵。

![图 13　BDFD9 v3 上的检测结果对比。](figures/bdfd9v3_compare.jpg)

**图 13　BDFD9 v3 上的检测结果对比。**

### 5.3 组件消融

**表 6　CKFD 上的组件消融实验。**

| 基线 | MCE | GIU | 参数量 | FLOPs | P | R | mAP@50 | mAP@50:95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ✓ | × | × | **3.01** | **8.1** | 91.0 | 82.5 | 90.5 | 58.4 |
| ✓ | ✓ | × | **3.01** | **8.1** | 95.0 | 88.1 | 94.1 | <u>63.8</u> |
| ✓ | × | ✓ | **3.01** | **8.1** | <u>96.9</u> | <u>90.9</u> | <u>95.4</u> | 63.3 |
| ✓ | ✓ | ✓ | **3.01** | **8.1** | **97.0** | **94.3** | **97.3** | **65.5** |

表 6 分析了 MCE 和 GIU 在 CKFD 上各自的贡献。保留最近邻上采样时，加入 MCE 将 mAP@50:95 从 58.4% 提高到 63.8%。其中，竖向瑕疵的分类别增益最大，其 AP@50:95 从 52.8% 提升至 65.5%，与 MCE 沿狭长竖向瑕疵聚合上下文的设计相符。保留原有骨干网络时，加入 GIU 后 mAP@50 达到 95.4%，破洞的 AP@50:95 从 59.5% 提升至 62.7%，与 GIU 针对不同大小开口进行特征重建的设计相符。组合使用 MCE 和 GIU 时，mAP@50 和 mAP@50:95 分别达到 97.3% 和 65.5%，较两项指标各自最优的单模块结果分别高 1.9 和 1.7 个百分点。组合后的增益支持在骨干网络中引入方向感知编码，并在自顶向下特征融合中应用内容自适应重建。

#### 5.3.1 骨干网络模块对比

本文将 MCE 与坐标注意力（CA）[31]、卷积块注意力模块（CBAM）[40] 及高效通道注意力（ECA）[41] 进行比较。各模块均置于骨干网络 P3、P4 两处 C2f 的最后一个瓶颈块之后、分支拼接之前。两处自顶向下上采样均保留最近邻插值。表 7 给出了各变体在 CKFD 上的检测精度，以及在 RTX 3090 上的推理帧率。

**表 7　CKFD 上的骨干网络特征增强模块对比。**

| 模块 | 参数量 | FLOPs | P | R | mAP@50 | mAP@50:95 | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 无（YOLOv8n） [28] | **3.01** | **8.1** | 91.0 | 82.5 | 90.5 | 58.4 | **553** |
| CA [31] | **3.01** | **8.1** | **100.0** | <u>90.3</u> | 93.7 | 62.2 | 525 |
| CBAM [40] | **3.01** | **8.1** | <u>95.4</u> | **93.2** | **94.5** | <u>63.1</u> | 453 |
| ECA [41] | **3.01** | **8.1** | 85.0 | 89.7 | 91.3 | 59.0 | <u>542</u> |
| MCE | **3.01** | **8.1** | 95.0 | 88.1 | <u>94.1</u> | **63.8** | 531 |

固定模块插入位置和上采样方式时，MCE 的 mAP@50:95 最高，达到 63.8%，CA 和 CBAM 分别为 62.2% 和 63.1%。CA 和 MCE 都沿两个空间方向进行池化。MCE 进一步细化各方向的池化描述，并对部分通道进行残差修正。与 CA 相比，MCE 在 mAP@50:95 上的增益高于在 mAP@50 上的增益，说明在采用更严格的框重叠条件进行评价时，该设计可能更有利于定位。与 CBAM 相比，MCE 的推理帧率更高（531 FPS 对 453 FPS）。ECA 的推理帧率略高，为 542 FPS，其 mAP@50:95 为 59.0%。

#### 5.3.2 上采样算子对比

将 GIU 与最近邻插值、双线性插值、CARAFE [42] 和 DySample [43] 进行比较。所有变体沿用 YOLOv8n 原有骨干网络，在两处自顶向下上采样位置（$P_5$ 至 $P_4$、$P_4$ 至 $P_3$）同时使用相同的待比较算子。表 8 对比了各算子在 CKFD 上的检测精度及在 RTX 3090 上的推理帧率。

**表 8　CKFD 测试集上的上采样算子对比。**

| 上采样算子 | 参数量 | FLOPs | P | R | mAP@50 | mAP@50:95 | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 最近邻（YOLOv8n） [28] | **3.01** | **8.1** | 91.0 | 82.5 | 90.5 | 58.4 | **553** |
| 双线性 | **3.01** | **8.1** | **96.9** | 87.5 | 92.1 | 59.1 | <u>535</u> |
| CARAFE [42] | 3.15 | <u>8.4</u> | <u>95.9</u> | <u>90.3</u> | **96.2** | **64.3** | 377 |
| DySample [43] | <u>3.02</u> | **8.1** | 89.4 | **90.9** | 93.5 | 59.4 | 508 |
| GIU | **3.01** | **8.1** | **96.9** | **90.9** | <u>95.4</u> | <u>63.3</u> | 506 |

保持骨干网络不变时，用双线性插值替换最近邻插值，mAP@50:95 从 58.4% 提升至 59.1%。GIU 达到 63.3%，表明根据局部特征自适应混合两种插值方式，在本实验中比单独使用任一种方式更有效。GIU 与 DySample 的推理帧率相近（506 FPS 对 508 FPS），但 GIU 的 mAP@50:95 高 3.9 个百分点。CARAFE 的 mAP@50:95 最高，为 64.3%。GIU 使用共享的低分辨率权重图，以较轻量的方式实现内容自适应重建，在 RTX 3090 上达到 506 FPS，CARAFE 为 377 FPS。

### 5.4 模型部署与端侧性能

为在 RK3566 边缘设备上部署 MCGI-YOLO，先将训练好的模型导出为固定输入尺寸为 $640\times640$ 的 ONNX 模型，再通过 RKNN-Toolkit2 [44] 转换为 INT8 RKNN 模型。在 CKFD 测试集上，INT8 模型保留了全精度模型的大部分检测精度。mAP@50 从 97.3% 变为 96.7%，mAP@50:95 从 65.5% 变为 64.0%。部署后的 MCGI-YOLO 在两项 mAP 上分别比 INT8 YOLOv8n 高 6.5 和 6.7 个百分点（表 9）。在 RK3566 上，MCGI-YOLO 和 YOLOv8n 的模型推理帧率分别为 23 FPS 和 33 FPS。MCGI-YOLO 的实测推理帧率为第 3.4 节根据指定织机转速和相机视场推导出的 10 FPS 设计目标的 2.3 倍，为该工况下的模型推理预留了余量。

**表 9　RK3566 上 INT8 部署模型的检测精度与推理帧率。**

| 模型 | P | R | mAP@50 | mAP@50:95 | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 88.3 | 81.3 | 90.2 | 57.3 | **33** |
| **MCGI-YOLO** | **97.6** | **93.0** | **96.7** | **64.0** | 23 |

## 6. 结论

本文提出一套专用布匹瑕疵检测系统，将质量检查融入圆纬机织造过程。硬件集成全局快门成像、LED 照明、同轴 SerDes 传输、旋转激活检测和 RK3566 边缘处理，实现连续的织机端检测。系统根据织机运行条件和相机视场推导处理器吞吐量要求，为硬件选型提供了工程依据。系统将检测输出与本地停机控制相结合，以阻止瑕疵继续蔓延。

轻量化检测器 MCGI-YOLO 使用 MCE 关联横向和竖向细长瑕疵中空间分离的响应，通过 GIU 对不同形状和尺度的瑕疵实施自适应特征重建。组件消融结果表明，两种模块均能提高检测精度，组合使用时在两项 mAP 上均取得最高结果。在 CKFD 测试集上，MCGI-YOLO 的 mAP@50 和 mAP@50:95 分别为 97.3% 和 65.5%。在报告的模型复杂度相同的情况下，分别较 YOLOv8n 高 6.8 和 7.1 个百分点。在 BDFD9 v3 上训练后，MCGI-YOLO 的 mAP@50 和 mAP@50:95 分别达到 89.8% 和 45.5%。INT8 模型在 CKFD 上分别达到 96.7% 和 64.0%，在 RK3566 上的模型推理帧率为 23 FPS。

综合检测精度、较低的模型复杂度和端侧推理结果，该系统适合在纺织行业圆纬机上规模化开展实时瑕疵检测。通过整合图像采集、形态感知检测和本地停机控制，该系统可在织造过程中对异常进行干预，从源头限制瑕疵蔓延。

## 致谢

本研究得到国家自然科学基金（项目编号 U22A2012）的部分资助。

## 参考文献

1. Cotton Incorporated。Knit Basics。CottonWorks。 [链接](https://cottonworks.com/learning-hub/knitting/knit-basics/)（访问日期 Oct. 8, 2026）
2. The Woolmark Company。Circular Knit Technology。 [链接](https://www.woolmark.com/industry/product-development/processing-innovations/circular-knitting-technology/)（访问日期 Oct. 8, 2026）
3. Cotton Incorporated。Single and Double Knits。CottonWorks。 [链接](https://cottonworks.com/learning-hub/knitting/single-and-double-knits/)（访问日期 Oct. 8, 2026）
4. International Textile Manufacturers Federation。Global Textile Machinery Shipments Shrunk in 2025, Except for Spinning。2026。 [链接](https://www.itmf.org/images/dl/press-releases/2026/2026-07-24-ITMSS-48-2025.pdf)（访问日期 Oct. 10, 2026）
5. United Nations Environment Programme。Transforming the Textile Industry: Learning to Manage Waste, Better。United Nations Environment Programme, 2025。 [链接](https://wedocs.unep.org/handle/20.500.11822/48707)（访问日期 Oct. 14, 2026）
6. S. Takeuchi, K. Nishioka, H. Uematsu, S. Tanoue。Research into development of the defect detection system for knitted fabric produced by the circular knitting machines by image analysis。Journal of Textile Engineering, 2018, 64(2), 45–49。 [DOI](https://doi.org/10.4188/jte.64.45)
7. M. M. K. Akter, U. N. Haq, M. M. Islam, M. A. Uddin。Textile-apparel manufacturing and material waste management in the circular economy: A conceptual model to achieve sustainable development goal (SDG) 12 for Bangladesh。Cleaner Environmental Systems, 2022, 4, 100070。 [DOI](https://doi.org/10.1016/j.cesys.2022.100070)
8. Z. Xiang, Y. Shen, M. Ma, M. Qian。HookNet: Efficient multiscale context aggregation for high-accuracy detection of fabric defects。IEEE Trans. Instrum. Meas., 2023, 72, 1–11。 [DOI](https://doi.org/10.1109/TIM.2023.3280519)（Art. no. 5016311）
9. A. Kumar。Computer-vision-based fabric defect detection: A survey。IEEE Trans. Ind. Electron., 2008, 55(1), 348–363。 [DOI](https://doi.org/10.1109/TIE.2007.896476)
10. Y. Xu, R. Sun, C. Zhi, Z. Liu, J. Chen, Z. Ke, L. Yu。Zero-defect manufacturing in the textile industry: A review of current advances and challenges。Textile Research Journal, 2025, 95(1-2), 194–219。 [DOI](https://doi.org/10.1177/00405175241260892)
11. R. Machado, L. A. M. Barros, V. Vieira, F. Dias da Silva, H. Costa, V. Carvalho。Textile defect detection using artificial intelligence and computer vision–-A preliminary deep learning approach。Electronics, 2025, 14(18), 3692。 [DOI](https://doi.org/10.3390/electronics14183692)
12. J. Barman, H.-C. Wu, C.-F. J. Kuo。Development of a real-time home textile fabric defect inspection machine system for the textile industry。Textile Research Journal, 2022, 92(23-24), 4778–4788。 [DOI](https://doi.org/10.1177/00405175221111477)
13. C.-F. J. Kuo, W.-R. Wang, J. Barman。Automated optical inspection for defect identification and classification in actual woven fabric production lines。Sensors, 2022, 22(19), 7246。 [DOI](https://doi.org/10.3390/s22197246)
14. S. Zhao, J. Wang, J. Zhang, J. Bao, R. Zhong。Edge-cloud collaborative fabric defect detection based on industrial internet architecture。Proc. IEEE 18th Int. Conf. Industrial Informatics (INDIN), 2020, 483–487。 [DOI](https://doi.org/10.1109/INDIN45582.2020.9442236)
15. R. Ghazi Saeidi, M. Latifi, S. Shaikhzadeh Najar, A. Ghazi Saeidi。Computer vision-aided fabric inspection system for on-circular knitting machine。Textile Research Journal, 2005, 75(6), 492–497。 [DOI](https://doi.org/10.1177/0040517505053874)
16. H. \.I. Çelik, L. C. Dülger, B. Öztaş, M. Kertmen, E. Gültekin。A novel industrial application of CNN approach: Real time fabric inspection and defect classification on circular knitting machine。Tekstil ve Konfeksiyon, 2022, 32(4), 344–352。 [DOI](https://doi.org/10.32710/tekstilvekonfeksiyon.1017016)
17. H. Y. T. Ngan, G. K. H. Pang, N. H. C. Yung。Automated fabric defect detection–-a review。Image Vis. Comput., 2011, 29(7), 442–458。
18. J. Redmon, S. Divvala, R. Girshick, A. Farhadi。You only look once: Unified, real-time object detection。Proc. IEEE Conf. Comput. Vis. Pattern Recognit., 2016, 779–788。
19. K. Yu, W. Lyu, X. Yu, Q. Guo, W. Xu, L. Zhang。FA-YOLO: A high-precision and efficient method for fabric defect detection in textile industry。IEICE Transactions on Fundamentals of Electronics, Communications and Computer Sciences, 2024, E107.A(6), 890–898。 [DOI](https://doi.org/10.1587/transfun.2023EAP1030)
20. Z. Zhang, T. Huang, W. Zhang, Y. Yang, Q. Yu。DGHR-YOLO: Fabric defect detection based on high-level screening-feature pyramid networks and deformable convolution。Nondestructive Testing and Evaluation, 2025, 40(12), 5919–5944。 [DOI](https://doi.org/10.1080/10589759.2025.2451768)
21. Y. Zhao, Q. Liu, H. Su, J. Zhang, H. Ma, W. Zou, S. Liu。Attention-based multiscale feature fusion for efficient surface defect detection。IEEE Trans. Instrum. Meas., 2024, 73, 1–10。 [DOI](https://doi.org/10.1109/TIM.2024.3372229)（Art. no. 5013310）
22. N. An, L. Wan。JDCBL: A joint dynamic contexts and balanced learning framework for real-world fabric defect detection。IEEE Trans. Instrum. Meas., 2025, 74, 1–12。 [DOI](https://doi.org/10.1109/TIM.2025.3558828)（Art. no. 5026412）
23. H. Wang, B. Chen, C. Xie, W. Ye。Real-time oriented fabric defect detection via position-guided fusion and multiscale rotation-guided strip coupling。IEEE Trans. Ind. Informat., 2026, 1–12。 [DOI](https://doi.org/10.1109/TII.2026.3717200)（Early Access）
24. THine Electronics, Inc.。THCV241A: MIPI CSI-2 to V-by-One HS Serializer。 [链接](https://www.thine.co.jp/en/products/detail/THCV241A.html)（访问日期 Oct. 16, 2026）
25. THine Electronics, Inc.。THCV242A: V-by-One HS to MIPI CSI-2 Deserializer。 [链接](https://www.thine.co.jp/en/products/detail/THCV242A.html)（访问日期 Oct. 16, 2026）
26. Rockchip。RKNN Model Zoo。2026。 [链接](https://github.com/airockchip/rknn_model_zoo/blob/main/README.md)（访问日期 2026-11-11）
27. Rockchip Electronics。RK3566 Brief Datasheet。 [链接](https://www.rock-chips.com/uploads/pdf/2022.8.26/191/RK3566%20Brief%20Datasheet.pdf)（访问日期 Oct. 15, 2026）
28. Ultralytics。Ultralytics YOLO。2023。 [链接](https://github.com/ultralytics/ultralytics)（访问日期 2026-09-24）
29. T.-Y. Lin, P. Dollar, R. Girshick, K. He, B. Hariharan, S. Belongie。Feature pyramid networks for object detection。Proc. IEEE Conf. Comput. Vis. Pattern Recognit., 2017, 2117–2125。 [DOI](https://doi.org/10.1109/CVPR.2017.106)
30. S. Liu, L. Qi, H. Qin, J. Shi, J. Jia。Path aggregation network for instance segmentation。Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit., 2018, 8759–8768。 [DOI](https://doi.org/10.1109/CVPR.2018.00913)
31. Q. Hou, D. Zhou, J. Feng。Coordinate attention for efficient mobile network design。Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2021, 13713–13722。 [链接](https://openaccess.thecvf.com/content/CVPR2021/html/Hou_Coordinate_Attention_for_Efficient_Mobile_Network_Design_CVPR_2021_paper.html)
32. P. C. Nath, F. Zahra, A. Islam, M. M. A. Shah, M. S. U. Miah, M. M. Rahman。BDFD9: An annotated image dataset of nine fabric defect types collected in Bangladeshi textile and garment factories。Mendeley Data, version 3, 2026。 [DOI](https://doi.org/10.17632/z49cc7zvfc.3) [链接](https://data.mendeley.com/datasets/z49cc7zvfc/3)
33. C.-Y. Wang, I.-H. Yeh, H.-Y. M. Liao。YOLOv9: Learning what you want to learn using programmable gradient information。Proc. Eur. Conf. Comput. Vis., 2025, 1–21。 [DOI](https://doi.org/10.1007/978-3-031-72751-1_1)
34. A. Wang, H. Chen, L. Liu, K. Chen, Z. Lin, J. Han, G. Ding。YOLOv10: Real-time end-to-end object detection。Adv. Neural Inf. Process. Syst., 2024, 37, 107984–108011。 [DOI](https://doi.org/10.52202/079017-3429)
35. Y. Tian, Q. Ye, D. Doermann。YOLOv12: Attention-centric real-time object detectors。Adv. Neural Inf. Process. Syst., 2025, 38。 [DOI](https://doi.org/10.52202/085713-2627)
36. W. Lv 等。RT-DETR: Official repository with RT-DETRv2 implementations。 [链接](https://github.com/lyuwenyu/RT-DETR)（访问日期 Oct. 20, 2026）
37. N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, S. Zagoruyko。End-to-end object detection with transformers。Proc. Eur. Conf. Comput. Vis., 2020, 213–229。
38. X. Zhu, W. Su, L. Lu, B. Li, X. Wang, J. Dai。Deformable DETR: Deformable transformers for end-to-end object detection。Proc. Int. Conf. Learn. Representations, 2021。
39. S. Ren, K. He, R. Girshick, J. Sun。Faster R-CNN: Towards real-time object detection with region proposal networks。Adv. Neural Inf. Process. Syst., 2015, 28。
40. S. Woo, J. Park, J.-Y. Lee, I. S. Kweon。CBAM: Convolutional block attention module。Proc. Eur. Conf. Comput. Vis. (ECCV), 2018, 3–19。 [链接](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.php)
41. Q. Wang, B. Wu, P. Zhu, P. Li, W. Zuo, Q. Hu。ECA-Net: Efficient channel attention for deep convolutional neural networks。Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2020, 11534–11542。 [链接](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_ECA-Net_Efficient_Channel_Attention_for_Deep_Convolutional_Neural_Networks_CVPR_2020_paper.pdf)
42. J. Wang, K. Chen, R. Xu, Z. Liu, C. C. Loy, D. Lin。CARAFE: Content-aware reassembly of features。Proc. IEEE/CVF Int. Conf. Comput. Vis., 2019, 3007–3016。 [DOI](https://doi.org/10.1109/ICCV.2019.00310)
43. W. Liu, H. Lu, H. Fu, Z. Cao。Learning to upsample by learning to sample。Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2023, 6027–6037。 [链接](https://openaccess.thecvf.com/content/ICCV2023/html/Liu_Learning_to_Upsample_by_Learning_to_Sample_ICCV_2023_paper.html)
44. Rockchip。RKNN Toolkit2。2026。 [链接](https://github.com/airockchip/rknn-toolkit2)（访问日期 2026-09-27）
