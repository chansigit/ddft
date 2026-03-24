# Seed: Learnable Feature Arrangement for Vector-to-Image Conversion

**Author**: Human Researcher
**Date**: 2026-03-02
**Status**: Seed (待形式化)

---

## Core Idea

给定高维向量型输入 $x \in \mathbb{R}^{F}$（表格特征、组学特征、通用 embedding），模型自动学习将 $F$ 个 feature 映射到 $H \times W$ 二维网格上，形成"特征图像" $X \in \mathbb{R}^{H \times W}$，再接卷积式网络进行下游任务。

**核心假设**: 卷积网络具有空间局部性归纳偏置（locality inductive bias）。如果模型把统计相关或存在高阶交互的 feature 放置在二维网格的邻近位置，卷积核更容易以局部模式捕获 feature–feature interactions，从而提升重建质量与潜变量表征的有效性。

**关键机制**: 重建误差（以及可选的下游任务损失）反向提供关于"如何排列更好"的梯度信号，使得"学排列"与"学表征/学任务"形成闭环的端到端优化。

---

## Constraints (硬约束)

1. **可微性**: FeatureArrange 模块必须端到端可微，梯度能从下游损失流回到排列参数
2. **排列语义**: 输出必须是（软/近似）排列，即每个 feature 分配到唯一的网格位置（或至少趋向于此）
3. **可扩展性**: 必须支持 $F$ 从数百到数千（如 scRNA-seq 的 HVG 数量级），GPU 显存可行
4. **下游兼容性**: 输出的二维特征图像必须可直接接标准卷积架构（VAE、分类器等）
5. **数据场景**:
   - 小数据: scanpy pbmc3k 单细胞转录组数据, HVG + log1p normalized
   - 大数据: `/home/users/chensj16/s/projects/genofoundation/data/tms/mini-tms.h5ad`

---

## Open Questions (需要回答)

1. **排列表示**: 用 Sinkhorn（当前实现）还是有更好的替代？Gumbel-Sinkhorn vs 匈牙利算法 vs 其他？
2. **网格拓扑**: 二维方形网格是否最优？是否考虑六角网格、环面拓扑？
3. **Feature embedding**: 如何初始化 feature embedding？是否利用数据统计量（如相关矩阵）做热启动？
4. **多通道**: 是否允许单个网格位置承载多个 feature（多通道图像）？
5. **正则化**: 排列矩阵的熵正则化系数如何调节？是否需要其他正则项（如空间平滑性）？
6. **温度退火**: Sinkhorn 温度的退火策略？
7. **联合优化 vs 交替优化**: FeatureArrange 和下游网络是联合优化还是交替优化更稳定？
8. **评估指标**: 如何定量评估排列质量？除了重建误差，是否需要排列稳定性、特征邻近性分析？

---

## Existing Implementation

当前已有 `sinkhorn_vae.py`，实现了:
- Sinkhorn-Knopp 特征排列 + 卷积 VAE
- 可学习的 feature embedding 和 grid embedding
- Gumbel 噪声注入
- 温度退火
- 匈牙利算法硬化排列

需要形式化数学推导，探索替代方案，并系统性实验验证。

---

## Desired Outputs

1. 形式化的数学方案文档（含完整推导）
2. 至少两种替代排列机制的对比分析
3. 在 pbmc3k 和 mini-tms 数据上的实验验证
4. 排列质量的可视化与定量分析
