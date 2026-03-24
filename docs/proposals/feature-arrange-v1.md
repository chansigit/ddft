# Proposal: Learnable Feature Arrangement via Sinkhorn Permutation

**Version**: v1.1
**Date**: 2026-03-02
**Status**: Reviewed (基于 Critic/Verifier/Experimenter 反馈修订)
**Seed**: `docs/proposals/seed-feature-arrange.md`
**Review**: `docs/reviews/feature-arrange-v1-review.md`
**Proofs**: `docs/proofs/sinkhorn-convergence.md`, `docs/derivations/gradient-flow-analysis.md`
**Experiments**: `docs/experiments/feature-arrange-exp-plan.md`

---

## 1. Prior Work Summary

### 1.1 固定排列方法（Non-learnable）

| 方法 | 排列策略 | 优点 | 缺点 |
|------|---------|------|------|
| **DeepInsight** (Sharma 2019) | t-SNE/UMAP 投影到 2D | 简单，保留全局结构 | 图像稀疏，大量空白像素，不可学习 |
| **IGTD** (Zhu 2021) | 最小化特征距离排名与像素距离排名之差 | 紧凑（每像素一个特征） | 启发式优化，不可学习，与下游任务脱节 |
| **REFINED** (Bazgir 2020) | BMDS + hill climbing | 保留邻域结构 | 慢（hill climbing），不可学习 |

**关键缺陷**: 上述方法的排列在数据预处理阶段确定，**不参与模型的端到端优化**。排列质量取决于统计量的选择（如相关矩阵 vs 互信息），且无法根据下游任务目标调整。

### 1.2 可微排列学习

| 方法 | 松弛策略 | 理论保证 |
|------|---------|---------|
| **Sinkhorn** (Adams 2011) | 交替行列归一化 → 双随机矩阵 | 收敛到 Birkhoff polytope |
| **Gumbel-Sinkhorn** (Mena 2018) | Sinkhorn + Gumbel 噪声 | $\tau \to 0$ 时收敛到排列采样 |
| **NeuralSort** (Grover 2019) | Plackett-Luce → 单峰行随机 | 行随机但非双随机 |
| **Birkhoff reparameterization** (Linderman 2018) | Stick-breaking → Birkhoff polytope | 精确参数化 |

**本方案选择 Gumbel-Sinkhorn**，因为它在排列保证（双随机性）、梯度质量（无偏连续松弛）和计算效率（$O(LFG)$ 矩阵操作）之间取得最佳平衡。

### 1.3 本方案的定位

本方案**首次将可微排列学习与表格数据图像化结合**，实现端到端的"学排列 + 学表征"闭环。与 DeepInsight/IGTD/REFINED 相比，排列参数由下游损失（重建/分类）直接驱动优化。

---

## 2. Core Insight

**一句话**: 卷积核的感受野天然定义了特征交互的局部窗口；如果我们把需要交互的特征放在同一个窗口内，就能用廉价的卷积操作替代昂贵的全连接层来建模特征交互。

**类比**: 想象一个图书馆——如果相关的书被放在相邻书架上（好的排列），读者（卷积核）只需浏览一小段就能获取相关信息；如果相关的书散落各处（随机排列），读者需要遍历整个图书馆（全连接）。

---

## 3. Assumption → Mechanism → Prediction

### Assumption
1. **A1 (Locality Hypothesis)**: 高维向量的 $F$ 个特征中，存在**局部交互结构**——某些特征子集之间的统计依赖远强于与其他特征的依赖。
2. **A2 (Convolution Inductive Bias)**: 标准卷积核（$3 \times 3$ 或 $5 \times 5$）能有效捕获空间局部模式，且参数效率远高于全连接层。
3. **A3 (Gradient Signal Sufficiency)**: 重建误差（或下游任务损失）产生的梯度信号足够强，能通过可微排列模块回传，驱动有意义的排列更新。

### Mechanism
1. **M1 (Sinkhorn Permutation)**: 通过 Gumbel-Sinkhorn 松弛，将离散排列问题转化为连续优化。Feature embeddings 和 grid embeddings 的内积定义了 feature-to-position 的亲和度，Sinkhorn 迭代将其投影到（近似）排列矩阵空间。
2. **M2 (End-to-End Optimization)**: 排列参数（feature/grid embeddings）与下游网络参数共享同一个优化器和损失函数。重建误差的梯度通过 $\partial \mathcal{L} / \partial P \cdot \partial P / \partial E$ 流回排列参数。
3. **M3 (Temperature Annealing)**: 温度 $\tau$ 从高到低退火：初期软分配允许探索，后期硬化锁定排列。

### Prediction
1. **P1**: 训练结束后，学到的排列应使得统计相关的特征在二维网格上趋于邻近（可通过排列后的特征相关矩阵 vs 网格距离矩阵的 Spearman 相关验证）。
2. **P2**: 相比随机排列和固定启发式排列（PCA/t-SNE），学到的排列应获得更低的重建误差。
3. **P3**: 排列矩阵在训练后期应趋于稀疏（每行接近 one-hot），排列熵应单调下降。
4. **P4**: 如果 A1 不成立（特征间无局部结构），学到的排列不应显著优于随机排列——这是一个**可证伪的预测**。

---

## 4. Mathematical Formulation

完整推导见 `docs/derivations/feature-arrange.md`，此处给出核心公式。

### 4.1 Feature Arrangement Module

**输入**: $x \in \mathbb{R}^{B \times F}$ (batch of feature vectors)

**参数**:
- $E^{\text{feat}} \in \mathbb{R}^{F \times d}$ (learnable feature embeddings)
- $E^{\text{grid}} \in \mathbb{R}^{F \times d}$ (learnable grid embeddings，使用 $F$ 而非 $G$ 个)

**Affinity**:
$$M = \frac{E^{\text{feat}} \cdot (E^{\text{grid}})^\top}{\sqrt{d}} \in \mathbb{R}^{F \times F} \tag{4.1}$$

**Gumbel-Sinkhorn**:
$$\tilde{M} = M + G, \quad G_{ij} \sim \text{Gumbel}(0,1) \quad \text{(training only)} \tag{4.2}$$
$$P = \text{Sinkhorn}_L(\tilde{M}, \tau) \in \mathbb{R}^{F \times F} \tag{4.3}$$

其中 $\text{Sinkhorn}_L$ 执行 $L$ 次交替行列归一化（详见 derivations eq. 3.1-3.4）。

**Arrangement**:
$$x_{\text{arr}} = x \cdot P \in \mathbb{R}^{B \times F} \tag{4.4}$$
$$X = \text{reshape}(\text{pad}(x_{\text{arr}}, G - F), [B, 1, H, W]) \tag{4.5}$$

### 4.2 Convolutional VAE

**Encoder**: $X \xrightarrow{\text{Conv-BN-ReLU} \times N_l} h \xrightarrow{\text{flatten}} \xrightarrow{\text{Linear}} (\mu, \log\sigma^2)$

**Reparameterization**: $z = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$ $\tag{4.6}$

**Decoder**: $z \xrightarrow{\text{Linear}} \xrightarrow{\text{reshape}} \xrightarrow{\text{ConvT-BN-ReLU} \times N_l} \hat{X}$

**v1.1 注意 (Issue 9)**: Decoder 最后一层的激活函数取决于数据值域:
- 数据 min-max scaled 到 $[0,1]$ → Sigmoid（当前实现）
- 数据 z-score 标准化（值域无界） → 无激活函数（identity）
- scRNA-seq log1p normalized: 值域 $[0, \sim 10]$，**必须先 min-max scale 到 $[0,1]$ 或去掉 Sigmoid**

### 4.3 Loss Function

$$\mathcal{L} = \underbrace{\frac{1}{B \cdot F}\sum_{b,m} (X_{b,m} - \hat{X}_{b,m})^2}_{\mathcal{L}_{\text{recon}}} + \beta \underbrace{\left(-\frac{1}{2B}\sum_{b,k}(1 + \log\sigma^2_{b,k} - \mu^2_{b,k} - \sigma^2_{b,k})\right)}_{\mathcal{L}_{\text{KL}}} + \lambda \underbrace{\left(-\frac{1}{F}\sum_{i,j} P_{ij}\log P_{ij}\right)}_{\mathcal{L}_{\text{ent}}} \tag{4.7}$$

其中 $m$ 索引 mask 内的有效位置。

---

## 5. Tensor Shape Ledger

```
Input:           x                [B, F]                  # raw feature vector
Affinity:        M = E_f @ E_g^T  [F, F]                  # feature-grid affinity
Sinkhorn:        P               [F, F]                   # soft permutation matrix
Arranged:        x_arr = x @ P   [B, F]                   # permuted features
Padded:          x_pad           [B, H*W]                 # zero-padded to grid size
Image:           X               [B, 1, H, W]             # 2D feature image

# Encoder (example: F=2000, H=W=48, 4 conv layers)
Conv1:           [B, 1, 48, 48]  -> [B, 32, 24, 24]       # stride=2, 3x3
Conv2:           [B, 32, 24, 24] -> [B, 64, 12, 12]       # stride=2, 3x3
Conv3:           [B, 64, 12, 12] -> [B, 128, 6, 6]        # stride=2, 3x3
Conv4:           [B, 128, 6, 6]  -> [B, 256, 3, 3]        # stride=2, 3x3
Flatten:         [B, 256, 3, 3]  -> [B, 2304]
FC_mu:           [B, 2304]       -> [B, K]                 # K = latent_dim
FC_logvar:       [B, 2304]       -> [B, K]

# Reparameterize
z:               [B, K]

# Decoder (symmetric)
FC:              [B, K]          -> [B, 2304]
Reshape:         [B, 2304]       -> [B, 256, 3, 3]
ConvT1:          [B, 256, 3, 3]  -> [B, 128, 6, 6]        # stride=2
ConvT2:          [B, 128, 6, 6]  -> [B, 64, 12, 12]       # stride=2
ConvT3:          [B, 64, 12, 12] -> [B, 32, 24, 24]       # stride=2
ConvT4:          [B, 32, 24, 24] -> [B, 1, 48, 48]        # stride=2, sigmoid
Output:          X_hat           [B, 1, H, W]
```

**Key shapes for scRNA-seq**:
- pbmc3k HVG: $F \approx 2000$, $H = W = 48$ ($48^2 = 2304 \geq 2000$, pad = 304)
- mini-tms HVG: $F$ 可能 2000-5000, grid 需相应调整

---

## 6. Architecture / Mechanism (Pseudocode)

```python
# === FeatureArrange Module ===
def feature_arrange(x, E_feat, E_grid, tau, L, use_gumbel):
    """
    x:       [B, F]  - input features
    E_feat:  [F, d]  - learnable feature embeddings
    E_grid:  [F, d]  - learnable grid embeddings
    tau:     float   - Sinkhorn temperature
    L:       int     - number of Sinkhorn iterations
    Returns: X [B, 1, H, W], P [F, F]
    """
    # Step 1: Compute affinity (eq. 4.1)
    M = E_feat @ E_grid.T / sqrt(d)            # [F, F]

    # Step 2: Optional Gumbel noise (eq. 4.2)
    if use_gumbel and training:
        G = -log(-log(Uniform(0,1)))            # [F, F]
        M = M + G

    # Step 3: Log-domain Sinkhorn iterations (eq. 4.3, numerically stable)
    log_S = M / tau                              # [F, F], stay in log domain
    for l in range(L):
        log_S = log_S - logsumexp(log_S, dim=1, keepdim=True)  # row norm
        log_S = log_S - logsumexp(log_S, dim=0, keepdim=True)  # col norm
    P = exp(log_S)                               # [F, F], safe since normalized

    # Step 4: Apply permutation (eq. 4.4-4.5)
    x_arr = x @ P                               # [B, F]
    x_pad = pad(x_arr, [0, H*W - F])           # [B, H*W]
    X = reshape(x_pad, [B, 1, H, W])           # [B, 1, H, W]

    return X, P


# === Full Forward Pass ===
def forward(x, model, tau, use_gumbel):
    X, P = feature_arrange(x, model.E_feat, model.E_grid, tau, L, use_gumbel)
    mu, logvar = model.encoder(X)               # [B, K], [B, K]
    z = mu + exp(0.5 * logvar) * randn_like(mu) # [B, K]
    X_hat = model.decoder(z)                    # [B, 1, H, W]
    return X, X_hat, mu, logvar, P


# === Training Loop (one epoch) ===
# v1.1: separate learning rates + lambda scheduling to address moving-target problem
def train_epoch(model, dataloader, optimizer, tau, epoch, total_epochs):
    # λ scheduling: ramp up as τ decreases (avoid τ-λ tension, Issue 1)
    lam_t = lam_max * (1 - (tau - tau_min) / (tau_init - tau_min))

    for x in dataloader:
        X, X_hat, mu, logvar, P = forward(x, model, tau, use_gumbel=True)
        loss = L_recon(X, X_hat, mask) + beta * L_KL(mu, logvar) + lam_t * L_ent(P)
        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
    tau = max(tau_min, tau * decay)

# Optimizer setup: slower lr for arrangement to reduce moving-target effect (Issue 5)
# optimizer = Adam([
#     {'params': model.encoder.parameters(), 'lr': 1e-3},
#     {'params': model.decoder.parameters(), 'lr': 1e-3},
#     {'params': [model.feature_embed, model.grid_embed], 'lr': 3e-4},  # 3x slower
# ])
```

---

## 7. Gradient Flow Analysis

### 7.1 关键梯度路径

```
L_recon → X_hat → Decoder → z → Encoder → X → x_arr → P → {E_feat, E_grid}
                                                 ↓
                                                 x (input, no grad needed)
```

### 7.2 梯度能否流过 Sinkhorn？

**是的**。完整推导见 `docs/derivations/gradient-flow-analysis.md`。关键结果:

1. $\frac{\partial \mathcal{L}}{\partial P} = x^\top \Delta_{\text{arr}}$（其中 $\Delta_{\text{arr}} = \partial \mathcal{L} / \partial x_{\text{arr}}$，由 autograd 通过 VAE 计算）
2. Sinkhorn 反向传播: 每步归一化的 Jacobian 非零特征值 $\leq 1$，零特征值对应双随机约束方向（正确投影）
3. $\overline{M} = \frac{1}{\tau} \overline{S^{(0)}} \odot S^{(0)}$
4. $\overline{E^{\text{feat}}} = \frac{1}{\sqrt{d}} \overline{M} \cdot E^{\text{grid}}$, $\overline{E^{\text{grid}}} = \frac{1}{\sqrt{d}} \overline{M}^\top \cdot E^{\text{feat}}$

**Verifier 结论: 梯度既不消失也不爆炸**（对 $L \leq 20$）。Sinkhorn Jacobian 在双随机矩阵附近的谱半径 $\approx 1$，梯度幅度保持稳定。

### 7.3 潜在的梯度问题及缓解

**问题 1: $\tau$ 过小时的 winner-take-all 效应**
- $\overline{M}_{ij} = \frac{1}{\tau} \overline{S^{(0)}}_{ij} \cdot S^{(0)}_{ij}$。当 $\tau \to 0$ 时，$S^{(0)}_{ij} \to 0$（对非 argmax 的 $j$），梯度只在"获胜"位置有效
- **缓解**: $\tau_{\min} = 0.1$；**log-domain Sinkhorn**（避免 float overflow）

**问题 2: Moving target（排列变化导致重建目标非稳态, Critic Issue 5）**
- 训练中 $P$ 不断更新 → $X = xP$ 作为重建目标在变化 → decoder 追逐移动靶
- 早期 $\tau$ 高时 $P$ 变化大，影响最严重
- **缓解策略**:
  - (a) 排列参数使用更低学习率（3x slower）减缓 $P$ 变化
  - (b) 可选: 前 $N_{\text{warmup}}$ 个 epoch 冻结排列参数，让 decoder 先学到基本重建能力
  - (c) 监控 $\|P^{(t+1)} - P^{(t)}\|_F$，如果波动过大则降低排列 lr

**问题 3: Gumbel 噪声的方差**
- Gumbel 噪声不可控地增加梯度方差
- **缓解**: 使用较大 batch size 或 gradient accumulation
- **v1.1 修改 (Issue 7)**: 从 epoch 0 启用 Gumbel 噪声（而非 epoch 50），通过 $\tau$ 退火控制随机性

---

## 8. Complexity Analysis

### 8.1 时间复杂度

| 操作 | 复杂度 | $F = 2000$ 时 |
|------|--------|--------------|
| Affinity $M = E_f E_g^\top / \sqrt{d}$ | $O(F^2 d)$ | $2000^2 \times 64 = 2.56 \times 10^8$ |
| Sinkhorn ($L$ 次迭代) | $O(L \cdot F^2)$ | $10 \times 4 \times 10^6 = 4 \times 10^7$ |
| Arrangement $x P$ | $O(B \cdot F^2)$ | per batch |
| Encoder/Decoder (Conv) | $O(B \cdot C^2 \cdot H \cdot W)$ | 标准 CNN 复杂度 |

**瓶颈**: Affinity 计算 $O(F^2 d)$，但只需要计算一次（不依赖 batch）。

### 8.2 空间复杂度（GPU 显存）

| 张量 | 大小 | $F = 2000, d = 64$ |
|------|------|-------------------|
| $E^{\text{feat}}, E^{\text{grid}}$ | $2 \times F \times d$ | $2 \times 2000 \times 64 \times 4 = 1$ MB |
| $M, P$ | $F \times F$ | $2000^2 \times 4 = 16$ MB |
| $S^{(l)}$ (Sinkhorn 中间) | $F \times F$ (in-place 可复用) | 16 MB |
| $X$ (batch 特征图像) | $B \times 1 \times H \times W$ | $B \times 48^2 \times 4 = 9.2B$ KB |

**估计 (v1.1 修正, Issue 10)**: $F = 2000, B = 256$ 时:
- 排列模块前向: ~50 MB
- **反向传播中间状态**: $L$ 个 $F \times F$ 矩阵 (float64) = $10 \times 2000^2 \times 8 = 320$ MB
- VAE: ~100-200 MB
- 总计: ~500-600 MB，可行

### 8.3 $F = 5000$ 的可扩展性

| 张量 | $F = 5000$ |
|------|-----------|
| $M, P$ (float32) | $5000^2 \times 4 = 100$ MB |
| Sinkhorn 反向传播 (float64) | $L \times 5000^2 \times 8 = 2$ GB |
| 反向传播 Jacobian-vector 临时空间 | ~1 GB |

**结论 (v1.1 修正)**: $F = 5000$ 时 Sinkhorn 反向传播需 **~3-4 GB**。仍可行（H100 80GB 充裕），但建议:
- $F \geq 5000$: 使用 **gradient checkpointing**（重算代替存储，减半显存、增加约 30% 计算时间）
- $F > 10000$: 需要分块 Sinkhorn 或降维
- **log-domain Sinkhorn 可全程用 float32**，显存减半至 ~1.5-2 GB

---

## 9. Assumptions

| # | 假设 | 强度 | 可验证性 |
|---|------|------|---------|
| A1 | 特征间存在局部交互结构 | **关键** | 可通过相关矩阵/互信息矩阵验证 |
| A2 | 卷积核能有效捕获局部特征交互 | 强 | 通过对比 CNN vs MLP 验证 |
| A3 | 梯度信号足够驱动排列学习 | 中等 | 通过排列参数的梯度范数监控 |
| A4 | $\tau$ 退火能避免局部最优 | 弱 | 通过多次随机初始化比较排列稳定性 |
| A5 | Sinkhorn 迭代次数 $L=10$ 足够收敛 | 强 | 可通过监控双随机性残差验证 |
| A6 | 方阵 Sinkhorn（$F \times F$）+ padding 优于矩形 | 中等 | 需实验对比 |

**最脆弱假设**: A1。如果特征间无显著局部结构（如完全独立的特征），学到的排列将不优于随机排列。

**v1.1 补充 (Critic Issue 4): scRNA-seq 数据的 A1 可行性分析**:
- 基因调控网络已知具有 **scale-free / hub-spoke 拓扑**（Barabasi & Oltvai 2004）
- Hub 基因（如 TP53, MYC）与数百个靶基因共变异，但 2D 网格上每个位置仅有 8 邻居（3x3 kernel）
- **缓解论点**: (1) 多层 CNN 的感受野递增（4 层 stride-2 后覆盖全图）；(2) 排列可能按 **基因模块**（共调控簇）组织而非单基因配对；(3) HVG 筛选已过滤掉低变异基因，剩余基因的交互结构可能更模块化
- **必要的预实验**: 计算 pbmc3k HVG 的相关矩阵 → 构建阈值化图 → 测量 2D embeddability（graph bandwidth / spectral embedding distortion）。如果 embeddability 差，则 A1 对该数据不成立，应预期 B5 不会显著优于随机排列

---

## 10. Weak Points + 反思检查清单

### 反思检查清单

- [x] **退化为已知算法?** 当 $\tau \to \infty$ 时，$P \to \frac{1}{F}\mathbf{1}\mathbf{1}^\top$，arrangement 退化为所有特征的均匀平均——等价于 mean pooling。当排列固定时，退化为标准 Conv-VAE。本方案的独特价值在于**排列本身是可学习的**。
- [x] **最坏情况?** 特征完全独立（A1 不成立）时，排列模块退化为随机排列 + 额外参数开销。不会比不用排列更差（worst case = random arrangement）。
- [x] **最脆弱假设?** A1（局部交互结构存在性）。去掉 A1 后，排列学习失去信号，但 VAE 仍可正常工作。
- [x] **梯度能否正常流过?** 可以。Sinkhorn 迭代全部由可微操作组成。主要风险是 $\tau$ 过小时的梯度消失，已通过 $\tau_{\min} = 0.1$ 缓解。
- [x] **数值稳定性?** v1.0 的 exp(M/τ) 方案在 τ=0.1 时有梯度死亡风险。**v1.1 改用 log-domain Sinkhorn**，全程 float32 即可。$\epsilon$ 统一为 $10^{-12}$（Critic Issue 6）。
- [x] **GPU 显存可行?** $F = 2000$ 含反向传播约 500-600 MB；$F = 5000$ 约 3-4 GB（Critic Issue 10 修正），建议 gradient checkpointing。

### Weak Points

1. **排列不稳定性**: 不同随机种子可能收敛到不同排列。缺乏关于全局最优性的保证。
   - 缓解: 多次运行取最优；使用数据统计量初始化 embeddings。

2. **$P$ 的稀疏性与可微性的矛盾**: 训练需要软 $P$（梯度流），但最终需要硬 $P$（排列语义）。温度退火是 heuristic，缺乏关于退火速率的理论指导。

3. **Padding 浪费与边界效应**: $H \times W$ 对齐到 16 的倍数引入 ~13-22% 无用像素。且 raster-scan 填充导致 padding 集中在右下角，边界处卷积核看到的全是零。
   - 缓解: 考虑 Hilbert curve 填充（分散边界效应）；或 minimal square grid（$\lceil\sqrt{F}\rceil^2$）。

4. **单通道限制**: 当前假设每个 grid 位置一个 feature。如果允许多通道，可能更灵活。

5. ~~**排列正则化符号**~~: **v1.1 已解决**。代码正确（最小化熵 = 鼓励硬分配），derivation §6.3 已修正。新增 $\tau$-$\lambda$ 调度策略。

6. **(新, Critic Issue 2) 数值稳定性**: 标准 Sinkhorn 在 $\tau = 0.1$ 时 exp(M/τ) 可达 $10^{24}$，非 argmax 位置梯度死亡。
   - **v1.1 方案**: 改用 log-domain Sinkhorn + 可选 embedding L2 normalization。

7. **(新, Critic Issue 5) Moving target**: 训练中 $P$ 变化导致重建目标非稳态。
   - **v1.1 方案**: 排列参数降低学习率 (3x slower)；可选 decoder warmup。

8. **(新, Critic Issue 12) 与 MLP 基线的对比**: 缺乏排列+CNN vs MLP 的参数效率对比。
   - CNN encoder (4层, 48x48): ~150K params; MLP (2000→2000): 4M params。CNN 参数效率高 25x，但需排列才能发挥局部性。实验中需加 MLP baseline。

---

## 11. Divergence from Seed

| # | Seed 原始想法 | 本方案的处理 | 理由 |
|---|-------------|-------------|------|
| D1 | Seed 未指定排列松弛方法 | 推荐 Gumbel-Sinkhorn | 文献调研表明 Gumbel-Sinkhorn 在排列保证、梯度质量、效率之间最优 |
| D2 | Seed 提出可能用六角网格 | 暂时只用方形网格 | 方形网格与标准卷积兼容，六角网格需自定义卷积核，增加工程复杂度 |
| D3 | Seed 提出多通道图像 | v1 版本使用单通道 | 简化实现，多通道作为 v2 扩展 |
| D4 | Seed 未指定 embedding 初始化 | 建议用数据相关矩阵做热启动 | 基于文献（REFINED 思想），利用数据先验加速收敛 |

---

## Appendix: Answers to Seed Open Questions

### Q1: 排列表示: Sinkhorn vs 其他?
**推荐 Gumbel-Sinkhorn**。见 §8 的方案对比。NeuralSort 不保证双随机性；匈牙利算法不可微（需 ST estimator，梯度有偏）；Birkhoff stick-breaking 参数量大且实现复杂。Sinkhorn 是最佳平衡点。

### Q2: 网格拓扑?
**v1 使用方形网格**。六角网格虽然邻居更多（6 vs 4），但需要自定义卷积核和非标准 padding，工程成本高。环面拓扑（周期边界）可通过 circular padding 简单实现，可作为消融实验。

### Q3: Feature embedding 初始化?
**建议用数据统计量热启动**:
1. 计算训练集的特征相关矩阵 $C \in \mathbb{R}^{F \times F}$
2. 对 $C$ 做 spectral embedding（取前 $d$ 个特征向量）作为 $E^{\text{feat}}$ 的初始化
3. Grid embeddings 用二维坐标的 sinusoidal encoding 初始化

这样初始排列已经粗略地把相关特征放在一起，端到端训练再微调。

### Q4: 多通道?
**v1 不使用多通道**。如果 $F > H \times W$，先做特征选择（如 HVG）降到 $F \leq HW$。v2 可考虑 $C$ 通道（$F = C \times H \times W$），排列矩阵变为 $P \in \mathbb{R}^{F \times (C \cdot G)}$。

### Q5: 排列正则化系数?
**$\lambda = 0.01$ 是合理的起点**。应监控 $P$ 的行熵随训练的变化。如果行熵不下降，增大 $\lambda$；如果下降过快（训练初期就接近 one-hot），减小 $\lambda$。

### Q6: 温度退火策略?
**指数退火**: $\tau_t = \max(\tau_{\min}, \tau_0 \cdot \rho^t)$，$\tau_0 = 1.0$, $\tau_{\min} = 0.1$, $\rho = 0.995$。
可考虑的改进: 余弦退火、基于排列稳定性的自适应退火。

### Q7: 联合 vs 交替优化?
**推荐联合优化**（单一 optimizer，所有参数一起更新）。理由:
1. 实现更简单
2. 当前实现已使用联合优化且有效
3. 交替优化需要额外的调度策略，增加超参数

如果遇到排列模块和 VAE "拉扯"的不稳定性，再考虑交替优化或不同学习率。

### Q8: 评估指标?
推荐以下指标:
1. **重建质量**: MSE, MAE (primary)
2. **排列质量**: 行熵、排列稀疏性（$\max_j P_{ij}$ 的均值）、与最近匈牙利排列的 Kendall τ
3. **特征邻近性**: 排列后相关特征的平均网格距离 vs 随机排列的比较
4. **排列稳定性**: 多次运行间排列的一致性（Kendall τ 或 edit distance）
5. **潜变量质量**: (如有下游任务) 分类准确率；(无监督) latent space 可视化质量
