# Derivation: Learnable Feature Arrangement via Sinkhorn Permutation

---

## 1. Problem Definition

**Given**: 一个样本 $x \in \mathbb{R}^F$，其中 $F$ 是特征数量。

**Goal**: 学习一个映射，将 $F$ 个特征重新排列到 $H \times W$ 的二维网格上（$G = H \times W \geq F$），得到"特征图像" $X \in \mathbb{R}^{1 \times H \times W}$，使得**卷积网络的空间局部性偏置能被充分利用**。

**形式化（统一使用 batched row-vector 记号，与代码一致）**:

我们需要学习一个（软）排列矩阵 $P \in \mathbb{R}^{F \times F}$（方阵，grid embedding 数量等于 $F$），使得对 batch 输入 $x \in \mathbb{R}^{B \times F}$:

$$x_{\text{arranged}} = x \cdot P \in \mathbb{R}^{B \times F} \tag{1.1}$$

然后 padding + reshape 为二维:

$$X = \text{reshape}(\text{pad}(x_{\text{arranged}}, G - F), [B, 1, H, W]) \tag{1.2}$$

其中 $G = H \times W \geq F$。

**语义**: $P_{ij}$ 表示"feature $i$ 被分配到线性位置 $j$ 的概率"。$(xP)_{b,j} = \sum_i x_{b,i} P_{ij}$，即位置 $j$ 接收所有 feature 的加权和，权重为 $P$ 的第 $j$ 列。

**约束**: $P$ 应近似为排列矩阵（双随机矩阵），即
- 每行和为 1（每个 feature 恰好分配到一个位置）: $P \mathbf{1} = \mathbf{1}$
- 每列和为 1（每个位置恰好接收一个 feature）: $P^\top \mathbf{1} = \mathbf{1}$

---

## 2. Affinity Matrix Construction

**Step 2.1**: 为每个 feature $i \in [F]$ 和每个 grid position $j \in [G]$ 学习 embedding。

定义:
- Feature embeddings: $\mathbf{e}_i^{\text{feat}} \in \mathbb{R}^d$, 组成矩阵 $E^{\text{feat}} \in \mathbb{R}^{F \times d}$
- Grid embeddings: $\mathbf{e}_j^{\text{grid}} \in \mathbb{R}^d$, 组成矩阵 $E^{\text{grid}} \in \mathbb{R}^{G \times d}$

其中 $d$ 是 embedding 维度。

**Step 2.2**: 计算 affinity matrix（亲和度矩阵）:

$$M_{ij} = \frac{\langle \mathbf{e}_i^{\text{feat}}, \mathbf{e}_j^{\text{grid}} \rangle}{\sqrt{d}} = \frac{(E^{\text{feat}} \cdot (E^{\text{grid}})^\top)_{ij}}{\sqrt{d}} \tag{2.1}$$

**理由**: 使用 scaled dot-product 是因为:
1. 点积度量 feature 与 grid position 的兼容性
2. $1/\sqrt{d}$ 缩放防止点积随 $d$ 增大而发散，保证 Sinkhorn 迭代的数值稳定性（类比 Transformer 的 attention scaling）

$M \in \mathbb{R}^{F \times G}$，$M_{ij}$ 越大表示 feature $i$ 越倾向于被分配到 grid position $j$。

---

## 3. Sinkhorn Operator: From Affinity to Soft Permutation

### 3.1 动机

我们需要将非负矩阵 $\exp(M/\tau)$ 投影到双随机矩阵空间（Birkhoff polytope）。Sinkhorn-Knopp 定理保证：对正矩阵交替进行行归一化和列归一化，收敛到双随机矩阵。

### 3.2 Sinkhorn 迭代定义

**Step 3.2.1**: 初始化。给定温度参数 $\tau > 0$：

$$S^{(0)} = \exp(M / \tau) \in \mathbb{R}^{F \times G}_+ \tag{3.1}$$

**理由**: $\exp(\cdot/\tau)$ 将实值亲和度转为正值，$\tau$ 控制分布的"硬度"。$\tau \to 0$ 时 $S^{(0)}$ 趋向于 one-hot（硬排列），$\tau \to \infty$ 时趋向于均匀分布。

**Step 3.2.2**: 交替行列归一化。对 $l = 0, 1, 2, \ldots, L-1$：

$$S^{(l+\frac{1}{2})} = \text{RowNorm}(S^{(l)}) = \text{diag}(S^{(l)} \mathbf{1})^{-1} \cdot S^{(l)} \tag{3.2}$$

$$S^{(l+1)} = \text{ColNorm}(S^{(l+\frac{1}{2})}) = S^{(l+\frac{1}{2})} \cdot \text{diag}(\mathbf{1}^\top S^{(l+\frac{1}{2})})^{-1} \tag{3.3}$$

**理由**: 行归一化使每行之和为 1（每个 feature 的分配概率归一），列归一化使每列之和为 1（每个位置的被占用概率归一）。

**Step 3.2.3**: 输出软排列矩阵:

$$P = S^{(L)} \in \mathbb{R}^{F \times G} \tag{3.4}$$

经过 $L$ 次迭代后，$P$ 近似双随机矩阵。

### 3.3 数值稳定性处理

**Step 3.3.1**: 在 $F > 500$ 时使用 float64 计算 Sinkhorn 迭代，因为:
- $\exp(M/\tau)$ 在 $\tau$ 小时产生极大值，float32 精度不足
- 行列归一化中的除法可能导致精度损失累积

**Step 3.3.2**: 添加 $\epsilon = 10^{-12}$ 的分母保护:

$$S^{(l+\frac{1}{2})}_{ij} = \frac{S^{(l)}_{ij}}{\sum_k S^{(l)}_{ik} + \epsilon} \tag{3.5}$$

**理由**: 防止除零。当某行/列的和极小时（接近数值零），不加 $\epsilon$ 会导致 NaN。

### 3.4 $G > F$ 时的处理

当 $G = H \times W > F$ 时，存在 $G - F$ 个 "空" grid positions。

**方法 A（当前实现）**: 仍使用 $F \times F$ 的 grid embeddings（即只用 $F$ 个位置），排列后 pad 零到 $G$。
- 优点: Sinkhorn 操作在方阵上，理论保证更强
- 缺点: 未利用全部 grid 拓扑信息

**方法 B（备选）**: 使用 $F \times G$ 的矩形亲和矩阵，Sinkhorn 迭代仍收敛到行和为 1、列和 $\leq 1$ 的矩阵。
- 需要修改列归一化步骤（使用 $\min(1, \cdot)$ 截断）

当前推荐 **方法 A**，因数值更稳定，且 padding 的代价可忽略。

### 3.5 Log-Domain Sinkhorn（数值稳定版本）

**动机**: 当 $\tau$ 较小时（如 $\tau = 0.1$），$\exp(M_{ij}/\tau)$ 可产生极大值（训练后期可达 $10^{24}$ 量级），导致:
1. 归一化后非 argmax 位置的 $P_{ij}$ 在 float64 下也趋于零
2. 这些位置的梯度随之"死亡"，阻碍排列探索

**Step 3.5.1**: 定义 log-domain 表示。令 $L_{ij} = M_{ij} / \tau$（或加 Gumbel 后 $L_{ij} = (M_{ij} + G_{ij}) / \tau$）。

**Step 3.5.2**: 行归一化在 log-domain 中:
标准 Sinkhorn 行归一化为 $S'_{ij} = S_{ij} / \sum_k S_{ik}$。
取对数: $\log S'_{ij} = \log S_{ij} - \log \sum_k S_{ik}$。

由于 $\log S_{ij} = L_{ij}$（初始）或上一轮的 log 值，定义 $\ell^{(l)}_{ij} = \log S^{(l)}_{ij}$:

$$\ell^{(l+\frac{1}{2})}_{ij} = \ell^{(l)}_{ij} - \text{logsumexp}_k\, \ell^{(l)}_{ik} \tag{3.6}$$

**理由**: logsumexp 是数值稳定的（内部减去行最大值），避免了直接计算 exp 的溢出问题。

**Step 3.5.3**: 列归一化在 log-domain 中:

$$\ell^{(l+1)}_{ij} = \ell^{(l+\frac{1}{2})}_{ij} - \text{logsumexp}_k\, \ell^{(l+\frac{1}{2})}_{kj} \tag{3.7}$$

**Step 3.5.4**: $L$ 轮迭代后，最终的软排列矩阵:

$$P_{ij} = \exp(\ell^{(L)}_{ij}) \tag{3.8}$$

此时 $P$ 的值域已被 Sinkhorn 归一化约束到 $(0, 1)$，exp 不会溢出。

**复杂度对比**: Log-domain Sinkhorn 每步需要额外的 logsumexp 操作（包含一次 max 和一次 exp+sum+log），计算量约增加 50%，但避免了 float64 的需求，整体在 float32 上可能更快。

**建议**: 将 log-domain Sinkhorn 作为 v1.1 的**默认实现**，保留标准 Sinkhorn 作为 $\tau > 0.5$ 时的快速路径。

---

## 4. Gumbel-Sinkhorn: 引入随机性

### 4.1 动机

纯 Sinkhorn 是确定性的。为了:
1. 在训练早期鼓励探索不同的排列
2. 近似对排列分布的采样（Gumbel-Softmax 的推广）

引入 Gumbel 噪声。

### 4.2 Gumbel 噪声注入

**Step 4.2.1**: 采样 Gumbel 噪声:

$$G_{ij} \sim \text{Gumbel}(0,1) = -\log(-\log(U_{ij})), \quad U_{ij} \sim \text{Uniform}(0,1) \tag{4.1}$$

**Step 4.2.2**: 将噪声加到亲和矩阵:

$$\tilde{M}_{ij} = M_{ij} + G_{ij} \tag{4.2}$$

**Step 4.2.3**: 在 $\tilde{M}$ 上执行 Sinkhorn 迭代:

$$P = \text{Sinkhorn}_L(\tilde{M}, \tau) \tag{4.3}$$

**理由**: Mena et al. (2018) 证明：当 $\tau \to 0$ 时，$P$ 收敛到从对数线性模型定义的排列分布中采样的硬排列矩阵。Gumbel 噪声使得每次前向传播可能产生不同的（软）排列，起到随机正则化的效果。

### 4.3 训练中的使用策略

当前实现在 epoch $\geq 50$ 后才启用 Gumbel 噪声。

**分析**: 这是一个 heuristic。更好的策略可能是:
- 全程启用 Gumbel，但通过 $\tau$ 退火控制随机性（$\tau$ 大 → 随机性高，$\tau$ 小 → 接近确定性）
- 或使用 Gumbel 噪声的缩放因子 $\alpha$: $\tilde{M} = M + \alpha \cdot G$，$\alpha$ 从 1 退火到 0

---

## 5. Feature Arrangement Operation

### 5.1 软排列应用

**Step 5.1.1**: 给定 batch $x \in \mathbb{R}^{B \times F}$ 和软排列矩阵 $P \in \mathbb{R}^{F \times G}$:

$$x_{\text{arranged}} = x \cdot P \in \mathbb{R}^{B \times G} \tag{5.1}$$

**注意**: 这等价于 $(P^\top x^\top)^\top$。当 $P$ 接近排列矩阵时，$x_{\text{arranged}}$ 近似为 $x$ 的特征重排。

**理由**: 当 $P$ 是真正的排列矩阵时，$x_{\text{arranged}}[b, j] = x[b, \pi^{-1}(j)]$，即 grid position $j$ 处的值是被分配到该位置的 feature 的值。当 $P$ 是软排列时，$x_{\text{arranged}}[b, j] = \sum_i P_{ij} \cdot x[b, i]$，是所有 feature 值的加权平均。

**Step 5.1.2**: Padding（如果 $G > F$）:

$$x_{\text{padded}} = [x_{\text{arranged}} ; \mathbf{0}_{B \times (HW - G)}] \in \mathbb{R}^{B \times HW} \tag{5.2}$$

**Step 5.1.3**: Reshape 为图像:

$$X = \text{reshape}(x_{\text{padded}}, [B, 1, H, W]) \tag{5.3}$$

### 5.2 当前实现的一个问题

当前代码使用 `P.T @ x.T`，即 $P^\top x^\top$。这里的形状:
- $P \in \mathbb{R}^{F \times F}$（方阵，$G$ 被截断为 $F$）
- $P^\top \in \mathbb{R}^{F \times F}$
- $x^\top \in \mathbb{R}^{F \times B}$
- 结果 $\in \mathbb{R}^{F \times B}$，转置回 $\mathbb{R}^{B \times F}$

**等价性**: $((P^\top x^\top)^\top) = x P$，所以两种写法数学等价。但 $x P$ 更直观且避免两次转置。

---

## 6. Loss Function

### 6.1 Reconstruction Loss（重建损失）

使用 masked MSE，仅在有效 feature 位置计算:

$$\mathcal{L}_{\text{recon}} = \frac{1}{B \cdot |\mathcal{M}|} \sum_{b=1}^{B} \sum_{(h,w) \in \mathcal{M}} (X_{b,h,w} - \hat{X}_{b,h,w})^2 \tag{6.1}$$

其中 $\mathcal{M} = \{(h,w) : h \cdot W + w < F\}$ 是有效像素的集合，$|\mathcal{M}| = F$。

**理由**: padding 位置（值为 0）不携带信息，不应参与重建损失计算，否则会引入 bias（模型会倾向于预测零）。

### 6.2 KL Divergence（VAE 正则化）

$$\mathcal{L}_{\text{KL}} = -\frac{1}{2B} \sum_{b=1}^{B} \sum_{k=1}^{K} \left(1 + \log\sigma_{b,k}^2 - \mu_{b,k}^2 - \sigma_{b,k}^2\right) \tag{6.2}$$

其中 $K$ 是潜变量维度，$\mu, \log\sigma^2$ 是 encoder 的输出。

**理由**: 标准 VAE 的 KL 散度项，鼓励潜变量分布接近标准正态。

### 6.3 Permutation Regularization（排列正则化）

代码实现 (`sinkhorn_vae.py:178`):
```python
perm_reg = -(P * torch.log(P + 1e-20)).sum() / P.shape[0]
```

数学等价为:

$$\mathcal{L}_{\text{ent}} = -\frac{1}{F} \sum_{i=1}^{F} \sum_{j=1}^{F} P_{ij} \log(P_{ij} + \epsilon) = \frac{1}{F} \sum_{i=1}^{F} H(P_{i,:}) \tag{6.3}$$

**Step 6.3.1**: 分析符号。由于 $P_{ij} \in (0,1)$，有 $\log P_{ij} < 0$，因此 $P_{ij}\log P_{ij} \leq 0$。
所以 $-\sum P_{ij}\log P_{ij} \geq 0$。

**Step 6.3.2**: 这正是 $P$ 每行的 Shannon 熵 $H(P_{i,:})$ 的平均值。熵在均匀分布时取最大值 $\log F$，在 one-hot 分布时取最小值 $0$。

**Step 6.3.3**: 总损失为 $\mathcal{L} = \mathcal{L}_{\text{recon}} + \beta \mathcal{L}_{\text{KL}} + \lambda \mathcal{L}_{\text{ent}}$，训练过程**最小化**此总损失。因此最小化 $\mathcal{L}_{\text{ent}}$ 等价于**最小化熵**，即**鼓励 $P$ 的每行趋向 one-hot（硬分配）**。

**结论**: 代码逻辑正确。最小化行熵鼓励硬排列分配。

### 6.3.1 温度-正则化交互分析 (τ-λ Tension)

**观察**: 温度退火和熵正则化存在方向性矛盾:
- 高 $\tau$（训练初期）: Sinkhorn 产生接近均匀的 $P$（高熵），有利于梯度流
- 熵正则化: 推动 $P$ 向低熵（one-hot），与高 $\tau$ 的效果对抗

**Step 6.3.1.1**: 在训练初期 $\tau = 1.0$ 时，$\exp(M/\tau)$ 各元素差异小，Sinkhorn 输出近似均匀。此时 $H(P) \approx \log F$（最大值），熵正则化梯度最大。但这时我们**需要**软 $P$ 来保证梯度流。

**Step 6.3.1.2**: 在训练后期 $\tau = 0.1$ 时，$P$ 已经接近 one-hot，$H(P) \approx 0$，熵正则化梯度很小。此时正则化几乎不起作用。

**建议**: 使用 $\lambda$ 调度，与 $\tau$ 退火协同:
$$\lambda^{(t)} = \lambda_{\max} \cdot \left(1 - \frac{\tau^{(t)} - \tau_{\min}}{\tau^{(0)} - \tau_{\min}}\right) \tag{6.4}$$

即 $\tau$ 高时 $\lambda \approx 0$（允许软分配），$\tau$ 低时 $\lambda \approx \lambda_{\max}$（鼓励硬化）。

### 6.4 Total Loss

$$\mathcal{L} = \mathcal{L}_{\text{recon}} + \beta \cdot \mathcal{L}_{\text{KL}} + \lambda \cdot \mathcal{L}_{\text{perm}} \tag{6.5}$$

可选扩展（有监督场景）:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{recon}} + \beta \cdot \mathcal{L}_{\text{KL}} + \lambda \cdot \mathcal{L}_{\text{perm}} + \gamma \cdot \mathcal{L}_{\text{task}} \tag{6.6}$$

---

## 7. Temperature Annealing

### 7.1 退火策略

$$\tau^{(t)} = \max(\tau_{\min}, \tau^{(0)} \cdot \rho^t) \tag{7.1}$$

当前参数: $\tau^{(0)} = 1.0$, $\tau_{\min} = 0.1$, $\rho = 0.995$。

**分析**:
- 初始 $\tau = 1.0$: 软分配，允许梯度流过所有路径
- 最终 $\tau = 0.1$: 接近硬排列，但仍保持可微性
- 达到 $\tau_{\min}$ 的 epoch 数: $\tau^{(0)} \rho^t = \tau_{\min} \Rightarrow t = \frac{\log(\tau_{\min}/\tau^{(0)})}{\log \rho} = \frac{\log 0.1}{\log 0.995} \approx 460$

**理由**: 渐进退火避免了在训练初期就锁定到局部最优排列。初期软分配允许所有 feature-position 配对都接收梯度信号，后期硬化使排列趋于确定性。

---

## 8. Alternative Approaches

### 8.1 替代方案 A: Attention-Based Soft Assignment

**Step 8.1.1**: 使用 multi-head cross-attention 替代 Sinkhorn:

$$\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right) V \tag{8.1}$$

其中 $Q = E^{\text{grid}} W_Q$, $K = E^{\text{feat}} W_K$, $V = x$.

**Step 8.1.2**: 这产生 $A \in \mathbb{R}^{G \times F}$（行随机但非列随机），每个 grid position 通过 attention 聚合 feature 值。

**优点**:
- 不需要 Sinkhorn 迭代，前向传播更快
- Multi-head attention 可捕获多种排列模式

**缺点**:
- $A$ 只是行随机而非双随机，不保证排列语义（多个 position 可能关注同一个 feature）
- 缺乏理论保证收敛到排列矩阵

**适用场景**: 当"软分配 + 信息混合"可接受时（如不严格需要一一对应）。

### 8.2 替代方案 B: Gumbel-Sinkhorn with Straight-Through (ST)

**Step 8.2.1**: 前向传播使用硬排列（匈牙利算法）:

$$P_{\text{hard}} = \text{Hungarian}(M) \tag{8.2}$$

**Step 8.2.2**: 反向传播使用软排列的梯度:

$$P_{\text{ST}} = P_{\text{hard}} + (P_{\text{soft}} - P_{\text{soft}}).detach() \tag{8.3}$$

即 $P_{\text{ST}}$ 前向值为 $P_{\text{hard}}$，梯度等于 $\partial P_{\text{soft}} / \partial \theta$。

**优点**:
- 前向传播始终使用真正的排列矩阵，无 feature mixing
- 梯度仍能流过

**缺点**:
- 梯度是有偏的（ST estimator 的固有问题）
- 匈牙利算法 $O(F^3)$ 且不可并行化

### 8.3 方案对比总结

| 维度 | Sinkhorn | Attention | ST-Hungarian |
|------|----------|-----------|-------------|
| 排列保证 | 双随机（近似排列） | 行随机（非排列） | 精确排列 |
| 时间复杂度 | $O(L \cdot F \cdot G)$ | $O(F \cdot G)$ | $O(F^3)$ per sample |
| 梯度质量 | 无偏（连续松弛） | 无偏 | 有偏（ST） |
| 可并行化 | 是（矩阵操作） | 是 | 否（匈牙利） |
| 收敛性 | 理论保证 | 无 | N/A |

**推荐**: Sinkhorn 方案，因为它在排列保证、梯度质量和计算效率之间取得最佳平衡。
