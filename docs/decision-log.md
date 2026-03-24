# Decision Log

记录关键研究决策及其理由。最新的在最上面。

---

## 2026-03-02 18:30 PST: Two-phase training + λ sweep — Sinkhorn 在 I_hard 评估下无优势

- **决策**: 三种 two-phase 训练方案和排列正则化权重扫描均未能使 Sinkhorn 混合在 I_hard（真实基因表达）评估下超越简单 baseline。
- **实验设计**:
  - **Approach A**: Phase 1 (ep 0-99) I_soft, Phase 2 (ep 100-199) I_hard input+target, P frozen
  - **Approach B**: Phase 1 (ep 0-99) I_soft, Phase 2 (ep 100-199) I_soft input, I_hard target (P trainable)
  - **Approach C**: Alpha annealing — target = (1-α)·sg(I_soft) + α·sg(I_hard), α 从 0→1 线性退火 (ep 50-149)
  - **λ sweep**: lam ∈ {0.0, 0.01, 0.05, 0.1, 0.2, 0.5}，排列熵正则化 R(P) = -(1/N)∑P_ij log P_ij
- **关键结果**:

  | Approach | MSE | Active | Sil | ARI | CH |
  |----------|-----|--------|-----|-----|-----|
  | MLP-VAE (baseline) | 0.00831 | 32 | **0.417** | **0.574** | **1014** |
  | Conv-B0 (baseline) | 0.00830 | 32 | 0.405 | 0.525 | 942 |
  | A: I_hard, P frozen | 0.00838 | 32 | -0.064 | 0.022 | 7.7 |
  | B: I_soft→I_hard | 0.00972 | 28 | -0.066 | 0.003 | 4.4 |
  | C: alpha annealing | 0.00992 | 27 | 0.242 | 0.012 | 2702 |
  | λ sweep (all) | ~0.0104 | 32 | ~-0.08 | ~0.01 | ~6.5 |

- **分析**:
  1. **Two-phase 均未改善**: MSE 与 baseline 持平或更差，latent quality 全面崩塌（Sil < 0，ARI < 0.03）
  2. **Approach C 的 CH=2702 是伪信号**: 高 CH 低 ARI 意味着 latent 形成了与真实细胞类型无关的紧密簇
  3. **λ 完全无效**: 0.0→0.5 范围内，sparsity/proximity/MSE/latent quality 均为噪声级波动。Sinkhorn operator (τ=0.1-1.0) 已产生近似 DS 矩阵，额外熵惩罚无法推向 one-hot
  4. **Approach B 33x 慢**: 每 batch 调用 Hungarian O(N^3) 导致 Phase 2 训练时间从 ~10s 涨到 ~313s
- **根本结论**: Sinkhorn 混合在训练中的 MSE 优势完全来自 I_soft 的平滑效应。当强制在 I_hard 上评估时，所有 Sinkhorn 条件均不优于简单的 Conv 或 MLP baseline，且 latent space 严重退化。
- **证据**: `results/two_phase_a/results.json`, `results/two_phase_b/results.json`, `results/two_phase_c/results.json`, `results/lam_sweep/results.json`
- **放弃了什么**: Two-phase 训练策略（三种变体均无效）；排列正则化权重调优（在有效范围内无效应）

---

## 2026-03-02 17:05 PST: Corrected VAE loss bug — posterior collapse was artifact of loss scaling mismatch

- **决策**: 修复所有 VAE 训练循环中的重建损失计算：从 mean-over-(features×batch) 改为 sum-over-features-per-sample, mean-over-batch。同时引入 free bits (0.25 nats/dim) 和 KL warmup (50 epochs)。新增强 MLP-VAE baseline（encoder 无 BN，更宽瓶颈 256→128→K）。
- **原因**: 之前所有 VAE 实验中，重建损失 = `sum / (mask.sum() * B)` 即 mean over (N_features × batch)，而 KL = `sum over K dims, mean over batch`。N=2000, K=32 → KL 实际权重是重建的 ~62x，导致全面后验坍缩（0-3 active dims, 负 silhouette）。修正后重建 = `sum(dim=(1,2,3)).mean()` 与 KL 量纲一致。
- **关键结果** (pbmc3k, 200 epochs, beta=1.0, free_bits=0.25):

| Condition | MSE | KL | Active/32 | Sil | ARI | CH |
|-----------|-----|-----|-----------|------|------|------|
| MLP-VAE | 0.00831 | 8.03 | 32 | 0.417 | 0.574 | 1014 |
| Conv-B0 | 0.00830 | 8.04 | 32 | 0.405 | 0.525 | 942 |
| Conv-C0 | 0.00829 | 8.04 | 32 | 0.402 | 0.560 | 1001 |
| Conv-C2 | 0.00190 | 8.00 | 32 | 0.012 | 0.220 | 636 |
| Conv-C5 | 0.00053 | 8.00 | 32 | -0.119 | 0.159 | 254 |

- **新发现**:
  1. **后验坍缩已修复**: 所有条件均 32/32 active dims（之前 0-3）。KL ≈ 8.0 = 32 × 0.25 nats (free_bits floor)
  2. **MLP-VAE ≈ Conv baselines**: 重建和 latent quality 几乎一致，再次确认 Conv 对 scRNA-seq 无优势
  3. **Sinkhorn 混合仍大幅降低 MSE**: C2 -77%, C5 -94% (之前 -8% 和 -2.5%，效应被坍缩掩盖)
  4. **但 Sinkhorn 破坏 latent structure**: C2 Sil=0.01, C5 Sil=-0.12（vs MLP Sil=0.42）。软混合层"吸收"了重建任务，latent space 退化
  5. **KL 全部卡在 free_bits floor**: 即使修正后，beta=1.0 仍然太强。没有 free bits 的话仍会坍缩
- **影响**:
  - 之前所有 VAE 重建 / latent quality 结论无效（分类实验不受影响，用的是纯 cross-entropy）
  - Sinkhorn 软混合的正则化效应比之前估计的强得多（-77%~-94% vs -8%~-2.5%）
  - 但这种正则化以 latent quality 为代价——在需要有意义 latent space 的任务中可能有害
- **证据**: `results/vae_comparison/results.json`, `experiments/run_vae_comparison.py`
- **文件修改**: `src/models/sinkhorn_vae.py` (compute_loss), `experiments/run_experiment.py` (train_fixed_vae), `experiments/run_mixing_ablation.py` (train_mixing_vae)
- **放弃了什么**: 所有基于旧 VAE 损失的重建 / latent quality 数值结论（Phase 1-3, mixing ablation, dropout comparison 中的绝对 MSE 值和 active dims 数）

---

## 2026-03-02: STE Classification fails; latent quality reveals deeper problem

- **决策**: STE hardened input (P_hard forward, P_soft backward) + 分类损失也无法学到有意义的排列。更重要的是，latent z 质量评估揭示了根本问题。
- **方案**: P_ste = P_hard + P_soft - sg(P_soft)，分类 loss 通过 STE 更新 arrangement embeddings
- **关键结果**:
  - **pbmc3k (8 类)**: B0=94.7%, B5_soft=95.0%, B5_ste=94.7% — 无差异，任务太简单（epoch 20 就 100% train acc）
  - **mini-TMS (148 类)**: B0=59.4%, B5_soft=59.1%, B5_ste=**55.4%** — STE 反而差 4 个百分点
  - Feature proximity ≈ 23.2-23.5（所有方法均为 random 水平）
  - **Latent quality**: mini-TMS 上所有方法 silhouette < 0（-0.09 到 -0.12），表明 conv encoder 学到的 latent space 甚至比随机聚类还差
- **STE 训练不稳定**: epoch 200 时 train loss 从 ~0 跳到 0.59（P_hard 突然更新导致 encoder 失配）
- **根本结论**: Conv 的局部性归纳偏置与 scRNA-seq 数据不匹配。这不是排列方案的问题，是架构选择的问题。
- **证据**: `results/ste_classification/results.json`, `results/ste_classification_tms/results.json`
- **放弃了什么**: STE 方案。在 Conv 架构下，没有排列策略能显著改善 scRNA-seq 的分类或 latent quality。

---

## 2026-03-02: Hard Target Training (P_hard detached) makes things worse

- **决策**: 将重建目标从 I_soft 改为 I_hard（匈牙利算法硬化排列，stop gradient）不仅没有改善排列质量，反而使 MSE 恶化。
- **方案**: Loss = ||D(E(I_soft)) - I_hard||²，其中 I_soft 来自 P_soft（有梯度），I_hard 来自 sg(P_hard)（无梯度）
- **关键结果**:
  - B0 (random): MSE=0.009611 (baseline)
  - B5_orig (soft target): MSE=0.008840 (-8.0%)
  - HT_1 (hard target, 每 epoch 更新): MSE=0.010176 (+5.9%)
  - HT_10 (hard target, 每 10 epoch 更新): MSE=0.010073 (+4.8%)
  - 所有方法 feature proximity ≈ 22.5-23.2（与 random 无显著差异）
  - 所有方法 active latent dims = 0/32（完全后验坍缩）
- **根因分析**:
  1. 训练初期 P_soft 近乎均匀（高 tau）→ encoder 输入是 2000 个特征的模糊混合 → 必须重建清晰的 I_hard → 任务不可能
  2. 移除 P_soft 同时出现在 input 和 target 两侧 → 移除了软混合的正则化效应 → 失去了 B5_orig 的唯一优势
  3. P_hard 每 epoch 变化（moving target）→ 训练不稳定
- **结论**: B5_orig 的 -8% MSE 优势确实来自训练时的软混合正则化效应。这不是 bug——就是机制本身。
- **证据**: `results/hard_target/results.json`
- **放弃了什么**: Hard Target / STE 方案。在自编码器框架下，任何可逆变换（包括排列）在 input=target 时都是等价的。只有训练动态（软混合）才能打破这个等价性。

---

## 2026-03-02: Mini-TMS classification confirms Conv architecture inferior to LogReg

- **决策**: 在 148 类 mini-TMS 上，Conv 分类器（所有排列方式）严格劣于 Logistic Regression。排列假设在分类任务上也被否定。
- **关键结果**:
  - LogReg: 63.8% acc, 42.6% macro_F1
  - bc=32: B0=59.5%, B3b=59.3%, B5=59.8%（均低于 LogReg）
  - bc=8: B0=52.8%, B3b=52.5%, B5=53.9%
  - B5 仍未学到有意义的排列（proximity ≈ random 23.5）
- **根因**: 基因表达向量不是空间结构数据。Conv 的局部性归纳偏置不适用于 scRNA-seq 分类
- **证据**: `results/classification_tms/summary.json`
- **影响**: 排列假设在所有测试的任务（重建、简单分类、困难分类）和所有容量水平上均被否定。唯一正面发现是软混合效应。

---

## 2026-03-02: Classification experiments confirm arrangement irrelevance on pbmc3k

- **决策**: pbmc3k 分类任务（8 类）上排列无效。Logistic Regression (95.0%) 优于所有 Conv 分类器。
- **原因**:
  - bc=32: B0=94.7%, B3b=93.5%, B5=94.7%, LogReg=95.0%
  - bc=8: B0=93.2%, B3b=93.7%, B5=92.7%
  - bc=4: B0=91.4%, B3b=91.2%, B5=92.4%
  - B5 在分类任务中也未学到有意义的排列（feature proximity ≈ random）
  - 所有容量下训练准确率在 epoch 20-40 达到 100%（严重过拟合）
  - 根本原因：pbmc3k 2000 HVGs + 8 类是线性可分任务，Conv 架构无增益
- **证据**: `results/classification/summary.json`, sklearn baseline 测试
- **放弃了什么**: pbmc3k 分类方向（任务太简单）
- **接下来**: 在 mini-TMS（148 类, 20K 细胞, LogReg=63.8%）上测试，这是真正困难的分类任务

---

## 2026-03-02: Mixing ablation confirms doubly-stochastic soft mixing as regularisation

- **决策**: 确认 B5 的优势来自双随机软混合的正则化效应
- **关键结果**:
  - C0 (identity): MSE=0.00961 (基线)
  - C2 (Sinkhorn anneal): MSE=0.00886 (-7.8%) — DS 约束 + 退火
  - C3 (free linear): MSE=0.01110 (+15.5%) — 无约束混合反而有害
  - C5 (Sinkhorn no anneal): MSE=0.00938 (-2.5%) — 仅 DS 约束
  - C1/C4 混淆变量（混合改变了重建目标）
- **机制**: Sinkhorn 软混合在训练中充当可微分特征混合层，DS 约束防止退化，τ 退火提供从强正则化到无正则化的课程
- **证据**: `results/mixing_ablation/results.json`
- **影响**: 这是一个独立于排列假设的新颖发现，可作为独立贡献

---

## 2026-03-02: Pivot to three-experiment plan after hypothesis rejection

- **决策**: 基于 Phase 1-3b 的否定结果，确定三个优先方向：(1) 分类任务验证排列假设, (2) 软混合效应的受控消融, (3) mini-tms 上的分类实验
- **原因**:
  - 重建任务上排列假设已被彻底否定（所有固定排列 MSE 相同；低容量下局部性排列反而有害）
  - B5 的 8-19% MSE 优势被确认来自软排列的训练动态，而非最终排列
  - 文献调研显示排列确实对分类任务有效（scDeepInsight, NCTD），故分类方向有强先验
  - 软混合效应是一个新颖的、独立于排列的发现，可构成独立贡献
- **证据**: `docs/proposals/next-directions-v2.md` (完整分析)
- **放弃了什么**:
  - Direction C (限制架构使其对排列敏感) -- 人为削弱架构来验证假设，科学价值低
  - Direction D (显式局部性损失) -- 通过修改损失来强制排列有效，属于目标后移
- **接下来**: 实现 Experiment 1 (分类) 和 Experiment 2 (软混合消融)

---

## 2026-03-02: Phase 3b -- 确认 B5 优势来自训练动态而非排列

- **决策**: 确认 B5 的 MSE 优势完全来自软排列的训练动态效应，硬化后的排列与随机排列无差异
- **方法**: 控制实验——取 B5 训练后硬化的排列，作为固定排列训练 FixedArrangementVAE
- **关键结果**: Fixed(B5_perm)/B0 ≈ 1.0 在所有容量水平（bc=4/8/16/32），而 Fixed(B5_perm)/B5 ≈ 1.09-1.19
- **结论**:
  1. B5 硬化排列与随机排列重建质量无差异 -> 排列本身无意义
  2. B5 的 8-19% MSE 优势来自软 P 在训练中充当可微分特征混合层的正则化效应
  3. 这一效应与排列的空间局部性无关（B5 的 feature proximity ≈ random）
- **证据**: `results/phase3_capacity/bc{4,8,16,32}/pbmc3k/B5_fixed/metrics.json`
- **影响**: 原始假设（CNN 局部性偏置在正确排列下有助于重建）在 pbmc3k 上不成立。需要重新审视方法论。

---

## 2026-03-02: Phase 3 -- 容量消融否定了"容量过大导致排列不敏感"假设

- **决策**: 否定原始假设——减少 Conv-VAE 容量并不会使局部性感知排列优于随机
- **实验**: base_channels ∈ {4, 8, 16, 32}，每种容量测试 B0（随机）、B3b（UMAP）、B5（Sinkhorn）
- **关键发现**:
  - bc=4（40K params）: B3b 比 B0 **差 24%**！局部性排列反而有害（冗余输入减少信息量）
  - bc=8（105K params）: B3b 仅比 B0 好 0.8%
  - bc=16/32: 无差异
  - B5 在所有容量下都比 B0/B3b 好 8-15%
- **解释**: 低容量 conv（4 channels, 3×3 kernel）需要每个 patch 的输入尽量多样化。相关特征放在一起 -> 冗余输入 -> 信息瓶颈。这与信号处理中"压缩前先去相关"的原理一致。
- **证据**: `results/phase3_capacity/bc{4,8,16,32}/pbmc3k/` 下各方法的 metrics.json
- **放弃了什么**: "减少容量可使排列敏感"的假设

---

## 2026-03-02: Phase 2 结果 -- B5 排列硬化成功但排列质量未优于随机

- **发现**: `embed_init_scale=1.0` + `affinity_scale=1.0` + `no_spectral_init` 修复了排列硬化（sparsity=0.949, entropy=0.035）
- **关键结论**:
  1. B5 MSE（0.00883）比基线（~0.00961）低约 8%，但 feature proximity（23.02）与随机（23.18）几乎相同
  2. 所有固定排列基线（B0-B4）MSE 完全一致，表明当前 Conv-VAE 架构对排列不敏感
  3. B5 的 MSE 优势可能来自额外参数（embedding）而非空间局部性
  4. 所有方法的 R^2 均为负（~-0.01），表明 VAE 在 per-feature level 不优于均值预测
- **证据**: `results/phase2/pbmc3k/summary.json`
- **下一步**: Phase 3 容量消融实验

---

## 2026-03-02: 确认 embed_init_scale=1.0 为最佳初始化方案

- **决策**: 推荐 `embed_init_scale=1.0` + `affinity_scale=1.0` + `no_spectral_init` + `tau_decay=0.98` + `perm_lr_factor=1.0`
- **原因**: 系统测试 8 种修正方案（A-H）的结果:
  - Fix A (fast tau only): sparsity=0.001
  - Fix B (+ scale=1.0): 0.032
  - Fix C (+ perm_lr=1.0): 0.072
  - Fix D (normalize + spectral): 0.008
  - Fix E (normalize + random): 0.018
  - Fix F (init_scale=0.1): 0.009
  - Fix G (init_scale=0.5): 0.786
  - Fix H (init_scale=1.0): 0.957
- **根因**: 小初始化（0.01）-> M row range 0.15 -> Gumbel noise (scale=1) 淹没 M -> P≈uniform -> 梯度无法区分位置 -> 无法硬化
- **证据**: `results/fix_A_fast_tau/` 到 `results/fix_H_init10/` 的实验结果
- **放弃了什么**: 小初始化（0.01）、spectral initialization（norm 不对称）

---

## 2026-03-02: 诊断 B5 排列未硬化问题并修正 affinity scaling

- **决策**: 新增可配置 `affinity_scale` 参数（默认 1/sqrt(d)），推荐使用 `affinity_scale=1.0` + `tau_decay=0.98`
- **原因**: Phase 1 实验中 B5 排列未硬化（sparsity=0.001, row_entropy=7.56≈uniform）。诊断发现 M 值过小（row range=0.149）:
  - Embedding 不对称：E_feat norm=0.44 vs E_grid norm=5.66（spectral init 导致）
  - 1/sqrt(d=64)=0.125 scaling 进一步缩小 M，使 M/tau=0.1 row range 仅 1.49（需 >>10 才能产生 sharp P）
  - tau_decay=0.995 太慢，100 epoch 后 tau=0.606（远未达到 tau_min=0.1）
- **证据**: Phase 1 results/pbmc3k/summary.json; 诊断脚本输出（M statistics at various tau）
- **放弃了什么**: 默认 1/sqrt(d) scaling 用于 B5 实验；tau_decay=0.995 用于 100 epoch 训练
- **正在测试**: (A) 仅加快 tau decay -> 0.98, (B) 加快 tau + scale=1.0, (C) 加快 tau + scale=1.0 + perm_lr_factor=1.0

---

## 2026-03-02: 采用 log-domain Sinkhorn 替代标准 Sinkhorn
- **决策**: v1.1 中将 log-domain Sinkhorn 作为默认实现
- **原因**: Critic 定量分析表明 τ=0.1 时 exp(M/τ) 可达 10^24，导致 float32 下非 argmax 位置梯度死亡。即使用 float64 也存在 numerically rank-1 rows 问题
- **证据**: `docs/reviews/feature-arrange-v1-review.md` Issue 2; `docs/proofs/sinkhorn-convergence.md` §2.4
- **放弃了什么**: 标准 exp-domain Sinkhorn（保留为 τ > 0.5 时的快速路径选项）

## 2026-03-02: 引入 τ-λ 协调调度策略
- **决策**: 排列正则化系数 λ 随 τ 退火同步调度，初期 λ≈0（允许软分配），后期 λ→λ_max（鼓励硬化）
- **原因**: Critic 发现 τ（鼓励软 P）和 λ（鼓励硬 P）存在方向性矛盾，尤其在训练初期
- **证据**: `docs/reviews/feature-arrange-v1-review.md` Issue 1; `docs/derivations/feature-arrange.md` §6.3.1
- **放弃了什么**: 固定 λ=0.01 全程不变（保留为消融实验选项）

## 2026-03-02: 排列参数使用更低学习率（3x slower）
- **决策**: 排列 embedding 参数 (E_feat, E_grid) 学习率设为 VAE 参数的 1/3
- **原因**: 缓解 moving-target 问题：P 变化导致重建目标非稳态，decoder 追逐移动靶
- **证据**: `docs/reviews/feature-arrange-v1-review.md` Issue 5
- **放弃了什么**: 统一学习率（v1.0 默认）；decoder warmup 方案（作为 fallback 保留）

## 2026-03-02: 选择 Gumbel-Sinkhorn 作为排列松弛方法
- **决策**: 选择 Gumbel-Sinkhorn，排除 NeuralSort、ST-Hungarian、Birkhoff stick-breaking
- **原因**: 双随机保证 + 无偏梯度 + O(LF^2) 效率。NeuralSort 非双随机；ST-Hungarian 梯度有偏且 O(F^3)
- **证据**: `docs/derivations/feature-arrange.md` §8; `docs/references.md` 文献 1, 3, 4
- **放弃了什么**: NeuralSort（梯度无偏但非排列保证）; ST-Hungarian（精确排列但梯度有偏）

## 2026-03-02: 全程启用 Gumbel 噪声（替代 epoch>=50 才启用）
- **决策**: 从 epoch 0 启用 Gumbel 噪声，依靠 τ 退火控制探索-利用平衡
- **原因**: Critic 指出延迟启用可能导致前 50 epoch 锁定到局部最优，epoch 50 突然注入噪声会不稳定
- **证据**: `docs/reviews/feature-arrange-v1-review.md` Issue 7; Mena et al. (2018) 的原始设计
- **放弃了什么**: 延迟 Gumbel（epoch >= 50），保留为消融实验选项

## 2026-03-02: v1 使用方形网格 + 单通道
- **决策**: 方形网格 (H=W=ceil(sqrt(F)), aligned to 16)，单通道特征图像
- **原因**: 与标准卷积兼容；六角网格/多通道增加工程复杂度但效果未验证
- **证据**: `docs/proposals/seed-feature-arrange.md` (Seed 约束: 兼容标准 CNN)
- **放弃了什么**: 六角网格（需自定义卷积核）; 多通道图像（v2 扩展方向）
