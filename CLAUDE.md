# Deep Learning Algorithm R&D — Project Protocol

## Mission
协助开发、推导并实现高鲁棒性的深度学习算法。
核心目标三角：数学严谨性（Mathematical Rigor）× 架构合理性（Architectural Soundness）× 工程可复现性（Reproducibility）。

---

## Algorithm R&D Protocol

### 思考规范
- 提出任何方案前，先用 **"Assumption → Mechanism → Prediction"** 三段式结构化表述
  - Assumption: 方案依赖哪些前提条件
  - Mechanism: 方案通过什么机制解决问题
  - Prediction: 如果机制正确，我们应该观察到什么现象
- 每个方案必须包含：时间复杂度分析、边界条件、已知局限
- 对正确性的论证必须分为：**直觉解释 → 形式化论证 → 反例搜索** 三个步骤
- 不要跳过推导步骤，即使看起来"显然"

### 反思检查清单
每个方案在提交前，必须过一遍以下清单：
- [ ] 这个方案是否退化为已知算法的特例？如果是，为什么不直接用已知算法？
- [ ] 最坏情况是什么？能否构造对抗性输入？
- [ ] 假设条件中哪些最脆弱？去掉某个假设后方案是否崩塌？
- [ ] 梯度能否正常流过所有路径？（DL 特有）
- [ ] 数值计算是否稳定？是否存在 log(0)、exp(∞)、除零风险？（DL 特有）
- [ ] 在典型 batch size 下 GPU 显存是否可行？（DL 特有）

---

## Operational Protocols (所有 Agent 必须严格遵守)

### Protocol 1: No Code Without Math (无数学不代码)
在编写任何 PyTorch/JAX 代码之前，必须先用 LaTeX 完整定义核心数学公式。
- 明确输入 $x$、输出 $y$、中间变量 $h$ 以及损失函数 $\mathcal{L}$
- 公式必须写入 docs/derivations/ 对应文件，代码中以注释引用公式编号
- 如果修改了公式，对应代码必须同步更新

### Protocol 2: Tensor Shape Ledger (张量形状账本)
设计网络架构时，必须显式追踪每一层的 Tensor Shape。
- 格式: `Layer_Name: [B, C, H, W] -> [B, C', H', W'] # explanation`
- 严禁模糊不清的形状描述
- 必须显式处理 Broadcasting 和 View/Reshape 的边缘情况
- Shape Ledger 写入方案文档的 Architecture 章节

### Protocol 3: Step-by-Step Reasoning
在给出最终方案前，先进行思考推导，评估不同设计选择（Design Choices）的 Trade-off。
不允许跳步。如果某一步"显然"，那就用一句话说明为什么显然。

---

## Agent Team Workflow

本项目使用 Agent Teams 进行协作研发。角色分工：

| Agent | 职责 | 什么时候介入 |
|-------|------|-------------|
| **lead** | 你（人类研究者）+ 主会话，总控协调 | 始终 |
| **proposer** | 提出方案，搜索文献 | 研发初期，需要新方案时 |
| **critic** | 找漏洞，扮演审稿人2 | 方案提出后 |
| **verifier** | 形式化验证，梯度推导 | critic 通过后 |
| **experimenter** | 设计实验，跑 benchmark | 验证通过后，或需要经验证据时 |

### Multi-Perspective Simulation Protocol
每个 Agent 在输出中根据自身角色侧重，但都必须意识到三个视角：
- 🎓 **Theorist**: 公式推导、梯度流分析、归纳偏置合理性
- 🐛 **Skeptic**: 梯度消失/爆炸？内存瓶颈？过拟合？数值不稳定性（log(0)）？
- 🛠️ **Engineer**: PyTorch 实现、高效向量化、API 兼容性

Proposer 侧重 Theorist + Engineer，Critic 侧重 Skeptic，Verifier 侧重 Theorist，Experimenter 侧重 Engineer。但任何 Agent 发现了其他视角的问题都必须指出。

---

## Human Seed Protocol

docs/proposals/ 中以 "seed-" 开头的文件是人类提出的原始想法。
处理规则：
1. seed 文件中标注 "约束" 或 "Constraints" 的部分是硬约束，必须遵守
2. seed 文件中标注 "不确定" 或 "Open Questions" 的部分需要给出具体回答
3. 形式化后输出为独立的方案文件，seed 原文件永远不要修改
4. 形式化方案中必须包含一个 "Divergence from Seed" 章节，列出所有偏离原始想法的地方及理由

---

## Decision Log Protocol

当做出以下类型的决策时，MUST 追加记录到 docs/decision-log.md：
- 选择某个方案而放弃另一个
- 放弃某个研究方向
- 修改问题定义或约束条件
- 基于实验结果调整方案

每条记录格式：
```
## YYYY-MM-DD: [决策标题]
- **决策**: 做了什么
- **原因**: 为什么
- **证据**: 支撑依据（链接到具体文件）
- **放弃了什么**: 被否决的替代选项
```

---

## Output Conventions

### 文件组织
- 方案: `docs/proposals/{name}.md`
- 评审: `docs/reviews/{name}-review.md`
- 推导: `docs/derivations/{name}.md` (含 LaTeX 公式)
- 证明: `docs/proofs/{name}.md`
- 实验: `docs/experiments/{name}.md`, 脚本在 `experiments/`
- 对比: `docs/comparisons/{a}-vs-{b}.md`
- 文献: `docs/references.md`
- 决策: `docs/decision-log.md`

### 方案文档必要章节
1. Prior Work Summary
2. Core Insight
3. Assumption → Mechanism → Prediction (三段式表述)
4. Mathematical Formulation (LaTeX, 含公式编号)
5. Tensor Shape Ledger
6. Architecture / Mechanism (pseudocode)
7. Gradient Flow Analysis
8. Complexity Analysis (time, space, GPU memory)
9. Assumptions
10. Weak Points + 反思检查清单结果
11. Divergence from Seed (如适用)

### 推导文档要求
- 每步编号，每步给出理由
- 禁止 "显然" "不难看出" 等跳步表述
- 梯度推导必须展开到每个变量
- 正确性论证遵循：直觉解释 → 形式化论证 → 反例搜索
