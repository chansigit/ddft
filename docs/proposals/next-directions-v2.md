# Next Directions After Hypothesis Rejection: Feature Arrangement v2

**Date**: 2026-03-02
**Status**: Proposal (Prioritized Experiment Plan)
**Predecessor**: `docs/proposals/feature-arrange-v1.md` (v1.1)
**Decision Context**: `docs/decision-log.md` (Phase 2, Phase 3, Phase 3b entries)

---

## 0. Summary of What We Know

### Definitively established facts from Phases 1-3b:

| Finding | Evidence | Implication |
|---------|----------|-------------|
| **F1**: All fixed arrangements (random, PCA, UMAP, HClust, IGTD) give identical MSE (~0.00961) | Phase 2, 6 methods, 200 epochs | Conv-VAE with bc=32 is insensitive to feature ordering |
| **F2**: UMAP has feature proximity 12.87 vs random 23.18, but same MSE | Phase 2 summary | Placing correlated features nearby does NOT help reconstruction |
| **F3**: At low capacity (bc=4, 40K params), UMAP is 24% WORSE than random | Phase 3, bc=4 | Correlated features in a patch = redundant input = information bottleneck |
| **F4**: B5 (Sinkhorn) MSE is 8-19% better than all fixed baselines across ALL capacities | Phase 3, bc=4/8/16/32 | B5 advantage is robust and capacity-independent |
| **F5**: B5's hardened permutation, used as fixed arrangement, gives MSE = random (B0) | Phase 3b control | The final permutation is meaningless; the benefit comes from training dynamics |
| **F6**: B5's feature proximity (23.02) is nearly identical to random (23.18) | Phase 2 | B5 does not discover locality structure |
| **F7**: All methods have negative per-gene R^2 (~-0.01 to -0.04) | Phase 2-3 | VAE at per-feature level does not outperform mean prediction |

### The core conclusion:

The soft permutation matrix $P$ during B5 training acts as a **differentiable feature mixer** -- a learned linear combination of input features that provides implicit regularization to the Conv-VAE. This is mechanistically similar to Mixup (Zhang et al. 2018), but operates in feature space rather than sample space, and the mixing weights are learned rather than sampled from Beta distributions. The arrangement itself (which feature maps to which grid position) is irrelevant.

---

## 1. Analysis of Each Proposed Direction

### Direction A: Classification Instead of Reconstruction

**Assumption -> Mechanism -> Prediction**:

- **Assumption**: CNN spatial locality bias helps classification more than reconstruction because classification only needs to detect a few discriminative local patterns (cell-type marker gene clusters), while reconstruction must recover ALL features regardless of position. The literature (scDeepInsight, Jia et al. 2023; NCTD, 2025) shows arrangement DOES matter for classification accuracy.
- **Mechanism**: For cell type classification, a CNN needs to distinguish ~8-10 cell types (pbmc3k). If marker genes for the same cell type are co-located in a 3x3 or 5x5 patch, a single convolutional filter can act as a "marker gene detector." With random arrangement, the network must use many more filters or fully-connected capacity to detect the same pattern.
- **Prediction**: (P-A1) With a classification head instead of reconstruction, UMAP/IGTD arrangements should outperform random. (P-A2) The advantage should be larger at lower capacity (bc=4). (P-A3) B5 should learn arrangements with lower feature proximity (correlated marker genes grouped together) when driven by classification loss.

**Strength of this direction**: HIGH. Published evidence (scDeepInsight achieves 87.5% accuracy with arrangement-aware CNN, 7% above baselines) strongly suggests arrangement matters for classification. This directly tests whether the original hypothesis holds for a different task.

**Risk**: Classification may be "too easy" on pbmc3k (only ~8 cell types, well-separated). Need to ensure the task is challenging enough that arrangement matters.

---

### Direction B: Keep the Soft Permutation (Don't Harden)

**Assumption -> Mechanism -> Prediction**:

- **Assumption**: The soft permutation $P$ (a doubly stochastic matrix) acts as a learnable linear mixing layer $x_{\text{arr}} = xP$ where each "arranged" feature is a learned weighted average of input features. This provides two benefits: (1) implicit dimensionality reduction (the effective rank of $P$ may be < $F$), and (2) feature decorrelation analogous to learned PCA/whitening.
- **Mechanism**: During training, each output position $j$ receives $x_{\text{arr},j} = \sum_i x_i P_{ij}$, a learned linear combination. The reconstruction loss drives $P$ toward combinations that are maximally informative for the Conv-VAE decoder. This is equivalent to a learned linear encoder layer $P \in \mathbb{R}^{F \times F}$ with the constraint that $P$ is doubly stochastic (rows and columns sum to 1).
- **Prediction**: (P-B1) If we keep soft $P$ at test time (no hardening), B5 should maintain its 8-19% MSE advantage. (P-B2) The effective rank of $P$ (number of significant singular values) should be < $F$, indicating dimensionality reduction. (P-B3) The columns of $P$ applied to features should produce more decorrelated representations than the original features.

**Strength of this direction**: MEDIUM-HIGH. This reframes the negative result into a positive finding about learned feature mixing. However, the "doubly stochastic linear layer" is a heavily constrained version of a standard learnable linear layer -- we must justify why the constraint helps.

**Risk**: If we keep soft $P$, then B5 is just "Conv-VAE with a learnable 2000x2000 linear mixing layer" -- why not just use a standard linear layer? We need to show the doubly stochastic constraint provides something a free linear layer does not.

---

### Direction C: Architecture That Benefits from Spatial Locality

**Assumption -> Mechanism -> Prediction**:

- **Assumption**: The current Conv-VAE with 4 stride-2 layers has an effective receptive field covering the entire 48x48 grid after just 2-3 layers (receptive field = 15x15 after 2 layers, full grid after 4). This means the network can always "reach" any feature from any position, making arrangement irrelevant.
- **Mechanism**: If we use architectures with strictly local processing -- e.g., single-layer CNN with small kernel (3x3), no pooling, directly to reconstruction -- then the network can ONLY use information within a 3x3 neighborhood. Under such constraints, arrangement MUST matter.
- **Prediction**: (P-C1) A single-layer 3x3 Conv encoder (no pooling, no FC) should show strong sensitivity to arrangement. (P-C2) UMAP arrangement should significantly outperform random under such architecture. (P-C3) But the absolute reconstruction quality will be much worse (severe capacity limitation).

**Strength of this direction**: LOW-MEDIUM. This is a "making the hypothesis true by construction" approach. We artificially cripple the architecture to force locality dependence. While scientifically interesting as a boundary condition, it's not practically useful (nobody would use such a weak architecture).

**Risk**: Tautological result -- we already know that if the network can only see 3x3 patches, local content matters. This doesn't advance understanding much.

---

### Direction D: Explicit Locality Pressure via Loss

**Assumption -> Mechanism -> Prediction**:

- **Assumption**: The current reconstruction loss provides no direct signal about spatial locality -- it only cares about overall MSE. Adding an explicit loss term that rewards spatial smoothness or locality-aware reconstruction could make arrangement matter.
- **Mechanism**: Add a spatial smoothness loss: $\mathcal{L}_{\text{smooth}} = \frac{1}{F}\sum_{(i,j) \text{ adjacent}} (X_i - X_j)^2$ on the arranged image. Or add a "local reconstruction" loss where each position must be predictable from its 3x3 neighborhood.
- **Prediction**: (P-D1) With smoothness loss, the learned arrangement should place similar-valued features nearby. (P-D2) But this conflates "smooth image" with "good representation" -- a smooth image may lose high-frequency information.

**Strength of this direction**: LOW. This is goal-post moving. We would be adding a loss that BY DEFINITION rewards good arrangement, rather than showing that arrangement helps an existing task. Not publishable as a standalone result.

---

### Direction E: Larger Dataset (mini-tms)

**Assumption -> Mechanism -> Prediction**:

- **Assumption**: pbmc3k (2638 cells, ~8 cell types) may be too simple for arrangement to matter. With mini-tms (20175 cells, 151 cell types), the data has much richer structure that locality-aware processing might exploit.
- **Mechanism**: More cell types means more complex gene interaction patterns. The feature correlation structure may be more modular (multiple gene programs for different lineages), making 2D embedding more meaningful.
- **Prediction**: (P-E1) On mini-tms, arrangement effects should be larger for BOTH reconstruction and classification. (P-E2) B5 should show even greater advantage, potentially with meaningful proximity structure.

**Strength of this direction**: MEDIUM. Scaling to a harder dataset is always good science. But if the fundamental issue is that reconstruction losses are arrangement-insensitive (F1-F2), a bigger dataset won't change that. Most useful as a COMPLEMENT to Direction A (classification on mini-tms).

---

### Direction F: Characterize the Soft Mixing Effect

**Assumption -> Mechanism -> Prediction**:

- **Assumption**: The B5 advantage (8-19% MSE) comes from the soft permutation acting as a learnable feature mixer during training. This is a novel and potentially publishable finding if properly characterized.
- **Mechanism**: The doubly stochastic $P$ constrains the mixing: each output feature is a convex combination of inputs (non-negative weights summing to 1), and each input feature contributes equally in total (column sum = 1). This is a specific form of implicit regularization with information-theoretic properties.
- **Prediction**: (P-F1) Replacing soft Sinkhorn $P$ with a free learnable matrix $W \in \mathbb{R}^{F \times F}$ should give WORSE performance (overfitting without doubly stochastic constraint). (P-F2) Replacing with a fixed doubly stochastic matrix (e.g., random doubly stochastic) should also be worse (no learned structure). (P-F3) The advantage should scale with the "softness" of $P$ -- moderate temperature should outperform both very hard ($\tau \to 0$) and very soft ($\tau \to \infty$).

**Strength of this direction**: HIGH. This is the most novel finding from the experiments. The "Gumbel-Sinkhorn as implicit regularizer" angle has not been studied in the literature. If we can rigorously characterize WHEN and WHY the doubly stochastic constraint helps, this is a publishable contribution independent of the arrangement question.

---

## 2. Prioritized Experiment Plan

Based on the analysis above, I recommend **three experiments** in priority order:

### Experiment 1 (HIGHEST PRIORITY): Classification Task on pbmc3k

**Rationale**: Directly tests whether the original locality hypothesis holds for a discriminative task. Has strong prior support from scDeepInsight literature. Can be done quickly by swapping the decoder for a classification head.

**Design**:
- Replace the VAE decoder with a classification head: Conv encoder -> FC -> softmax over cell types
- Same 6+1 arrangement strategies (B0-B5)
- Same capacity ablation (bc=4/8/16/32)
- Metric: classification accuracy, F1 macro, per-cell-type F1
- Dataset: pbmc3k (cell type labels available), 5-fold cross-validation

**What we learn**:
- If arrangement matters for classification but not reconstruction, this precisely characterizes when locality helps
- If B5 learns good arrangements under classification loss, the learnable arrangement idea is validated for discriminative tasks
- If arrangement still doesn't matter, then the Conv-VAE architecture is fundamentally arrangement-insensitive (even for classification)

**Implementation effort**: Moderate. Need a new model class (FixedArrangementClassifier) and evaluation loop. ~200 lines of code.

**Expected runtime**: ~30 min per method on H100 (bc=32, 200 epochs, pbmc3k).

---

### Experiment 2 (HIGH PRIORITY): Characterize the Soft Mixing Effect

**Rationale**: The most novel finding. Even if arrangement per se is useless, "Gumbel-Sinkhorn as learnable doubly-stochastic feature mixer" is a new regularization technique worth understanding.

**Design**: A controlled ablation study with 5 conditions, all using the SAME Conv-VAE (bc=32) on pbmc3k:

| Condition | Mixing Layer | Constraint | Learnable? |
|-----------|-------------|------------|------------|
| C0 | None (identity) | -- | No |
| C1 | Random doubly-stochastic $P_0$ (fixed) | DS | No |
| C2 | Soft Sinkhorn $P$ (current B5) | DS, Gumbel, $\tau$-annealed | Yes |
| C3 | Learnable linear $W \in \mathbb{R}^{F \times F}$ | None | Yes |
| C4 | Learnable linear $W$ with row-softmax | Row-stochastic | Yes |
| C5 | Soft Sinkhorn $P$ but NO temperature annealing (keep $\tau=1.0$) | DS, Gumbel | Yes |

**Metrics**:
- Test MSE
- Effective rank of mixing matrix (number of singular values > 1% of max)
- Feature decorrelation: mean absolute off-diagonal correlation after mixing
- Gradient norm of mixing parameters over training
- Training stability (loss variance across epochs)

**What we learn**:
- C0 vs C2: quantifies the mixing benefit (already known: 8-19%)
- C1 vs C2: is the LEARNED structure in $P$ important, or does any DS matrix help?
- C2 vs C3: does the DS constraint matter, or does any learnable linear layer help?
- C2 vs C4: is the column constraint (each input contributes equally) important?
- C2 vs C5: is temperature annealing important, or does constant-temperature mixing work?

**Implementation effort**: Low. C0 is just FixedArrangementVAE with identity. C1 needs a random DS matrix. C3/C4 need a simple nn.Linear + optional softmax. C5 is B5 with fixed tau.

**Expected runtime**: ~1 hour total (5 conditions x 12 min each).

---

### Experiment 3 (MEDIUM PRIORITY): Classification on mini-tms

**Rationale**: Scales the classification experiment to a much harder task (151 cell types, 20K cells). If arrangement matters for classification, the effect should be larger here.

**Design**:
- Same classification setup as Experiment 1
- Dataset: mini-tms (151 cell types, 20175 cells)
- Only bc=32 (full capacity) and bc=8 (low capacity)
- Only B0 (random, 5 seeds), B3b (UMAP), B5 (Sinkhorn)
- 5-fold cross-validation

**What we learn**:
- Whether arrangement effects scale with dataset complexity
- Whether B5 can learn meaningful arrangements for a hard classification task
- Direct comparison with scDeepInsight-style approach

**Implementation effort**: Low (reuses Experiment 1 code with different data loader).

**Expected runtime**: ~2 hours (larger dataset, more cell types).

---

## 3. Mathematical Framework for Experiment 2

### The Soft Mixing Layer

The key operation in B5 is:

$$x_{\text{arr}} = x P, \quad P \in \mathcal{B}_F \tag{1}$$

where $\mathcal{B}_F = \{P \in \mathbb{R}_{\geq 0}^{F \times F} : P\mathbf{1} = \mathbf{1}, P^\top\mathbf{1} = \mathbf{1}\}$ is the Birkhoff polytope of $F \times F$ doubly stochastic matrices.

Each output feature is a convex combination of inputs:

$$x_{\text{arr},j} = \sum_{i=1}^F P_{ij} x_i, \quad P_{ij} \geq 0, \quad \sum_i P_{ij} = 1 \tag{2}$$

The doubly stochastic constraint additionally imposes:

$$\sum_j P_{ij} = 1 \quad \forall i \tag{3}$$

This means each input feature $x_i$ distributes its "influence" equally across all output positions. Intuitively, this prevents the mixing layer from ignoring any input feature.

### Connection to Mixup

Standard Mixup creates virtual training examples $\tilde{x} = \lambda x_a + (1-\lambda) x_b$. Our soft permutation creates:

$$x_{\text{arr},j} = \sum_{i=1}^F P_{ij} x_i \tag{4}$$

This is a "multi-source Mixup" where each output position is a weighted combination of ALL input features, with weights constrained to form a doubly stochastic matrix.

### Why the DS Constraint Might Help (Hypothesis for Experiment 2)

**Claim**: The doubly stochastic constraint provides a form of **information-preserving regularization**. A free linear layer $W$ can learn to project all information onto a low-dimensional subspace (rank collapse), discarding input features. A DS matrix $P$ cannot do this because:

1. **Non-negative weights**: Each output is a convex combination, so no cancellation. Information is blended, not subtracted.
2. **Row sum = 1**: Each input's total contribution is 1, so no input can be zeroed out. This is analogous to dropout's effect of preventing co-adaptation, but softer.
3. **Column sum = 1**: Each output receives total weight 1, preventing any output from dominating.

**Formal argument**: For a doubly stochastic $P$, its singular values satisfy $\sigma_1(P) = 1$ (by Perron-Frobenius) and $\sigma_i(P) \leq 1$ for all $i$. The effective rank is $\text{rank}_\epsilon(P) = |\{i : \sigma_i(P) > \epsilon\}|$. For a "soft" $P$ (high temperature), most singular values are close to $1/F$ (rank 1, approaching the uniform doubly stochastic matrix $\mathbf{1}\mathbf{1}^\top / F$). As $P$ sharpens, singular values spread but remain $\leq 1$. This creates a natural curriculum: start with aggressive mixing (regularization), gradually sharpen toward an identity-like mapping.

### Testable Predictions

From the analysis above:

1. Condition C3 (free linear $W$) should show either (a) rank collapse (low effective rank, poor reconstruction) or (b) overfitting (good train MSE, poor test MSE).
2. Condition C2 (DS Sinkhorn) should maintain high effective rank throughout training.
3. The singular value spectrum of the learned $P$ in C2 should show a gradual transition from "flat" (early training, high $\tau$) to "peaked" (late training, low $\tau$), corresponding to the regularization curriculum.

---

## 4. Paper Framing

Given the experimental results so far and the proposed experiments, I see two viable paper stories:

### Story A: "Feature Arrangement Matters for Classification But Not Reconstruction"

**Requires**: Experiment 1 shows arrangement helps classification. Experiment 3 confirms at scale.

**Narrative**: We are the first to systematically test learnable feature arrangement across both reconstruction and classification tasks. We find that CNN spatial locality is task-dependent: reconstruction exploits global information (large receptive fields negate local structure), while classification benefits from local discriminative patterns. Learnable arrangement via Gumbel-Sinkhorn outperforms fixed heuristics for classification.

**Contribution**: (1) First controlled experiment showing arrangement sensitivity depends on task. (2) End-to-end learnable arrangement for scRNA-seq classification. (3) State-of-the-art cell type classification using learned CNN image representations.

### Story B: "Doubly Stochastic Feature Mixing as Implicit Regularization"

**Requires**: Experiment 2 shows DS constraint is critical. Can stand alone even if Experiment 1 is negative.

**Narrative**: We discover that training a Conv-VAE with a Gumbel-Sinkhorn feature mixer provides 8-19% MSE improvement, but the benefit comes entirely from training dynamics, not the final arrangement. We characterize this as a novel form of implicit regularization: the doubly stochastic constraint prevents rank collapse while the temperature annealing provides a natural regularization curriculum from aggressive mixing to near-identity.

**Contribution**: (1) Novel finding that soft permutation training dynamics regularize downstream networks. (2) Rigorous ablation separating the constraint, learnability, and annealing effects. (3) Connection to Mixup literature with information-theoretic analysis.

### Recommended strategy: **Run all three experiments. Story A and Story B are complementary and can be combined into a single paper regardless of Experiment 1's outcome.**

---

## 5. Assumption -> Mechanism -> Prediction Summary Table

| Experiment | Key Assumption | Mechanism | Prediction (Falsifiable) |
|------------|---------------|-----------|--------------------------|
| Exp 1 | Classification uses local discriminative patterns | CNN filters detect co-located marker genes | UMAP arrangement > random at bc=4; B5 learns low-proximity arrangement |
| Exp 2 | DS constraint prevents rank collapse | Convex combination preserves information | C2 > C3 (DS beats free); C2 > C1 (learned beats random DS); C2 effective rank > C3 |
| Exp 3 | More cell types = richer local structure | Arrangement becomes more impactful with task complexity | Effect size on mini-tms > pbmc3k for classification |

---

## 6. Reflection Checklist

- [x] **Does this degenerate to a known algorithm?** Condition C4 (row-softmax linear) is essentially an attention mechanism without queries. If C4 matches C2, then the DS constraint is not needed and we should just use attention. This is an important control.
- [x] **Worst case?** Experiment 1 shows arrangement doesn't help classification either. Then Story B becomes the sole contribution. Experiment 2's C2 is no better than C3 (free linear) -- then the DS constraint is not special, and the benefit is just "having more parameters." This would be a negative result for the whole approach.
- [x] **Weakest assumption?** For Exp 1: that pbmc3k cell types have spatially localizable marker gene signatures. If marker genes are distributed across many unrelated pathways, arrangement won't help even for classification.
- [x] **Gradient flow?** All proposed experiments use architectures with well-understood gradient properties. The classification head (cross-entropy + softmax) has strong, well-behaved gradients.
- [x] **Numerical stability?** No new numerical concerns beyond those already addressed in v1.1 (log-domain Sinkhorn).
- [x] **GPU memory?** All experiments fit easily on H100 80GB. The largest overhead is the F x F mixing matrix (2000^2 x 4 = 16MB), negligible.
