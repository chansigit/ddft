# Review: Learnable Feature Arrangement via Sinkhorn Permutation (v1)

**Reviewer**: Critic Agent (Skeptic perspective)
**Date**: 2026-03-02
**Reviewed documents**:
- `docs/proposals/feature-arrange-v1.md`
- `docs/derivations/feature-arrange.md`
- `sinkhorn_vae.py`

**Overall assessment**: The proposal is well-structured with clear mathematical formulation and honest weakness analysis. However, there are several issues ranging from a confirmed sign error in the loss function, numerical stability concerns that are under-addressed, to deeper questions about whether the core assumption holds for the target data modality. Below I detail each issue, ordered by severity.

---

## Issue 1: Permutation Regularization Sign Error (Major)

**Severity**: Major

**Description**: The proposal itself (Section 10, Weak Point 5) and the derivation (Section 6.3) both flag a potential sign issue but leave it unresolved. Let me trace it precisely.

The code (`sinkhorn_vae.py:178`) computes:
```python
perm_reg = -(P * torch.log(P + 1e-20)).sum() / P.shape[0]
```

This equals $-\frac{1}{F}\sum_{i,j} P_{ij}\log P_{ij}$. Since $P_{ij} \in (0,1)$ implies $\log P_{ij} < 0$, we have $P_{ij}\log P_{ij} \leq 0$, so $-\sum P_{ij}\log P_{ij} \geq 0$. This is the **entropy** $H(P)$, which is non-negative.

The total loss is `recon + beta * kl + lam * perm_reg`, so we **minimize** `lam * H(P)`. Minimizing entropy pushes $P$ toward hard (one-hot) rows. The code comment on line 177 says "negative entropy -> encourage hard assignment", which is consistent.

However, the derivation document (eq. 6.3-6.4) states the opposite: "最小化 $\mathcal{L}_{\text{perm}}$ 等价于**最大化** $P$ 的熵" and calls this a **problem**. This analysis in the derivation is **wrong** -- or more precisely, confusingly written. The derivation defines $\mathcal{L}_{\text{perm}} = -\frac{1}{F}\sum P_{ij}\log P_{ij}$ (eq. 6.3), which is $H(P) \geq 0$. Minimizing this **does** encourage hard assignment. The derivation then says minimizing this "等价于最大化熵", which is incorrect; minimizing $H(P)$ minimizes entropy.

The proposal document (eq. 4.7) writes the same expression with a `+` sign in front of $\lambda$, consistent with the code.

**Verdict**: The **code is correct** (minimizing entropy encourages hard assignment). The **derivation document contains an erroneous analysis** in Section 6.3 that contradicts the actual behavior. This must be fixed to avoid confusion.

**Recommendation**: Fix derivation Section 6.3. Remove the incorrect claim that the current implementation maximizes entropy. Clearly state: "The regularization term $\mathcal{L}_{\text{ent}} = H(P) = -\sum P_{ij}\log P_{ij} / F$. Since the total loss is minimized, this encourages low entropy (hard assignment), which is the desired behavior."

**However**, there is a subtlety worth flagging: at early training when $\tau$ is high, $P$ is already nearly uniform and entropy is near-maximal. The entropy regularization then fights against the soft assignment that $\tau$ encourages. This creates a **tension between temperature annealing and entropy regularization**: the temperature wants soft $P$ (for gradient flow) while the regularizer wants hard $P$ (for permutation semantics). This interaction is not analyzed in the proposal.

**Recommendation**: Add analysis of the $\tau$-$\lambda$ interaction. Consider scheduling $\lambda$ alongside $\tau$ (e.g., $\lambda = 0$ for early epochs, then ramp up as $\tau$ decreases).

---

## Issue 2: Numerical Stability of exp(M/tau) is Insufficiently Addressed (Major)

**Severity**: Major

**Description**: The proposal acknowledges the issue (Section 7.3, Problem 2) and the derivation mentions float64 (Section 3.3), but the quantitative analysis is missing.

Let me work through the numbers. With $d = 64$ and embeddings initialized as $\mathcal{N}(0, 0.01)$:
- Initial $M_{ij} = \frac{1}{\sqrt{64}} \sum_{k=1}^{64} e^f_{ik} e^g_{jk}$. With independent entries $\sim \mathcal{N}(0, 0.01)$, the dot product has mean 0 and std $\approx 0.01^2 \cdot \sqrt{64} \cdot \sqrt{64} = 0.01^2 \cdot 64 / \sqrt{64} \approx 0.0008$. After $/ \sqrt{64}$ scaling, $M_{ij}$ is initially $\sim \mathcal{N}(0, \sim 10^{-4})$. This is fine initially.

- But after training, embedding norms grow. Suppose embeddings reach norm $\sim 1$ per entry (typical after many gradient updates). Then $M_{ij} \sim \mathcal{N}(0, 1)$ (by CLT on scaled dot product). With $\tau = 0.1$: $M/\tau \sim \mathcal{N}(0, 10)$. The max of $F^2 = 4 \times 10^6$ draws from $\mathcal{N}(0, 10)$ is approximately $10 \times \sqrt{2 \ln(4 \times 10^6)} \approx 10 \times 5.7 \approx 57$. So $\exp(57) \approx 5.9 \times 10^{24}$.

- float64 max is $\approx 1.8 \times 10^{308}$, so the value itself fits. But the **ratio** between max and min entries in $\exp(M/\tau)$ can be $\exp(57 - (-57)) = \exp(114) \approx 3.5 \times 10^{49}$. After row/column normalization, entries far from the argmax are effectively zero in float64. This means:
  - The Sinkhorn iterations are operating on a matrix that is **numerically rank-1** in many rows.
  - Gradient through these near-zero entries is effectively killed.

- The Gumbel noise makes this worse: Gumbel(0,1) has unbounded support. With $F^2 = 4 \times 10^6$ Gumbel samples, the max is $\approx \ln(4 \times 10^6) \approx 15.2$. Added to $M/\tau$ before exp, this gives even larger values.

**The real risk is not overflow but gradient death**: when $\tau$ is small and $P$ is near-hard, gradients for non-winning feature-position pairs vanish. This is a well-known problem with the Sinkhorn operator at low temperatures, and it is only partially mitigated by $\tau_{\min} = 0.1$.

**Recommendation (high priority)**:
1. Implement **log-domain Sinkhorn** (Schmitzer 2019). Replace `exp(M/tau)` followed by iterative normalization with log-sum-exp operations:
   ```
   log S^(l+1/2)_ij = log S^(l)_ij - logsumexp_j(log S^(l)_ij)  # row normalize in log domain
   ```
   This is numerically stable regardless of $\tau$ value.
2. Add embedding norm constraints (e.g., L2 normalization of rows of $E^{\text{feat}}$ and $E^{\text{grid}}$) to prevent unbounded growth of $M_{ij}$.
3. Monitor `M.max() - M.min()` and `P.min()` during training as early warning metrics.

---

## Issue 3: Permutation Direction Ambiguity Between Proposal and Derivation (Major)

**Severity**: Major

**Description**: There is an inconsistency in how $P$ is applied between the derivation and the proposal/code.

- **Derivation** (eq. 1.1): $x_{\text{arranged}} = P^\top x$ where $P \in \mathbb{R}^{F \times G}$, i.e., features on rows, grid positions on columns.
- **Proposal** (eq. 4.4): $x_{\text{arr}} = x \cdot P$ where $x \in \mathbb{R}^{B \times F}$ and $P \in \mathbb{R}^{F \times F}$ (square, since $G$ is set to $F$).
- **Code** (line 136): `x_perm = (P.T @ x.T).T` which equals $x P$.

The derivation uses $P^\top x$ (unbatched) while the code uses $x P$ (batched). Are these consistent?

For unbatched: $x_{\text{arranged}} = P^\top x \in \mathbb{R}^G$, so $(x_{\text{arranged}})_j = \sum_i P_{ij} x_i$. Grid position $j$ receives a weighted sum of features with weights $P_{:,j}$ (column $j$ of $P$).

For batched code: $(x P)_{b,j} = \sum_i x_{b,i} P_{ij}$. Grid position $j$ receives a weighted sum of features with weights $P_{:,j}$ (column $j$ of $P$).

These are **consistent**. Good. But the derivation's Section 5.2 says:
> "当 $P$ 是真正的排列矩阵时，$x_{\text{arranged}}[b, j] = x[b, \pi^{-1}(j)]$"

For a permutation matrix where $P_{ij} = 1$ means "feature $i$ goes to position $j$": column $j$ of $P$ is one-hot with the 1 at row $\pi^{-1}(j)$ (the feature assigned to position $j$). Then $\sum_i P_{ij} x_i = x_{\pi^{-1}(j)}$. This is correct.

**However**, the semantic convention "$P_{ij} = 1$ means feature $i$ maps to position $j$" requires $P$ to have rows summing to 1 (each feature assigned to exactly one position) and columns summing to 1 (each position gets exactly one feature) -- i.e., doubly stochastic. The Sinkhorn operator produces this, so the convention is consistent.

**Remaining ambiguity**: The derivation's Section 5.1 says $x_{\text{arranged}} = x \cdot P$ (eq. 5.1) but then says this equals $(P^\top x^\top)^\top$. Let me verify: $(P^\top x^\top)^\top = (x^\top)^\top P = x P$. Yes, this is consistent. But eq. 1.1 says $x_{\text{arranged}} = P^\top x$, which is a **different formula** (for unbatched column vector $x$). The unbatched form $P^\top x$ and batched form $x P$ are indeed the same operation (batch dimension on the left). So this is actually fine, just notationally confusing.

**Verdict**: The math is consistent, but the notational switching between $P^\top x$ (unbatched, column-vector convention) and $x P$ (batched, row-vector convention) is confusing. The derivation should pick one convention and stick with it.

**Recommendation**: Standardize notation. Suggest using the batched form $x_{\text{arr}} = x P$ throughout since that matches the code.

---

## Issue 4: scRNA-seq HVG Data vs Locality Assumption A1 (Major)

**Severity**: Major

**Description**: The entire proposal hinges on A1 ("features have local interaction structure"). The proposal acknowledges this is the weakest assumption (Section 9) but provides no evidence for or against it in the target data modality (scRNA-seq).

Gene regulatory networks are known to have **scale-free** or **hub-spoke** topology (Barabasi & Oltvai, Nature Reviews Genetics 2004). Key transcription factors (e.g., TP53, MYC) interact with hundreds of target genes. This structure is fundamentally **non-local in 2D**: a hub gene needs to be adjacent to all its many targets, which is impossible on a 2D grid where each position has at most 8 neighbors (3x3 kernel) or 24 neighbors (5x5 kernel).

**Specific concern**: Consider a transcription factor $g_h$ that co-varies with 200 target genes $g_1, \ldots, g_{200}$. On a 48x48 grid, the 3x3 convolution kernel can see at most 8 neighbors. So $g_h$ can be placed adjacent to at most 8 of its 200 targets. The remaining 192 interactions must be captured by deeper layers (larger effective receptive field), which defeats the purpose of the local arrangement.

**Counter-argument**: The proposal could argue that:
1. Multi-layer CNNs have growing receptive fields, so deep layers can still capture longer-range interactions.
2. The arrangement might group genes by **modules** (co-regulated clusters) rather than individual pairwise interactions, and modules tend to be more local.
3. HVG selection already filters to a subset with stronger local structure.

But these counter-arguments are not in the proposal, and they weaken the core claim ("convolution can replace FC for feature interactions").

**Recommendation**:
1. Add an empirical pre-analysis: compute the gene-gene correlation matrix for pbmc3k HVGs, construct a thresholded graph, and measure its **embeddability** in 2D (e.g., graph bandwidth, treewidth, or distortion of a spectral embedding into 2D).
2. If the graph has high-degree hubs, explicitly discuss how multi-layer receptive fields compensate, and whether the asymptotic advantage over MLP still holds.
3. Add a **diagnostic experiment** (P4 from the proposal's own predictions): compare learned arrangement vs random arrangement. If the gap is small, A1 may not hold for this data.

---

## Issue 5: Missing Analysis of Arrangement-Reconstruction Coupling (Major)

**Severity**: Major

**Description**: The VAE decoder outputs $\hat{X}$ in the **arranged** space. The reconstruction loss compares $X = \text{reshape}(\text{pad}(x P))$ with $\hat{X}$. But the arrangement $P$ changes during training.

This means the **reconstruction target is non-stationary**: as $P$ changes, the same input $x$ maps to different target images $X$. The decoder must simultaneously learn to reconstruct AND adapt to a shifting target. This is a fundamental instability that the proposal does not address.

**Concrete failure mode**: At epoch $t$, the decoder learns to reconstruct $X^{(t)} = x P^{(t)}$. At epoch $t+1$, $P$ updates to $P^{(t+1)}$, and now $X^{(t+1)} = x P^{(t+1)} \neq X^{(t)}$. The decoder's weights, optimized for $P^{(t)}$, are now suboptimal for $P^{(t+1)}$. This creates a **moving target problem** that can slow convergence or cause oscillation.

**Mitigating factors** (not discussed in proposal):
- Temperature annealing makes $P$ changes smaller over time (as $P$ hardens)
- The VAE is optimized jointly, so it can adapt

**But**: In early training when $\tau$ is high and $P$ is soft, the arrangement changes substantially each epoch. The decoder must chase a rapidly moving target.

**Recommendation**:
1. Analyze or experimentally measure how much $\|P^{(t+1)} - P^{(t)}\|_F$ changes per epoch and correlate with reconstruction loss stability.
2. Consider **warming up the decoder** with a fixed (random or PCA-based) arrangement for $N_{\text{warmup}}$ epochs before enabling arrangement learning. This gives the decoder a stable target to initially learn from.
3. Consider using a separate learning rate for arrangement parameters (slower) vs VAE parameters (faster) to reduce the moving-target effect.

---

## Issue 6: epsilon Value Inconsistency (Minor)

**Severity**: Minor

**Description**: The code uses two different epsilon values:
- `sinkhorn_vae.py:123-124`: $\epsilon = 10^{-12}$ for Sinkhorn normalization denominators
- `sinkhorn_vae.py:178`: $\epsilon = 10^{-20}$ for `log(P + eps)` in entropy computation

The derivation (eq. 3.5) specifies $\epsilon = 10^{-12}$.

For the log-entropy computation: $\log(10^{-20}) \approx -46$, while $\log(10^{-12}) \approx -27.6$. In float32, $10^{-20}$ is representable (float32 min is $\sim 10^{-38}$). In float64, both are fine. However, $P_{ij} \cdot \log(P_{ij} + 10^{-20})$: if $P_{ij} \approx 10^{-15}$ (possible for hard-ish $P$), then $P_{ij} \log(P_{ij}) \approx 10^{-15} \times (-34.5) \approx -3.45 \times 10^{-14}$, which is negligible. So the choice of $10^{-12}$ vs $10^{-20}$ for log doesn't matter much numerically. But using $10^{-20}$ with float32 can cause $\log(P + \epsilon)$ to produce large negative values that, when multiplied by small $P$, create 0/0-type gradient issues.

**Recommendation**: Standardize to a single $\epsilon = 10^{-12}$ throughout, or better, use `torch.clamp(P, min=1e-12)` before taking log to avoid relying on additive epsilon.

---

## Issue 7: Gumbel Noise Activation Strategy (Minor)

**Severity**: Minor

**Description**: The code (`sinkhorn_vae.py:202`) enables Gumbel noise only after epoch 50:
```python
use_gumbel = epoch >= 50
```

The derivation (Section 4.3) notes this is a heuristic and suggests alternatives. The proposal (Section 6, pseudocode) does not mention this delayed activation.

**Concern**: Gumbel noise serves as exploration in permutation space. Delaying it to epoch 50 means the first 50 epochs use deterministic Sinkhorn, which may converge to a local minimum before exploration begins. Then suddenly injecting Gumbel noise at epoch 50 destabilizes the learned permutation.

The opposite strategy (Gumbel early, anneal away) is more standard in the literature (analogous to exploration-exploitation in RL).

**Recommendation**: Either:
- Enable Gumbel from epoch 0 and rely on $\tau$ annealing to reduce stochasticity over time, OR
- Use a Gumbel noise scaling factor $\alpha$ that anneals from 1 to 0, OR
- At minimum, document the rationale for the current strategy and add it as an ablation experiment.

---

## Issue 8: Evaluation Uses Non-Masked MSE (Minor)

**Severity**: Minor

**Description**: The `evaluate` function (`sinkhorn_vae.py:248-249`) computes MSE/MAE over the **entire** image including padding:
```python
mse_sum += F.mse_loss(I_hat, I, reduction='sum').item()
mae_sum += F.l1_loss(I_hat, I, reduction='sum').item()
```

But the training loss uses masked reconstruction (only valid feature positions). This means training and evaluation metrics are inconsistent: the evaluation MSE is diluted by padding positions where the target is zero and the model's sigmoid output is near zero (easy to predict).

**Recommendation**: Use the same `recon_mask` in evaluation to ensure consistent metrics. Otherwise, evaluation MSE will always look better than training MSE, which complicates debugging.

---

## Issue 9: Decoder Sigmoid Activation vs Unbounded Features (Minor)

**Severity**: Minor

**Description**: The decoder's last layer uses `nn.Sigmoid()` (`sinkhorn_vae.py:77`), which bounds output to $(0, 1)$. This is appropriate for images but problematic for scRNA-seq data.

The input features are described as "log1p normalized" HVG expression values. After `log1p`, values can range from 0 to $\sim 10$ or more. After standard scaling (z-score), values can be negative.

If the input to the VAE has values outside $[0, 1]$, the sigmoid output can never reconstruct them, creating a hard ceiling on reconstruction quality.

**Question**: Is the data normalized to $[0, 1]$ before being fed to the model? This is not specified in the proposal. If not, the decoder activation must be changed (e.g., to identity or clamp).

**Recommendation**: Explicitly document the expected input range. If data is not in $[0, 1]$, replace sigmoid with an appropriate activation or no activation.

---

## Issue 10: Memory Estimate for F=5000 Backward Pass (Question)

**Severity**: Question

**Description**: The proposal (Section 8.3) estimates Sinkhorn backward pass memory as "$L$ intermediate matrices, $L \times 100 = 1$ GB" for $F = 5000$.

Let me verify: each Sinkhorn iteration produces one intermediate $S^{(l)} \in \mathbb{R}^{5000 \times 5000}$. In float64, this is $5000^2 \times 8 = 200$ MB. For $L = 10$ iterations, PyTorch autograd needs to store all $L$ intermediate states: $10 \times 200 = 2$ GB.

Additionally, the backward pass through each Sinkhorn step requires computing Jacobian-vector products, which themselves require temporary $F \times F$ matrices. The actual memory is likely $\sim 3$-$4$ GB for $F = 5000$.

For $F = 2000$: $2000^2 \times 8 \times 10 = 320$ MB for intermediates. More reasonable.

**But**: the proposal claims "约 50 MB" for the permutation module at $F = 2000$ (Section 8.2), which only accounts for forward-pass tensors ($M, P$ in float32). The backward pass storage is not included in this estimate.

**Recommendation**: Revise memory estimates to include backward pass. For $F = 5000$, add gradient checkpointing as a recommended implementation detail (trade compute for memory).

---

## Issue 11: Sinkhorn Convergence with Square Matrix Assumption (Question)

**Severity**: Question

**Description**: The implementation uses $F \times F$ embeddings (both `feature_embed` and `grid_embed` have shape `[N, d]`), producing a square affinity matrix. But $G = H \times W > F$ in general (e.g., $G = 2304 > F = 2000$).

The derivation (Section 3.4) discusses this and recommends the square approach (Method A). But this means 304 grid positions are never assigned any feature -- they are simply zero-padded. The Sinkhorn permutation only decides which $F$ of the $F$ features go to which $F$ of the first $F$ linear positions.

**Concern**: The mapping from linear position to 2D grid position is determined by `i // W, i % W` (raster order). So features are permuted among linear positions 0 to $F-1$, which correspond to rows 0 to 41 and part of row 42 in the 48x48 grid. The remaining positions (part of row 42, rows 43-47) are zeros.

This means the "2D topology" of the grid is only partially exploited. Features near position $F$ are at the boundary between data and padding. The convolution kernel at this boundary sees padding zeros, which provides no useful local structure.

**Question**: Would it be better to use a non-raster fill pattern (e.g., space-filling curve like Hilbert curve) so that the boundary between data and padding is more distributed? Or use Method B (rectangular Sinkhorn) so features can be placed anywhere on the grid?

**Recommendation**: Add discussion of the boundary effect. Consider Hilbert-curve ordering as an alternative to raster scan for mapping linear positions to 2D. This would reduce the concentration of padding in one corner of the grid.

---

## Issue 12: Comparison with MLP Baseline (Question)

**Severity**: Question

**Description**: The proposal's core claim is that arrangement + CNN is better than MLP for feature interaction. But no theoretical or empirical comparison is provided.

Consider: an MLP layer $h = \text{ReLU}(W x + b)$ with $W \in \mathbb{R}^{F \times F}$ has $F^2$ parameters and models all pairwise interactions. A 3x3 convolution on a $48 \times 48$ grid has $9 C_{\text{in}} C_{\text{out}}$ parameters per layer, which is much smaller. But the MLP can model **any** feature interaction in a single layer, while the CNN needs multiple layers to grow the receptive field.

**Question**: For the target data (scRNA-seq, $F = 2000$):
- How many CNN layers are needed for the receptive field to cover the entire 48x48 grid? With stride-2 3x3 convolutions: 4 layers give receptive field of 15x15, effective coverage of 48 with 4 stride-2 layers maps 48 down to 3. So the bottleneck sees the entire image. But the early layers have limited receptive field (3x3, 7x7, 15x15, 31x31).
- What is the total parameter count of the 4-layer CNN encoder vs a single-layer MLP with the same input/output dimensions?

The proposal should include this comparison to justify the added complexity of the Sinkhorn arrangement.

**Recommendation**: Add a "Parameter efficiency" comparison table: CNN encoder params vs equivalent MLP encoder params, along with a theoretical analysis of when the arrangement + CNN approach dominates.

---

## Reflective Checklist (per CLAUDE.md)

| Check | Assessment |
|-------|-----------|
| Does this degenerate to a known algorithm? | Yes, at $\tau \to \infty$: mean pooling; at fixed $P$: standard Conv-VAE. **Proposal correctly identifies this.** |
| Worst case? | Features fully independent -> arrangement adds overhead, no benefit. **Proposal correctly identifies this.** |
| Weakest assumption? | A1 (locality). **Correctly identified, but insufficient analysis for scRNA-seq (Issue 4).** |
| Gradient flow? | Yes, but with caveats at low $\tau$ (Issue 2) and moving target (Issue 5). **Partially addressed.** |
| Numerical stability? | **Insufficiently addressed (Issue 2).** Log-domain Sinkhorn is strongly recommended. |
| GPU memory feasibility? | Estimates are **underestimates** for backward pass (Issue 10). Still feasible for $F \leq 5000$ but margins are tighter than claimed. |

---

## Summary and Priority-Ordered Recommendations

**Overall score**: 6/10. Solid formulation with clear structure, but several unresolved issues that must be addressed before implementation experiments.

### Priority 1 (Must fix before proceeding)

| # | Issue | Action |
|---|-------|--------|
| 1 | Entropy regularization: derivation contradicts code | Fix derivation Section 6.3; add $\tau$-$\lambda$ interaction analysis |
| 2 | Numerical stability | Implement log-domain Sinkhorn; add embedding norm constraints |
| 5 | Moving target problem | Add decoder warmup strategy or separate learning rates; at minimum analyze convergence |

### Priority 2 (Should address in v1.1)

| # | Issue | Action |
|---|-------|--------|
| 4 | A1 (locality) for scRNA-seq | Empirical pre-analysis of gene correlation graph embeddability |
| 3 | Notation inconsistency | Standardize derivation to batched convention |
| 7 | Gumbel activation strategy | Reverse to "early Gumbel, anneal away" |
| 9 | Sigmoid decoder vs unbounded data | Document input range; change activation if needed |

### Priority 3 (Address in experiments)

| # | Issue | Action |
|---|-------|--------|
| 8 | Evaluation metric inconsistency | Use masked metrics in evaluation |
| 6 | Epsilon inconsistency | Standardize to $10^{-12}$ |
| 10 | Memory estimate correction | Revise with backward pass included; add gradient checkpointing for $F \geq 5000$ |
| 11 | Raster-scan boundary effect | Compare with Hilbert curve fill |
| 12 | MLP baseline comparison | Add parameter efficiency analysis |
