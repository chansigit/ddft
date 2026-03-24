# Experiment Plan: Learnable Feature Arrangement via Sinkhorn Permutation

**Date**: 2026-03-02
**Proposal**: `docs/proposals/feature-arrange-v1.md`
**Implementation**: `sinkhorn_vae.py`
**Status**: Plan (pending execution)

---

## 1. Data Preparation

### 1.1 Dataset: pbmc3k (small-scale benchmark)

| Property | Value |
|----------|-------|
| Source | `scanpy.datasets.pbmc3k_processed()` |
| Raw shape | 2638 cells x 13714 genes |
| Processed shape | 2638 cells x 1838 genes (pre-filtered) |
| Cell type labels | `louvain` column, 8 types |
| Cell type distribution | CD4 T (1144), CD14+ Mono (480), B (342), CD8 T (316), NK (154), FCGR3A+ Mono (150), DC (37), Megakaryocytes (15) |
| X dtype | float32, range [-2.85, 10.0] |
| Sparsity | ~0% (processed/scaled data) |

**Preprocessing pipeline**:
1. Load `pbmc3k_processed()` which is already normalized and log1p-transformed
2. HVG selection: use the existing 1838 genes (already filtered) OR re-select from `adata.raw` (13714 genes) using `sc.pp.highly_variable_genes(n_top_genes=2000)` for a rounder number
3. **Recommended**: select F=2000 HVG from raw, then apply log1p normalization and per-gene z-score standardization
4. Grid size: H=W=48 (48^2=2304 >= 2000, pad=304, 13.2% padding)
5. Train/Val/Test split: 70/15/15 stratified by cell type -> 1846/396/396 cells
6. Min-max scale each gene to [0, 1] (fitted on train only) since Decoder uses Sigmoid output

**Alternative F values for ablation**: F in {1000, 1500, 2000}

### 1.2 Dataset: mini-tms (large-scale benchmark)

| Property | Value |
|----------|-------|
| Source | `/home/users/chensj16/s/projects/genofoundation/data/tms/mini-tms.h5ad` |
| File size | 653 MB |
| Shape | 20175 cells x 17983 genes |
| HVG pre-annotated | 2338 genes (`highly_variable` column in `var`) |
| Cell type labels | `cell_type` column, 151 unique types |
| Tissues | 23 tissues (adipose, aorta, bladder, bone marrow, brain, ...) |
| Sparsity | 88.6% |
| X dtype | float32, range [0, 10.0] |

**Preprocessing pipeline**:
1. Load h5ad file
2. HVG selection strategies (for ablation):
   - **Default**: use pre-annotated 2338 HVG -> round to F=2000 (top 2000 by dispersion)
   - **Large**: F=3000 or F=5000 for scalability test
3. log1p normalization (data appears already log-normalized given max=10.0, verify)
4. Per-gene z-score standardization (fitted on train)
5. Min-max scale to [0, 1] (fitted on train)
6. Grid sizes: F=2000 -> H=W=48; F=3000 -> H=W=64 (64^2=4096); F=5000 -> H=W=80 (80^2=6400)
7. Train/Val/Test split: 70/15/15 stratified by cell type -> 14122/3026/3027 cells

### 1.3 Data Summary Table

| Dataset | N (cells) | F (features) | Grid H x W | Padding | Sparsity | Cell types | Split |
|---------|-----------|-------------|------------|---------|----------|-----------|-------|
| pbmc3k | 2638 | 2000 | 48 x 48 | 304 (13.2%) | ~0% | 8 | 1846/396/396 |
| mini-tms | 20175 | 2000 | 48 x 48 | 304 (13.2%) | 88.6% | 151 | 14122/3026/3027 |
| mini-tms (large) | 20175 | 5000 | 80 x 80 | 1400 (21.9%) | ~90% | 151 | 14122/3026/3027 |

---

## 2. Baseline Methods (6 Arrangement Strategies)

All baselines share the **same** Conv-VAE architecture; only the feature-to-grid mapping differs.

### B0: Random Arrangement (lower bound)

- **Method**: Random permutation of F features to grid positions. Fixed (not learned).
- **Rationale**: Establishes the worst-case baseline. Any arrangement strategy should beat random.
- **Implementation**: `perm = np.random.permutation(F)`, apply before training, keep fixed.
- **Repeat**: 5 random seeds, report mean +/- std.

### B1: PCA-based Arrangement

- **Method**:
  1. Compute PCA on training data feature matrix (genes x cells), take first 2 PCs
  2. Each gene gets a 2D coordinate from its PC1/PC2 loading
  3. Map genes to nearest grid position using linear assignment (Hungarian algorithm) to minimize total displacement
- **Rationale**: Preserves the dominant axes of gene variation. Similar to DeepInsight with PCA instead of t-SNE.
- **Implementation**: `sklearn.decomposition.PCA(n_components=2)` on gene loadings, then `scipy.optimize.linear_sum_assignment` for grid assignment.

### B2: Correlation-based Hierarchical Clustering

- **Method**:
  1. Compute Pearson correlation matrix C of all F features (on training data)
  2. Hierarchical clustering with Ward linkage on distance = 1 - |C|
  3. Leaf ordering (optimal leaf ordering) gives a 1D feature order
  4. Fill 2D grid in Hilbert curve order (to preserve 1D locality in 2D)
- **Rationale**: Places correlated features nearby. Hierarchical clustering captures multi-scale structure. Hilbert curve preserves 1D ordering locality when mapping to 2D.
- **Implementation**: `scipy.cluster.hierarchy.linkage` + `optimal_leaf_ordering` + Hilbert curve index.

### B3: t-SNE / UMAP 2D Embedding (DeepInsight-style)

- **Method**:
  1. Compute feature-feature similarity (correlation or mutual information)
  2. Apply t-SNE or UMAP to get 2D embedding of F features
  3. Map to grid via Hungarian assignment (same as B1)
- **Rationale**: Non-linear dimensionality reduction may capture complex feature relationships better than PCA.
- **Variants**: B3a (t-SNE), B3b (UMAP). Report both.
- **Implementation**: `sklearn.manifold.TSNE` / `umap.UMAP` on correlation matrix, then Hungarian assignment.

### B4: IGTD-style Rank Matching

- **Method**:
  1. Compute pairwise feature distance matrix D_feat (1 - |corr|)
  2. Compute pairwise grid distance matrix D_grid (Euclidean on grid positions)
  3. Iteratively swap feature assignments to minimize rank discrepancy between D_feat and D_grid
  4. Use the published IGTD algorithm (greedy swap-based optimization)
- **Rationale**: Directly optimizes for preserving distance rank structure. Strong baseline from the literature (Zhu 2021).
- **Implementation**: Reimplementation of IGTD's greedy rank-matching algorithm. Fixed max iterations = 2000.

### B5: Sinkhorn Learnable Arrangement (proposed method)

- **Method**: Full model as described in `docs/proposals/feature-arrange-v1.md` and `sinkhorn_vae.py`.
  1. Learnable feature/grid embeddings with Gumbel-Sinkhorn permutation
  2. Temperature annealing from tau=1.0 to tau_min=0.1
  3. End-to-end training with reconstruction + KL + permutation entropy loss
  4. Final permutation hardened via Hungarian algorithm
- **Rationale**: The proposed method. Permutation is learned jointly with the downstream task, unlike B0-B4 which are fixed a priori.

### Baseline Summary Table

| ID | Method | Learnable | End-to-End | Locality Aware | Key Hyperparams |
|----|--------|-----------|-----------|----------------|-----------------|
| B0 | Random | No | No | No | seed |
| B1 | PCA | No | No | Linear | n_components=2 |
| B2 | Corr + HClust + Hilbert | No | No | Yes (multi-scale) | linkage method |
| B3a | t-SNE + Hungarian | No | No | Yes (non-linear) | perplexity |
| B3b | UMAP + Hungarian | No | No | Yes (non-linear) | n_neighbors |
| B4 | IGTD rank-matching | No | No | Yes (rank) | max_iters |
| B5 | Sinkhorn (ours) | Yes | Yes | Yes (learned) | tau, L, d, lambda |

---

## 3. Evaluation Metrics

### 3.1 Reconstruction Quality

| Metric | Formula | Notes |
|--------|---------|-------|
| **MSE** | $\frac{1}{N \cdot F}\sum_{n,f}(x_{nf} - \hat{x}_{nf})^2$ | Primary metric. Computed on valid (non-padded) pixels only |
| **MAE** | $\frac{1}{N \cdot F}\sum_{n,f}\|x_{nf} - \hat{x}_{nf}\|$ | More robust to outliers |
| **R-squared** | $1 - \frac{\sum(x - \hat{x})^2}{\sum(x - \bar{x})^2}$ | Per-gene R^2, then average. Interpretable scale |

All reconstruction metrics computed on the **test set** after training converges.

### 3.2 Permutation Quality

| Metric | Formula | Notes |
|--------|---------|-------|
| **Row entropy** | $H_{\text{row}} = -\frac{1}{F}\sum_i \sum_j P_{ij}\log P_{ij}$ | Low = sharp assignment. Only for B5 (soft P) |
| **Permutation sparsity** | $\frac{1}{F}\sum_i \max_j P_{ij}$ | 1.0 = perfect permutation. Only for B5 |
| **Feature proximity** | Mean grid distance between top-k correlated feature pairs | All methods. Lower = better locality |
| **Correlation-distance Spearman** | Spearman correlation between feature correlation and grid distance | All methods. Higher magnitude = better structure preservation |

**Feature proximity** detail:
- For each feature $i$, find its top-$k$ most correlated features (by absolute Pearson correlation on training data)
- Compute the mean Euclidean grid distance between feature $i$'s grid position and its top-$k$ neighbors' grid positions
- Average over all features. Use $k \in \{5, 10, 20\}$

### 3.3 Permutation Stability (B5 only)

| Metric | Definition |
|--------|-----------|
| **Kendall tau** | Between hardened permutations from 5 independent runs with different random seeds |
| **Agreement rate** | Fraction of features mapped to the same grid position across runs |

### 3.4 Latent Space Quality

| Metric | Definition | Notes |
|--------|-----------|-------|
| **kNN classification accuracy** | Train kNN (k=15) on latent z, predict cell type | Both datasets have cell type labels |
| **Silhouette score** | Silhouette score of cell type clusters in latent space | Higher = better separation |
| **UMAP visualization** | 2D UMAP of latent z, colored by cell type | Qualitative assessment |

### 3.5 Training Efficiency

| Metric | Definition |
|--------|-----------|
| **Convergence epoch** | Epoch at which validation loss plateaus (< 0.1% improvement for 10 epochs) |
| **Time per epoch** | Wall-clock seconds per epoch (B5 vs fixed-permutation baselines) |
| **Total training time** | Wall-clock time to convergence |
| **Peak GPU memory** | Maximum allocated GPU memory during training |

---

## 4. Ablation Experiments

All ablations are conducted on **pbmc3k** (F=2000) for efficiency. Significant findings are verified on mini-tms.

### A1: Sinkhorn Iteration Count

| Setting | Values |
|---------|--------|
| Variable | `num_sinkhorn_iters` L |
| Search | L in {5, 10, 20, 50} |
| Default | L = 10 |
| Monitor | Doubly-stochastic residual: $\|P\mathbf{1} - \mathbf{1}\|_\infty + \|P^\top\mathbf{1} - \mathbf{1}\|_\infty$ |
| Hypothesis | L=10 sufficient; L>20 adds cost without benefit; L<5 produces poor permutations |

### A2: Temperature Annealing Strategy

| Setting | Values |
|---------|--------|
| Variable | Annealing schedule for tau |
| Search | (a) Exponential: $\tau_t = \max(\tau_{\min}, \tau_0 \cdot 0.995^t)$ (b) Cosine: $\tau_t = \tau_{\min} + \frac{\tau_0 - \tau_{\min}}{2}(1 + \cos(\pi t / T))$ (c) Fixed: $\tau = 0.5$ throughout |
| Default | Exponential with $\tau_0=1.0$, $\tau_{\min}=0.1$, $\rho=0.995$ |
| Hypothesis | Exponential and cosine are comparable; fixed tau significantly worse |

### A3: Embedding Dimension

| Setting | Values |
|---------|--------|
| Variable | `d` (dimension of feature and grid embeddings) |
| Search | d in {32, 64, 128} |
| Default | d = 64 |
| Hypothesis | d=32 may underfit; d=128 marginal improvement over d=64 at higher memory cost |

### A4: Grid Size Strategy

| Setting | Values |
|---------|--------|
| Variable | Grid alignment strategy |
| Search | (a) Minimal square: ceil(sqrt(F))^2 (e.g., 45x45=2025 for F=2000) (b) Align to 16: 48x48=2304 (c) Align to 32: 64x64=4096 |
| Default | Align to 16 (current implementation) |
| Hypothesis | Minimal square reduces padding waste; align-to-32 adds too much padding but may help Conv architecture |

### A5: Gumbel Noise Schedule

| Setting | Values |
|---------|--------|
| Variable | When to inject Gumbel noise |
| Search | (a) Full training (all epochs) (b) Second half only (current: epoch >= 50 out of 100) (c) No Gumbel noise |
| Default | Second half only |
| Note | Current implementation starts Gumbel at epoch 50. The proposal suggests it should be used more broadly. This ablation will clarify. |
| Hypothesis | Gumbel noise helps exploration; no-Gumbel may converge to poor local optima |

### A6: Embedding Initialization

| Setting | Values |
|---------|--------|
| Variable | Initialization strategy for E_feat and E_grid |
| Search | (a) Random N(0, 0.01) (current) (b) Spectral: E_feat from top-d eigenvectors of correlation matrix; E_grid from sinusoidal 2D positional encoding |
| Default | Random |
| Hypothesis | Spectral initialization provides a warm start, leading to faster convergence and possibly better final permutation |

### A7: Permutation Regularization Strength

| Setting | Values |
|---------|--------|
| Variable | lambda (coefficient on entropy regularizer) |
| Search | lambda in {0, 0.001, 0.01, 0.1} |
| Default | lambda = 0.01 |
| Monitor | Row entropy of P over training, final permutation sparsity |
| Hypothesis | lambda=0 may cause P to stay soft; lambda=0.1 may force premature hardening |

### Ablation Summary Table

| ID | Variable | Values | Default | Key Metric |
|----|----------|--------|---------|-----------|
| A1 | Sinkhorn iters L | {5, 10, 20, 50} | 10 | Doubly-stochastic residual, MSE |
| A2 | Tau schedule | {exp, cosine, fixed} | exp | MSE, convergence speed |
| A3 | Embed dim d | {32, 64, 128} | 64 | MSE, GPU memory |
| A4 | Grid align | {minimal, align16, align32} | align16 | MSE, padding % |
| A5 | Gumbel noise | {all, second_half, none} | second_half | MSE, permutation stability |
| A6 | Embed init | {random, spectral} | random | Convergence speed, MSE |
| A7 | Lambda | {0, 0.001, 0.01, 0.1} | 0.01 | Row entropy, MSE |

---

## 5. Visualization Plan

### 5.1 Permutation Matrix Heatmap (Training Dynamics)

- Plot $P$ as a heatmap at epochs {1, 10, 25, 50, 75, 100}
- Expected: transition from uniform (high entropy) to sparse (low entropy)
- Also plot the hardened (Hungarian) permutation matrix at the end
- Color scale: log scale to reveal structure in near-zero entries

### 5.2 Feature Image Examples

- For each arrangement strategy (B0-B5), show 4 example feature images from different cell types
- 6 strategies x 4 examples = 24 panels (arranged as 6 rows x 4 columns)
- Annotate with cell type label

### 5.3 Training Curves

- Plot per-epoch: total loss, recon loss, KL loss, perm_reg loss (4 subplots)
- Overlay tau schedule on a secondary y-axis
- Plot row entropy and permutation sparsity vs epoch
- Compare B5 training curve against fixed-permutation baselines (recon loss only)

### 5.4 Correlation-Distance Scatter Plot

- X-axis: absolute Pearson correlation between feature pair (|corr(gene_i, gene_j)|)
- Y-axis: Euclidean grid distance between their positions in the arrangement
- One scatter plot per arrangement strategy (B0-B5), shown as a 2x3 grid
- Overlay Spearman correlation coefficient
- Expectation: B5 should show strongest negative correlation (correlated features closer on grid)

### 5.5 Latent Space Visualization

- UMAP of latent z, colored by cell type (if available)
- One UMAP per method (B0-B5), arranged as 2x3 grid
- pbmc3k: 8 cell types, clear separation expected
- mini-tms: 151 cell types, color by tissue (23 types) for clarity

### 5.6 Ablation Result Plots

- Bar chart for each ablation variable, grouped by metric (MSE, row entropy, sparsity)
- For A2 (tau schedule), additionally plot tau trajectory and permutation entropy over epochs

### 5.7 Feature Proximity Analysis

- Box plot of grid distances between top-k correlated features, grouped by method
- Violin plot of per-feature proximity scores across methods

---

## 6. Experiment Configuration

### 6.1 Default Hyperparameters

| Parameter | Value | Source |
|-----------|-------|--------|
| **Model** | | |
| Embedding dim d | 64 | Proposal default |
| Latent dim K | 32 | Proposal default |
| Sinkhorn iters L | 10 | Proposal default |
| Grid align | 16 | `choose_grid_size()` |
| Encoder/Decoder layers | 4 (auto from grid size) | `sinkhorn_vae.py` |
| **Training** | | |
| Optimizer | Adam | Current implementation |
| Learning rate | 1e-3 | Current implementation |
| Batch size | 256 | Proposal default |
| Epochs | 100 (pbmc3k), 200 (mini-tms) | |
| Gradient clipping | max_norm=5.0 | Current implementation |
| **Loss** | | |
| Beta (KL weight) | 1.0 | Current implementation |
| Lambda (perm reg) | 0.01 | Proposal default |
| **Temperature** | | |
| tau_init | 1.0 | Proposal default |
| tau_min | 0.1 | Proposal default |
| tau_decay | 0.995 | Proposal default |
| **Gumbel** | | |
| Gumbel noise start | epoch 50 (of 100) | Current implementation |
| **Reproducibility** | | |
| Random seeds | {0, 1, 2, 3, 4} | 5 seeds for stability |

### 6.2 Compute Resource Estimates

**Hardware**: NVIDIA H100 80GB HBM3

| Experiment | Config | Est. GPU Memory | Est. Time/Epoch | Est. Total Time |
|------------|--------|-----------------|-----------------|-----------------|
| **pbmc3k, F=2000** | | | | |
| B0-B4 (fixed perm) | B=256, 48x48, 4-layer CNN | ~0.5 GB | ~2 sec | ~3 min (100 ep) |
| B5 (Sinkhorn) | B=256, 48x48, F^2 affinity | ~1 GB | ~5 sec | ~8 min (100 ep) |
| **mini-tms, F=2000** | | | | |
| B0-B4 (fixed perm) | B=256, 48x48, 4-layer CNN | ~0.5 GB | ~15 sec | ~50 min (200 ep) |
| B5 (Sinkhorn) | B=256, 48x48, F^2 affinity | ~1 GB | ~20 sec | ~67 min (200 ep) |
| **mini-tms, F=5000** | | | | |
| B5 (Sinkhorn) | B=256, 80x80, F^2 affinity | ~3 GB | ~60 sec | ~200 min (200 ep) |
| **Ablations (pbmc3k)** | 7 ablations x ~4 configs x 100 ep | ~1 GB each | ~5 sec | ~3 hours total |

**Total estimated compute**: ~6-8 hours on a single H100 (all experiments sequentially).

Note: These are rough estimates. The H100 80GB has ample memory for all configurations. The main bottleneck is wall-clock time, not memory.

### 6.3 Experiment Execution Order

**Phase 1: Data prep & sanity checks** (~30 min)
1. Load and preprocess both datasets
2. Verify data shapes, splits, normalization ranges
3. Sanity check: train B0 (random) for 20 epochs, verify loss decreases

**Phase 2: Baselines on pbmc3k** (~1 hour)
1. Compute fixed arrangements: B1 (PCA), B2 (HClust+Hilbert), B3a (t-SNE), B3b (UMAP), B4 (IGTD)
2. Train Conv-VAE with each fixed arrangement for 100 epochs
3. Train B5 (Sinkhorn) for 100 epochs
4. Evaluate all methods on test set

**Phase 3: Ablations on pbmc3k** (~3 hours)
1. Run A1-A7 ablations (each ~4 configs x 100 epochs)
2. Select best config for B5

**Phase 4: Main comparison on mini-tms** (~3 hours)
1. Compute fixed arrangements B0-B4 on mini-tms
2. Train all methods for 200 epochs
3. Evaluate on test set
4. Scalability test: B5 with F=5000

**Phase 5: Analysis & Visualization** (~1 hour)
1. Generate all plots (Section 5)
2. Compute all metrics (Section 3)
3. Statistical tests: paired t-test or Wilcoxon signed-rank test across seeds

### 6.4 Success Criteria

The experiment is considered successful if:

1. **Primary**: B5 achieves statistically significantly lower test MSE than B0 (random) on both datasets (p < 0.05, paired test across 5 seeds)
2. **Secondary**: B5 achieves lower test MSE than the best fixed-arrangement baseline (B1-B4) on at least one dataset
3. **Permutation quality**: B5's learned permutation shows higher feature proximity (lower grid distance between correlated features) than random
4. **Prediction P3**: Permutation entropy decreases monotonically during training
5. **Falsifiability (P4)**: If B5 does NOT outperform random on a dataset, investigate whether A1 (locality hypothesis) holds for that dataset

### 6.5 Known Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|-----------|
| Sinkhorn numerical instability at low tau | NaN losses | float64 for Sinkhorn (already in code), tau_min=0.1 |
| pbmc3k too small for reliable comparison | High variance across seeds | 5 seeds, statistical testing |
| IGTD baseline slow for F=5000 | Delayed Phase 4 | Cap IGTD iterations at 2000; skip IGTD for F=5000 |
| Gumbel noise start at epoch 50 may be suboptimal | Poor exploration | Ablation A5 addresses this |
| mini-tms high sparsity (88.6%) | Reconstruction trivially good on zeros | Report MSE only on non-zero entries as secondary metric |
| Cell type imbalance in mini-tms (151 types) | kNN accuracy misleading | Also report macro-F1 and silhouette score |

---

## Appendix: Code Observations

Notes from reading `sinkhorn_vae.py` relevant to experiment design:

1. **Permutation direction**: The forward pass uses `P.T @ x.T` (line 136), meaning columns of P map features to grid positions. The proposal (eq. 4.4) uses `x @ P`. These are equivalent when P is a permutation matrix ($P^\top = P^{-1}$), but differ for soft P. Needs attention during implementation.

2. **Gumbel noise starts at epoch 50** (line 202): `use_gumbel = epoch >= 50`. The proposal suggests Gumbel throughout training. Ablation A5 will test alternatives.

3. **Decoder uses Sigmoid** (line 77): This constrains output to [0, 1], so input features must be scaled to this range.

4. **Mask handles padding** (lines 102-106): Only valid (non-padded) positions contribute to reconstruction loss.

5. **choose_grid_size aligns to 16** (line 21): This may add unnecessary padding. Ablation A4 will test alternatives.
