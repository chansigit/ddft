# Gradient Flow Analysis: From Loss to Permutation Parameters

**Date**: 2026-03-02
**Status**: Formal Verification
**References**: `docs/derivations/feature-arrange.md`, `docs/proposals/feature-arrange-v1.md`

---

## Overview

This document provides a complete, step-by-step derivation of the gradient flow from the total loss $\mathcal{L}$ back through the convolutional VAE, through the feature arrangement operation, through the Sinkhorn iterations, and finally to the learnable embedding parameters $E^{\text{feat}}$ and $E^{\text{grid}}$.

The gradient path is:

$$
\mathcal{L} \xrightarrow{\S1} P \xrightarrow{\S2} S^{(l)} \text{ (Sinkhorn chain)} \xrightarrow{\S3} M \xrightarrow{\S3} \{E^{\text{feat}}, E^{\text{grid}}\}
$$

**Notation conventions**:
- $B$: batch size, $F$: number of features, $d$: embedding dimension
- $[\cdot]_{ij}$: the $(i,j)$ entry of a matrix
- $\odot$: elementwise (Hadamard) product
- $\mathbf{1}$: all-ones vector (dimension inferred from context)
- $\text{diag}(v)$: diagonal matrix with vector $v$ on the diagonal

---

## 1. Gradient of Reconstruction Loss with Respect to $P$

### 1.1 Setup

The feature arrangement operation is (cf. feature-arrange.md eq. 5.1, proposal eq. 4.4):

$$x_{\text{arr}} = x \cdot P \in \mathbb{R}^{B \times F} \tag{1.1}$$

where $x \in \mathbb{R}^{B \times F}$ is the input batch and $P \in \mathbb{R}^{F \times F}$ is the soft permutation matrix produced by Sinkhorn iterations.

After arrangement, the features are zero-padded and reshaped into a 2D image:

$$X = \text{reshape}(\text{pad}(x_{\text{arr}}, G - F), [B, 1, H, W]) \tag{1.2}$$

where $G = H \times W \geq F$. This image $X$ is fed through the encoder-decoder, producing reconstruction $\hat{X}$.

### 1.2 Reconstruction loss

The masked reconstruction loss is (cf. feature-arrange.md eq. 6.1):

$$\mathcal{L}_{\text{recon}} = \frac{1}{B \cdot F} \sum_{b=1}^{B} \sum_{m \in \mathcal{M}} (X_{b,m} - \hat{X}_{b,m})^2 \tag{1.3}$$

where $\mathcal{M}$ is the set of valid (non-padded) pixel indices, $|\mathcal{M}| = F$, and we index the 2D image in flattened form for notational convenience.

### 1.3 Gradient through the VAE: $\partial \mathcal{L}_{\text{recon}} / \partial X$

**Step 1.3.1**: The reconstruction loss depends on $X$ both directly (as the target) and through $\hat{X}$ (which is a function of $X$ via the encoder). We write:

$$\frac{\partial \mathcal{L}_{\text{recon}}}{\partial X_{b,m}} = \frac{2}{B \cdot F}(X_{b,m} - \hat{X}_{b,m}) \cdot \left(1 - \frac{\partial \hat{X}_{b,m}}{\partial X_{b,m}}\right) \tag{1.4}$$

**Reason**: By the chain rule, the derivative of $(X - \hat{X})^2$ with respect to $X$ involves two paths: (i) the direct dependence of $X$ as the "target" in the squared error (contributing $+2(X - \hat{X})/(BF)$), and (ii) the dependence through $\hat{X} = \text{Decoder}(\text{Encoder}(X))$ (contributing $-2(X - \hat{X}) \cdot \partial \hat{X}/\partial X / (BF)$). In practice, PyTorch autograd handles both paths automatically.

**Step 1.3.2**: For the gradient analysis of the permutation module, the key quantity is $\partial \mathcal{L} / \partial x_{\text{arr}}$. Regardless of the specific form of the VAE gradients, we can denote:

$$\Delta_{\text{arr}} := \frac{\partial \mathcal{L}}{\partial x_{\text{arr}}} \in \mathbb{R}^{B \times F} \tag{1.5}$$

This is the gradient of the total loss with respect to the arranged feature vector, which is computed by the autograd system through the entire VAE (encoder $\to$ reparameterization $\to$ decoder $\to$ loss). The padding and reshape operations simply route the first $F$ components of the flattened image back to $x_{\text{arr}}$.

**Reason**: The padding operation adds zeros in positions $F, F+1, \ldots, G-1$. Its transpose (used in backpropagation) is the slicing operation that extracts the first $F$ components. The reshape operation has a trivial Jacobian (identity on flattened vectors). Therefore $\partial \mathcal{L} / \partial x_{\text{arr}}$ is simply $\partial \mathcal{L} / \partial X_{\text{flat}}$ restricted to the first $F$ indices.

### 1.4 Gradient from $x_{\text{arr}}$ to $P$

**Step 1.4.1**: From eq. (1.1), $x_{\text{arr}} = x \cdot P$. We compute the gradient of $\mathcal{L}$ with respect to $P_{ij}$.

Since $[x_{\text{arr}}]_{b,j} = \sum_{k=1}^{F} x_{b,k} \cdot P_{k,j}$, we have:

$$\frac{\partial [x_{\text{arr}}]_{b,j}}{\partial P_{i,j}} = x_{b,i} \tag{1.6}$$

and $\frac{\partial [x_{\text{arr}}]_{b,j'}}{\partial P_{i,j}} = 0$ for $j' \neq j$.

**Reason**: The matrix product $x \cdot P$ is linear in $P$. Each entry $P_{ij}$ only affects column $j$ of $x_{\text{arr}}$, with coefficient $x_{b,i}$ for batch element $b$.

**Step 1.4.2**: By the chain rule:

$$\frac{\partial \mathcal{L}}{\partial P_{ij}} = \sum_{b=1}^{B} \sum_{j'=1}^{F} \frac{\partial \mathcal{L}}{\partial [x_{\text{arr}}]_{b,j'}} \cdot \frac{\partial [x_{\text{arr}}]_{b,j'}}{\partial P_{ij}} = \sum_{b=1}^{B} [\Delta_{\text{arr}}]_{b,j} \cdot x_{b,i} \tag{1.7}$$

**Step 1.4.3**: In matrix form, collecting all $(i,j)$ entries:

$$\boxed{\frac{\partial \mathcal{L}}{\partial P} = x^\top \cdot \Delta_{\text{arr}} \in \mathbb{R}^{F \times F}} \tag{1.8}$$

where $x^\top \in \mathbb{R}^{F \times B}$ and $\Delta_{\text{arr}} \in \mathbb{R}^{B \times F}$.

**Verification**: Dimensions: $(F \times B) \cdot (B \times F) = F \times F$, matching the shape of $P$. Correct.

**Reason**: This is a standard result for the gradient of a bilinear form. For $\mathcal{L}(xP)$ with $\mathcal{L}$ scalar-valued, $\partial \mathcal{L}/\partial P = x^\top (\partial \mathcal{L}/\partial (xP))$.

### 1.5 Contribution from the permutation regularization

**Step 1.5.1**: The permutation regularization term is (cf. feature-arrange.md eq. 6.3):

$$\mathcal{L}_{\text{perm}} = -\frac{1}{F} \sum_{i=1}^{F} \sum_{j=1}^{F} P_{ij} \log(P_{ij} + \epsilon) \tag{1.9}$$

**Step 1.5.2**: Taking the derivative with respect to $P_{ij}$:

$$\frac{\partial \mathcal{L}_{\text{perm}}}{\partial P_{ij}} = -\frac{1}{F}\left(\log(P_{ij} + \epsilon) + \frac{P_{ij}}{P_{ij} + \epsilon}\right) \tag{1.10}$$

**Reason**: Using the product rule: $\partial(P \log(P+\epsilon))/\partial P = \log(P+\epsilon) + P/(P+\epsilon)$.

**Step 1.5.3**: When $\epsilon$ is negligible relative to $P_{ij}$ (which holds for the bulk of entries since $P$ is doubly stochastic and $\epsilon = 10^{-20}$), this simplifies to:

$$\frac{\partial \mathcal{L}_{\text{perm}}}{\partial P_{ij}} \approx -\frac{1}{F}\left(\log P_{ij} + 1\right) \tag{1.11}$$

**Step 1.5.4**: In matrix form:

$$\frac{\partial \mathcal{L}_{\text{perm}}}{\partial P} \approx -\frac{1}{F}(\log P + \mathbf{1}\mathbf{1}^\top) \tag{1.12}$$

### 1.6 Total gradient with respect to $P$

**Step 1.6.1**: Combining the reconstruction, KL, and permutation terms:

$$\frac{\partial \mathcal{L}}{\partial P} = \underbrace{x^\top \cdot \Delta_{\text{arr}}}_{\text{from } \mathcal{L}_{\text{recon}} + \beta \mathcal{L}_{\text{KL}}} + \lambda \cdot \frac{\partial \mathcal{L}_{\text{perm}}}{\partial P} \tag{1.13}$$

**Reason**: The KL term $\mathcal{L}_{\text{KL}}$ depends on $\mu, \log\sigma^2$ which depend on the encoder input $X$, hence on $x_{\text{arr}}$. Its contribution is already absorbed into $\Delta_{\text{arr}}$ (which is $\partial \mathcal{L}_{\text{total}} / \partial x_{\text{arr}}$ excluding the permutation regularization). The permutation regularization depends directly on $P$ and adds the second term.

---

## 2. Gradient Through Sinkhorn Iterations

### 2.1 Notation for Sinkhorn iterations

The Sinkhorn operator produces $P = S^{(L)}$ from an initial matrix $S^{(0)} = \exp(M/\tau)$ through $L$ alternating row and column normalizations. We index the half-steps:

- $S^{(0)} = \exp(M/\tau)$ (initialization)
- $S^{(l+1/2)} = \text{RowNorm}(S^{(l)})$ (row normalization at step $l$)
- $S^{(l+1)} = \text{ColNorm}(S^{(l+1/2)})$ (column normalization at step $l$)

for $l = 0, 1, \ldots, L-1$, and $P = S^{(L)}$.

We are given $\partial \mathcal{L}/\partial P = \partial \mathcal{L}/\partial S^{(L)}$ from Section 1, and we need to backpropagate through each normalization step.

### 2.2 Jacobian of row normalization

**Step 2.2.1**: Row normalization is defined as:

$$[S^{(l+1/2)}]_{ij} = \frac{S^{(l)}_{ij}}{r^{(l)}_i} \tag{2.1}$$

where $r^{(l)}_i = \sum_{k=1}^{F} S^{(l)}_{ik}$ is the $i$-th row sum.

**Reason**: This makes each row sum to 1.

**Step 2.2.2**: We compute $\partial [S^{(l+1/2)}]_{ij} / \partial S^{(l)}_{i'j'}$. There are three cases:

**Case 1**: $i' \neq i$. Then $S^{(l+1/2)}_{ij}$ does not depend on $S^{(l)}_{i'j'}$ at all, because row normalization operates independently on each row.

$$\frac{\partial [S^{(l+1/2)}]_{ij}}{\partial S^{(l)}_{i'j'}} = 0 \quad (i' \neq i) \tag{2.2}$$

**Reason**: Row $i$ of $S^{(l+1/2)}$ depends only on row $i$ of $S^{(l)}$.

**Case 2**: $i' = i$ and $j' = j$. The entry $S^{(l)}_{ij}$ appears both in the numerator and in the row sum $r_i$:

$$\frac{\partial [S^{(l+1/2)}]_{ij}}{\partial S^{(l)}_{ij}} = \frac{1}{r_i} - \frac{S^{(l)}_{ij}}{(r_i)^2} = \frac{1}{r_i}\left(1 - \frac{S^{(l)}_{ij}}{r_i}\right) = \frac{1}{r_i}(1 - S^{(l+1/2)}_{ij}) \tag{2.3}$$

**Reason**: Using the quotient rule: $\partial(a/b)/\partial a = 1/b$ for the numerator dependence, and $\partial(a/b)/\partial a|_{\text{through }b} = -a/b^2$ for the denominator dependence (since $a$ contributes to $b = r_i$).

**Case 3**: $i' = i$ and $j' \neq j$. The entry $S^{(l)}_{ij'}$ appears only in the row sum $r_i$ (denominator), not the numerator:

$$\frac{\partial [S^{(l+1/2)}]_{ij}}{\partial S^{(l)}_{ij'}} = -\frac{S^{(l)}_{ij}}{(r_i)^2} = -\frac{S^{(l+1/2)}_{ij}}{r_i} \quad (j' \neq j) \tag{2.4}$$

**Reason**: $S^{(l)}_{ij'}$ only affects $S^{(l+1/2)}_{ij}$ through the denominator $r_i$, giving $-S^{(l)}_{ij}/r_i^2$.

**Step 2.2.3**: Combining all three cases into a compact Jacobian formula. For fixed row $i$, the $F \times F$ sub-Jacobian (mapping row $i$ of $S^{(l)}$ to row $i$ of $S^{(l+1/2)}$) is:

$$J^{\text{row}}_i = \frac{1}{r_i}\left(I_F - S^{(l+1/2)}_{i,:}\mathbf{1}^\top\right) \cdot \text{but restricted to row } i \tag{2.5a}$$

More precisely, let $p_i = S^{(l+1/2)}_{i,:} \in \mathbb{R}^F$ (the normalized row). The Jacobian of the row normalization for row $i$ is:

$$J^{\text{row}}_i = \frac{1}{r_i}\left(\text{diag}(\mathbf{1}) - \mathbf{1} \cdot p_i^\top\right) = \frac{1}{r_i}\left(I_F - \mathbf{1} p_i^\top\right) \tag{2.5b}$$

Wait -- let us be more careful. We have:

$$\frac{\partial S^{(l+1/2)}_{ij}}{\partial S^{(l)}_{ij'}} = \frac{1}{r_i}(\delta_{jj'} - S^{(l+1/2)}_{ij}) \tag{2.5}$$

where $\delta_{jj'}$ is the Kronecker delta. This holds for all $j, j'$ when $i' = i$, and equals zero when $i' \neq i$.

**Reason**: Equations (2.2), (2.3), and (2.4) are unified: when $j'=j$, $\delta_{jj'}=1$ gives eq. (2.3); when $j' \neq j$, $\delta_{jj'}=0$ gives eq. (2.4).

**Step 2.2.4**: In matrix form for row $i$, defining $p_i := S^{(l+1/2)}_{i,:}$:

$$J^{\text{row}}_i = \frac{1}{r_i}(I_F - \mathbf{1} \cdot p_i^\top) \in \mathbb{R}^{F \times F} \tag{2.6}$$

This maps perturbations $\delta S^{(l)}_{i,:}$ to perturbations $\delta S^{(l+1/2)}_{i,:}$.

**Reason**: This is the standard Jacobian of the softmax-like normalization $x \mapsto x / \|x\|_1$ restricted to positive inputs.

### 2.3 Jacobian of column normalization

**Step 2.3.1**: Column normalization is defined as:

$$[S^{(l+1)}]_{ij} = \frac{S^{(l+1/2)}_{ij}}{c^{(l)}_j} \tag{2.7}$$

where $c^{(l)}_j = \sum_{k=1}^{F} S^{(l+1/2)}_{kj}$ is the $j$-th column sum.

**Reason**: This makes each column sum to 1.

**Step 2.3.2**: By symmetry with the row normalization analysis (transposing the roles of rows and columns), the Jacobian for fixed column $j$ is:

$$\frac{\partial [S^{(l+1)}]_{ij}}{\partial S^{(l+1/2)}_{i'j'}} = \begin{cases} \frac{1}{c_j}(\delta_{ii'} - S^{(l+1)}_{ij}) & \text{if } j' = j \\ 0 & \text{if } j' \neq j \end{cases} \tag{2.8}$$

**Reason**: Column normalization operates independently on each column. Within column $j$, the analysis is identical to row normalization with rows and columns swapped. Specifically, $S^{(l+1)}_{ij} = S^{(l+1/2)}_{ij}/c_j$, and $S^{(l+1/2)}_{i'j}$ affects $S^{(l+1)}_{ij}$ through the denominator $c_j$.

**Step 2.3.3**: In matrix form for column $j$, defining $q_j := S^{(l+1)}_{:,j}$:

$$J^{\text{col}}_j = \frac{1}{c_j}(I_F - \mathbf{1} \cdot q_j^\top) \in \mathbb{R}^{F \times F} \tag{2.9}$$

This maps perturbations $\delta S^{(l+1/2)}_{:,j}$ to perturbations $\delta S^{(l+1)}_{:,j}$.

### 2.4 Backpropagation through a single Sinkhorn step

**Step 2.4.1**: Given $\overline{S^{(l+1)}} := \partial \mathcal{L}/\partial S^{(l+1)} \in \mathbb{R}^{F \times F}$ (the incoming gradient), we need to compute $\overline{S^{(l)}} := \partial \mathcal{L}/\partial S^{(l)}$.

The forward pass for one full Sinkhorn step is:

$$S^{(l)} \xrightarrow{\text{RowNorm}} S^{(l+1/2)} \xrightarrow{\text{ColNorm}} S^{(l+1)} \tag{2.10}$$

**Step 2.4.2**: First, backpropagate through column normalization. We need $\overline{S^{(l+1/2)}} := \partial \mathcal{L}/\partial S^{(l+1/2)}$.

For each column $j$, using eq. (2.8):

$$[\overline{S^{(l+1/2)}}]_{i,j} = \sum_{i'=1}^{F} [\overline{S^{(l+1)}}]_{i',j} \cdot \frac{\partial S^{(l+1)}_{i'j}}{\partial S^{(l+1/2)}_{ij}} = \sum_{i'=1}^{F} [\overline{S^{(l+1)}}]_{i',j} \cdot \frac{1}{c_j}(\delta_{i'i} - S^{(l+1)}_{i'j}) \tag{2.11}$$

**Reason**: By the chain rule, the gradient with respect to $S^{(l+1/2)}_{ij}$ sums over all downstream entries that depend on it. Since column normalization is column-independent, only column $j$ of $S^{(l+1)}$ depends on column $j$ of $S^{(l+1/2)}$.

**Step 2.4.3**: Expanding eq. (2.11):

$$[\overline{S^{(l+1/2)}}]_{i,j} = \frac{1}{c_j}\left([\overline{S^{(l+1)}}]_{i,j} - S^{(l+1)}_{ij} \sum_{i'=1}^{F} [\overline{S^{(l+1)}}]_{i',j}\right) \tag{2.12}$$

**Reason**: Separating the $\delta_{i'i}$ term (which picks out $i'=i$) from the $-S^{(l+1)}_{i'j}$ term (which sums over all $i'$).

**Step 2.4.4**: In matrix form, defining $g_j = \sum_{i'} [\overline{S^{(l+1)}}]_{i',j}$ as the column sums of the incoming gradient:

$$\overline{S^{(l+1/2)}} = \frac{1}{\mathbf{c}^\top} \odot \left(\overline{S^{(l+1)}} - S^{(l+1)} \odot (\mathbf{1} \cdot \mathbf{g}^\top)\right) \tag{2.13}$$

where $\mathbf{c} = (c_1, \ldots, c_F)^\top$ contains the column sums, $\mathbf{g} = (g_1, \ldots, g_F)^\top$ contains the column sums of the incoming gradient, and $1/\mathbf{c}^\top$ is broadcast across rows.

**Reason**: Eq. (2.13) rewrites eq. (2.12) in matrix form: for each column $j$, the gradient is scaled by $1/c_j$ and adjusted by subtracting $S^{(l+1)}_{:,j} \cdot g_j$.

**Step 2.4.5**: Second, backpropagate through row normalization. By the same logic (transposing rows and columns), given $\overline{S^{(l+1/2)}}$, we compute:

$$[\overline{S^{(l)}}]_{i,j} = \frac{1}{r_i}\left([\overline{S^{(l+1/2)}}]_{i,j} - S^{(l+1/2)}_{ij} \sum_{j'=1}^{F} [\overline{S^{(l+1/2)}}]_{i,j'}\right) \tag{2.14}$$

**Reason**: Row normalization operates on rows. The derivation is identical to step 2.4.3 with rows and columns swapped.

**Step 2.4.6**: In matrix form:

$$\overline{S^{(l)}} = \frac{1}{\mathbf{r}} \odot \left(\overline{S^{(l+1/2)}} - S^{(l+1/2)} \odot (\mathbf{h} \cdot \mathbf{1}^\top)\right) \tag{2.15}$$

where $\mathbf{r} = (r_1, \ldots, r_F)^\top$ contains the row sums, $\mathbf{h} = (h_1, \ldots, h_F)^\top$ with $h_i = \sum_{j'} [\overline{S^{(l+1/2)}}]_{i,j'}$ (row sums of the intermediate gradient), and $1/\mathbf{r}$ is broadcast across columns.

### 2.5 Full Sinkhorn backward pass: chaining $L$ steps

**Step 2.5.1**: The complete backward pass through $L$ Sinkhorn iterations applies the single-step backpropagation rule (eqs. 2.13 + 2.15) repeatedly for $l = L-1, L-2, \ldots, 0$:

$$\overline{S^{(L)}} \xrightarrow{\text{ColNorm}^{-1}} \overline{S^{(L-1/2)}} \xrightarrow{\text{RowNorm}^{-1}} \overline{S^{(L-1)}} \xrightarrow{\text{ColNorm}^{-1}} \cdots \xrightarrow{\text{RowNorm}^{-1}} \overline{S^{(0)}} \tag{2.16}$$

This amounts to applying $2L$ Jacobian-vector products in sequence.

### 2.6 Spectral analysis: gradient decay/explosion as $L$ grows

**Step 2.6.1**: Consider the Jacobian of row normalization for a single row $i$ (eq. 2.6):

$$J^{\text{row}}_i = \frac{1}{r_i}(I_F - \mathbf{1} p_i^\top) \tag{2.17}$$

where $p_i = S^{(l+1/2)}_{i,:}$ satisfies $\sum_j p_{ij} = 1$, $p_{ij} > 0$.

**Step 2.6.2**: The eigenvalues of $(I_F - \mathbf{1} p_i^\top)$ are:

- $p_i$ is a left eigenvector with eigenvalue 0: $(I - \mathbf{1} p_i^\top) \mathbf{1} = \mathbf{1} - \mathbf{1}(p_i^\top \mathbf{1}) = \mathbf{1} - \mathbf{1} = \mathbf{0}$. Wait, let us be precise.

Actually, $\mathbf{1} p_i^\top$ is a rank-1 matrix. Its eigenvalues are $p_i^\top \mathbf{1} = 1$ (with eigenvector $\mathbf{1}$) and 0 (with multiplicity $F-1$, for any vector orthogonal to $p_i$).

Therefore $I_F - \mathbf{1} p_i^\top$ has eigenvalues:
- $1 - 1 = 0$ (eigenvector $\mathbf{1}$)
- $1 - 0 = 1$ (multiplicity $F-1$, eigenvectors in $\{v : p_i^\top v = 0\}$)

**Reason**: For a rank-1 perturbation $I - uv^\top$ with $v^\top u = 1$, the eigenvalues are $0$ (eigenvector $u$) and $1$ ($F-1$ times).

**Step 2.6.3**: After scaling by $1/r_i$, the Jacobian $J^{\text{row}}_i$ has eigenvalues $\{0, 1/r_i, \ldots, 1/r_i\}$.

**Step 2.6.4**: The spectral radius of $J^{\text{row}}_i$ (restricted to the non-zero eigenspace) is $1/r_i$. Now, for the initialized matrix $S^{(0)} = \exp(M/\tau)$:

- When $\tau$ is large (e.g. $\tau = 1.0$ at initialization): $S^{(0)}_{ij} \approx e^{M_{ij}}$, values are moderate, $r_i = \sum_j e^{M_{ij}/\tau}$ is $O(F)$ (since $M_{ij}$ are small at initialization due to $0.01$ scaling). Thus $1/r_i \approx 1/F$, which is very small.
- As Sinkhorn iterations progress: $S^{(l)}$ approaches a doubly stochastic matrix, so $r_i \to 1$ and $1/r_i \to 1$. This means the Jacobian eigenvalues approach 1.
- When $\tau$ is small: $S^{(0)}$ is peaky, initial row sums can be very large (dominated by $\exp(\max_j M_{ij}/\tau)$), so $1/r_i$ can be small. But after row normalization, the row sums become 1.

**Step 2.6.5**: The key observation for gradient stability. After the first few Sinkhorn iterations, $S^{(l)}$ is close to doubly stochastic, meaning both $r_i \approx 1$ and $c_j \approx 1$. In this regime:

$$J^{\text{row}}_i \approx I_F - \mathbf{1} p_i^\top \tag{2.18}$$

This is a projection matrix (it projects out the component along $\mathbf{1}$). Its non-zero eigenvalues are all 1, so **the gradient magnitude is preserved** (no decay or explosion) in the eigenspace orthogonal to $\mathbf{1}$.

**Reason**: When $r_i = 1$, the normalization is a no-op on already-normalized rows, and the Jacobian becomes a projection.

**Step 2.6.6**: However, there is a contractive effect: the zero eigenvalue means the component of the gradient along $\mathbf{1}$ is annihilated at each step. After $2L$ normalizations (alternating row and column), the gradient is repeatedly projected into the subspace orthogonal to the row/column marginal constraints.

**Step 2.6.7**: Specifically, the gradient component that corresponds to a uniform shift of all entries (i.e., adding the same constant to an entire row or column of $P$) is killed. This is **expected and correct**: such shifts would violate the doubly stochastic constraint, so the gradient should not propose them.

**Step 2.6.8**: Gradient decay behavior as a function of $L$.

Define the "informative gradient" as the component of $\overline{S^{(0)}}$ that lies in the subspace consistent with doubly stochastic perturbations. The analysis above shows:

1. **No exponential decay**: The non-zero eigenvalues of the per-step Jacobian are $\approx 1$ (when $S$ is near doubly stochastic). The product of $2L$ such Jacobians has spectral radius $\leq 1$ on the informative subspace, with equality when the rows/columns are already normalized.

2. **No exponential explosion**: The spectral radius is bounded above by $1/\min(r_i, c_j)$. After a few Sinkhorn iterations, all $r_i, c_j$ are close to 1, so the spectral radius is close to 1.

3. **Mild contraction due to non-commutativity**: The row and column Jacobians do not commute exactly (they project onto different subspaces). Their alternating application causes a mild contraction of the gradient. This effect is bounded and does not grow exponentially with $L$.

**Conclusion on $L$ dependence**: For moderate $L$ (say $L \leq 20$), the Sinkhorn backward pass is well-conditioned. The gradient does not vanish or explode. The main effect of increasing $L$ is a more complete projection of the gradient onto the doubly stochastic tangent space, which is geometrically appropriate. This is consistent with the proposal's recommendation of $L = 10$.

---

## 3. Gradient from $P$ to Embedding Parameters

### 3.1 From $P$ to $S^{(0)}$

**Step 3.1.1**: After applying the $2L$-step backward chain from Section 2, we obtain:

$$\overline{S^{(0)}} = \frac{\partial \mathcal{L}}{\partial S^{(0)}} \in \mathbb{R}^{F \times F} \tag{3.1}$$

### 3.2 From $S^{(0)}$ to $M$

**Step 3.2.1**: The initialization is $S^{(0)}_{ij} = \exp(M_{ij}/\tau)$ (or $\exp(\tilde{M}_{ij}/\tau)$ with Gumbel noise, but $\tilde{M} = M + G$ and $G$ is treated as constant for the purpose of gradient w.r.t. $M$). Therefore:

$$\frac{\partial S^{(0)}_{ij}}{\partial M_{kl}} = \frac{1}{\tau} \exp(M_{ij}/\tau) \cdot \delta_{ik}\delta_{jl} = \frac{1}{\tau} S^{(0)}_{ij} \cdot \delta_{ik}\delta_{jl} \tag{3.2}$$

**Reason**: The exponential is applied elementwise, so $S^{(0)}_{ij}$ depends only on $M_{ij}$, not on other entries. The derivative of $\exp(a)$ is $\exp(a)$, and the chain rule contributes $1/\tau$.

**Step 3.2.2**: By the chain rule:

$$[\overline{M}]_{ij} := \frac{\partial \mathcal{L}}{\partial M_{ij}} = [\overline{S^{(0)}}]_{ij} \cdot \frac{1}{\tau} S^{(0)}_{ij} \tag{3.3}$$

In matrix form:

$$\boxed{\overline{M} = \frac{1}{\tau} \overline{S^{(0)}} \odot S^{(0)}} \tag{3.4}$$

**Reason**: Each entry independently contributes $\overline{S^{(0)}}_{ij} \cdot \partial S^{(0)}_{ij}/\partial M_{ij}$, and the Jacobian is diagonal in $(i,j)$ pairs.

### 3.3 Analysis of the $1/\tau$ factor

**Step 3.3.1**: Equation (3.4) contains a factor $1/\tau$. As $\tau$ decreases during annealing:

- The $1/\tau$ factor amplifies the gradient w.r.t. $M$.
- However, $S^{(0)} = \exp(M/\tau)$ becomes increasingly peaked, and after Sinkhorn iterations, $\overline{S^{(0)}}$ also becomes concentrated on the support of $S^{(0)}$.
- The product $\overline{S^{(0)}} \odot S^{(0)}$ involves entries where $S^{(0)}_{ij}$ is large (the "winning" assignments) multiplied by their gradients. For entries where $S^{(0)}_{ij} \to 0$, the product vanishes regardless of $1/\tau$.

**Step 3.3.2**: Net effect: For "winning" entries (those near 1 in the hard permutation), the gradient is amplified by $1/\tau$ but bounded by the downstream gradient magnitude. For "losing" entries (near 0), the gradient vanishes due to $S^{(0)}_{ij} \to 0$. This creates a **sharpening effect**: as $\tau$ decreases, only the dominant feature-position assignments receive gradient signal.

**Reason**: This is the well-known "winner-take-all" behavior of Gumbel-Softmax-type relaxations. It is desirable for the permutation to harden, but problematic if hardening occurs too early (cutting off exploration). This motivates $\tau_{\min} = 0.1$ rather than $\tau_{\min} = 0$.

### 3.4 From $M$ to $E^{\text{feat}}$ and $E^{\text{grid}}$

**Step 3.4.1**: The affinity matrix is (cf. feature-arrange.md eq. 2.1):

$$M = \frac{1}{\sqrt{d}} E^{\text{feat}} (E^{\text{grid}})^\top \tag{3.5}$$

This is a matrix product scaled by $1/\sqrt{d}$.

**Step 3.4.2**: Gradient with respect to $E^{\text{feat}}$. We have $M_{ij} = \frac{1}{\sqrt{d}} \sum_{k=1}^{d} E^{\text{feat}}_{ik} E^{\text{grid}}_{jk}$. Therefore:

$$\frac{\partial M_{ij}}{\partial E^{\text{feat}}_{i'k}} = \frac{1}{\sqrt{d}} E^{\text{grid}}_{jk} \cdot \delta_{ii'} \tag{3.6}$$

**Reason**: $M_{ij}$ depends on $E^{\text{feat}}_{ik}$ only when the row index matches ($i' = i$), and the dependence is linear with coefficient $E^{\text{grid}}_{jk}/\sqrt{d}$.

**Step 3.4.3**: By the chain rule:

$$\frac{\partial \mathcal{L}}{\partial E^{\text{feat}}_{ik}} = \sum_{i',j} [\overline{M}]_{i'j} \frac{\partial M_{i'j}}{\partial E^{\text{feat}}_{ik}} = \sum_{j} [\overline{M}]_{ij} \cdot \frac{1}{\sqrt{d}} E^{\text{grid}}_{jk} \tag{3.7}$$

**Reason**: The $\delta_{ii'}$ in eq. (3.6) collapses the sum over $i'$ to just $i' = i$.

**Step 3.4.4**: In matrix form:

$$\boxed{\frac{\partial \mathcal{L}}{\partial E^{\text{feat}}} = \frac{1}{\sqrt{d}} \overline{M} \cdot E^{\text{grid}} \in \mathbb{R}^{F \times d}} \tag{3.8}$$

**Verification**: Dimensions: $(F \times F) \cdot (F \times d) = F \times d$, matching $E^{\text{feat}}$. Correct.

**Step 3.4.5**: Gradient with respect to $E^{\text{grid}}$. By symmetry, $M_{ij} = \frac{1}{\sqrt{d}} \sum_k E^{\text{feat}}_{ik} E^{\text{grid}}_{jk}$, so:

$$\frac{\partial M_{ij}}{\partial E^{\text{grid}}_{j'k}} = \frac{1}{\sqrt{d}} E^{\text{feat}}_{ik} \cdot \delta_{jj'} \tag{3.9}$$

**Reason**: $M_{ij}$ depends on $E^{\text{grid}}_{jk}$ only when the column index matches ($j' = j$).

**Step 3.4.6**: By the chain rule:

$$\frac{\partial \mathcal{L}}{\partial E^{\text{grid}}_{jk}} = \sum_{i,j'} [\overline{M}]_{ij'} \frac{\partial M_{ij'}}{\partial E^{\text{grid}}_{jk}} = \sum_{i} [\overline{M}]_{ij} \cdot \frac{1}{\sqrt{d}} E^{\text{feat}}_{ik} \tag{3.10}$$

**Step 3.4.7**: In matrix form:

$$\boxed{\frac{\partial \mathcal{L}}{\partial E^{\text{grid}}} = \frac{1}{\sqrt{d}} \overline{M}^\top \cdot E^{\text{feat}} \in \mathbb{R}^{F \times d}} \tag{3.11}$$

**Verification**: Dimensions: $(F \times F)^\top \cdot (F \times d) = (F \times F) \cdot (F \times d) = F \times d$, matching $E^{\text{grid}}$. Correct.

### 3.5 Complete gradient chain summary

**Step 3.5.1**: Collecting all the results, the full gradient path is:

1. **Loss to $P$** (Section 1, eq. 1.8 + 1.13):
$$\overline{P} = x^\top \Delta_{\text{arr}} + \lambda \frac{\partial \mathcal{L}_{\text{perm}}}{\partial P}$$

2. **$P$ to $S^{(0)}$ through Sinkhorn** (Section 2, eqs. 2.13-2.15 applied $L$ times):
$$\overline{S^{(0)}} = \text{SinkhornBackward}_{L}(\overline{P}, \{S^{(l)}\}_{l=0}^{L})$$

3. **$S^{(0)}$ to $M$** (Section 3, eq. 3.4):
$$\overline{M} = \frac{1}{\tau} \overline{S^{(0)}} \odot S^{(0)}$$

4. **$M$ to embeddings** (Section 3, eqs. 3.8 and 3.11):
$$\overline{E^{\text{feat}}} = \frac{1}{\sqrt{d}} \overline{M} \cdot E^{\text{grid}}, \qquad \overline{E^{\text{grid}}} = \frac{1}{\sqrt{d}} \overline{M}^\top \cdot E^{\text{feat}}$$

### 3.6 Gradient magnitude analysis

**Step 3.6.1**: At initialization ($E^{\text{feat}}, E^{\text{grid}} \sim \mathcal{N}(0, 0.01^2)$), the affinity $M_{ij} = \frac{1}{\sqrt{d}} \sum_k E^{\text{feat}}_{ik} E^{\text{grid}}_{jk}$. Each term $E^{\text{feat}}_{ik} E^{\text{grid}}_{jk}$ has mean 0 and variance $0.01^4 = 10^{-8}$. The sum of $d$ such terms has variance $d \times 10^{-8}$. After scaling by $1/\sqrt{d}$: $\text{Var}(M_{ij}) = 10^{-8}$.

**Reason**: For independent zero-mean random variables, the variance of the sum is the sum of variances. The $1/\sqrt{d}$ scaling converts variance $d \sigma^4$ to $\sigma^4$.

**Step 3.6.2**: At initialization, $M_{ij} \approx 0$, so $S^{(0)} = \exp(M/\tau) \approx \mathbf{1}\mathbf{1}^\top$ (approximately uniform). After Sinkhorn, $P \approx \frac{1}{F}\mathbf{1}\mathbf{1}^\top$ (uniform doubly stochastic matrix).

**Step 3.6.3**: The gradient $\overline{M} = \frac{1}{\tau} \overline{S^{(0)}} \odot S^{(0)}$. Since $S^{(0)} \approx 1$ everywhere at initialization, $\overline{M} \approx \frac{1}{\tau} \overline{S^{(0)}}$, and the Sinkhorn backward pass is well-conditioned (Section 2.6.8). Thus $\|\overline{M}\| \sim \frac{1}{\tau} \|\overline{P}\|$, which is $O(1)$ for $\tau = 1.0$.

**Step 3.6.4**: The embedding gradients scale as:

$$\|\overline{E^{\text{feat}}}\| \sim \frac{1}{\sqrt{d}} \|\overline{M}\| \cdot \|E^{\text{grid}}\| \sim \frac{0.01}{\sqrt{d}} \|\overline{M}\| \tag{3.12}$$

This is small at initialization (due to $0.01$ scaling of embeddings), which means the permutation parameters start with small gradient steps -- a desirable property for stability.

**Reason**: At initialization the embeddings have magnitude $\sim 0.01$, so the gradient is proportionally small. As training progresses and embeddings grow, the gradient magnitude increases, allowing the permutation to make larger adjustments. This is a form of implicit warm-up.

---

## 4. Summary of Key Findings

### 4.1 Well-posedness of gradient flow

The gradient flow from $\mathcal{L}$ to $\{E^{\text{feat}}, E^{\text{grid}}\}$ is well-defined and involves only smooth, differentiable operations:
- Matrix multiplication (linear, trivial Jacobian)
- Elementwise division (smooth where denominator $> 0$, guaranteed by $\epsilon$-protection)
- Elementwise exponential (smooth everywhere)
- All intermediate Jacobians are bounded at initialization and during training

### 4.2 No vanishing/exploding gradients (for moderate $L$)

The Sinkhorn backward pass has spectral properties that prevent gradient pathology:
- Non-zero eigenvalues of per-step Jacobians are $\leq 1$ (no explosion)
- Non-zero eigenvalues approach 1 as $S$ approaches doubly stochastic (no vanishing on informative subspace)
- The zero eigenvalue projects out constraint-violating directions (correct behavior)

### 4.3 Temperature affects gradient quality

- High $\tau$ (early training): Broad gradients, all feature-position pairs updated
- Low $\tau$ (late training): Sharp gradients, only "winning" pairs updated
- The $1/\tau$ amplification factor is compensated by $S^{(0)}$ concentration

### 4.4 Note on the code implementation

The current implementation (`sinkhorn_vae.py`) uses `(P.T @ x.T).T` for the arrangement operation. As noted in feature-arrange.md Section 5.2, this is mathematically equivalent to `x @ P` (verified: $((P^\top x^\top)^\top)_{bj} = \sum_i P_{ij} x_{bi} = [xP]_{bj}$). The gradient derivation in Section 1 applies to both forms, since PyTorch autograd handles the transposes automatically.
