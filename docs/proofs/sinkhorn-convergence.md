# Sinkhorn-Knopp Convergence Analysis

**Date**: 2026-03-02
**Status**: Formal Verification
**References**: `docs/derivations/feature-arrange.md` Section 3, `docs/proposals/feature-arrange-v1.md` Section 7

---

## 1. Sinkhorn-Knopp Theorem: Classical Result

### 1.1 Setup and statement

**Definition 1.1 (Doubly Stochastic Matrix)**. A matrix $D \in \mathbb{R}^{n \times n}$ is doubly stochastic if $D_{ij} \geq 0$ for all $i,j$, $\sum_j D_{ij} = 1$ for all $i$ (row sums), and $\sum_i D_{ij} = 1$ for all $j$ (column sums). The set of all $n \times n$ doubly stochastic matrices is called the Birkhoff polytope $\mathcal{B}_n$.

**Definition 1.2 (Positive Matrix)**. A matrix $A \in \mathbb{R}^{n \times n}$ is positive (written $A > 0$) if $A_{ij} > 0$ for all $i,j$.

**Definition 1.3 (Sinkhorn Operator)**. For a positive matrix $A$, define:

$$T_{\text{row}}(A)_{ij} = \frac{A_{ij}}{\sum_k A_{ik}} \tag{1.1}$$

$$T_{\text{col}}(A)_{ij} = \frac{A_{ij}}{\sum_k A_{kj}} \tag{1.2}$$

$$T(A) = T_{\text{col}}(T_{\text{row}}(A)) \tag{1.3}$$

The Sinkhorn iteration is $A^{(l+1)} = T(A^{(l)})$, starting from $A^{(0)} = A$.

**Theorem 1.1 (Sinkhorn-Knopp, 1967)**. Let $A \in \mathbb{R}^{n \times n}$ be a positive matrix ($A > 0$). Then there exist unique positive diagonal matrices $D_1, D_2 \in \mathbb{R}^{n \times n}$ (with positive diagonal entries) such that $D_1 A D_2$ is doubly stochastic. Moreover, the Sinkhorn iteration $A^{(l)} = T^l(A)$ converges to $D_1 A D_2$ as $l \to \infty$.

### 1.2 Proof sketch

We provide the key arguments. The full proof can be found in Sinkhorn and Knopp (1967) and the survey by Idel (2016).

**Step 1.2.1 (Existence via compactness)**. Define the row-scaling function $R(A) = T_{\text{row}}(A)$ and column-scaling function $C(A) = T_{\text{col}}(A)$. After one application of $R$, the matrix has row sums equal to 1. After one application of $C$, the matrix has column sums equal to 1.

Consider the sequence of column-sum vectors after each full iteration:

$$c^{(l)}_j = \sum_i [T_{\text{row}}(A^{(l)})]_{ij} \tag{1.4}$$

**Reason for considering column sums**: After row normalization, row sums are exactly 1. The "error" is captured by the deviation of column sums from 1. If we show $c^{(l)} \to \mathbf{1}$, then convergence to a doubly stochastic matrix follows.

**Step 1.2.2 (Monotone contraction)**. Define the column-sum imbalance:

$$\phi(A) = \max_j \frac{\sum_i A_{ij}}{\min_{j'} \sum_i A_{ij'}} \tag{1.5}$$

This measures the ratio of the largest column sum to the smallest. For a doubly stochastic matrix, $\phi = 1$.

One can show that for any positive matrix $A$:

$$\phi(T(A)) \leq \phi(A) \tag{1.6}$$

with equality if and only if $A$ is already doubly stochastic (up to diagonal scaling).

**Reason**: Row normalization does not increase the column-sum imbalance (it makes the matrix "more balanced"). Column normalization sets all column sums to 1, trivially achieving $\phi = 1$ for column sums, but then the row sums may no longer be 1. The next iteration's row normalization again preserves the improvement. The contraction is strict for non-doubly-stochastic matrices because the normalization operations are strictly contractive on the space of scaling classes.

**Step 1.2.3 (Convergence)**. Since $\phi(A^{(l)})$ is a non-increasing sequence bounded below by 1, it converges. The strict inequality in eq. (1.6) for non-fixed points implies that the limit must satisfy $\phi = 1$, i.e., the limit is doubly stochastic.

**Step 1.2.4 (Uniqueness)**. Suppose $D_1 A D_2$ and $D_1' A D_2'$ are both doubly stochastic. Then $D_1' D_1^{-1} (D_1 A D_2) D_2' D_2^{-1}$ is doubly stochastic. Let $\Delta_1 = D_1' D_1^{-1}$ and $\Delta_2 = D_2' D_2^{-1}$. Since $\Delta_1 B \Delta_2$ is doubly stochastic for doubly stochastic $B$, and $\Delta_1, \Delta_2$ are positive diagonal, one can show $\Delta_1 = \alpha I$ and $\Delta_2 = \alpha^{-1} I$ for some $\alpha > 0$. Since the diagonal scalings are unique up to a common scalar, and this scalar cancels in the product $D_1 A D_2$, the doubly stochastic matrix $D_1 A D_2$ is unique.

**Reason**: The key algebraic fact is that a positive diagonal rescaling of a doubly stochastic matrix that remains doubly stochastic must be trivial ($\alpha I$). This can be verified by examining what the doubly stochastic constraints impose on the diagonal entries.

### 1.3 Convergence rate

**Theorem 1.2 (Linear Convergence)**. For a positive matrix $A > 0$, the Sinkhorn iteration converges linearly. Specifically, let $D^* = D_1 A D_2$ be the doubly stochastic limit. Then:

$$\|A^{(l)} - D^*\|_F \leq C \cdot \rho^l \tag{1.7}$$

where $C > 0$ is a constant depending on $A$, and $0 < \rho < 1$ is the convergence rate.

**Step 1.3.1**: The convergence rate $\rho$ depends on the matrix $A$ through its "doubly stochastic conditioning." Following Knight (2008), define the Hilbert projective metric on the space of positive vectors:

$$d_H(u, v) = \log\left(\frac{\max_i u_i/v_i}{\min_i u_i/v_i}\right) \tag{1.8}$$

**Reason**: The Hilbert metric is invariant under positive scalar multiplication and is the natural metric for the projective space of positive vectors. Sinkhorn iterations are contractive in this metric.

**Step 1.3.2**: The contraction coefficient of a single row (or column) normalization step is related to the Birkhoff contraction coefficient:

$$\kappa(A) = \frac{1 - \sqrt{\lambda(A)}}{1 + \sqrt{\lambda(A)}} \tag{1.9}$$

where $\lambda(A) = \min_{i,j,k,l} \frac{A_{ij} A_{kl}}{A_{il} A_{kj}}$ is the minimum "cross-ratio" of the matrix.

**Reason**: The Birkhoff contraction coefficient measures how much the Hilbert metric contracts under a positive linear map. For row or column normalization of a positive matrix, the contraction is governed by the cross-ratio, which measures how "close to rank 1" the matrix is.

**Step 1.3.3**: The convergence rate satisfies $\rho \leq \kappa(A)^2$ per full Sinkhorn iteration (one row + one column normalization).

**Reason**: Each half-step (row or column normalization) contracts the Hilbert metric by at most $\kappa(A)$. A full step contracts by at most $\kappa(A)^2$. The square arises because the column normalization step sees a matrix that has already been row-normalized, but the contraction coefficient is bounded by the same $\kappa(A)$ for the original matrix.

**Step 1.3.4**: For well-conditioned positive matrices ($\lambda(A)$ bounded away from 0), $\kappa(A) < 1$ and convergence is geometric. For ill-conditioned matrices ($\lambda(A) \to 0$), $\kappa(A) \to 1$ and convergence slows.

---

## 2. Temperature $\tau$ and Its Effect on Convergence

### 2.1 The Sinkhorn input matrix

In our application, the Sinkhorn iteration operates on:

$$S^{(0)} = \exp(M / \tau) \tag{2.1}$$

where $M \in \mathbb{R}^{F \times F}$ is the affinity matrix and $\tau > 0$ is the temperature.

**Step 2.1.1**: Since $\exp(\cdot)$ maps $\mathbb{R}$ to $\mathbb{R}_{> 0}$, $S^{(0)}$ is always a positive matrix regardless of the values in $M$. This means Theorem 1.1 applies: the Sinkhorn iteration on $S^{(0)}$ always converges to a doubly stochastic matrix.

**Reason**: The exponential function has range $(0, \infty)$, never producing zero or negative values. This is a key design choice: the $\exp(\cdot)$ ensures the positivity condition required by the Sinkhorn-Knopp theorem.

### 2.2 Large $\tau$ regime

**Step 2.2.1**: When $\tau \to \infty$, $M/\tau \to 0$, and:

$$S^{(0)}_{ij} = \exp(M_{ij}/\tau) \to \exp(0) = 1 \quad \text{for all } i,j \tag{2.2}$$

So $S^{(0)} \to \mathbf{1}\mathbf{1}^\top$ (the all-ones matrix).

**Reason**: As $\tau$ grows, the argument $M_{ij}/\tau$ shrinks to zero for any finite $M_{ij}$.

**Step 2.2.2**: The all-ones matrix $\mathbf{1}\mathbf{1}^\top$ is already proportional to a doubly stochastic matrix: $\frac{1}{F}\mathbf{1}\mathbf{1}^\top$ is doubly stochastic.

**Step 2.2.3**: The cross-ratio for $\mathbf{1}\mathbf{1}^\top$ is:

$$\lambda(\mathbf{1}\mathbf{1}^\top) = \min_{i,j,k,l} \frac{1 \cdot 1}{1 \cdot 1} = 1 \tag{2.3}$$

Therefore $\kappa(\mathbf{1}\mathbf{1}^\top) = \frac{1-1}{1+1} = 0$.

**Reason**: When all entries are equal, every cross-ratio equals 1, and the Birkhoff contraction coefficient is 0 (maximal contraction). This means one Sinkhorn iteration already gives the exact doubly stochastic matrix.

**Step 2.2.4**: By continuity, for large $\tau$, $S^{(0)}$ is close to $\mathbf{1}\mathbf{1}^\top$, and $\kappa(S^{(0)}) \approx 0$. Convergence is very fast (1-2 iterations suffice).

**Conclusion for large $\tau$**: Sinkhorn converges rapidly, but the resulting $P \approx \frac{1}{F}\mathbf{1}\mathbf{1}^\top$ is a uniform doubly stochastic matrix that carries no permutation information. This is the "exploration" phase.

### 2.3 Small $\tau$ regime

**Step 2.3.1**: When $\tau \to 0^+$, $\exp(M_{ij}/\tau)$ concentrates on the maximum entries. For each row $i$, let $j^*(i) = \arg\max_j M_{ij}$. Then:

$$\frac{S^{(0)}_{ij}}{S^{(0)}_{ij^*(i)}} = \exp\left(\frac{M_{ij} - M_{ij^*(i)}}{\tau}\right) \to 0 \quad \text{for } j \neq j^*(i) \tag{2.4}$$

**Reason**: For $j \neq j^*(i)$, $M_{ij} - M_{ij^*(i)} < 0$ (assuming a unique maximum), and dividing by $\tau \to 0$ sends the exponent to $-\infty$.

**Step 2.3.2**: While $S^{(0)}$ remains strictly positive (all entries are $> 0$ since $\exp(\cdot) > 0$), the dynamic range (ratio of largest to smallest entry) grows exponentially:

$$\frac{\max_{ij} S^{(0)}_{ij}}{\min_{ij} S^{(0)}_{ij}} = \exp\left(\frac{\max_{ij} M_{ij} - \min_{ij} M_{ij}}{\tau}\right) \tag{2.5}$$

For fixed $M$ with $\max M \neq \min M$, this ratio diverges as $\tau \to 0$.

**Reason**: The exponential amplifies differences: entries corresponding to large $M_{ij}$ become much larger than entries corresponding to small $M_{ij}$.

**Step 2.3.3**: The cross-ratio degrades:

$$\lambda(S^{(0)}) = \min_{i,j,k,l} \frac{S^{(0)}_{ij} S^{(0)}_{kl}}{S^{(0)}_{il} S^{(0)}_{kj}} = \min_{i,j,k,l} \exp\left(\frac{(M_{ij} - M_{il}) + (M_{kl} - M_{kj})}{\tau}\right) \tag{2.6}$$

As $\tau \to 0$, if the minimizing cross-ratio has a negative exponent argument, then $\lambda(S^{(0)}) \to 0$.

**Reason**: The cross-ratio is the exponential of a linear combination of $M$ entries divided by $\tau$. If this linear combination is negative for some index choice, the cross-ratio vanishes as $\tau \to 0$.

**Step 2.3.4**: The contraction coefficient:

$$\kappa(S^{(0)}) = \frac{1 - \sqrt{\lambda(S^{(0)})}}{1 + \sqrt{\lambda(S^{(0)})}} \to \frac{1 - 0}{1 + 0} = 1 \tag{2.7}$$

**Reason**: As $\lambda \to 0$, the numerator approaches 1 and the denominator approaches 1, so $\kappa \to 1$.

**Step 2.3.5**: With $\kappa \to 1$, the convergence rate $\rho \leq \kappa^2 \to 1$, meaning convergence becomes arbitrarily slow.

**Conclusion for small $\tau$**: While Sinkhorn still converges in the limit ($S^{(0)} > 0$ is always satisfied), the convergence rate deteriorates as $\tau \to 0$. More iterations $L$ are needed to achieve a given level of doubly stochastic accuracy.

### 2.4 Quantitative analysis: when does convergence become problematic?

**Step 2.4.1**: Let us estimate the dynamic range at $\tau = 0.1$ for typical affinity values. With initial embeddings $\sim \mathcal{N}(0, 0.01^2)$ and $d = 64$, $M_{ij}$ has standard deviation $\approx 0.01$ (from the proposal Section 8). After training, suppose $M$ entries have range $[-2, 2]$ (typical for learned embeddings). Then at $\tau = 0.1$:

$$\frac{\max S^{(0)}}{\min S^{(0)}} = \exp\left(\frac{2 - (-2)}{0.1}\right) = \exp(40) \approx 2.35 \times 10^{17} \tag{2.8}$$

**Step 2.4.2**: This extreme dynamic range means that in float32 (precision $\sim 7$ decimal digits), the smallest entries of $S^{(0)}$ are rounded to 0, violating the positivity assumption. This is why the implementation switches to float64 (precision $\sim 15$ decimal digits) for $F > 500$.

**Reason**: Float32 has a mantissa of 23 bits, giving $\sim 2^{23} \approx 8.4 \times 10^6$ precision. A ratio of $10^{17}$ far exceeds this, causing underflow.

**Step 2.4.3**: Even in float64, with a ratio of $10^{17}$, some entries may be negligible ($< 10^{-17}$ relative to the largest entry in the same row). The $\epsilon = 10^{-12}$ denominator protection in the implementation then becomes active, effectively replacing near-zero entries with $\epsilon$-level values.

**Step 2.4.4**: The modified matrix $S^{(0)} + \epsilon$ (with the $\epsilon$-protection) has a cross-ratio bounded below by:

$$\lambda(S^{(0)} + \epsilon) \geq \frac{\epsilon^2}{(\max S^{(0)})^2} \tag{2.9}$$

This is very small but nonzero, guaranteeing that Sinkhorn still converges, albeit slowly.

**Reason**: The worst-case cross-ratio occurs when $S_{ij} \approx \epsilon$ and $S_{kl} \approx \epsilon$ while $S_{il}$ and $S_{kj}$ are large. In this case the ratio is approximately $\epsilon^2 / (\max S)^2$.

**Step 2.4.5**: **Practical recommendation**: At $\tau = 0.1$ with trained embeddings, $L = 10$ iterations may not be sufficient for full convergence. However, exact convergence is not necessary: the gradient analysis in the companion document (`gradient-flow-analysis.md`) shows that approximate doubly stochasticity suffices for gradient flow. Increasing $L$ to 20 at low $\tau$ is a reasonable precaution.

### 2.5 The role of $\epsilon$-regularization

**Proposition 2.1**. Adding $\epsilon > 0$ to $S^{(0)}$ before Sinkhorn iterations guarantees convergence for any $\tau > 0$ and any $M$.

**Step 2.5.1**: Define $\tilde{S}^{(0)} = \exp(M/\tau) + \epsilon \cdot \mathbf{1}\mathbf{1}^\top$.

**Step 2.5.2**: Then $\tilde{S}^{(0)}_{ij} \geq \epsilon > 0$ for all $i,j$, so $\tilde{S}^{(0)}$ is a positive matrix.

**Reason**: Each entry is the sum of $\exp(M_{ij}/\tau) > 0$ and $\epsilon > 0$, both strictly positive.

**Step 2.5.3**: By Theorem 1.1, the Sinkhorn iteration on $\tilde{S}^{(0)}$ converges to a unique doubly stochastic matrix.

**Step 2.5.4**: The cross-ratio of $\tilde{S}^{(0)}$ satisfies:

$$\lambda(\tilde{S}^{(0)}) \geq \frac{\epsilon^2}{(\max_{ij} S^{(0)}_{ij} + \epsilon)^2} > 0 \tag{2.10}$$

**Reason**: The minimum entry is at least $\epsilon$, and the maximum entry is at most $\max \exp(M_{ij}/\tau) + \epsilon$. The worst-case cross-ratio is $(\text{min entry})^2 / (\text{max entry})^2$.

**Step 2.5.5**: The convergence rate is bounded by:

$$\rho \leq \left(\frac{1 - \epsilon / (\max S^{(0)} + \epsilon)}{1 + \epsilon / (\max S^{(0)} + \epsilon)}\right)^2 \tag{2.11}$$

When $\epsilon \ll \max S^{(0)}$ (which is the case for $\epsilon = 10^{-12}$), $\rho \approx 1 - 2\epsilon/\max S^{(0)}$, confirming slow but guaranteed convergence.

**Step 2.5.6**: **Important note on the current implementation**: The current code (`sinkhorn_vae.py`) does not add $\epsilon$ to $S^{(0)}$ before Sinkhorn iterations. Instead, $\epsilon$ is added to the denominator during normalization (eq. 3.5 in feature-arrange.md). This provides a weaker form of regularization: it prevents division by zero but does not prevent entries of $S$ from becoming exactly zero (in floating point). The effect is similar in practice but the theoretical guarantee is slightly different.

---

## 3. Gumbel Noise and Convergence

### 3.1 Setup

During training, the affinity matrix is perturbed with i.i.d. Gumbel noise:

$$\tilde{M}_{ij} = M_{ij} + G_{ij}, \quad G_{ij} \sim \text{Gumbel}(0,1) \tag{3.1}$$

The Sinkhorn iteration then operates on:

$$\tilde{S}^{(0)} = \exp(\tilde{M}/\tau) = \exp(M/\tau) \odot \exp(G/\tau) \tag{3.2}$$

### 3.2 Positivity preservation

**Proposition 3.1**. $\tilde{S}^{(0)}$ is a positive matrix almost surely.

**Step 3.2.1**: $G_{ij} = -\log(-\log(U_{ij}))$ where $U_{ij} \sim \text{Uniform}(0,1)$. The support of the Gumbel distribution is $(-\infty, +\infty)$, so $G_{ij}$ is a finite real number almost surely.

**Reason**: $U_{ij} \in (0,1)$ almost surely, so $-\log(U_{ij}) \in (0, \infty)$, and $-\log(-\log(U_{ij})) \in (-\infty, \infty)$.

**Step 3.2.2**: Therefore $\tilde{M}_{ij} = M_{ij} + G_{ij}$ is a finite real number almost surely, and:

$$\tilde{S}^{(0)}_{ij} = \exp(\tilde{M}_{ij}/\tau) > 0 \quad \text{almost surely} \tag{3.3}$$

**Reason**: The exponential of any finite real number is strictly positive.

**Step 3.2.3**: By Theorem 1.1, the Sinkhorn iteration on $\tilde{S}^{(0)}$ converges to a doubly stochastic matrix almost surely.

**Conclusion**: Gumbel noise does not break the positivity condition. Sinkhorn convergence is preserved for every realization of the noise.

### 3.3 Does Gumbel noise preserve doubly stochastic limit?

**Proposition 3.2**. The Sinkhorn output $P = \text{Sinkhorn}_L(\tilde{M}, \tau)$ is (approximately, for large $L$) doubly stochastic for each realization of the Gumbel noise.

**Step 3.3.1**: For any fixed realization of $G$, $\tilde{S}^{(0)} = \exp(\tilde{M}/\tau) > 0$ is a fixed positive matrix.

**Reason**: Once $G$ is sampled, $\tilde{M}$ is a deterministic matrix.

**Step 3.3.2**: Theorem 1.1 guarantees that Sinkhorn iterations on any positive matrix converge to a doubly stochastic matrix.

**Step 3.3.3**: Therefore, for each realization of the noise, $P$ converges to a doubly stochastic matrix as $L \to \infty$.

**Conclusion**: Yes. The doubly stochastic property is preserved for every noise realization. The stochasticity introduced by Gumbel noise is in **which** doubly stochastic matrix we converge to (a different noise draw leads to a different permutation), not in **whether** we converge to one.

### 3.4 Effect of Gumbel noise on the convergence rate

**Step 3.4.1**: The Gumbel noise changes the entries of $S^{(0)}$ by multiplicative factors $\exp(G_{ij}/\tau)$. Since $G_{ij}$ has the standard Gumbel distribution:

$$\mathbb{E}[\exp(G_{ij}/\tau)] = \Gamma(1 + 1/\tau) \tag{3.4}$$

where $\Gamma(\cdot)$ is the Gamma function.

**Reason**: The moment generating function of the Gumbel distribution is $\mathbb{E}[\exp(tG)] = \Gamma(1+t)$ for $t > -1$.

**Step 3.4.2**: The variance of $\exp(G_{ij}/\tau)$:

$$\text{Var}[\exp(G_{ij}/\tau)] = \Gamma(1 + 2/\tau) - \Gamma(1 + 1/\tau)^2 \tag{3.5}$$

**Step 3.4.3**: For large $\tau$ (e.g., $\tau = 1$): $\exp(G/\tau)$ has moderate variance ($\Gamma(2) - \Gamma(2)^2 = 1 - 1 = 0$... let us compute more carefully).

For $\tau = 1$: $\mathbb{E}[\exp(G)] = \Gamma(2) = 1$, $\mathbb{E}[\exp(2G)] = \Gamma(3) = 2$, so $\text{Var} = 2 - 1 = 1$.

**Reason**: $\Gamma(n) = (n-1)!$ for positive integers. $\Gamma(2) = 1! = 1$, $\Gamma(3) = 2! = 2$.

**Step 3.4.4**: For small $\tau$ (e.g., $\tau = 0.1$): $\exp(G/\tau) = \exp(10G)$. The moment generating function gives $\mathbb{E}[\exp(10G)] = \Gamma(11) = 10! = 3628800$, and $\mathbb{E}[\exp(20G)] = \Gamma(21) = 20!$. The variance is enormous.

**Reason**: At small $\tau$, the Gumbel noise is amplified by $1/\tau$, creating extreme variation in $S^{(0)}$.

**Step 3.4.5**: The effect on the convergence rate is twofold:

1. **Increased dynamic range**: Gumbel noise widens the spread of $S^{(0)}$ entries, increasing the dynamic range and degrading the cross-ratio $\lambda(\tilde{S}^{(0)})$. This slows convergence.

2. **Increased effective temperature**: At the same time, Gumbel noise "randomizes" the matrix, making it less structured. For large noise (large $1/\tau$), the noise dominates and $\tilde{S}^{(0)}$ becomes nearly random positive matrix. Random positive matrices tend to have moderate cross-ratios (not too extreme), so in this regime convergence is actually acceptable.

**Step 3.4.6**: The net effect depends on the signal-to-noise ratio $\|M\|/\tau$ vs. the noise magnitude $\|G\|/\tau$. Since both $M$ and $G$ are scaled by $1/\tau$:

- When $\|M\| \gg \|G\|$: the noise is negligible, convergence is governed by $M$ alone (Section 2 analysis).
- When $\|M\| \sim \|G\|$: the noise mixes with the signal, somewhat randomizing $S^{(0)}$ and potentially improving the cross-ratio relative to the noise-free case.
- When $\|M\| \ll \|G\|$: the noise dominates, $S^{(0)}$ is essentially a random positive matrix, convergence is moderate.

**Reason**: The Gumbel distribution has mean $\gamma \approx 0.5772$ (Euler-Mascheroni constant) and variance $\pi^2/6 \approx 1.645$. So $\|G\|_F \sim O(\sqrt{F^2 \cdot \pi^2/6}) = O(F\sqrt{\pi^2/6})$. When $M$ entries are small (early training), $\|G\|$ can easily exceed $\|M\|$.

### 3.5 Gumbel-Sinkhorn as a distribution over permutations

**Step 3.5.1**: Mena et al. (2018) prove the following: Let $P(\tau, G) = \lim_{L \to \infty} \text{Sinkhorn}_L(\tilde{M}, \tau)$ with $\tilde{M} = M + G$, $G$ i.i.d. Gumbel. Then as $\tau \to 0^+$:

$$P(\tau, G) \to P_\sigma \quad \text{a.s.} \tag{3.6}$$

where $P_\sigma$ is the permutation matrix corresponding to a permutation $\sigma$ sampled from:

$$\Pr(\sigma) \propto \exp\left(\sum_{i} M_{i,\sigma(i)}\right) = \exp(\text{tr}(M^\top P_\sigma)) \tag{3.7}$$

**Reason**: This is the Gumbel-max trick generalized from vectors (softmax) to matrices (Sinkhorn). Just as $\arg\max(M_j + G_j)$ samples from $\text{softmax}(M)$, applying Sinkhorn to $M + G$ at $\tau \to 0$ samples a permutation with probability proportional to $\exp(\text{tr}(M^\top P_\sigma))$.

**Step 3.5.2**: For finite $\tau > 0$, $P(\tau, G)$ is a continuous relaxation: a "soft sample" from this permutation distribution. Different realizations of $G$ give different soft permutations, whose average is not necessarily the same as the Sinkhorn output without noise.

**Step 3.5.3**: The Gumbel-Sinkhorn framework thus provides:
1. A differentiable way to sample permutations (for training)
2. A low-variance estimator of gradients through the permutation (compared to REINFORCE)
3. A principled $\tau$-annealing interpretation: as $\tau$ decreases, the soft samples concentrate around the MAP permutation

### 3.6 Does Gumbel noise break doubly stochasticity of the finite-$L$ output?

**Proposition 3.3**. The Sinkhorn output $S^{(L)}$ has the same doubly stochastic approximation quality regardless of whether Gumbel noise is used, for any fixed $L$.

**Step 3.6.1**: The Sinkhorn iteration guarantees that after $L$ full iterations:
- After the final row normalization: all row sums are exactly 1
- After the final column normalization: all column sums are exactly 1

The current implementation alternates row then column normalization, ending with column normalization. After $L$ iterations, row sums are approximately 1 (from the second-to-last step) and column sums are exactly 1 (from the last step). The approximation quality depends on $L$ and the condition of the input matrix, not on whether that matrix came from $\exp(M/\tau)$ or $\exp((M+G)/\tau)$.

**Reason**: Sinkhorn iteration treats the input as a black-box positive matrix. Its convergence behavior depends on the matrix's properties (positivity, cross-ratio), not on how the matrix was generated.

**Step 3.6.2**: Since Gumbel noise preserves positivity (Proposition 3.1) and Sinkhorn convergence depends only on the input matrix's properties, the doubly stochastic quality of $S^{(L)}$ is determined by:
- The effective cross-ratio $\lambda(\exp(\tilde{M}/\tau))$
- The number of iterations $L$

Both with and without Gumbel noise, $L$ iterations produce a matrix that is close to doubly stochastic, with the closeness depending on $\rho^L$ where $\rho$ is the convergence rate.

---

## 4. Summary

### 4.1 Key results

| Property | Guarantee | Condition |
|----------|-----------|-----------|
| Convergence to doubly stochastic | Yes (Theorem 1.1) | $S^{(0)} > 0$, always satisfied by $\exp(\cdot)$ |
| Convergence rate | Linear, rate $\rho \leq \kappa^2$ | $\rho$ depends on condition of $S^{(0)}$ |
| Large $\tau$: fast convergence | Yes, $\rho \approx 0$ | $S^{(0)} \approx$ uniform |
| Small $\tau$: slow convergence | Yes, $\rho \to 1$ | $S^{(0)}$ has extreme dynamic range |
| $\epsilon$-regularization helps | Yes, guarantees $\lambda > 0$ | $\epsilon > 0$ provides strict positivity floor |
| Gumbel noise breaks convergence? | No | Positivity preserved a.s. |
| Gumbel noise breaks doubly stochasticity? | No | Sinkhorn output is doubly stochastic for any positive input |
| Gumbel noise affects convergence rate? | Yes, may slow or improve | Depends on signal-to-noise ratio |

### 4.2 Practical implications for the implementation

1. **$L = 10$ is sufficient for $\tau \geq 0.5$**: At high temperature, convergence is fast and 10 iterations are more than enough.

2. **$L = 10$ may be marginal for $\tau = 0.1$**: At the minimum temperature, the cross-ratio degrades and convergence slows. Consider increasing $L$ to 15-20 at low $\tau$, or using an adaptive stopping criterion based on the deviation from doubly stochastic: $\|\mathbf{r} - \mathbf{1}\|_\infty + \|\mathbf{c} - \mathbf{1}\|_\infty < \delta$.

3. **float64 is necessary for small $\tau$**: The dynamic range analysis (eq. 2.8) shows ratios of $\sim 10^{17}$ at $\tau = 0.1$, exceeding float32 precision. The current implementation's float64 switch for $F > 500$ is appropriate.

4. **$\epsilon$-protection in the denominator is essential**: Without it, numerical underflow in $S^{(0)}$ could create zero rows/columns, causing NaN in the normalization. The current $\epsilon = 10^{-12}$ is adequate for float64.

5. **Gumbel noise is safe**: It does not break any theoretical guarantees. The main effect is to change which doubly stochastic matrix the iteration converges to, providing stochastic exploration of the permutation space.
