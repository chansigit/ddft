# References

研究过程中发现的相关文献。由 proposer agent 维护。

---

## Core: Differentiable Permutation Learning

1. **Mena, G., Belanger, D., Linderman, S., & Snoek, J. (2018).** Learning Latent Permutations with Gumbel-Sinkhorn Networks. *ICLR 2018*. [arXiv:1802.08665](https://arxiv.org/abs/1802.08665)
   - 提出 Gumbel-Sinkhorn 方法，将离散排列松弛为双随机矩阵，通过 Sinkhorn 归一化实现可微排列学习。
   - 核心公式: $S_\tau(M) = \lim_{l\to\infty} T_l$，其中 $T_l$ 为交替行列归一化迭代。

2. **Adams, R. P. & Zemel, R. S. (2011).** Ranking via Sinkhorn Propagation. [arXiv:1106.1925](https://arxiv.org/abs/1106.1925)
   - 早期将 Sinkhorn 算子用于排序/排列问题的工作。

3. **Linderman, S. et al. (2018).** Reparameterizing the Birkhoff Polytope for Variational Permutation Inference. *AISTATS 2018*. [arXiv:1710.09508](https://arxiv.org/abs/1710.09508)
   - 将排列矩阵松弛到 Birkhoff polytope（双随机矩阵凸包），引入 stick-breaking 参数化。

4. **Grover, A. et al. (2019).** Stochastic Optimization of Sorting Networks via Continuous Relaxations (NeuralSort). *ICLR 2019*. [OpenReview](https://openreview.net/pdf?id=H1eSS3CcKX)
   - NeuralSort: 基于 Plackett-Luce 分布的连续松弛，产生单峰行随机矩阵。

5. **Petersen, F. et al. (2021).** Differentiable Sorting Networks for Scalable Sorting and Ranking Supervision. *ICML 2021*. [Paper](http://proceedings.mlr.press/v139/petersen21a/petersen21a.pdf)
   - 可微排序网络，用于大规模排序与排名的监督学习。

6. **Cuturi, M. (2013).** Sinkhorn Distances: Lightspeed Computation of Optimal Transport. *NeurIPS 2013*.
   - 熵正则化最优传输的基础工作，Sinkhorn 迭代高效求解。

7. **Mena, G. et al. (2020).** Sinkhorn Permutation Variational Marginal Inference. *Symposium on Advances in Approximate Bayesian Inference*.
   - Sinkhorn 排列用于变分推断的后续工作。

## Core: Tabular Data -> Image Conversion

8. **Sharma, A. et al. (2019).** DeepInsight: A methodology to transform a non-image data to an image for convolution neural network architecture. *Scientific Reports 9, 11399*.
   - 使用 t-SNE/UMAP 将特征嵌入 2D 平面，基于投影坐标将特征放置在像素网格。
   - 缺点: 大量空白像素，图像尺寸大，排列固定（不可学习）。

9. **Zhu, Y. et al. (2021).** Converting tabular data into images for deep learning with convolutional neural networks (IGTD). *Scientific Reports 11, 11325*. [Nature](https://www.nature.com/articles/s41598-021-90923-y)
   - IGTD: 通过最小化特征距离排名与像素距离排名之差来生成紧凑图像表示。
   - 每个像素对应一个唯一特征，比 DeepInsight 更紧凑。

10. **Bazgir, O. et al. (2020).** REFINED: Representation of Features as Images with Neighborhood Dependencies. *Nature Communications 11, 4391*. [Nature](https://www.nature.com/articles/s41467-020-18197-y)
    - 使用贝叶斯多维标度(BMDS) + hill climbing 优化特征排列。
    - 目标: 让特征在图像中的邻近关系匹配其统计相似性。
    - 缺点: 排列固定，不参与端到端训练。

## Core: scRNA-seq Cell Type Classification via Image Conversion

16. **Jia, S., Zhao, B., et al. (2023).** scDeepInsight: a supervised cell-type identification method for scRNA-seq data with deep learning. *Briefings in Bioinformatics 24(5), bbad266*. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10516353/)
    - Uses DeepInsight (t-SNE) to convert scRNA-seq data to images, then EfficientNet-b3 for classification.
    - Average accuracy 87.5%, 7% above baselines on 6 test datasets.
    - Key evidence that feature arrangement matters for CLASSIFICATION (not reconstruction).

17. **Jia, S. et al. (2025).** scHDeepInsight: a hierarchical deep learning framework for precise immune cell annotation in single-cell RNA-seq data. *Briefings in Bioinformatics 26(5), bbaf523*. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12502058/)
    - Extension of scDeepInsight with hierarchical annotation architecture.
    - Multi-level classification preserving biological cell type hierarchies.
    - Further validates image-based CNN approach for scRNA-seq.

18. **NCTD (2025).** Transforming tabular data into images via enhanced spatial relationships for CNN processing. *Scientific Reports*. [Nature](https://www.nature.com/articles/s41598-025-01568-0)
    - Novel Algorithm for Convolving Tabular Data using rotation/translation/reflection transforms.
    - Benchmarked against IGTD, DeepInsight, REFINED, TINTO, HACNet, Fotomics.
    - Shows arrangement strategy significantly impacts classification accuracy across 10 datasets.

## Related: Optimal Transport in Deep Learning

11. **Peyre, G. & Cuturi, M. (2019).** Computational Optimal Transport. *Foundations and Trends in Machine Learning*.
    - OT 综述，含 Sinkhorn 算法的理论分析。

12. **Tay, Y. et al. (2020).** Sparse Sinkhorn Attention. [arXiv:2002.11296](https://arxiv.org/abs/2002.11296)
    - 将 Sinkhorn 归一化用于稀疏注意力机制。

## Related: Permutation Learning Applications

13. **Min, Y. et al. (2023).** Unsupervised Learning Permutations for TSP using Gumbel-Sinkhorn Operator. *NeurIPS 2023 OT Workshop*. [Paper](https://www.cs.cornell.edu/gomes/pdf/2023_min_neurips_ot.pdf)
    - Gumbel-Sinkhorn 用于 TSP 问题的无监督排列学习。

14. **Santa Cruz, R. et al. (2017).** DeepPermNet: Visual Permutation Learning. *CVPR 2017*.
    - 学习图像块的排列（jigsaw puzzle），使用 Sinkhorn 层。

15. **Differentiable Extensions with Rounding Guarantees for Combinatorial Optimization over Permutations (2024).** [arXiv:2411.10707](https://arxiv.org/abs/2411.10707)
    - Birkhoff 扩展，将排列函数扩展为 Birkhoff polytope 上的可微函数。

## Related: Doubly Stochastic Matrices and Learned Symmetries

19. **Marchetti, G. L. et al. (2024).** Learning symmetries via weight-sharing with doubly stochastic tensors. [arXiv:2412.04594](https://arxiv.org/html/2412.04594)
    - Learns weight-sharing schemes via collections of learnable doubly stochastic matrices acting as soft permutation matrices.
    - Uses entropy regularizer to encourage sparsity in weight-sharing.
    - Relevant to our finding that DS matrices provide useful structural constraints.

20. **Liu, Y. et al. (2024).** Diff-Reg: Diffusion Model in Doubly Stochastic Matrix Space for Registration Problem. *ECCV 2024*. [Springer](https://link.springer.com/chapter/10.1007/978-3-031-73650-6_10)
    - Applies doubly stochastic matrix space to point cloud registration.
    - Shows DS constraint is useful in combinatorial matching problems beyond permutations.

## Related: Mixup and Implicit Regularization

21. **Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018).** mixup: Beyond Empirical Risk Minimization. *ICLR 2018*.
    - Original Mixup paper. Creates virtual training examples via convex combinations.
    - Connection to our work: soft Sinkhorn P creates "multi-source Mixup" in feature space.

22. **Jiang, Z., et al. (2024).** A Survey on Mixup Augmentations and Beyond. [arXiv:2409.05202](https://arxiv.org/abs/2409.05202)
    - Comprehensive survey of Mixup variants including manifold mixup, CutMix, etc.
    - Implicit regularization of Mixup adds directional derivative penalties of ascending orders.
    - Relevant to understanding why our soft mixing provides regularization.

23. **Pinto, F. et al. (2022).** RegMixup: Mixup as a Regularizer Can Surprisingly Improve Accuracy and Out Distribution Robustness. [arXiv:2206.14502](https://arxiv.org/abs/2206.14502)
    - Shows Mixup used as explicit regularization term (rather than data augmentation) improves both accuracy and OOD robustness.
    - Supports our framing of soft Sinkhorn as a form of regularization.
