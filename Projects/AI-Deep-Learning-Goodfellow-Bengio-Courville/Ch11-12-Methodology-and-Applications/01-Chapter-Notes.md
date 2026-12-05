# Chapters 11–12: Practical Methodology & Applications

## 1. Beginner Intuition: How to Build Real ML Systems Without Guessing
Goodfellow et al. (Ch 11) give a disciplined 4-step engineering loop:
1. **Determine your goals** (choose a single scalar evaluation metric like $F_1$, BLEU, or top-5 error).
2. **Establish a working end-to-end baseline** as fast as possible.
3. **Instrument the system** and diagnose whether the bottleneck is **underfitting** (high training error $\to$ bigger model, better optimizer), **overfitting** (large train-val gap $\to$ more data, regularization), or **data/implementation bugs**.
4. **Make incremental changes** guided by learning curves and error analysis.

## 2. Core Mathematics

### 2.1 Precision, Recall & $F_1$ Score
For imbalanced binary detection (True Positives $TP$, False Positives $FP$, False Negatives $FN$):
$$P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2 P R}{P + R}.$$
Accuracy is misleading when $99\%$ of examples are negative; $F_1$ (the harmonic mean of $P$ and $R$) penalizes extreme imbalance between precision and recall.

### 2.2 Hyperparameter Search: Grid vs. Random Search
Bergstra & Bengio (2012): If a model depends strongly on $1$ important hyperparameter and weakly on $1$ unimportant one:
- A $3 \times 3$ **grid search** ($9$ trials) only tests $3$ distinct values of the important hyperparameter!
- $9$ trials of **random search** test $9$ distinct values of the important hyperparameter, finding better optima at the same compute budget.

### 2.3 Large-Vocabulary Softmax Scaling (Ch 12 NLP)
Computing standard softmax over vocabulary size $|V| = 100{,}000$ costs $O(d \cdot |V|)$ per token.
- **Hierarchical Softmax** organizes words in a binary Huffman tree, reducing cost from $O(|V|)$ to $O(\log_2 |V|)$.
- **Importance Sampling / NCE** approximates the normalization constant using $k \ll |V|$ negative samples.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why is the harmonic mean $F_1 = \frac{2PR}{P+R}$ used instead of the arithmetic mean $\frac{P+R}{2}$?**
   A trivial classifier that predicts "positive" for *everything* gets $R = 1.0$ and $P \approx 0.01$. Its arithmetic mean would look deceptively high ($0.505$), whereas its harmonic mean is $\frac{2(0.01)(1)}{1.01} \approx 0.0198$ — properly exposing the uselessness of the classifier!
2. **Why sample learning rates on a log-uniform scale rather than linear?**
   Learning rates span orders of magnitude ($10^{-5}$ to $10^{-1}$). Sampling uniformly in linear space on $[10^{-5}, 10^{-1}]$ puts $90\%$ of samples in $[0.01, 0.1]$ and almost none near $10^{-4}$. Sampling $\eta = 10^u$ with $u \sim \text{Uniform}(-5, -1)$ gives equal density to every decade!
3. **Why does random search beat grid search?**
   Because most ML loss surfaces have low **effective dimensionality** (only a few hyperparameters matter most). Random search never wastes trials duplicating the same coordinate along an important axis.
