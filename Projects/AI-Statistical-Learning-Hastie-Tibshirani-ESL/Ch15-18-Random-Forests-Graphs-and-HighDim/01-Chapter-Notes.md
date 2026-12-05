# Chapters 15–18: Random Forests, Graphical Models & High-Dimensional ($p \gg N$) Learning

> **Reference:** Hastie, Tibshirani, Friedman, *ESL*, Ch. 15–18  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch15_18_rf_highdim.py](ch15_18_rf_highdim.py)

---

## 1. Random Forests (Chapter 15)

- **Key Upgrade over Bagging:** At each tree split, consider only a random subset of $m \approx \sqrt{p}$ (classification) or $p/3$ (regression) features!
- **Why?** Prevents one dominant predictor from making all $B$ bootstrap trees look identical — slashing pairwise correlation $\rho$ and driving ensemble variance $\rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$ way down!
- **Out-of-Bag (OOB) Error:** Each bootstrap sample leaves out $\approx e^{-1} \approx 36.8\%$ of the training rows. Predicting each row $i$ using only trees where $i$ was OOB gives a free CV-like validation error!

---

## 2. Undirected Graphical Models (Chapter 17) & High-Dim $p \gg N$ (Chapter 18)

- **Gaussian Graphical Model (Graphical Lasso):** Maximize penalized Gaussian log-likelihood over precision matrix $\Theta = \Sigma^{-1}$:

$$
\max_{\Theta \succ 0} \; \log\det \Theta - \operatorname{tr}(S \Theta) - \lambda \|\Theta\|_1
$$

  Zero entry $\Theta_{ij} = 0$ means variables $i$ and $j$ are **conditionally independent** given all other variables!
- **$p \gg N$ High-Dimensional Learning (Ch. 18):** When $p = 10{,}000$ features and $N = 100$ samples, OLS/QDA fail because $\hat{\Sigma}$ is singular! Solutions: **Nearest Shrunken Centroids**, **Ridge ($\lambda \to 0^+$ min-norm)**, and **FDR control (Benjamini–Hochberg)**.

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why is $\approx 36.8\%$ of data Out-of-Bag (OOB) in each bootstrap sample?**
  Drawing $N$ times with replacement gives each row $(1 - \frac{1}{N})$ chance of *not* being picked on one draw, so $(1 - \frac{1}{N})^N \to e^{-1} \approx 0.3679$!
