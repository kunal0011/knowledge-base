# Chapter 5: Solved Numericals

## Numerical 1: Wald / IV Estimator Under Unobserved Confounding
Suppose a randomized encouragement email ($Z \in \{0, 1\}$) nudges users to take a course ($X \in \{0, 1\}$), which affects salary ($Y$), while unobserved motivation $U$ affects both $X$ and $Y$:
- $\mathbb{E}[X \mid Z=1] = 0.70$, $\mathbb{E}[X \mid Z=0] = 0.20$ (First stage / compliance rate $= 0.50$).
- $\mathbb{E}[Y \mid Z=1] = \$65{,}000$, $\mathbb{E}[Y \mid Z=0] = \$60{,}000$ (Intent-to-Treat effect $= +\$5{,}000$).
- **IV (LATE) Estimate:**
  $$\hat{\beta}_{\text{Wald}} = \frac{65{,}000 - 60{,}000}{0.70 - 0.20} = \frac{5{,}000}{0.50} = \$10{,}000.$$

## Numerical 2: Frisch-Waugh-Lovell / Double ML Orthogonalization
Suppose $W \sim \mathcal{N}(0, 1)$, $X = 2W + \epsilon_X$, $Y = 3X + 4W + \epsilon_Y$.
- Naive regression of $Y$ on $X$ alone gives biased slope $\frac{\text{Cov}(X, Y)}{\text{Var}(X)} = 3 + 4\frac{\text{Cov}(X, W)}{\text{Var}(X)} = 3 + 4\frac{2}{5} = 4.6$ (biased by $+1.6$!).
- Residualizing both $X$ and $Y$ on $W$ gives $\tilde{X} = \epsilon_X$ and $\tilde{Y} = 3\epsilon_X + \epsilon_Y$, so $\frac{\text{Cov}(\tilde{X}, \tilde{Y})}{\text{Var}(\tilde{X})} = 3.0$ (unbiased!).
