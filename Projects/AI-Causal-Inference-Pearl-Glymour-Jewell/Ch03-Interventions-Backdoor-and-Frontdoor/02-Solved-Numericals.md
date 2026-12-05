# Chapter 3: Solved Numericals

## Numerical 1: Backdoor Adjustment vs. IPW
Suppose $P(Z=1) = 0.4$, $P(Z=0) = 0.6$, propensity $P(X=1 \mid Z=1) = 0.8$, $P(X=1 \mid Z=0) = 0.2$.
Conditional outcomes: $\mathbb{E}[Y \mid X=1, Z=1] = 10$, $\mathbb{E}[Y \mid X=1, Z=0] = 4$; $\mathbb{E}[Y \mid X=0, Z=1] = 6$, $\mathbb{E}[Y \mid X=0, Z=0] = 2$.
1. **Causal effect of $do(X=1)$:**
   $\mathbb{E}[Y \mid do(X=1)] = 10(0.4) + 4(0.6) = 4.0 + 2.4 = 6.4$.
2. **Causal effect of $do(X=0)$:**
   $\mathbb{E}[Y \mid do(X=0)] = 6(0.4) + 2(0.6) = 2.4 + 1.2 = 3.6$.
3. **Average Treatment Effect (ATE):** $6.4 - 3.6 = 2.8$.
   (Notice naive observational $\mathbb{E}[Y \mid X=1] - \mathbb{E}[Y \mid X=0]$ would be heavily biased upward because $Z=1$ has both higher $X=1$ probability and higher $Y$!)

## Numerical 2: Frontdoor Adjustment (Smoking $X \to$ Tar $M \to$ Cancer $Y$ with Unobserved Gene $U$)
Suppose $P(X=1) = 0.5$, $P(M=1 \mid X=1) = 0.8$, $P(M=1 \mid X=0) = 0.1$, and:
- $P(Y=1 \mid X=1, M=1) = 0.9$, $P(Y=1 \mid X=0, M=1) = 0.6$.
- $P(Y=1 \mid X=1, M=0) = 0.5$, $P(Y=1 \mid X=0, M=0) = 0.1$.
1. Causal effect of $M$ on $Y$ (adjusting for $X$):
   - $P(Y=1 \mid do(M=1)) = 0.5(0.9) + 0.5(0.6) = 0.75$.
   - $P(Y=1 \mid do(M=0)) = 0.5(0.5) + 0.5(0.1) = 0.30$.
2. Chain with $P(M \mid X=1) = [0.2, 0.8]$ and $P(M \mid X=0) = [0.9, 0.1]$:
   - $P(Y=1 \mid do(X=1)) = 0.8(0.75) + 0.2(0.30) = 0.60 + 0.06 = 0.66$.
   - $P(Y=1 \mid do(X=0)) = 0.1(0.75) + 0.9(0.30) = 0.075 + 0.27 = 0.345$.
   - $\text{ATE} = 0.66 - 0.345 = 0.315$.
