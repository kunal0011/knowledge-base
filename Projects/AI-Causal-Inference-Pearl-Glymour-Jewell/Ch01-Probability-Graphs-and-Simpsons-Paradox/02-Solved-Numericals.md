# Chapter 1: Solved Numericals

## Numerical 1: Simpson's Paradox (Drug Recovery Example)
Suppose $700$ patients choose whether to take a drug ($X=1$) or not ($X=0$), confounded by Gender ($Z$):
- **Men ($Z=M$):**
  - Drug ($X=1$): $81 / 87$ recovered $= 93.10\%$.
  - No Drug ($X=0$): $234 / 270$ recovered $= 86.67\%$. (**Drug wins by $+6.44\%$**)
- **Women ($Z=F$):**
  - Drug ($X=1$): $192 / 263$ recovered $= 73.00\%$.
  - No Drug ($X=0$): $55 / 80$ recovered $= 68.75\%$. (**Drug wins by $+4.25\%$**)
- **Combined (ignoring $Z$):**
  - Drug ($X=1$): $(81 + 192) / (87 + 263) = 273 / 350 = 78.00\%$.
  - No Drug ($X=0$): $(234 + 55) / (270 + 80) = 289 / 350 = 82.57\%$. (**No Drug wins by $+4.57\%$!**)

**Causal resolution:** Since Gender $Z$ affects both treatment choice $X$ and recovery $Y$ ($Z \to X, Z \to Y$), $Z$ is a confounder. Stratifying by $Z$ with population weights $P(M) = 357/700 = 0.51$, $P(F) = 343/700 = 0.49$ gives the true causal recovery rates:
- $P(Y=1 \mid do(X=1)) = 0.51(0.93103) + 0.49(0.73004) = 0.83255$ ($83.25\%$).
- $P(Y=1 \mid do(X=0)) = 0.51(0.86667) + 0.49(0.68750) = 0.77888$ ($77.89\%$).
So the drug **helps** by $+5.37\%$!

## Numerical 2: Linear SCM Variance & Correlation
Given $X = U_X$, $Z = 2X + U_Z$, $Y = 3Z + U_Y$ with independent $U_X, U_Z, U_Y \sim \mathcal{N}(0, 1)$:
- $\text{Var}(Z) = 4(1) + 1 = 5$.
- $\text{Cov}(X, Y) = \text{Cov}(X, 3(2X + U_Z) + U_Y) = 6\,\text{Var}(X) = 6$.
- Under intervention $do(Z = 1)$: $Y = 3(1) + U_Y \sim \mathcal{N}(3, 1)$, and $\text{Cov}(X, Y \mid do(Z=1)) = 0$.
