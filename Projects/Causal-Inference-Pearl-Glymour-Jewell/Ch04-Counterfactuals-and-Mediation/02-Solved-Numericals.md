# Chapter 4: Solved Numericals

## Numerical 1: 3-Step Counterfactual in a Linear SCM
Consider SCM: $X = U_X$, $Z = 2X + U_Z$, $Y = X + 3Z + U_Y$.
We observe an individual with $(X, Z, Y) = (1, 4, 15)$.
Question: **What would $Y$ have been had $X$ been $2$ ($Y_{X=2} \mid X=1, Z=4, Y=15$)?**
1. **Abduction:** Solve for $\mathbf{U}$ from observed values:
   - $U_X = X = 1$.
   - $U_Z = Z - 2X = 4 - 2(1) = 2$.
   - $U_Y = Y - X - 3Z = 15 - 1 - 3(4) = 2$.
2. **Action:** Replace $X := 2$ (keeping $U_Z = 2, U_Y = 2$ fixed!).
3. **Prediction:**
   - $Z_{X=2} = 2(2) + U_Z = 4 + 2 = 6$.
   - $Y_{X=2} = 2 + 3(6) + U_Y = 2 + 18 + 2 = 22$.

## Numerical 2: Linear Mediation (NDE & NIE)
In the same SCM $Z = 2X + U_Z$, $Y = X + 3Z + U_Y$ (with $\mathbb{E}[\mathbf{U}] = \mathbf{0}$):
- **Direct effect (NDE):** Holding $Z$ fixed at $Z_0 = U_Z$ and changing $X: 0 \to 1$ changes $Y$ by $+1$.
- **Indirect effect (NIE):** Changing $Z$ from $Z_0 = U_Z$ to $Z_1 = 2 + U_Z$ while holding $X=0$ changes $Y$ by $3 \times 2 = +6$.
- **Total effect:** $\text{NDE} + \text{NIE} = 1 + 6 = +7$.
