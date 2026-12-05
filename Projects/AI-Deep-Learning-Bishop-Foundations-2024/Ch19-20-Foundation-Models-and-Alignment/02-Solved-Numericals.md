# Chapters 19–20: Solved Numericals

## Numerical 1: LoRA Parameter Savings
Consider a Transformer projection $\mathbf{W}_0 \in \mathbb{R}^{4096 \times 4096}$ adapted with rank $r = 16$:
- Full fine-tuning parameters: $4096 \times 4096 = 16,777,216$.
- LoRA parameters ($\mathbf{A} \in \mathbb{R}^{16 \times 4096}$, $\mathbf{B} \in \mathbb{R}^{4096 \times 16}$): $2 \times 16 \times 4096 = 131,072$.
- Ratio: $\frac{131,072}{16,777,216} = \frac{1}{128} = 0.78125\%$ (a $128\times$ reduction in trainable parameters).

## Numerical 2: Bradley-Terry Reward Loss & DPO Loss
Suppose for a prompt $x$ and temperature $\beta = 0.1$:
- Log-ratio for winning response: $\ln \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} = -1.2 - (-2.0) = +0.8$.
- Log-ratio for losing response: $\ln \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)} = -2.5 - (-1.5) = -1.0$.
- Implicit reward margin: $\Delta = \beta(0.8 - (-1.0)) = 0.1(1.8) = 0.18$.
- DPO loss: $-\ln \sigma(0.18) = -\ln(0.54488) = 0.60719$.

## Numerical 3: Group Relative Advantage (GRPO-style Normalization)
For a prompt $x$, suppose we sample $G = 4$ completions with verifier rewards $\mathbf{r} = [1.0, 0.0, 1.0, 0.0]$:
- Mean $\bar{r} = 0.5$, std $\sigma_r = 0.5$.
- Group-normalized advantages: $A_i = \frac{r_i - \bar{r}}{\sigma_r} = [+1.0, -1.0, +1.0, -1.0]$ — no critic network required!
