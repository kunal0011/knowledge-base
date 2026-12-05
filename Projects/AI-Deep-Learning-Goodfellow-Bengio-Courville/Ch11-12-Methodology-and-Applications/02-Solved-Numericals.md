# Chapters 11–12: Solved Numericals

## Numerical 1: Precision, Recall, $F_1$ vs. Accuracy on Imbalanced Data
Suppose $1000$ medical scans have $20$ positives and $980$ negatives. A detector outputs $TP = 15$, $FP = 5$, $FN = 5$, $TN = 975$:
- Accuracy $= \frac{15 + 975}{1000} = 99.0\%$ (note: predicting all-negative also gets $98.0\%$!).
- Precision $P = \frac{15}{15 + 5} = 0.75$.
- Recall $R = \frac{15}{15 + 5} = 0.75$.
- $F_1 = \frac{2(0.75)(0.75)}{0.75 + 0.75} = 0.75$.

## Numerical 2: Hierarchical Softmax Compute Speedup
For $|V| = 131{,}072 = 2^{17}$ words and hidden dim $d = 512$:
- Full softmax dot products per token: $131{,}072$.
- Balanced binary-tree Hierarchical Softmax dot products per token: $\log_2(131{,}072) = 17$.
- Speedup factor: $\frac{131{,}072}{17} \approx 7{,}710\times$ fewer output-layer dot products!
