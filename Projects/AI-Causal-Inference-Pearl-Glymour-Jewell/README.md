# Causal Inference in Statistics: A Primer — Judea Pearl, Madelyn Glymour & Nicholas P. Jewell

A beginner-first, mathematically complete companion to **Pearl, Glymour & Jewell** (Wiley, 2016) plus modern Causal ML & $do$-calculus extensions, bridging correlation-based statistics to interventional and counterfactual reasoning.

---

## Prerequisites & Knowledge-Base Cross-Links

| Prerequisite / Companion | Where It Connects |
|---|---|
| [Probability — Blitzstein & Hwang](../AI-Probability-Blitzstein-Hwang-Stat110/README.md) | Conditional probability, Bayes' rule, Simpson's paradox, independence |
| [Statistics — Larry Wasserman](../AI-Statistics-Wasserman-All-of-Statistics/README.md) | Confounding, regression, estimators, hypothesis testing |
| [Statistical Learning — Hastie & Tibshirani](../AI-Statistical-Learning-Hastie-Tibshirani-ESL/README.md) | Double Machine Learning, CATE estimation |
| [Reinforcement Learning — Sutton & Barto](../AI-Reinforcement-Learning-Sutton-and-Barto/README.md) | Off-policy evaluation, counterfactual credit assignment |
| [Deep Learning — Goodfellow et al.](../AI-Deep-Learning-Goodfellow-Bengio-Courville/README.md) | Directed graphical models, d-separation, explaining away |

---

## Module Roadmap

| # | Sub-Module | Coverage | Core Topics | Lab |
|---|---|---|---|---|
| 01 | [Probability, Graphs & Simpson's Paradox](Ch01-Probability-Graphs-and-Simpsons-Paradox/01-Chapter-Notes.md) | Ch 1 | Ladder of Causation, Simpson's paradox, SCMs, DAGs, chains/forks/colliders | [ch01_simpson_scm.py](Ch01-Probability-Graphs-and-Simpsons-Paradox/ch01_simpson_scm.py) |
| 02 | [d-Separation & Graphical Models](Ch02-d-Separation-and-Graphical-Models/01-Chapter-Notes.md) | Ch 2 | Path blocking, collider conditioning bias, Berkson's paradox, d-separation | [ch02_d_separation.py](Ch02-d-Separation-and-Graphical-Models/ch02_d_separation.py) |
| 03 | [Interventions, Backdoor & Frontdoor](Ch03-Interventions-Backdoor-and-Frontdoor/01-Chapter-Notes.md) | Ch 3 | $do(X=x)$, mutilated graphs, Backdoor Criterion, Frontdoor Criterion, IPW | [ch03_backdoor_frontdoor.py](Ch03-Interventions-Backdoor-and-Frontdoor/ch03_backdoor_frontdoor.py) |
| 04 | [Counterfactuals & Mediation](Ch04-Counterfactuals-and-Mediation/01-Chapter-Notes.md) | Ch 4 | Abduction–Action–Prediction, ETT, Natural Direct/Indirect Effects (NDE/NIE) | [ch04_counterfactuals.py](Ch04-Counterfactuals-and-Mediation/ch04_counterfactuals.py) |
| 05 | [Causal ML, IV & Do-Calculus](Ch05-Causal-ML-IV-and-Do-Calculus/01-Chapter-Notes.md) | Beyond | Instrumental Variables (2SLS), 3 Rules of $do$-Calculus, Double ML | [ch05_iv_dml.py](Ch05-Causal-ML-IV-and-Do-Calculus/ch05_iv_dml.py) |
