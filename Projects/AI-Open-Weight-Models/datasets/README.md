# LLM Training Datasets: Pretraining, Mid-Training, SFT, and RL / Alignment

> **Parent Module:** [Open-Weight Models Master Guide](../INDEX.md)  
> **Scope:** Exhaustive production guide to the open datasets, curation pipelines, synthetic recipes, licensing rules, and quality-filtering techniques used across **every stage** of modern LLM training (Pretraining $\to$ Mid-Training $\to$ SFT $\to$ Preference/DPO $\to$ Verifiable RL/GRPO).

---

## End-to-End LLM Data Pipeline Architecture

```mermaid
flowchart LR
    Raw["Raw Web / Code / PDFs / Repos"] -->|"URL/Lang/MinHash Dedup + Classifier Filter"| PT["Stage 1: Pretraining (1T–15T tokens)\nFineWeb-Edu, DCLM, Dolma, Stack v2"]
    PT -->|"Long-Context + STEM Upsampling"| MT["Stage 2: Mid-Training / Annealing\nFineMath, ProLong, Textbook/Code Mix"]
    MT -->|"Chat Templates + Loss Masking (-100)"| SFT["Stage 3: Supervised Fine-Tuning (SFT)\nTulu-3, SmolTalk, OpenThoughts, xLAM"]
    SFT -->|"Chosen vs Rejected Pairs (y_w > y_l)"| DPO["Stage 4a: Preference / DPO / RLHF\nUltraFeedback, HelpSteer2, Tulu-3 Pref"]
    SFT -->|"Verifiable Rewards (Math / Unit Tests)"| RL["Stage 4b: Verifiable RL / GRPO\nOpenR1-Math, Big-Math, TACO, SWE-smith"]
```

---

## Module Contents

| File | Stage Covered | Key Datasets & Techniques |
| :--- | :--- | :--- |
| [**01-Pretraining-Datasets.md**](01-Pretraining-Datasets.md) | **Stage 1: Pretraining** | `FineWeb`, `FineWeb-Edu`, `DCLM-Baseline`, `Dolma`, `Nemotron-CC`, `The Stack v2`, `FineMath`; MinHashLSH dedup, classifier filtering, DoReMi data mixing |
| [**02-MidTraining-and-SFT-Datasets.md**](02-MidTraining-and-SFT-Datasets.md) | **Stage 2 & 3: Mid-Training & SFT** | `ProLong`, `SmolTalk`, `Tulu-3-SFT`, `OpenHermes-2.5`, `OpenThoughts`, `xLAM-function-calling`; chat templates, packing & user-turn loss masking |
| [**03-Preference-and-RL-Datasets.md**](03-Preference-and-RL-Datasets.md) | **Stage 4: Preference (DPO/RLHF) & RL (GRPO)** | `UltraFeedback`, `HelpSteer2`, `OpenR1-Math-220k`, `NuminaMath`, `Big-Math-RL-Verified`, `DeepScaleR`, `TACO`; Bradley-Terry pairs, Rejection Sampling & Verifiable Rewards |

---

## Quick Stage-by-Stage Sizing & Token Budget Cheat Sheet

| Training Stage | Typical Scale | Precision / Format | Primary Optimization Objective | Data Quality Sensitivity |
| :--- | :--- | :--- | :--- | :--- |
| **Pretraining** | $1\text{T}\text{--}15\text{T}$ tokens | `bf16` / `fp8`, packed sequences | Next-Token Prediction (Cross-Entropy) | Medium-High (dedup + domain mix) |
| **Mid-Training / Annealing** | $50\text{B}\text{--}500\text{B}$ tokens | Long context ($32\text{K}\text{--}128\text{K}$) | Next-Token Prediction + RoPE base extension | **Very High** (STEM, code, synthetic textbooks) |
| **SFT** | $100\text{K}\text{--}2\text{M}$ conversations | Multi-turn JSON / ChatML | Masked Cross-Entropy (assistant tokens only) | **Critical** (garbage-in = style/format collapse) |
| **Preference (DPO / ORPO)** | $50\text{K}\text{--}500\text{K}$ pairs | `(prompt, chosen, rejected)` | Bradley-Terry / DPO Margin | **Critical** (on-policy pairs beat stale off-policy) |
| **Verifiable RL (GRPO / PPO)** | $10\text{K}\text{--}500\text{K}$ prompts | `(prompt, ground_truth / unit_tests)` | Policy Gradient + KL penalty ($\beta$) | **Strict** (zero false-positive verifiers!) |
