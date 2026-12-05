# Build a Large Language Model (From Scratch) — Sebastian Raschka (2024)

A beginner-first, code-and-math companion to **Sebastian Raschka**'s books (*Build a Large Language Model (From Scratch)*, *Build a Reasoning Model (From Scratch)*) and *Ahead of AI* blog (`magazine.sebastianraschka.com`) — covering every step from tokenization, embeddings, positional encodings, attention variants, and MoE to pretraining, LoRA/DoRA/QLoRA, DPO, RLVR, GRPO, and modern open-weight architectures.

---

## Visual Learning Roadmap

```mermaid
flowchart LR
    P["Prerequisites (Linear Algebra, Info Theory, DL, PyTorch)"] --> M1["01: Tokenization & PEs"]
    M1 --> M2["02: Attention & KV-Cache"]
    M2 --> M3["03: GPT, Norms & MoE"]
    M3 --> M4["04: Pretraining & Decoding"]
    M4 --> M5["05: SFT, LoRA/DoRA & DPO"]
    M5 --> M6["06: Reasoning LLMs & GRPO"]
    M6 --> M7["07: Open-Weight Architectures"]
```

---

## Prerequisites & Knowledge-Base Cross-Links

| Prerequisite / Companion | Where It Connects |
|---|---|
| [Linear Algebra — Gilbert Strang](../AI-Linear-Algebra-Gilbert-Strang/README.md) | Matrix multiplications, Q/K/V projections, low-rank LoRA & MLA matrices |
| [Information Theory — Cover & Thomas](../AI-Information-Theory-Cover-and-Thomas/README.md) | Cross-entropy loss, perplexity, KL penalties in alignment |
| [Deep Learning — Bishop & Bishop (2024)](../AI-Deep-Learning-Bishop-Foundations-2024/README.md) | Attention theory, AdamW, LoRA, RLHF & DPO |
| [Deep Learning — Goodfellow et al.](../AI-Deep-Learning-Goodfellow-Bengio-Courville/README.md) | Backpropagation, sequence modeling, Adam, LayerNorm |
| [PyTorch & JAX Zero to Production](../AI-PyTorch-and-JAX-Zero-to-Production/README.md) | GPU tensor ops, mixed precision, distributed training |
| [Open-Weight Models Catalog](../AI-Open-Weight-Models/README.md) | Model selection, deployment & task benchmarks |

---

## Module Roadmap

| # | Sub-Module | Book Chapters | Core Topics | Solved Numericals | Lab |
|---|---|---|---|---|---|
| 01 | [Tokenization, Embeddings & All PEs](Ch01-02-Tokenization-BPE-and-Embeddings/01-Chapter-Notes.md) | Ch 1–2 | Byte-level BPE, Weight-tied/Factorized embeddings, Learned/Sinusoidal/Relative/ALiBi/RoPE, NTK & YaRN | [02-Solved-Numericals.md](Ch01-02-Tokenization-BPE-and-Embeddings/02-Solved-Numericals.md) | [ch01_02_bpe_embed.py](Ch01-02-Tokenization-BPE-and-Embeddings/ch01_02_bpe_embed.py) |
| 02 | [All Attention Variants & KV-Cache](Ch03-Attention-KV-Cache-and-Causal-Masking/01-Chapter-Notes.md) | Ch 3 | Causal/Bidirectional/Cross, MHA/MQA/GQA/MLA, Sliding Window & Sinks, FlashAttention, PagedAttention, Linear Attention | [02-Solved-Numericals.md](Ch03-Attention-KV-Cache-and-Causal-Masking/02-Solved-Numericals.md) | [ch03_attention_kv.py](Ch03-Attention-KV-Cache-and-Causal-Masking/ch03_attention_kv.py) |
| 03 | [GPT Architecture, SwiGLU & MoE](Ch04-GPT-Architecture-LayerNorm-and-GELU/01-Chapter-Notes.md) | Ch 4 | Pre-Norm vs Post-Norm, LayerNorm/RMSNorm, GELU/SwiGLU, Sparse MoE routing, Aux & Aux-Free Load Balancing | [02-Solved-Numericals.md](Ch04-GPT-Architecture-LayerNorm-and-GELU/02-Solved-Numericals.md) | [ch04_gpt_arch.py](Ch04-GPT-Architecture-LayerNorm-and-GELU/ch04_gpt_arch.py) |
| 04 | [Pretraining, Scaling Laws & Decoding](Ch05-Pretraining-CrossEntropy-and-Decoding/01-Chapter-Notes.md) | Ch 5 | Perplexity & BPB, AdamW + cosine warmup, Chinchilla scaling, temperature, top-$k$ & top-$p$ sampling | [02-Solved-Numericals.md](Ch05-Pretraining-CrossEntropy-and-Decoding/02-Solved-Numericals.md) | [ch05_pretrain_decode.py](Ch05-Pretraining-CrossEntropy-and-Decoding/ch05_pretrain_decode.py) |
| 05 | [Fine-Tuning, LoRA/DoRA/QLoRA & DPO](Ch06-07-FineTuning-LoRA-and-DPO-Alignment/01-Chapter-Notes.md) | Ch 6–7 & Blog | Classification & Instruction SFT, prompt loss masking, LoRA/DoRA/QLoRA NF4, DPO gradient derivation | [02-Solved-Numericals.md](Ch06-07-FineTuning-LoRA-and-DPO-Alignment/02-Solved-Numericals.md) | [ch06_07_sft_lora_dpo.py](Ch06-07-FineTuning-LoRA-and-DPO-Alignment/ch06_07_sft_lora_dpo.py) |
| 06 | [Reasoning LLMs, GRPO & Big LLM Comparison](Ch08-Reasoning-LLMs-GRPO-and-Big-Architecture-Comparison/01-Chapter-Notes.md) | Reasoning Book & *Ahead of AI* | Llama 4/DeepSeek-V3/Gemma 3/Qwen3/OLMo 2, QK-Norm, DSA, Self-Consistency, RLVR, GRPO, Distillation | [02-Solved-Numericals.md](Ch08-Reasoning-LLMs-GRPO-and-Big-Architecture-Comparison/02-Solved-Numericals.md) | [ch08_reasoning_grpo.py](Ch08-Reasoning-LLMs-GRPO-and-Big-Architecture-Comparison/ch08_reasoning_grpo.py) |
| 07 | [Open-Weight Model Architectures Deep Dive](Ch09-Open-Weight-Model-Architectures-Deep-Dive/01-Chapter-Notes.md) | *Ahead of AI* Architecture Series | Full layer-by-layer breakdown of GPT-2/3, Llama 3/4 (iRoPE), DeepSeek-V3/R1/V3.2 (MLA+DSA), Gemma 3 (5:1 SWA), OLMo 2 (Post-LN+QK-Norm), Qwen 3, Mixtral | [02-Solved-Numericals.md](Ch09-Open-Weight-Model-Architectures-Deep-Dive/02-Solved-Numericals.md) | [ch09_open_weight_archs.py](Ch09-Open-Weight-Model-Architectures-Deep-Dive/ch09_open_weight_archs.py) |
