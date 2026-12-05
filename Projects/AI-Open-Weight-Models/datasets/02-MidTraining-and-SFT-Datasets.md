# Stages 2 & 3: Mid-Training (Annealing) and Supervised Fine-Tuning (SFT) Datasets

> **Parent:** [LLM Training Datasets](README.md)  
> **Goal:** Bridge raw next-token knowledge to **long-context coherence**, **instruction following**, **step-by-step reasoning**, and **structured tool use**.

---

## 1. Stage 2: Mid-Training / Cooldown (Annealing) Datasets

Before SFT, frontier open-weight models (Llama-3, Qwen-2.5/3, SmolLM2, OLMo-2) run a **cooldown / annealing phase** over the final $5\%\text{--}10\%$ of pretraining tokens while decaying learning rate toward $0$:
- **High-Signal STEM & Textbook Upsampling:** `FineMath-4+`, `MegaMath`, synthetic textbooks (`Cosmopedia`, `Phi-style` curated lessons), and clean `The Stack v2` repositories.
- **Long-Context Extension (`32K -> 128K`):** Datasets like **`ProLong`** and **`Long-Data-Collections`** (long books, multi-file git repositories, full arXiv papers) while raising RoPE base frequency $\theta_{\text{base}}$ from $10{,}000 \to 500{,}000+$ (**ABF — Adjusted Base Frequency**).

---

## 2. Stage 3: Premier Open SFT & Reasoning Datasets Matrix

| Dataset | Maintainer | Scale | Focus & Highlights | License |
| :--- | :--- | :--- | :--- | :--- |
| **`Tulu-3-SFT-Mixture`** | AllenAI (AI2) | **939K** examples | Gold-standard open recipe: persona-driven math, code, safety, non-compliance, general chat | `ODC-By 1.0` |
| **`SmolTalk`** | HuggingFace | **1.1M** examples | Clean synthetic instruction, rewrite, summarization, and Python/math mix (used in SmolLM2) | `Apache 2.0` |
| **`OpenHermes-2.5`** | Nous Research / Teknium | **1.0M** examples | High-diversity GPT-4 distilled STEM, coding, roleplay, and reasoning | `MIT / Apache` |
| **`UltraChat-200k`** | Tsinghua / H4 | **200K** multi-turn | Multi-turn dialogue coherence across 30+ topic areas (Zephyr SFT backbone) | `MIT` |
| **`OpenThoughts-114k` / `OpenR1`** | OpenThoughts / HF | **114K+** traces | Verified `<think>...</think>` long CoT reasoning distilled from DeepSeek-R1 for math, science, code | `Apache 2.0` |
| **`Bespoke-Stratos-17k` / `s1K`** | Bespoke / Stanford | **17K / 1K** traces | Ultra-curated reasoning traces proving **1,000 high-quality examples** can unlock test-time scaling! | `Apache 2.0` |
| **`xlam-function-calling-60k`** | Salesforce | **60K** examples | Verified JSON schema function-calling & parallel tool-use trajectories | `CC-BY 4.0` |
| **`SWE-smith` / `SWE-Gym`** | Princeton / UIUC | **50K+** trajectories | Multi-turn bash/repo-editing trajectories verified against real GitHub pytest suites | `MIT` |
| **`Magpie-Pro-300K`** | UW / AllenAI | **300K** examples | Zero-seed synthetic instruction generation elicited directly from aligned models | `MIT` |

---

## 3. Critical SFT Engineering Rules (Loss Masking & Sequence Packing)

1. **Assistant-Only Loss Masking (`labels = -100` on System/User Tokens):**
   Never train the cross-entropy loss on the user's prompt tokens! Mask `<|system|>` and `<|user|>` tokens with PyTorch's `ignore_index=-100` so gradients **only** update on `<|assistant|>` response tokens (plus `<|eos|>`).
2. **Sequence Packing (Zero Padding Waste):**
   Pack multiple short SFT conversations end-to-end into a single `4096`-token sequence separated by `<|eos|>`, and pass **block-diagonal attention masks** (or `FlexAttention` document IDs / FlashAttention `cu_seqlens`) so Conversation A never leaks into Conversation B!
3. **Why Less Is More (LIMA & s1):**
   1,000 diverse, verified, contamination-free reasoning traces (`s1K`) consistently outperform 500,000 noisy scraped shares because SFT mainly teaches **output format and style**, while knowledge comes from Pretraining!

---

## 4. Python Example: ChatML Loss Masking (`ignore_index = -100`)

```python
def mask_user_tokens_example(tokenizer, user_text: str, assistant_text: str):
    prompt = f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"
    full = prompt + assistant_text + "<|im_end|>"
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    # Mask prompt tokens with -100 so CrossEntropyLoss ignores them!
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}
```
