# Stage 1: LLM Pretraining Datasets & Curation Pipelines

> **Parent:** [LLM Training Datasets](README.md)  
> **Goal:** Build a diverse, deduplicated, high-signal corpus ($1\text{T}\text{--}15\text{T}$ tokens) spanning web text, code, math, science, and multilingual knowledge.

---

## 1. Premier Open Pretraining Datasets Matrix

| Dataset | Maintainer | Size (Tokens / Docs) | Composition & Highlights | License |
| :--- | :--- | :--- | :--- | :--- |
| **`FineWeb`** | HuggingFace | **15T tokens** (96 CommonCrawl dumps) | Cleanest general English web baseline; heuristic + dedup pipeline | `ODC-By 1.0` |
| **`FineWeb-Edu`** | HuggingFace | **1.3T tokens** (5.4T unfiltered pool) | Subset scored $\ge 3/5$ for educational value by Llama-3-70B-distilled classifier; huge MMLU/ARC boost | `ODC-By 1.0` |
| **`DCLM-Baseline`** | Apple / UW / Toyota | **3.8T tokens** (filtered from 240T raw) | Model-based fastText quality filter (`OH-2.5` + `ELI5`); top performance-per-token web corpus | `CC-BY 4.0` |
| **`Dolma` (v1.7)** | AllenAI (AI2) | **3.0T tokens** | Transparent mix: CommonCrawl + GitHub Code + Reddit + Semantic Scholar (peS2o) + Wikipedia + Gutenberg | `ODC-By 1.0` |
| **`Nemotron-CC`** | NVIDIA | **6.3T tokens** | Rewrites low/medium-quality web pages synthetically + preserves high-quality tokens across 99 dumps | NVIDIA Open / CC |
| **`The Stack v2`** | BigCode / ServiceNow | **900B+ tokens** (600+ langs) | Permissively licensed source code + GitHub PRs/issues/Jupyter notebooks | `per-repo` |
| **`FineMath` / `OpenWebMath`** | HuggingFace / Eleuther | **34B / 14.7B tokens** | Math-filtered CommonCrawl preserving LaTeX equations (`FineMath-4+` for step-by-step reasoning) | `ODC-By 1.0` |
| **`peS2o` / `arXiv`** | AI2 / RedPajama | **~40B tokens** | Academic papers, STEM proofs, and LaTeX source | `ODC-By` / `arXiv` |
| **`FineWeb2` / `CulturaX`** | HuggingFace / UPenn | **5T+ / 6.3T tokens** | Multilingual web corpora across 100–1,000+ languages | `ODC-By 1.0` |

---

## 2. Production Pretraining Curation Pipeline (How `FineWeb` / `DCLM` Are Built)

```mermaid
flowchart LR
    CC["Raw CommonCrawl WARC"] --> Ext["Trafilatura Text Extraction"]
    Ext --> Lang["FastText Language ID (p > 0.65)"]
    Lang --> Heur["Heuristic Filters (Gopher/C4: repetition, symbol ratio, word len)"]
    Heur --> Dedup["Exact + MinHashLSH Fuzzy Dedup (Jaccard > 0.8)"]
    Dedup --> Clf["Model-Based Quality Classifier (FineWeb-Edu / DCLM fastText)"]
    Clf --> PII["PII Scrubbing (Emails, IPs, SSNs) & Benchmark Decontamination"]
```

### Key Curation Principles
1. **Deduplication Matters More Than Raw Size:** Repeated boilerplate (navigation bars, cookie banners, spam templates) causes **memorization** and wastes compute. Production pipelines run:
   - **URL + Exact Hash Dedup** (SHA-256 per document/line)
   - **MinHash + LSH Fuzzy Dedup** (typically 5-grams, 112–128 permutations, Jaccard similarity threshold $0.7\text{--}0.8$).
2. **Classifier-Based Filtering (`FineWeb-Edu`, `DCLM`):** Heuristic rules alone miss "SEO spam that looks grammatical." Training a lightweight **FastText** or **DeBERTa** classifier on synthetic LLM educational ratings (`0..5`) doubles downstream MMLU/GSM8K learning efficiency per FLOP!
3. **Domain Mixing & `DoReMi` / `RegMix`:** Never train on 100% web crawl—a typical frontier pretraining mix is ~60–70% curated web, ~15–20% code, ~5–10% math/science, ~5–10% books/encyclopedias/multilingual.
4. **Decontamination:** Remove $n$-gram overlaps ($8$-gram to $13$-gram) against evaluation benchmarks (`MMLU`, `GSM8K`, `MATH`, `HumanEval`, `GPQA`) so validation metrics remain honest.

---

## 3. Streaming a Pretraining Dataset in Python (`datasets` + Packing)

```python
from datasets import load_dataset

# Stream FineWeb-Edu without downloading 1.3T tokens to local disk!
ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
for i, sample in enumerate(ds):
    if i == 0:
        print("Score:", sample["score"], "Tokens approx:", len(sample["text"]) // 4)
        break
```
