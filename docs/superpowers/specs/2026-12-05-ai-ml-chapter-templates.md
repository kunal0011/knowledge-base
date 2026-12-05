# AI/ML Module & Chapter Templates

**Date:** 2026-12-05
**Status:** Active (Phase 2 Pilot Standard)
**Parent Spec:** [2026-12-05-ai-ml-modules-revisit-design.md](file:///Users/kunalkumar/Desktop/knowledge-base/docs/superpowers/specs/2026-12-05-ai-ml-modules-revisit-design.md)

---

## 1. Module `README.md` Standard

Every AI/ML book or course module `README.md` must include:
1. **Title & Concise Scope Summary** (1–2 sentences: book/course, author, and end-to-end scope).
2. **Visual Learning Roadmap** (a Mermaid `flowchart LR` or `flowchart TD` connecting parts/chapters and prerequisites).
3. **Prerequisites & Knowledge-Base Cross-Links Table** (verified relative links `../<Module>/README.md`).
4. **Module Roadmap Table** (sub-module number, link to `01-Chapter-Notes.md` / chapter file, book chapters, core topics, and links to `02-Solved-Numericals.md` and `*.py` lab where present).

---

## 2. Textbook / Course Chapter Template (7-Section Standard)

Applies to `01-Chapter-Notes.md` (and standalone chapter `.md` files in Tier 1, Tier 2 classic books, Tier 3 technical deep-dives, and Tier 4 NPTEL lectures).
**Companion files (`02-Solved-Numericals.md`, `02-Quiz-and-Solutions.md`, `*.py` labs) are preserved intact.**

### Required Sections

1. **Title & Metadata Banner**
   - `# <Chapter/Module Title>`
   - Compact metadata block/table: **Module** (`[README](../README.md)`), **Book/Course Chapters**, **Prerequisites**, **Companion Lab** (`[file.py](file.py)`), **Solved Numericals** (`[02-Solved-Numericals.md](02-Solved-Numericals.md)` if present), and **Key Concepts**.
2. **Chapter Overview & Visual Architecture**
   - 2–4 sentences framing the problem this chapter solves and how it connects to surrounding chapters.
   - At least one **Mermaid diagram** (`flowchart`, `sequenceDiagram`, or `stateDiagram-v2`) with quoted node labels when parentheses/brackets appear (`id["Label (Detail)"]`).
3. **Beginner Intuition ("Why This Exists")**
   - Concrete motivation before formalism: what breaks with simpler approaches, and the core mental model.
4. **Core Mathematics & Derivations**
   - Step-by-step KaTeX derivations (`$...$` inline, `$$...$$` display).
   - **Strict KaTeX / GFM Formatting Rules:**
     - Every display math block `$$` must be on its own `$$\n...\n$$` block with a blank line before and after (never indented `  $$...$$` inside lists without blank lines).
     - Use `\Vert` instead of `\|` for norms and KL divergence (`D_{\text{KL}}(P \Vert Q)`, `\Vert \mathbf{w} \Vert_2^2`) so Markdown parsers and GFM tables never strip the backslash.
     - Use `\mathbf{...}` instead of `\boldsymbol{...}` for bold vectors/symbols so all Markdown/KaTeX/IDE renderers parse them cleanly.
     - Preserve any existing "Step-by-Step Trivial Details" breakdowns.
   - Explicit **tensor/matrix shapes** (e.g., $\mathbf{X} \in \mathbb{R}^{B \times d_{\text{in}}}$) where linear algebra or neural layers appear.
5. **Algorithms, Failure Modes & Edge Cases**
   - Pseudocode or algorithmic steps where relevant.
   - Concrete **failure modes, numerical stability caveats, and edge cases** (e.g., log-sum-exp overflow, vanishing/exploding gradients, rank deficiency, non-identifiability, hyperparameter regimes).
6. **Lab & Companion Walkthrough**
   - Brief guide to what the companion `.py` lab implements/verifies and what `02-Solved-Numericals.md` practices (exact relative links, never inventing files).
7. **Summary, Key Takeaways & Navigation**
   - 3–5 crisp bullet takeaways.
   - **Prev / Index / Next** footer:
     `← [Previous: ...](...) | [Module Index](../README.md) | [Next: ...](...) →`

---

## 3. Adapted Reference / Curriculum Template

Applies to **`AI-Open-Weight-Models`** (reference catalog) and **`AI-Math`** (128-file multi-part curriculum):
- **Preserve existing folder layout, filenames, and existing deep derivations.**
- Ensure every directory `README.md` has a Mermaid overview diagram and verified relative links.
- Ensure every content `.md` file has:
  1. Top metadata/backlink to its section `README.md`.
  2. At least one Mermaid diagram where architecture/pipeline/concept flow aids comprehension.
  3. Consistent `Prev | Index | Next` footer links.
  4. Active, concise prose passing `writing-guidelines` checks and zero broken relative links.
