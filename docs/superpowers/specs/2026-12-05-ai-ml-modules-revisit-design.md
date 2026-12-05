# Design Specification: AI/ML Book & Course Modules Revisit (`Projects/`)

**Date:** 2026-12-05
**Status:** Approved
**Target Scope:** 25 AI/ML, Math/Stats, Production AI, and NPTEL modules under `Projects/` (~455 `.md` files)

---

## 1. Intent & Why

Revisit, audit, and systematically upgrade all AI/ML-related technical book and course modules in `/Users/kunalkumar/Desktop/knowledge-base/Projects/` so they match the structural rigor, visual clarity, and prose quality of the repository's newer modules (such as `Projects/Database-Internals/` and `Projects/Database-PostgreSQL-Internals/`).

Today, the AI/ML modules vary widely in depth and completeness:
- Some chapters are concise 35–40 line summaries (e.g., `Projects/AI-Deep-Learning-Bishop-Foundations-2024/Ch01-04-Deep-Learning-Foundations-and-Linear/01-Chapter-Notes.md`) without Mermaid diagrams, invariants/failure modes, or Prev/Next navigation.
- At least two folders are empty or near-empty stubs (`Projects/AI-Information-Theory-Cover-and-Source-Coding/` has `0` `.md` files; `Projects/AI-NPTEL-Deep-Learning-IITM-IISc/` has `1` `.md` file).
- Prose, `README.md` roadmaps, and cross-links across prerequisites have not been systematically audited against writing guidelines or reader-tested.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Complete Inventory & Gap Audit (Phase 1):** Audit all 25 AI/ML modules across four tiers to measure completeness, technical depth, visual/Mermaid coverage, cross-link integrity, and prose quality.
2. **Standardized Chapter & Module Template (Phase 2):** Define a repeatable template for AI/ML book/course modules (incorporating `doc-coauthoring` structure/reader-testing and `writing-guidelines` prose rules) and validate it on one pilot module before scaling.
3. **Tiered Upgrade Rollout (Phase 3):** Upgrade modules in priority order by tier using parallel subagents per module/book, resolving stubs/empty folders (`AI-Information-Theory-Cover-and-Source-Coding`, `AI-NPTEL-Deep-Learning-IITM-IISc`) and broken relative links.
4. **Preserve Existing Strengths:** Keep existing valid LaTeX derivations, "Beginner Intuition" / "Step-by-Step Trivial Details" explanations, and working Python labs (`*.py`) intact while enriching structure, visuals, and rigor.

### Non-Goals
- **Not Rewriting Working Python Labs From Scratch:** Existing `.py` lab scripts are preserved and linked; only broken references or missing lab pointers in `README.md` are flagged/fixed unless a module explicitly lacks labs where its roadmap promises them.
- **Not Touching Non-AI/ML Systems Modules:** Folders outside the 25 AI/ML-related modules (e.g., `Database-Internals`, `Database-PostgreSQL-Internals`, `Systems-Operating-System`, `Systems-K8s`, `Production-iOS-Development-Swift-and-SwiftUI`, and `AI-Data-and-AI-Frameworks`) are out of scope.
- **No External `knowledge-work` Plugin Dependency:** No plugin/skill named `knowledge-work` is installed; the workflow uses `superpowers:writing-plans`, `.agent/skills/anthropics-skills/skills/doc-coauthoring`, `.agent/skills/vercel-agent-skills/skills/writing-guidelines`, and `.agent/skills/mattpocock-skills/.agents/writing-docs.md`.

### Anti-Goals
- **Blind Bulk Rewriting Before Auditing:** Rewriting ~455 `.md` files without first scoring what is already strong vs. thin/broken would waste effort and risk degrading good existing derivations.
- **Superficial Formatting-Only Edits:** Adding headers without fixing thin technical explanations, missing failure modes/edge cases, or broken cross-links.
- **Inconsistent Templates Across Tiers:** Every upgraded module must follow one coherent `README.md` + chapter layout.

---

## 3. Constraints

- **Workspace:** `/Users/kunalkumar/Desktop/knowledge-base`
- **Format:** GitHub-Flavored Markdown (`.md`) with Mermaid diagrams (`flowchart`, `sequenceDiagram`, `stateDiagram-v2`, etc.) and KaTeX-compatible LaTeX math (`$...$`, `$$...$$`).
- **File Granularity & Companion Files:** Preserve existing folder and file groupings (e.g., `Ch01-04-.../01-Chapter-Notes.md` + `02-Solved-Numericals.md`) and existing paths/cross-links; apply the 7-section chapter template to `01-Chapter-Notes.md` (and standalone chapter files) while keeping `02-Solved-Numericals.md` intact as companion problem sets.
- **Non-Book & Large-Curriculum Adaptation:** Catalog modules (`AI-Open-Weight-Models`) and the 128-file `AI-Math` curriculum use an adapted reference/curriculum template (preserving their existing layout while adding Mermaid overviews, cross-links, and prose polish) rather than forcing the 7-section textbook-chapter template onto every file.
- **Writing & Review Standards:**
  - Use `doc-coauthoring` principles (clear audience/impact, structured sections, fresh-reader verification) and `writing-guidelines` rules for prose clarity.
  - Only cite real theorems, papers, architectures, and file paths verified in the repository.
- **Scope Inventory (25 Modules in 4 Tiers):**
  - **Tier 1 — Core AI/ML & LLM Books (8):**
    `AI-Build-an-LLM-From-Scratch-Raschka`, `AI-Deep-Learning-Bishop-Foundations-2024`, `AI-Deep-Learning-Goodfellow-Bengio-Courville`, `AI-PML-Kevin-Murphy-Vol1-Introduction`, `AI-PML-Kevin-Murphy-Vol2-Advanced`, `AI-Reinforcement-Learning-Sutton-and-Barto`, `AI-Statistical-Learning-Hastie-Tibshirani-ESL`, `AI-Causal-Inference-Pearl-Glymour-Jewell`
  - **Tier 2 — Math, Stats & Information Theory (8):**
    `AI-Linear-Algebra-Gilbert-Strang`, `AI-Mathematics-for-Machine-Learning`, `AI-Convex-Optimization-Boyd-Vandenberghe`, `AI-Probability-Blitzstein-Hwang-Stat110`, `AI-Statistics-Wasserman-All-of-Statistics`, `AI-Information-Theory-Cover-and-Thomas`, `AI-Information-Theory-Cover-and-Source-Coding` (stub), `AI-DL-RL-Mathematical-Analysis-Books`, plus `AI-Math` (128 `.md` files — treated as a dedicated sub-audit within Tier 2)
  - **Tier 3 — Production AI/ML & Systems (4):**
    `AI-Multimodal-Deep-Learning-and-Production-MLLM-Systems`, `AI-Open-Weight-Models`, `AI-PyTorch-and-JAX-Zero-to-Production`, `AI-GPU-TPU-Architecture-and-Distributed-LLM-Training`
  - **Tier 4 — NPTEL Courses (4):**
    `AI-NPTEL-Deep-Learning-IITM-IISc` (stub), `AI-NPTEL-Deep-Learning-IITM-Khapra`, `AI-NPTEL-Mathematics-for-ML-IISc-Prathosh`, `AI-NPTEL-Reinforcement-Learning-IITM-IISc`

*(Note: `AI-Math` is counted separately above; total is 25 folders.)*

---

## 4. Approaches Considered

1. **Approach A — Phased Audit-First, Then Upgrade by Tier (Selected)**
   - **Phase 1:** Read-only audit across all 25 modules producing a scored gap matrix (completeness, depth, Mermaid/visuals, cross-links, prose).
   - **Phase 2:** Lock the target chapter template and pilot it on one core book module.
   - **Phase 3:** Roll out upgrades tier-by-tier (Tier 1 → Tier 2 → Tier 3 → Tier 4) with parallel subagents per book and a fresh-reader/writing-guidelines verification pass.
   - *Trade-off:* Adds an upfront audit and pilot checkpoint, but prevents applying the wrong template across ~455 files.

2. **Approach B — Core 8 Books Deep-Dive Only**
   - Upgrade only Tier 1 (8 core AI/ML books) and leave Math, Systems, NPTEL, and empty stubs untouched.
   - *Trade-off:* Faster, but leaves broken/empty modules (`AI-Information-Theory-Cover-and-Source-Coding`, `AI-NPTEL-Deep-Learning-IITM-IISc`) unresolved.

3. **Approach C — Structural & Prose Polish Pass Only**
   - Standardize `README.md`, cross-links, and prose across all 25 modules without deepening thin chapter notes.
   - *Trade-off:* Fast, but leaves 35-line chapters shallow.

**Decision:** User selected **Approach A**.

---

## 5. Phased Execution Architecture

### Phase 1: Audit & Gap Matrix
- Inspect every `.md` file and `README.md` across the 25 modules (using a read-only script/subagent pass).
- Score each module on 5 criteria:
  1. **Completeness:** Expected chapters vs. present files (flagging stubs like `AI-Information-Theory-Cover-and-Source-Coding` and `AI-NPTEL-Deep-Learning-IITM-IISc`, and deciding whether stubs should be populated or merged/redirected).
  2. **Technical Depth:** Presence of intuition, formal math/derivations, edge cases/failure modes, and concrete examples.
  3. **Visuals:** Presence of Mermaid diagrams (`flowchart`, `sequenceDiagram`, etc.) and ASCII/tensor-shape diagrams.
  4. **Navigation & Cross-Links:** `README.md` roadmap table, Prev/Next chapter links, and valid relative links to prerequisite modules and `.py` labs.
  5. **Prose & Clarity:** Compliance with `writing-guidelines` (concise active voice, scannable headings, no dead links).
- Output: `docs/superpowers/specs/2026-12-05-ai-ml-audit-report.md` with per-module scores and prioritized upgrade backlog.

### Phase 2: Target Template & Pilot
- Define two standardized templates (adapting `Database-Internals` / `Database-PostgreSQL-Internals` for AI/ML):
  - **Textbook/Course Chapter Template** (for `01-Chapter-Notes.md` and standalone chapter files):
    1. Title & Metadata Banner (Book/Course, Prerequisites, Key Concepts)
    2. Chapter Overview & Mermaid Concept/Architecture Diagram
    3. Beginner Intuition ("Why This Exists")
    4. Core Mathematics & Derivations (step-by-step, with tensor shapes/dimensions where applicable)
    5. Algorithms, Failure Modes & Edge Cases (e.g., numerical stability, vanishing gradients, identifiability, convergence conditions)
    6. Lab / Code Walkthrough Link (preserving existing `.py` labs and `02-Solved-Numericals.md` links)
    7. Summary, Key Takeaways & Prev/Next Links
  - **Adapted Reference/Curriculum Template** (for `AI-Open-Weight-Models` and `AI-Math`): preserves existing folder/index structure while ensuring a Mermaid overview, verified cross-links, Prev/Next navigation, and `writing-guidelines` prose compliance.
- Pilot the Textbook Chapter Template on **one** Tier 1 module (selected from the Phase 1 audit as representative), review with the user, and run a `writing-guidelines` + fresh-reader check.

### Phase 3: Tiered Parallel Rollout
- Execute per-tier implementation plans (`superpowers:writing-plans` → parallel subagents per book module), **pausing for brief user sign-off after each wave**:
  - **Wave 1:** Tier 1 (8 Core AI/ML Books) → *User Wave Sign-off*
  - **Wave 2:** Tier 2 (Math/Stats/Info Theory + `AI-Math` + resolve `AI-Information-Theory-Cover-and-Source-Coding` stub) → *User Wave Sign-off*
  - **Wave 3:** Tier 3 (Production AI/ML & Systems) → *User Wave Sign-off*
  - **Wave 4:** Tier 4 (NPTEL Courses + resolve `AI-NPTEL-Deep-Learning-IITM-IISc` stub) → *Final Sign-off*
- After each wave: verify all relative markdown links, check Mermaid block syntax, and update root `README.md` / `INDEX.md` if module counts or titles changed.

---

## 6. What Is Left to the Builder

- Exact implementation of the Phase 1 read-only audit script (e.g., Python script in `scratch/` or subagent fan-out) to collect line counts, heading counts, Mermaid block counts, and broken relative links across the 25 modules.
- Selection of the Phase 2 pilot module based on Phase 1 findings.
- Recommendation on whether `AI-Information-Theory-Cover-and-Source-Coding` and `AI-NPTEL-Deep-Learning-IITM-IISc` should be expanded or consolidated into `AI-Information-Theory-Cover-and-Thomas` / `AI-NPTEL-Deep-Learning-IITM-Khapra` (flagged for user decision during Phase 1 review).
- Subagent batching strategy and link/Mermaid verification commands per wave.
