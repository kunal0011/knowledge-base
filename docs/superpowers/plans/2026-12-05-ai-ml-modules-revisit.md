# AI/ML Book & Course Modules Revisit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Audit all 25 AI/ML, Math/Stats, Production AI, and NPTEL modules under `Projects/` (~455 `.md` files), validate a standardized chapter/reference template on one pilot module, and roll out upgrades wave-by-wave with verified links, Mermaid diagrams, and prose quality.

**Architecture:** Three-phase execution: (1) automated read-only Python audit + `writing-guidelines` prose spot-check producing a scored gap matrix (`docs/superpowers/specs/2026-12-05-ai-ml-audit-report.md`); (2) lock the Textbook Chapter Template and Adapted Reference Template on one Tier 1 pilot module with fresh-reader verification; (3) four parallelized Tier waves (Core 8 Books → Math/Stats/Info Theory + `AI-Math` → Production AI/Systems → NPTEL) with link/Mermaid verification and a brief user sign-off after each wave.

**Tech Stack:** Python 3 (audit & link/Mermaid verification script), GitHub-Flavored Markdown, Mermaid diagrams, KaTeX LaTeX math, `doc-coauthoring`, `writing-guidelines`, `superpowers:dispatching-parallel-agents`.

**Spec:** [2026-12-05-ai-ml-modules-revisit-design.md](file:///Users/kunalkumar/Desktop/knowledge-base/docs/superpowers/specs/2026-12-05-ai-ml-modules-revisit-design.md)

## Global Constraints

- Scope is strictly the 25 AI/ML-related modules under `Projects/` (`AI-Data-and-AI-Frameworks` and non-AI/ML systems modules are excluded).
- Preserve existing folder/chapter groupings (`Ch01-04-.../01-Chapter-Notes.md` + `02-Solved-Numericals.md`) and existing `.py` lab scripts; apply the 7-section chapter template to `01-Chapter-Notes.md` and standalone chapter files, keeping `02-Solved-Numericals.md` intact.
- Catalog (`AI-Open-Weight-Models`) and large-curriculum (`AI-Math`, 128 `.md` files) modules use the Adapted Reference/Curriculum Template rather than forcing the 7-section textbook template onto every file.
- Format: GitHub-Flavored Markdown with Mermaid diagrams (`flowchart`, `sequenceDiagram`, `stateDiagram-v2`, etc.) and KaTeX-compatible LaTeX math (`$...$`, `$$...$$`).
- Only cite real theorems, papers, architectures, and verified repository file paths.
- Pause for user sign-off after Phase 1 (audit & stub disposition), Phase 2 (pilot), and each Phase 3 wave (Waves 1–4).

## Review Focus

- **Broken relative links across prerequisite modules & `.py` labs:** Upgrading `README.md` or chapter files must not leave dead `../Module/README.md` or lab links; verified by an automated relative-link checker on every wave.
- **Unclosed or invalid Mermaid / LaTeX blocks:** Adding Mermaid diagrams and multi-line `$$...$$` math can break GitHub/KaTeX rendering if fences or `$` delimiters are unbalanced; verified by a fenced-block & delimiter sanity check.
- **Overwriting `02-Solved-Numericals.md` or `.py` labs:** Automated or subagent edits must skip `02-Solved-Numericals.md` and `.py` files unless fixing a broken link; enforced in task file filters.
- **Empty/stub module handling (`AI-Information-Theory-Cover-and-Source-Coding`, `AI-NPTEL-Deep-Learning-IITM-IISc`):** Stubs must not be silently deleted or left empty without explicit user disposition in Phase 1.
- **Inconsistent `AI-Math` / `AI-Open-Weight-Models` formatting:** Applying the 7-section textbook template to a 128-file curriculum or model catalog would break navigation; enforced by separate template selection in Phase 2/3.

---

### Task 1: Build & Run the Read-Only AI/ML Module Audit Script (Phase 1)

**Files:**
- Create: `scratch/audit_ai_ml_modules.py` (in artifact scratch dir `/Users/kunalkumar/.gemini/antigravity/brain/46f78848-723c-44a8-adab-35d46478ee8e/scratch/audit_ai_ml_modules.py`, keeping repo clean)
- Test/Run: CLI execution against `/Users/kunalkumar/Desktop/knowledge-base/Projects`
- Output: `/Users/kunalkumar/.gemini/antigravity/brain/46f78848-723c-44a8-adab-35d46478ee8e/scratch/audit_results.json`

**Interfaces:**
- Produces: `audit_results.json` containing per-module metrics for all 25 modules: `tier`, `module_name`, `md_count`, `chapter_notes_count`, `numericals_count`, `py_lab_count`, `has_readme`, `avg_lines_per_note`, `mermaid_block_count`, `prev_next_link_count`, `broken_relative_links` (list of `{file, link}`).

- [ ] **Step 1: Write `audit_ai_ml_modules.py`**

Implement `audit_modules(projects_root: Path) -> dict` that iterates over the exact 25 module names from the spec, classifies each `.md` file (`README.md`, `02-Solved-Numericals.md`, vs. chapter/content `.md`), counts lines, ` ```mermaid ` blocks, `Prev`/`Next` navigation links, `.py` files, and validates all relative markdown links `[text](relative_path)` (stripping `#anchor`) against disk existence.

- [ ] **Step 2: Run the audit script and verify JSON output**

Run: `python3 /Users/kunalkumar/.gemini/antigravity/brain/46f78848-723c-44a8-adab-35d46478ee8e/scratch/audit_ai_ml_modules.py`
Expected: Exit `0`, `audit_results.json` written with exactly `25` module entries and non-null metrics.

- [ ] **Step 3: Verify Review Focus edge cases on audit output**

Confirm `AI-Information-Theory-Cover-and-Source-Coding` reports `md_count == 0`, `AI-NPTEL-Deep-Learning-IITM-IISc` reports `md_count == 1`, and `AI-Math` reports `md_count == 128` without crashing on nested directories.

---

### Task 2: Produce Scored Gap Matrix & Stub Recommendation (Phase 1 Gate)

**Files:**
- Create: `docs/superpowers/specs/2026-12-05-ai-ml-audit-report.md`
- Read: `/Users/kunalkumar/.gemini/antigravity/brain/46f78848-723c-44a8-adab-35d46478ee8e/scratch/audit_results.json`

**Interfaces:**
- Consumes: `audit_results.json` from Task 1.
- Produces: `docs/superpowers/specs/2026-12-05-ai-ml-audit-report.md` with per-module 5-dimension scores (Completeness, Depth, Visuals, Navigation/Cross-Links, Prose), broken-link list, recommended Phase 2 pilot module, and stub disposition options for `AI-Information-Theory-Cover-and-Source-Coding` and `AI-NPTEL-Deep-Learning-IITM-IISc`.

- [ ] **Step 1: Spot-check prose quality across 1 sample file per tier**

Apply `.agent/skills/vercel-agent-skills/skills/writing-guidelines/SKILL.md` rules to 4 representative files (one from each tier) and record recurring prose/formatting issues.

- [ ] **Step 2: Write `docs/superpowers/specs/2026-12-05-ai-ml-audit-report.md`**

Include: (a) Tier 1–4 scored tables using exact counts from `audit_results.json`, (b) broken relative links list, (c) recommended pilot module (e.g., `AI-Deep-Learning-Bishop-Foundations-2024` or highest-gap Tier 1 book), and (d) explicit expand-vs-consolidate options for the 2 stub modules.

- [ ] **Step 3: Commit audit report & pause for Phase 1 User Sign-off**

```bash
git add docs/superpowers/specs/2026-12-05-ai-ml-modules-revisit-design.md docs/superpowers/specs/2026-12-05-ai-ml-audit-report.md
git commit -m "docs(ai-ml): add revisit design spec and phase 1 audit report"
```
Stop and ask user to approve stub disposition and pilot module selection.

---

### Task 3: Lock Templates & Execute Single-Module Pilot (Phase 2 Gate)

**Files:**
- Modify: `Projects/<Pilot-Module>/README.md` and its `01-Chapter-Notes.md` (or chapter `.md`) files
- Create/Update: `docs/superpowers/specs/2026-12-05-ai-ml-chapter-templates.md` (documenting both the 7-Section Textbook Chapter Template and the Adapted Reference/Curriculum Template)

**Interfaces:**
- Consumes: Approved pilot module and stub decisions from Task 2.
- Produces: Reusable `2026-12-05-ai-ml-chapter-templates.md` and one fully upgraded pilot module.

- [ ] **Step 1: Write `docs/superpowers/specs/2026-12-05-ai-ml-chapter-templates.md`**

Codify the exact section order, metadata banner, Mermaid diagram requirement, LaTeX conventions, failure-modes section, lab/numericals link block, and Prev/Next footer for both templates.

- [ ] **Step 2: Upgrade the pilot module (`README.md` + all chapter notes)**

Preserve all existing `.py` labs and `02-Solved-Numericals.md` files; upgrade `README.md` (Mermaid roadmap + prerequisites) and every chapter note to the 7-section template.

- [ ] **Step 3: Run `writing-guidelines`, fresh-reader check, and link/Mermaid verification**

Run link + Mermaid/LaTeX verification on `Projects/<Pilot-Module>/` (0 broken relative links, balanced ` ```mermaid ` and `$$` fences) and dispatch a fresh `research` subagent (`doc-coauthoring` Reader Testing) to flag any unclear derivations or missing links.

- [ ] **Step 4: Commit pilot & pause for Phase 2 User Sign-off**

```bash
git add docs/superpowers/specs/2026-12-05-ai-ml-chapter-templates.md Projects/<Pilot-Module>/
git commit -m "docs(ai-ml): finalize chapter templates and complete pilot upgrade"
```
Stop and get user approval on the pilot quality before Wave 1.

---

### Task 4: Phase 3 — Wave 1: Tier 1 Core AI/ML & LLM Books (7 Remaining Modules)

**Files:**
- Modify: Remaining 7 Tier 1 modules under `Projects/` (excluding the completed pilot)

**Interfaces:**
- Consumes: `2026-12-05-ai-ml-chapter-templates.md` from Task 3.

- [ ] **Step 1: Dispatch parallel subagents (1 per Tier 1 module)**

Each subagent upgrades `README.md` and `01-Chapter-Notes.md` / chapter `.md` files to the Textbook Chapter Template while preserving `.py` labs and `02-Solved-Numericals.md`.

- [ ] **Step 2: Verify links, Mermaid fences, and LaTeX balance across all Tier 1 modules**

Run the verification script across all 8 Tier 1 directories; fix any broken relative links or unbalanced fences.

- [ ] **Step 3: Commit Wave 1 & pause for Wave 1 User Sign-off**

```bash
git add Projects/
git commit -m "docs(ai-ml): upgrade Tier 1 core AI/ML book modules (Wave 1)"
```

---

### Task 5: Phase 3 — Wave 2: Tier 2 Math, Stats, Info Theory & `AI-Math`

**Files:**
- Modify: `AI-Linear-Algebra-Gilbert-Strang`, `AI-Mathematics-for-Machine-Learning`, `AI-Convex-Optimization-Boyd-Vandenberghe`, `AI-Probability-Blitzstein-Hwang-Stat110`, `AI-Statistics-Wasserman-All-of-Statistics`, `AI-Information-Theory-Cover-and-Thomas`, `AI-DL-RL-Mathematical-Analysis-Books`, `AI-Math` (Adapted Curriculum Template), plus approved stub resolution for `AI-Information-Theory-Cover-and-Source-Coding`

- [ ] **Step 1: Execute approved stub action for `AI-Information-Theory-Cover-and-Source-Coding`**
- [ ] **Step 2: Dispatch parallel subagents per Tier 2 module (using Adapted Template for `AI-Math`)**
- [ ] **Step 3: Verify links, Mermaid fences, and LaTeX balance across Tier 2**
- [ ] **Step 4: Commit Wave 2 & pause for Wave 2 User Sign-off**

---

### Task 6: Phase 3 — Wave 3: Tier 3 Production AI/ML & Systems (4 Modules)

**Files:**
- Modify: `AI-Multimodal-Deep-Learning-and-Production-MLLM-Systems`, `AI-Open-Weight-Models` (Adapted Reference Template), `AI-PyTorch-and-JAX-Zero-to-Production`, `AI-GPU-TPU-Architecture-and-Distributed-LLM-Training`

- [ ] **Step 1: Dispatch parallel subagents per Tier 3 module**
- [ ] **Step 2: Verify links, Mermaid fences, and LaTeX balance across Tier 3**
- [ ] **Step 3: Commit Wave 3 & pause for Wave 3 User Sign-off**

---

### Task 7: Phase 3 — Wave 4: Tier 4 NPTEL Courses & Root Index Sync (4 Modules)

**Files:**
- Modify: `AI-NPTEL-Deep-Learning-IITM-Khapra`, `AI-NPTEL-Mathematics-for-ML-IISc-Prathosh`, `AI-NPTEL-Reinforcement-Learning-IITM-IISc`, plus approved stub resolution for `AI-NPTEL-Deep-Learning-IITM-IISc`
- Modify (if titles/counts changed): `README.md`, `INDEX.md`

- [ ] **Step 1: Execute approved stub action for `AI-NPTEL-Deep-Learning-IITM-IISc`**
- [ ] **Step 2: Dispatch parallel subagents per Tier 4 module**
- [ ] **Step 3: Re-run `audit_ai_ml_modules.py` across all 25 modules & update root `README.md` if needed**

Expected: `0` broken relative links across all 25 modules, 100% `README.md` coverage, and target Mermaid/template compliance.

- [ ] **Step 4: Commit Wave 4 & final verification report**

```bash
git add Projects/ README.md
git commit -m "docs(ai-ml): complete Tier 4 NPTEL modules and root index sync (Wave 4)"
```
