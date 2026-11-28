#!/usr/bin/env python3
"""
QA & Content Governance Validator for Projects/ai_math.

Checks:
1. Index vs. disk chapter count synchronization (00_index_and_tracker.md, README.md).
2. Broken relative markdown links (excluding fenced code blocks & LaTeX math).
3. Balanced $$ display-math delimiters.
4. Pedagogical structure consistency (H2 Part 1-8 vs numbered, nav links, summaries, etc.).
5. Python syntax & test/assertion presence across all code/*.py files.
   Pass --run-code to execute all companion scripts.
"""

import argparse
import ast
import glob
import os
import re
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def strip_code_and_math(text: str) -> str:
    """Remove fenced code blocks, inline code, and LaTeX math before link scanning."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`\n]+`", "", text)
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.S)
    text = re.sub(r"\$[^$\n]+\$", "", text)
    return text


def check_index_sync(dirs: list[str]) -> list[str]:
    """Verify chapter counts in 00_index_and_tracker.md and README.md match disk."""
    errors = []
    disk_counts = {}
    for d in dirs:
        mod_num = d.split("_")[0]
        disk_counts[mod_num] = len(glob.glob(os.path.join(BASE_DIR, d, "[0-9]*.md")))

    for idx_name in ("00_index_and_tracker.md", "README.md"):
        idx_path = os.path.join(BASE_DIR, idx_name)
        if not os.path.exists(idx_path):
            errors.append(f"Missing index file: {idx_name}")
            continue
        with open(idx_path, "r", encoding="utf-8") as f:
            txt = f.read()
        for m in re.finditer(r"\*\*Module\s+(\d+)\*\*.*?\|\s*(\d+)\s+Chapters\s*\|", txt):
            mod_num, declared = m.group(1).zfill(2), int(m.group(2))
            actual = disk_counts.get(mod_num)
            if actual is None:
                errors.append(f"{idx_name}: Module {mod_num} not found on disk")
            elif declared != actual:
                errors.append(
                    f"{idx_name}: Module {mod_num} declares {declared} Chapters, "
                    f"but {actual} .md files exist on disk"
                )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate ai_math course content and code.")
    parser.add_argument("--run-code", action="store_true", help="Execute all companion Python scripts.")
    args = parser.parse_args()

    dirs = sorted(
        d for d in os.listdir(BASE_DIR)
        if os.path.isdir(os.path.join(BASE_DIR, d)) and re.match(r"^\d{2}_", d)
    )

    index_errors = check_index_sync(dirs)
    broken_links = []
    odd_latex = []
    py_syntax_errors = []
    py_no_asserts = []
    py_runtime_errors = []

    stats = {
        "chapters": 0,
        "scripts": 0,
        "part_h2": 0,
        "numbered_h2": 0,
        "has_nav": 0,
        "has_prereq": 0,
        "has_summary": 0,
        "has_callout": 0,
        "has_mermaid": 0,
    }

    for d in dirs:
        mds = sorted(glob.glob(os.path.join(BASE_DIR, d, "[0-9]*.md")))
        pys = sorted(glob.glob(os.path.join(BASE_DIR, d, "code", "*.py")))
        stats["chapters"] += len(mds)
        stats["scripts"] += len(pys)

        for md in mds:
            rel = os.path.relpath(md, BASE_DIR)
            with open(md, "r", encoding="utf-8") as f:
                txt = f.read()

            if len(re.findall(r"(?<!\\)\$\$", txt)) % 2 != 0:
                odd_latex.append(rel)

            cleaned = strip_code_and_math(txt)
            for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", cleaned):
                target = m.group(1).split("#")[0].strip()
                if not target or target.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = os.path.normpath(os.path.join(os.path.dirname(md), target))
                if not os.path.exists(resolved):
                    broken_links.append((rel, m.group(1)))

            if len(re.findall(r"^##\s+Part\s+\d+", txt, re.M)) >= 8:
                stats["part_h2"] += 1
            elif len(re.findall(r"^##\s+\d+\.", txt, re.M)) >= 8:
                stats["numbered_h2"] += 1

            if "Next" in txt or "Previous" in txt or "00_index_and_tracker" in txt:
                stats["has_nav"] += 1
            if "Prerequisite" in txt:
                stats["has_prereq"] += 1
            if any(k in txt for k in ("TL;DR", "Summary", "Takeaway", "Cheatsheet")):
                stats["has_summary"] += 1
            if any(k in txt for k in ("[!NOTE]", "[!IMPORTANT]", "[!TIP]", "[!WARNING]")):
                stats["has_callout"] += 1
            if "```mermaid" in txt:
                stats["has_mermaid"] += 1

        for py in pys:
            rel = os.path.relpath(py, BASE_DIR)
            with open(py, "r", encoding="utf-8") as f:
                src = f.read()
            try:
                ast.parse(src)
            except SyntaxError as e:
                py_syntax_errors.append((rel, str(e)))
                continue
            if not any(k in src for k in ("assert", "unittest", "pytest")):
                py_no_asserts.append(rel)
            if args.run_code:
                res = subprocess.run(
                    [sys.executable, py],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if res.returncode != 0:
                    py_runtime_errors.append((rel, res.stderr.strip().splitlines()[-1] if res.stderr else "non-zero exit"))

    print(f"=== ai_math QA Report ({stats['chapters']} chapters, {stats['scripts']} scripts) ===")
    print(f"Index sync errors   : {len(index_errors)}")
    for e in index_errors:
        print(f"  - {e}")
    print(f"Broken links        : {len(broken_links)}")
    for rel, target in broken_links:
        print(f"  - {rel} -> {target}")
    print(f"Unbalanced $$ math  : {len(odd_latex)}")
    print(f"Python syntax errors: {len(py_syntax_errors)}")
    print(f"Python missing tests: {len(py_no_asserts)}")
    if args.run_code:
        print(f"Python runtime fails: {len(py_runtime_errors)}")
        for rel, err in py_runtime_errors:
            print(f"  - {rel}: {err}")

    print("\n--- Pedagogical & Formatting Coverage ---")
    c = stats["chapters"]
    print(f"H2 style (Part N / Numbered): {stats['part_h2']}/{c} vs {stats['numbered_h2']}/{c}")
    print(f"Navigation links            : {stats['has_nav']}/{c}")
    print(f"Prerequisites block         : {stats['has_prereq']}/{c}")
    print(f"Summary / Checklist         : {stats['has_summary']}/{c}")
    print(f"GitHub callout blocks       : {stats['has_callout']}/{c}")
    print(f"Mermaid diagrams            : {stats['has_mermaid']}/{c}")

    has_hard_errors = bool(index_errors or broken_links or odd_latex or py_syntax_errors or py_runtime_errors)
    return 1 if has_hard_errors else 0


if __name__ == "__main__":
    sys.exit(main())
