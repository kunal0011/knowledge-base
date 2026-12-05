# Chapter 19: Enterprise AI Marketplace — Deep Explainability Guide

> **Companion Links:**
> - **Chapter Hub:** [`README.md`](README.md)
> - **Architectural Blueprint:** [`01-Architectural-Blueprint.md`](01-Architectural-Blueprint.md)
> - **Interview Playbook:** [`02-Interactive-Interview-Playbook.md`](02-Interactive-Interview-Playbook.md)
> - **Runnable Code Lab:** [`ai_marketplace_engine.py`](ai_marketplace_engine.py)

---

## 1. Key Technology Showdowns ("Why X over Y?")

### Showdown 1: OCI Registry (Container-Style) vs. Pure Git-Repo Registry
- **Pure Git Registry (e.g., Homebrew taps / raw GitHub URLs):** Easy to start, but breaks down at enterprise scale: no native binary/MCP wheel distribution, slow `git clone` for large orgs, weak per-version cryptographic attestation, and painful air-gapped mirroring.
- **OCI Registry (ORAS / Artifact Manifests):** Natively supports **content-addressable SHA-256 layers**, **immutable tags**, **Sigstore/Cosign signatures + SBOM attachments**, **CDN edge caching**, and **standard enterprise mirroring** (JFrog Artifactory, AWS ECR, Harbor already speak OCI!).

### Showdown 2: Client Adapter Transpiler vs. Lowest-Common-Denominator Spec
- **Lowest-Common-Denominator:** Restricting all skills to plain Markdown loses rich features (Antigravity sidecars, Claude Code tool hooks, Cursor file-glob scoping).
- **Canonical IR + Client Adapters:** Preserves full expressiveness in `marketplace.yaml`, compiles cleanly to each client's native format (`agy`, `claude-code`, `copilot`, `cursor`), and surfaces explicit **capability downgrade warnings** when a target client lacks a feature.

### Showdown 3: Static Scanning Only vs. Static + Dynamic MicroVM Verification
- Malicious MCP servers can obfuscate payloads (`base64` decode + `eval`, dynamic `importlib`, or delayed HTTP exfiltration) that bypass static regexes. Combining **fast L1 static AST/prompt-injection checks** with **L2 microVM execution tracing** (capturing syscalls and egress attempts) catches both text-level prompt injections and runtime exfiltration.
