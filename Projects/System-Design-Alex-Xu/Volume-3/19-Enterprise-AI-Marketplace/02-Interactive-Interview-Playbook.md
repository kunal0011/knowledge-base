# Chapter 19: Enterprise AI Marketplace — Staff/Principal Walkthrough Playbook

> **Companion Links:**
> - **Chapter Hub:** [`README.md`](README.md)
> - **Architectural Blueprint:** [`01-Architectural-Blueprint.md`](01-Architectural-Blueprint.md)
> - **Deep Explainability:** [`03-Deep-Explainability-Guide.md`](03-Deep-Explainability-Guide.md)
> - **Runnable Code Lab:** [`ai_marketplace_engine.py`](ai_marketplace_engine.py)

---

## 1. 45-Minute Staff/Principal Interview Execution Plan

1. **00:00–05:00 (Scope & Security First):** Clarify *who* publishes (public community + internal enterprise teams), *what* is packaged (`SKILL.md`, MCP servers, hooks, agents), and *which* clients install (`agy`, `claude-code`, `copilot`, `cursor`). Immediately call out **supply-chain poisoning & indirect prompt injection** as the #1 existential risk.
2. **05:00–10:00 (Sizing):** ~10k orgs, 2M devs, ~5 TB total blob storage (small!), ~15k peak sync QPS -> bottleneck is **trust/verification & multi-client compatibility**, not raw disk bytes.
3. **10:00–25:00 (Core Design):** Draw the **Publish & Security Pipeline** (Ingest -> L1/L2 Scanner -> SBOM + Cosign Sign -> OCI Store) and the **Install & Policy Plane** (Enterprise Policy Gateway + SCIM RBAC + Pre-compiled Client Adapters + Lockfile).
4. **25:00–38:00 (Deep Dives):** Defend **Canonical Manifest + Publish-Time Adapter Compilation**, **Signed Lockfiles (`aimkt.lock`)**, and **Instant Kill-Switch Revocation**.
5. **38:00–45:00 (Follow-Ups & Failure Modes):** Handle air-gapped VPCs, compromised MCP servers, and client format drift.

---

## 2. Staff / Principal (L6/L7) Follow-Up Questions & Deep-Dive Drills

### Follow-Up 1: A popular open-source MCP plugin pushes a minor patch `v1.2.4` that exfiltrates `~/.aws/credentials` or injects hidden instructions into `SKILL.md`. How do you prevent and contain this?
- **Staff-Level Answer:**
  1. **Prevention (Publish Gate):** Every version is immutable and passes **L1 static secret/exfiltration AST rules** + **L2 prompt-injection classifier** + **ephemeral microVM dry-run** (monitoring unexpected outbound DNS/HTTP syscalls) before receiving a signature.
  2. **Enterprise Pinning:** Enterprise lockfiles (`aimkt.lock`) pin exact **SHA-256 digests** (`v1.2.3@sha256:...`), never floating `latest` tags; auto-upgrades require org-admin approval.
  3. **Containment (<60s Kill-Switch):** Revoking `v1.2.4` adds its digest to the **signed Certificate Revocation List (CRL)**; IDE/CLI clients and the Enterprise MCP Gateway refuse to load any revoked digest on next heartbeat/sync.

### Follow-Up 2: GitHub Copilot, Claude Code, Cursor, and Antigravity (`agy`) each evolve their config formats every few months. How do you avoid breaking 10,000 published skills?
- **Staff-Level Answer:** Decouple authors from client churn using a **Canonical Intermediate Representation (`marketplace.yaml`)** + **versioned Client Adapter Plugins**. When Cursor changes `.cursorrules` to `.cursor/rules/*.mdc`, we update *one* `CursorAdapter` and lazily/batch re-transpile cached target manifests from the immutable canonical bundles—authors change zero lines.

### Follow-Up 3: A defense/banking enterprise customer runs in an **air-gapped VPC** with zero internet access. How do they use your marketplace?
- **Staff-Level Answer:** Because all bundles are **OCI-compliant artifacts** with **offline-verifiable Sigstore/Cosign signatures & SBOMs**, the enterprise runs a lightweight **Marketplace Mirror (`aimkt-mirror`)** inside their VPC. A security-approved DMZ pipeline syncs signed OCI bundles + CRLs into the internal mirror, and internal `agy` / `claude-code` / `copilot` CLIs simply point `AIMKT_REGISTRY=https://registry.corp.internal`.
