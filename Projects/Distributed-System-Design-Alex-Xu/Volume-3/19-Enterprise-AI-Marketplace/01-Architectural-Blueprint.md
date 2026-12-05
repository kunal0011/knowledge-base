---
date: "2026-12-03"
type: system-design
status: active
volume: 3
chapter: 19
difficulty: very-hard
tags:
  - system-design
  - ai-marketplace
  - mcp
  - skills
  - agents
  - enterprise-security
  - supply-chain
---

# Design an Enterprise AI Marketplace (Skills, Plugins & Agents Across Copilot, Claude Code, Cursor & Antigravity)

> [!tip] Companion Links
> - **Chapter Hub:** [`README.md`](README.md)
> - **Interview Playbook:** [`02-Interactive-Interview-Playbook.md`](02-Interactive-Interview-Playbook.md)
> - **Deep Explainability:** [`03-Deep-Explainability-Guide.md`](03-Deep-Explainability-Guide.md)
> - **Runnable Code Lab:** [`ai_marketplace_engine.py`](ai_marketplace_engine.py)

---

## 1. Problem Statement & Enterprise Motivation

Modern engineering organizations run **heterogeneous AI coding and agentic clients** simultaneously: developers use **GitHub Copilot**, **Claude Code**, **Cursor / Codex**, and **Antigravity (`agy`)** across IDEs, CLIs, and CI/CD runners.

Without a unified **Enterprise AI Marketplace**:
1. **Fragmented Formats:** Each client expects different packaging and config layouts (`.github/copilot-instructions.md` & Copilot Extensions vs. `.claude/skills/` & `.mcp.json` vs. `.cursor/rules/` vs. `.gemini/antigravity/` plugins/skills).
2. **Shadow AI & Supply-Chain Risk:** Developers copy-paste unvetted `SKILL.md` files and third-party MCP servers from GitHub—exposing internal repos to **indirect prompt injection**, **exfiltration via malicious MCP tools**, and **leaked OAuth/API credentials**.
3. **Zero Governance or Observability:** Security teams cannot enforce **RBAC/SCIM allowlists**, pin approved versions, revoke compromised plugins instantaneously, or measure which skills actually improve PR/ticket outcomes.

We are designing a **multi-tenant, enterprise-grade AI Marketplace** where authors can **upload** `Skills`, `Plugins` (MCP servers + hooks + rules), and `Agents`, and enterprises can **govern, verify, and install** them seamlessly across **Copilot, Claude Code, Cursor, and Antigravity (`agy`)**.

---

## 2. Requirements Clarification & Scope

### Functional Requirements (FR)
- **FR-1 (Artifact Publishing & Versioning):** Authors publish versioned bundles (`semver`: `1.2.3`) of type `skill`, `plugin` (MCP + hooks + rules), or `agent` via CLI (`aimkt publish`) or Web UI, backed by a **Canonical Manifest (`marketplace.yaml`)**.
- **FR-2 (Multi-Client Adapter Transpilation):** A single published artifact installs cleanly into **Antigravity (`agy`)**, **Claude Code (`claude`)**, **GitHub Copilot**, and **Cursor** via client-specific adapter compilers (`aimkt install <id> --target claude-code|copilot|cursor|agy`).
- **FR-3 (Supply-Chain Security & Prompt-Injection Scanning):** Every upload passes automated **static AST/secret scanning**, **prompt-injection & tool-poisoning detection**, **MCP permission-scope linting**, **SBOM generation**, and **cryptographic signing (Sigstore/Cosign)**.
- **FR-4 (Enterprise Governance & Private Registries):** Orgs configure **allowlists/denylists**, **mandatory human approval workflows**, **SCIM/RBAC team-scoped visibility** (e.g., `payments-team` only), and **air-gapped VPC registry mirrors**.
- **FR-5 (Kill-Switch & Telemetry):** Instant revocation of compromised versions (pushed to IDE/CLI clients on next sync) + privacy-preserving adoption & failure-rate telemetry.

### Non-Functional Requirements (NFR)
| Metric | Target | Strategy |
|:---|:---|:---|
| **Install / Sync Latency** | $< 150\text{ ms}$ $P_{99}$ for metadata; $< 1\text{ s}$ for bundle pull | OCI-compatible CDN edge + ETag/SHA-256 content-addressable blobs |
| **Revocation Propagation** | $< 60\text{ s}$ global kill-switch | Short-TTL signed revocation list (CRL) + SSE/poll push to enterprise gateways |
| **Security Gate** | $100\%$ of public/org uploads scanned & signed before `PUBLISHED` | Synchronous L1 scan + async L2 LLM-judge/sandbox detonation |
| **Availability** | $99.99\%$ for `install` / `sync` read path | Immutable CDN blobs + multi-region read replicas + local client lockfile cache |

---

## 3. Back-of-the-Envelope Capacity Sizing

- **Scale:** $10{,}000$ Enterprise Orgs, $2\text{M}$ active developers, $100{,}000$ published artifacts ($\times 10$ versions avg $= 1\text{M}$ artifact versions).
- **Bundle Size:** Skills/Agents average $50\text{ KB}$; Plugins (with MCP server binaries/wheels) average $15\text{ MB}$.
  $$\text{Total Blob Storage} \approx 10^6 \times 5\text{ MB (blended avg)} \approx \mathbf{5\text{ TB}}$$ (trivial for S3 + CloudFront/CDN with content-addressed deduplication!).
- **Read QPS (IDE/CLI Sync + CI Installs):** $2\text{M}$ devs $\times 20$ sync/install checks per day $\approx 40\text{M req/day} \approx 500\text{ avg QPS}$, peaking at **$\sim 15{,}000\text{ QPS}$** during morning CI/CD bursts (95%+ served via CDN `304 Not Modified` / ETag).

---

## 4. High-Level Architecture

```mermaid
flowchart LR
    subgraph Publish["Publish & Supply-Chain Security Plane"]
        Author["Author CLI / GitHub Action"] --> Ingest["Ingest API + Canonical Validator"]
        Ingest --> Scan["L1/L2 Security Pipeline<br/>(Secrets, Prompt-Injection, AST, Sandbox)"]
        Scan --> Sign["KMS / Sigstore Signer + SBOM"]
        Sign --> OCI["OCI / Content-Addressed Blob Store (S3)"]
        Sign --> MetaDB["Registry Metadata DB (Postgres + Search Index)"]
    end

    subgraph Install["Enterprise Governance & Multi-Client Install Plane"]
        Dev["Developer CLI / IDE<br/>(agy / claude / copilot / cursor)"] --> Edge["Edge CDN + Enterprise Policy Gateway"]
        Edge --> Policy["RBAC / SCIM / Allowlist + CRL Kill-Switch"]
        Edge --> Adapter["Client Adapter Transpiler<br/>(Canonical -> Target Config)"]
        Adapter --> OCI
        Policy --> MetaDB
    end
```

### 4.1 Canonical Manifest & Client Adapter Transpilation
Instead of forcing authors to maintain 4 separate packages, authors upload **one canonical bundle** (`marketplace.yaml` + `SKILL.md` + `mcp/` + `agents/`):
- **`agy` (Antigravity):** Emits `~/.gemini/config/plugins/<name>/` (`plugin.json`, `skills/*/SKILL.md`, `mcp_config.json`, `rules/*.md`).
- **`claude-code`:** Emits `.claude/skills/<name>/SKILL.md`, `.mcp.json`, and `.claude/settings.json` hooks.
- **`copilot`:** Emits `.github/copilot-instructions.md` fragments, `.vscode/mcp.json`, and Copilot Extension manifest.
- **`cursor`:** Emits `.cursor/rules/<name>.mdc` (with `globs` frontmatter) and `.cursor/mcp.json`.

*(Note: Unsupported features on a target client—e.g., an Antigravity sidecar UI in a CLI-only client—emit a deterministic capability warning rather than failing silently.)*

---

## 5. Staff / Principal (L6/L7) Production Deep-Dive

> Cross-reference: [Staff & Principal Engineering Rubric](../../00-Staff-Principal-Engineering-Rubric.md)

### 1. Blast-Radius Isolation & Cell Architecture
- Partition **Enterprise Private Registries** into **tenant-isolated KMS encryption keys & policy cells** (`org_id % C`) and isolate **dynamic MCP sandbox verification** inside ephemeral **Firecracker/gVisor microVMs** with zero outbound network access. A compromised public skill never touches private enterprise metadata.

### 2. Multi-Region Consistency, RPO/RTO & Failover
- **Immutable OCI Blobs** replicate asynchronously across regions to CDN edge PoPs (**RPO = 0** once `PUBLISHED`, **RTO < 1s** via CDN Anycast). **Revocation Lists (CRL)** use short-TTL (30s) signed manifests so a kill-switch propagates globally within 1 minute; clients fall back to local lockfiles (`aimkt.lock`) during total control-plane outages (**fail-closed** only for revoked SHA-256 digests).

### 3. Tail-Latency ($P_{99}$) & Hot-Key / Saturation Mitigation
- 95% of IDE startup syncs send `If-None-Match: <lockfile_etag>` and receive **`304 Not Modified`** at the CDN edge ($P_{99} < 20\text{ ms}$). Pre-compile client-adapted manifests (`agy`, `claude-code`, `copilot`, `cursor`) at **publish time** (not install time!) so installs are pure static blob fetches.

### 4. Zero-Downtime Migration & Evolution Playbook
- Version the **Canonical Manifest Schema (`apiVersion: v1alpha1 -> v1`)** with backward-compatible adapter shims. Test new client adapters against a **golden corpus of 500 real skills/plugins** in CI before rolling out to the publish pipeline.

### 5. FinOps & Cost-per-Request Governance
- Store skill/plugin files as **content-addressed deduplicated OCI layers** (shared MCP runtimes/dependencies stored once). Run **L1 CPU-only regex/AST/DeBERTa scanners** to filter 95% of bad uploads before invoking expensive **L2 LLM-as-a-Judge + microVM detonation**.
