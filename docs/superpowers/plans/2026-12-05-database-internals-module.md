# Database Internals Master Module Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the complete `Projects/Database-Internals/` conceptual deep-dive module covering all 14 chapters of Alex Petrov's *Database Internals* plus 5 "+Extra" DBMS engine chapters (Buffer Pool, Concurrency/Latching/MVCC, ARIES, Query Optimization/Execution, Columnar/HTAP/Cloud-Native Storage) and a module `README.md`.

**Architecture:** Three-part directory structure under `Projects/Database-Internals/` (`Part-1-Storage-Engines/`, `Part-2-Distributed-Systems/`, `Part-3-DBMS-Engine-Extras/`) anchored by a `README.md` portal with a Mermaid architecture sitemap, textbook bibliography, and chapter index. Every chapter follows a uniform 5-section deep-dive template (Metadata Banner, Overview + Mermaid Diagram, Core Deep-Dive with ASCII/protocol layouts & invariants, Real-World Engine Implementations, Summary & Cross-Links).

**Tech Stack:** GitHub-Flavored Markdown, Mermaid diagrams, LaTeX math, ASCII structural/byte-layout diagrams.

**Spec:** `docs/superpowers/specs/2026-12-05-database-internals-design.md`

## Global Constraints

- Target directory: `Projects/Database-Internals/` in `/Users/kunalkumar/Desktop/knowledge-base`.
- Preserve 1:1 chapter numbering with Alex Petrov's *Database Internals* for Chapters 01–14.
- Conceptual deep dive only: no runnable Python/C++ simulation labs or coding exercises; use pseudocode/struct layouts only for conceptual clarity.
- Every chapter must include: (1) Title & Metadata Banner, (2) Chapter Overview & Mermaid diagram, (3) Core Concepts & Deep-Dive sections with ASCII/protocol layouts, invariants, and trade-offs, (4) Real-World Engine Implementations comparison, (5) Summary & Key Takeaways with prev/next navigation links.
- All relative links in `README.md` and chapter footers must resolve to exact filenames on disk.
- Mermaid syntax rule: quote node labels containing parentheses or brackets (`id["Label (Info)"]`), and avoid HTML tags in labels.

## Review Focus

- **Broken relative links**: URL-encoded spaces (`%20`) or mismatched filenames between `Projects/Database-Internals/README.md`, chapter footers, and actual `.md` files on disk — verify with a link-check script.
- **Mermaid syntax errors**: Unquoted parentheses/brackets or `<br/>` / HTML tags in Mermaid node labels — verify all Mermaid blocks parse cleanly.
- **Superficial "+Extra" or Distributed chapters**: Omitting concrete byte/page layouts (Slotted Page, ARIES LSN/DPT/TT, Raft RPCs/Figure 8, TrueTime $\epsilon$) — verify every chapter includes its spec-mandated algorithms, invariants, and engine comparisons.
- **Chapter numbering drift**: Shifting Petrov's Ch 01–14 numbering or misnaming Part I/II/III directories — verify exact filenames match the spec.
- **Root `README.md` mismatch**: Adding a broken link or badge in `/Users/kunalkumar/Desktop/knowledge-base/README.md` — verify root `README.md` links and directory tree entry resolve cleanly.

---

### Task 1: Module Portal (`Projects/Database-Internals/README.md`)

**Files:**
- Create: `Projects/Database-Internals/README.md`

**Interfaces:**
- Produces: Exact canonical filenames for all 19 chapters across `Part-1-Storage-Engines/`, `Part-2-Distributed-Systems/`, and `Part-3-DBMS-Engine-Extras/` (used by Tasks 2–7).

- [ ] **Step 1: Create `Projects/Database-Internals/README.md`**
  Include:
  - Title and executive summary banner.
  - Mermaid `flowchart TD` sitemap showing Part I (Ch 01–07), Part II (Ch 08–14), and Part III (Ch 15–19) and how they connect in a DBMS stack.
  - Core Textbooks Referenced table (*Database Internals* — Petrov; *Architecture of a Database System* — Hellerstein/Stonebraker/Hamilton; *The Red Book*; *Database System Concepts*; *Principles of Distributed Database Systems* — Özsu/Valduriez).
  - Complete Chapter Index tables for Part I, Part II, and Part III with exact relative links to all 19 `.md` files from the spec.
  - Cross-reference section linking to `../Distributed-Designing-Data-Intensive-Applications/README.md` and `../Systems-Operating-System/README.md`.

- [ ] **Step 2: Verify `README.md` structure and Mermaid syntax**
  Run: `rg -n "flowchart|Part-1-Storage-Engines|Part-2-Distributed-Systems|Part-3-DBMS-Engine-Extras" Projects/Database-Internals/README.md`
  Expected: Matches for the Mermaid diagram and all three part directories.

---

### Task 2: Part I — Storage Engines, Chapters 01–04

**Files:**
- Create: `Projects/Database-Internals/Part-1-Storage-Engines/01. Introduction and Overview - DBMS Architecture and Storage Models.md`
- Create: `Projects/Database-Internals/Part-1-Storage-Engines/02. B-Tree Basics - Paged Storage, Binary Search Trees and Ubiquitous B-Trees.md`
- Create: `Projects/Database-Internals/Part-1-Storage-Engines/03. File Formats - Slotted Pages, Cell Layouts and Data Representation.md`
- Create: `Projects/Database-Internals/Part-1-Storage-Engines/04. Implementing B-Trees - Page Splits, Merges, Sibling Links and Maintenance.md`

**Interfaces:**
- Consumes: Canonical filenames and template from Task 1 & Spec Section 5.

- [ ] **Step 1: Write Chapter 01 (Introduction & Overview)**
  Cover: Memory vs. disk/SSD hierarchy (latency, IOPS, sequential vs. random I/O, page-level access), DBMS architecture (transport, query processor, execution engine, storage engine), row-oriented vs. column-oriented files, OLTP vs. OLAP workloads, buffering/immutability/ordering primitives. Include Mermaid DBMS architecture diagram and engine comparison table (PostgreSQL, InnoDB, RocksDB, DuckDB).

- [ ] **Step 2: Write Chapter 02 (B-Tree Basics)**
  Cover: Binary search trees vs. paged B-Trees, disk-friendly fanout math ($O(\log_B N)$), B-Tree invariants (balance, occupancy, sorted keys), lookup & range-scan mechanics, separator keys, page-level vs. tuple-level addressing. Include ASCII B-Tree node/fanout diagram and Mermaid lookup flow.

- [ ] **Step 3: Write Chapter 03 (File Formats — Slotted Pages & Cell Layouts)**
  Cover: Motivation for binary formats, page headers (magic numbers, LSN, checksums, flags), **Slotted Pages** (slot array growing downward, cell data growing upward, free-space pointer, fragmentation & in-page compaction), fixed-size vs. variable-size records, overflow pages (PostgreSQL TOAST, SQLite overflow chains), endianness & byte alignment. Include detailed ASCII byte-level Slotted Page layout diagram.

- [ ] **Step 4: Write Chapter 04 (Implementing B-Trees)**
  Cover: Page header & binary search inside slotted pages, node splits (leaf & internal, midpoint selection, median key promotion), node merges & underflow rebalancing (borrowing vs. merging), sibling pointers, breadcrumbs, node reclamation (freelist / Free Space Map). Include Mermaid/ASCII split-and-merge sequence diagrams.

- [ ] **Step 5: Verify Chapters 01–04**
  Run: `wc -l Projects/Database-Internals/Part-1-Storage-Engines/0[1-4]*.md && rg -c "^## " Projects/Database-Internals/Part-1-Storage-Engines/0[1-4]*.md`
  Expected: All 4 files exist, substantial depth, and each has all 5 template sections.

---

### Task 3: Part I — Storage Engines, Chapters 05–07

**Files:**
- Create: `Projects/Database-Internals/Part-1-Storage-Engines/05. Transaction Processing and Recovery - WAL, Steal-No-Force and Isolation.md`
- Create: `Projects/Database-Internals/Part-1-Storage-Engines/06. B-Tree Variants - B+Trees, B-Link Trees, Copy-on-Write and Lazy B-Trees.md`
- Create: `Projects/Database-Internals/Part-1-Storage-Engines/07. Log-Structured Storage - LSM-Trees, MemTables, SSTables and Compaction.md`

**Interfaces:**
- Consumes: Canonical filenames and template from Task 1 & Spec Section 5.

- [ ] **Step 1: Write Chapter 05 (Transaction Processing and Recovery)**
  Cover: Buffer management basics, Steal/No-Force vs. No-Steal/Force matrix, Write-Ahead Logging (WAL) & shadow paging, recovery basics, concurrency control overview (pessimistic vs. optimistic), lock vs. latch distinction, anomaly taxonomy (dirty read, non-repeatable read, phantom, write skew). Cross-link to Part III Ch 16 & Ch 17 for full ARIES and MVCC deep dives.

- [ ] **Step 2: Write Chapter 06 (B-Tree Variants)**
  Cover: B+Trees vs. classic B-Trees, Copy-on-Write B-Trees (LMDB, Btrfs, ZFS — no-overwrite immutability, root pointer swap), Lazy/Buffered B-Trees & Fractal Trees ($B^\varepsilon$-Trees — message buffers at internal nodes), FD-Trees (SSD-optimized), Bw-Trees (lock-free mapping table & delta chains), B-Link Trees (Lehman-Yao high keys & right sibling pointers), Cache-Oblivious B-Trees (van Emde Boas layout). Include comparison matrix across all variants.

- [ ] **Step 3: Write Chapter 07 (Log-Structured Storage — LSM-Trees)**
  Cover: LSM-Tree architecture (MemTable SkipList/RB-Tree, WAL, immutable SSTables, index/filter/data blocks), Bloom filters (false positive math $p \approx (1 - e^{-kn/m})^k$, optimal $k = \frac{m}{n}\ln 2$), Compaction strategies (STCS, LCS, FIFO, TWCS), **RUM Conjecture** (Read, Update, Memory/Space amplification formulas & trade-offs), tombstones & range deletes, RocksDB/Cassandra/Pebble specifics.

- [ ] **Step 4: Verify Chapters 05–07**
  Run: `wc -l Projects/Database-Internals/Part-1-Storage-Engines/0[5-7]*.md && rg -c "^## " Projects/Database-Internals/Part-1-Storage-Engines/0[5-7]*.md`
  Expected: All 3 files exist, substantial depth, and each has all 5 template sections.

---

### Task 4: Part II — Distributed Systems, Chapters 08–11

**Files:**
- Create: `Projects/Database-Internals/Part-2-Distributed-Systems/08. Distributed Systems Introduction - Models, Clocks and Partial Failures.md`
- Create: `Projects/Database-Internals/Part-2-Distributed-Systems/09. Failure Detection - Heartbeats, Phi Accrual and SWIM Protocol.md`
- Create: `Projects/Database-Internals/Part-2-Distributed-Systems/10. Leader Election - Bully, Next-in-Line, Paxos-Based and Split-Brain Prevention.md`
- Create: `Projects/Database-Internals/Part-2-Distributed-Systems/11. Replication and Consistency - Linearizability, Serializability and Quorums.md`

**Interfaces:**
- Consumes: Canonical filenames and template from Task 1 & Spec Section 5.

- [ ] **Step 1: Write Chapter 08 (Distributed Systems Introduction)**
  Cover: Distributed abstractions, FLP impossibility result, CAP theorem & PACELC, synchronous vs. asynchronous vs. partially synchronous models, crash-stop vs. crash-recovery vs. Byzantine faults, physical clocks (NTP, drift, leap seconds) vs. logical clocks (Lamport timestamps, Vector Clocks, Hybrid Logical Clocks / HLC).

- [ ] **Step 2: Write Chapter 09 (Failure Detection)**
  Cover: Heartbeats & ping-ack, timeouts & false positives, **Phi Accrual Failure Detector** ($\Phi$ calculation over sliding inter-arrival window), **SWIM** protocol (ping, indirect ping-req, piggybacked membership dissemination, alive/suspect/dead state machine, incarnation numbers). Include Mermaid state diagram for SWIM.

- [ ] **Step 3: Write Chapter 10 (Leader Election)**
  Cover: Leader election problem & invariants, Bully algorithm, Next-in-Line / Ring, Invitation algorithm, election via consensus & leader leases, **fencing tokens** & epoch numbers, split-brain prevention (quorums, STONITH). Include Mermaid sequence diagram for fencing token rejection.

- [ ] **Step 4: Write Chapter 11 (Replication and Consistency)**
  Cover: Single-leader vs. multi-leader vs. leaderless (Dynamo-style) replication, quorum math ($R + W > N$), sloppy quorums & hinted handoff, consistency models hierarchy (Strict Serializability, Linearizability, Serializability, Sequential, Causal, Eventual), Jepsen-style anomaly analysis.

- [ ] **Step 5: Verify Chapters 08–11**
  Run: `wc -l Projects/Database-Internals/Part-2-Distributed-Systems/{08,09,10,11}*.md && rg -c "^## " Projects/Database-Internals/Part-2-Distributed-Systems/{08,09,10,11}*.md`
  Expected: All 4 files exist, substantial depth, and each has all 5 template sections.

---

### Task 5: Part II — Distributed Systems, Chapters 12–14

**Files:**
- Create: `Projects/Database-Internals/Part-2-Distributed-Systems/12. Anti-Entropy and Dissemination - Merkle Trees, Read Repair, Gossip and CRDTs.md`
- Create: `Projects/Database-Internals/Part-2-Distributed-Systems/13. Distributed Transactions - 2PC, 3PC, Percolator, Calvin and Spanner.md`
- Create: `Projects/Database-Internals/Part-2-Distributed-Systems/14. Consensus - Paxos, Multi-Paxos, Raft, Zab and Byzantine Consensus.md`

**Interfaces:**
- Consumes: Canonical filenames and template from Task 1 & Spec Section 5.

- [ ] **Step 1: Write Chapter 12 (Anti-Entropy and Dissemination)**
  Cover: Active vs. passive anti-entropy, Read Repair (blocking vs. async), **Merkle Trees** (hash tree diffing), Bitmap version vectors & Dotted Version Vectors, **Gossip / Epidemic dissemination** (push, pull, push-pull, fanout), CRDTs (state-based CvRDT join-semilattice vs. op-based CmRDT).

- [ ] **Step 2: Write Chapter 13 (Distributed Transactions)**
  Cover: Distributed atomicity, **Two-Phase Commit (2PC)** (prepare/commit phases, coordinator failure blocking), **Three-Phase Commit (3PC)** (non-blocking under synchronous assumption, network partition flaw), Distributed 2PL, **Calvin** deterministic execution, **Google Percolator** (2PC over Bigtable + timestamp oracle), **Google Spanner & TrueTime** ($\epsilon$ uncertainty bounds & commit-wait), CockroachDB (HLC + Write Intents).

- [ ] **Step 3: Write Chapter 14 (Consensus)**
  Cover: Consensus problem & safety/liveness properties, **Single-Decree Paxos** (Prepare/Promise, Propose/Accept, dueling proposers), **Multi-Paxos** & leader leases, **Raft** (leader election, log replication, safety / Figure 8 commitment rule, joint consensus), **Zab** (ZooKeeper Atomic Broadcast), EPaxos, and Byzantine Fault Tolerance (PBFT 3-phase commit, $3f+1$ bound).

- [ ] **Step 4: Verify Chapters 12–14**
  Run: `wc -l Projects/Database-Internals/Part-2-Distributed-Systems/{12,13,14}*.md && rg -c "^## " Projects/Database-Internals/Part-2-Distributed-Systems/{12,13,14}*.md`
  Expected: All 3 files exist, substantial depth, and each has all 5 template sections.

---

### Task 6: Part III — DBMS Engine Extras, Chapters 15–17

**Files:**
- Create: `Projects/Database-Internals/Part-3-DBMS-Engine-Extras/15. Buffer Pool Management - Page Table, Replacement Policies and Direct I-O.md`
- Create: `Projects/Database-Internals/Part-3-DBMS-Engine-Extras/16. Concurrency Control and Latching - Latch Crabbing, 2PL, OCC and MVCC.md`
- Create: `Projects/Database-Internals/Part-3-DBMS-Engine-Extras/17. ARIES Crash Recovery - LSNs, Dirty Page Table, Redo-Undo and CLRs.md`

**Interfaces:**
- Consumes: Canonical filenames and template from Task 1 & Spec Section 5.

- [ ] **Step 1: Write Chapter 15 (Buffer Pool Management)**
  Cover: Buffer Pool Manager architecture (frames, page table, dirty bit, pin count), OS Page Cache vs. `O_DIRECT` (double buffering, `fsync` anomalies), replacement policies (FIFO, LRU, Clock/Second-Chance, **LRU-K**, **2Q**, ARC/S3-FIFO), sequential scan flooding, background writer/checkpointer, prefetching.

- [ ] **Step 2: Write Chapter 16 (Concurrency Control and Latching)**
  Cover: Latching vs. Locking, **Latch Crabbing / Coupling** (pessimistic vs. optimistic), B-Link Tree latch-free reads, Lock Manager (hash table, S/X/IS/IX/SIX lock modes, deadlock detection waits-for graph vs. prevention Wait-Die/Wound-Wait), Optimistic Concurrency Control (OCC), **MVCC** (append-only vs. delta/undo-log vs. time-travel storage, PostgreSQL tuple visibility vs. InnoDB rollback segments, Vacuum/GC), Snapshot Isolation vs. Serializable Snapshot Isolation (SSI).

- [ ] **Step 3: Write Chapter 17 (ARIES Crash Recovery)**
  Cover: **ARIES** (Steal + No-Force), Log Sequence Numbers (`pageLSN`, `flushedLSN`, `recLSN`), Dirty Page Table (DPT) & Transaction Table (TT), Fuzzy Checkpointing (`begin_checkpoint` / `end_checkpoint`), **Analysis -> Redo (repeating history) -> Undo** phases, Compensation Log Records (CLRs) & `undoNextLSN` for crash-during-recovery idempotence. Include step-by-step ASCII trace of a crash and recovery cycle.

- [ ] **Step 4: Verify Chapters 15–17**
  Run: `wc -l Projects/Database-Internals/Part-3-DBMS-Engine-Extras/{15,16,17}*.md && rg -c "^## " Projects/Database-Internals/Part-3-DBMS-Engine-Extras/{15,16,17}*.md`
  Expected: All 3 files exist, substantial depth, and each has all 5 template sections.

---

### Task 7: Part III — DBMS Engine Extras (Chapters 18–19) & Root Integration

**Files:**
- Create: `Projects/Database-Internals/Part-3-DBMS-Engine-Extras/18. Query Processing and Optimization - Volcano, Vectorized Execution and Cost Models.md`
- Create: `Projects/Database-Internals/Part-3-DBMS-Engine-Extras/19. Columnar, HTAP and Cloud-Native Storage - PAX, Compression and Disaggregation.md`
- Modify: `README.md` (add `Database-Internals` badge, directory tree entry, and pillar summary if applicable)

**Interfaces:**
- Consumes: Canonical filenames and template from Task 1 & Spec Section 5.

- [ ] **Step 1: Write Chapter 18 (Query Processing and Optimization)**
  Cover: End-to-end query lifecycle (Parser -> Binder -> Rewriter -> Optimizer -> Executor), Logical vs. Physical plans, **System R** dynamic programming optimizer vs. **Cascades/Volcano** top-down memoization, Cardinality estimation & Histograms (Equi-width, Equi-depth, HyperLogLog), Execution models (**Volcano/Iterator**, **Vectorized/Batch**, **JIT/Data-Centric Codegen** — HyPer/LLVM), Join algorithms (Nested Loop, Block Nested Loop, Grace/Hybrid Hash Join, External Sort-Merge Join).

- [ ] **Step 2: Write Chapter 19 (Columnar, HTAP and Cloud-Native Storage)**
  Cover: **PAX (Partition Attributes Across)** / Hybrid Row-Columnar (Parquet/ORC/DuckDB), Columnar compression (RLE, Dictionary, Bit-Packing, Frame-of-Reference, Delta), Late Materialization & SIMD vectorized filtering, Zone Maps / Min-Max Indexes / Bloom Indexes, HTAP architectures (TiDB/TiFlash, AlloyDB, Snowflake), Cloud-Native Disaggregated Storage (**Amazon Aurora** log-is-the-database, **Neon** Pageserver + Safekeepers, **Snowflake** S3 + FoundationDB metadata).

- [ ] **Step 3: Update root `README.md` and run full verification**
  Add `Projects/Database-Internals/` to `/Users/kunalkumar/Desktop/knowledge-base/README.md` (directory tree + badge/pillar reference matching existing style).
  Run a Python verification script to check:
  1. All 19 chapter files + `Projects/Database-Internals/README.md` exist.
  2. Every relative markdown link in `Projects/Database-Internals/README.md` and in all 19 chapters resolves to an existing file on disk.
  3. Every Mermaid block in all 20 files has balanced fences and no unquoted `(` or `[` inside node labels or HTML `<br/>` tags.
  Expected: 0 broken links, 0 Mermaid lint errors, 20 files verified.

---

## Self-Review Summary
- **Spec coverage:** Every requirement in `docs/superpowers/specs/2026-12-05-database-internals-design.md` (all 14 Petrov chapters, all 5 "+Extra" chapters, `README.md` portal, standard 5-section template, Mermaid/ASCII diagrams, root `README.md` integration) maps directly to Tasks 1–7.
- **Step scan:** Each step names exact files, exact topics/algorithms/invariants, and concrete verification commands.
- **Type/naming consistency:** All 19 filenames and 3 part directory names match Spec Section 5 verbatim.
- **Review Focus coverage:** Task 7 Step 3 includes automated verification of all relative links, file existence, and Mermaid syntax across all 20 files.
