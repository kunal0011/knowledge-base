# Database Internals — Complete Engineering & Architecture Reference

> **An exhaustive, first-principles deep dive into database storage engines, distributed systems protocols, and core DBMS internals.**  
> Anchored on **all 14 chapters of Alex Petrov's *Database Internals*** (O'Reilly) and extended with **5 "+Extra" DBMS Engine chapters** synthesized from *Architecture of a Database System*, *Readings in Database Systems (The Red Book)*, *Database System Concepts*, and *Principles of Distributed Database Systems*.

---

## 🏛️ Module Architecture & Visual Sitemap

```mermaid
flowchart TD
    subgraph Part1 ["Part I: Storage Engines (Petrov Ch 01-07)"]
        C01["01. DBMS Architecture & Storage Models"]
        C02["02. B-Tree Basics & Paged Storage"]
        C03["03. File Formats & Slotted Pages"]
        C04["04. Implementing B-Trees (Splits & Merges)"]
        C05["05. Transaction Processing & Recovery Intro"]
        C06["06. B-Tree Variants (CoW, Fractal, Bw-Tree, B-Link)"]
        C07["07. Log-Structured Storage (LSM-Trees & RUM)"]
        C01 --> C02 --> C03 --> C04 --> C05 --> C06 --> C07
    end

    subgraph Part2 ["Part II: Distributed Systems (Petrov Ch 08-14)"]
        C08["08. Distributed Models, Clocks & Partial Failures"]
        C09["09. Failure Detection (Phi Accrual & SWIM)"]
        C10["10. Leader Election & Fencing Tokens"]
        C11["11. Replication, Quorums & Consistency"]
        C12["12. Anti-Entropy, Merkle Trees, Gossip & CRDTs"]
        C13["13. Distributed Transactions (2PC, Percolator, Spanner)"]
        C14["14. Consensus (Paxos, Raft, Zab & PBFT)"]
        C08 --> C09 --> C10 --> C11 --> C12 --> C13 --> C14
    end

    subgraph Part3 ["Part III: DBMS Engine Extras (Ch 15-19)"]
        C15["15. Buffer Pool Management & Direct I/O"]
        C16["16. Concurrency Control, Latching & MVCC"]
        C17["17. ARIES Crash Recovery & WAL Internals"]
        C18["18. Query Processing, Optimization & Execution"]
        C19["19. Columnar, HTAP & Cloud-Native Storage"]
        C15 --> C16 --> C17 --> C18 --> C19
    end

    C07 ==> C15
    C05 ==> C16
    C05 ==> C17
    C14 ==> C13
    C19 ==> C08
```

---

## 📚 Core Textbooks & Papers Referenced

| Source | Authors | Primary Contribution to This Module |
| :--- | :--- | :--- |
| **Database Internals** | Alex Petrov | **Primary Anchor (Chapters 01–14)**: Storage engine byte layouts, B-Trees, LSM-Trees, failure detection, leader election, replication, anti-entropy, distributed transactions, and consensus. |
| **Architecture of a Database System** | Hellerstein, Stonebraker, Hamilton | Process models, buffer pool management, query parser/optimizer/executor architecture, and concurrency control integration. |
| **Readings in Database Systems (The Red Book, 5th Ed.)** | Bailis, Hellerstein, Stonebraker | Classic systems papers: System R, ARIES, Volcano, B-Link trees, Spanner, Calvin, and modern columnar/cloud architectures. |
| **Database System Concepts (7th Ed.)** | Silberschatz, Korth, Sudarshan | Formal transaction theory, 2PL/OCC/MVCC schedules, cost-based query optimization, and external sort/hash joins. |
| **Principles of Distributed Database Systems (4th Ed.)** | Özsu & Valduriez | Distributed query processing, 2PC/3PC commit protocols, distributed deadlock handling, and replication algebra. |

---

## 📑 Complete Chapter Index

### Part I: Storage Engines (Petrov Chapters 01–07)
On-disk data structures, page layouts, B-Tree maintenance, LSM-Tree compaction, and storage amplification trade-offs.

| Ch | Title | Core Concepts | Real-World Systems |
| :--- | :--- | :--- | :--- |
| **01** | [**Introduction and Overview**](./Part-1-Storage-Engines/01.%20Introduction%20and%20Overview%20-%20DBMS%20Architecture%20and%20Storage%20Models.md) | Memory vs. SSD/HDD hierarchy, DBMS subsystems, row vs. column files, OLTP vs. OLAP | PostgreSQL, MySQL InnoDB, RocksDB, DuckDB |
| **02** | [**B-Tree Basics**](./Part-1-Storage-Engines/02.%20B-Tree%20Basics%20-%20Paged%20Storage,%20Binary%20Search%20Trees%20and%20Ubiquitous%20B-Trees.md) | Paged storage, fanout math, B-Tree invariants, separator keys, lookup & range scans | SQLite, InnoDB, PostgreSQL |
| **03** | [**File Formats**](./Part-1-Storage-Engines/03.%20File%20Formats%20-%20Slotted%20Pages,%20Cell%20Layouts%20and%20Data%20Representation.md) | Page headers, slotted pages, cell layouts, fragmentation, overflow pages, endianness | PostgreSQL Heap/TOAST, SQLite B-Tree pages, InnoDB pages |
| **04** | [**Implementing B-Trees**](./Part-1-Storage-Engines/04.%20Implementing%20B-Trees%20-%20Page%20Splits,%20Merges,%20Sibling%20Links%20and%20Maintenance.md) | Binary search in pages, leaf/internal splits, merges & underflow, sibling links, freelist | SQLite, BoltDB/bbolt, InnoDB |
| **05** | [**Transaction Processing and Recovery**](./Part-1-Storage-Engines/05.%20Transaction%20Processing%20and%20Recovery%20-%20WAL,%20Steal-No-Force%20and%20Isolation.md) | Steal/No-Force, WAL & shadow paging, locks vs. latches, isolation anomaly taxonomy | PostgreSQL, InnoDB, SQLite WAL |
| **06** | [**B-Tree Variants**](./Part-1-Storage-Engines/06.%20B-Tree%20Variants%20-%20B%2BTrees,%20B-Link%20Trees,%20Copy-on-Write%20and%20Lazy%20B-Trees.md) | B+Trees, Copy-on-Write (CoW), Fractal/Buffered ($B^\varepsilon$) Trees, Bw-Trees, B-Link Trees | LMDB, ZFS/Btrfs, TokuDB, PostgreSQL `nbtree` |
| **07** | [**Log-Structured Storage**](./Part-1-Storage-Engines/07.%20Log-Structured%20Storage%20-%20LSM-Trees,%20MemTables,%20SSTables%20and%20Compaction.md) | MemTables, SSTables, Bloom filters, STCS/LCS/TWCS compaction, RUM Conjecture, tombstones | RocksDB, Cassandra, Pebble, LevelDB |

---

### Part II: Distributed Systems (Petrov Chapters 08–14)
Partial failures, physical & logical clocks, membership, replication, anti-entropy, distributed transactions, and consensus.

| Ch | Title | Core Concepts | Real-World Systems |
| :--- | :--- | :--- | :--- |
| **08** | [**Distributed Systems Introduction**](./Part-2-Distributed-Systems/08.%20Distributed%20Systems%20Introduction%20-%20Models,%20Clocks%20and%20Partial%20Failures.md) | FLP impossibility, CAP & PACELC, fault models, NTP, Lamport, Vector & Hybrid Logical Clocks | CockroachDB (HLC), Dynamo, Spanner |
| **09** | [**Failure Detection**](./Part-2-Distributed-Systems/09.%20Failure%20Detection%20-%20Heartbeats,%20Phi%20Accrual%20and%20SWIM%20Protocol.md) | Heartbeats, false positives, Phi Accrual ($\Phi$) detector, SWIM protocol & incarnation numbers | Cassandra, Akka, Consul (Serf), HashiCorp Memberlist |
| **10** | [**Leader Election**](./Part-2-Distributed-Systems/10.%20Leader%20Election%20-%20Bully,%20Next-in-Line,%20Paxos-Based%20and%20Split-Brain%20Prevention.md) | Bully, Ring, Invitation, consensus-backed election, leases, fencing tokens, STONITH | ZooKeeper, etcd, Chubby, Patroni |
| **11** | [**Replication and Consistency**](./Part-2-Distributed-Systems/11.%20Replication%20and%20Consistency%20-%20Linearizability,%20Serializability%20and%20Quorums.md) | Single/multi-leader/leaderless, quorums ($R+W>N$), sloppy quorums, consistency hierarchy | Dynamo, Cassandra, PostgreSQL Streaming, Jepsen |
| **12** | [**Anti-Entropy and Dissemination**](./Part-2-Distributed-Systems/12.%20Anti-Entropy%20and%20Dissemination%20-%20Merkle%20Trees,%20Read%20Repair,%20Gossip%20and%20CRDTs.md) | Read repair, Merkle trees, Dotted Version Vectors, Epidemic Gossip, CvRDT & CmRDT | Cassandra, Riak, Redis Enterprise |
| **13** | [**Distributed Transactions**](./Part-2-Distributed-Systems/13.%20Distributed%20Transactions%20-%202PC,%203PC,%20Percolator,%20Calvin%20and%20Spanner.md) | 2PC blocking, 3PC, Distributed 2PL, Calvin, Percolator, Spanner TrueTime ($\epsilon$), HLC + Intents | Google Spanner, CockroachDB, TiDB, FaunaDB |
| **14** | [**Consensus**](./Part-2-Distributed-Systems/14.%20Consensus%20-%20Paxos,%20Multi-Paxos,%20Raft,%20Zab%20and%20Byzantine%20Consensus.md) | Single-Decree Paxos, Multi-Paxos, Raft (Figure 8 rule), Zab, EPaxos, PBFT ($3f+1$) | etcd, CockroachDB, ZooKeeper, Chubby, Tendermint |

---

### Part III: DBMS Engine Extras (Synthesized Chapters 15–19)
Buffer pool management, fine-grained latching/MVCC, ARIES crash recovery, query optimization/execution, and modern columnar/disaggregated engines.

| Ch | Title | Core Concepts | Real-World Systems |
| :--- | :--- | :--- | :--- |
| **15** | [**Buffer Pool Management**](./Part-3-DBMS-Engine-Extras/15.%20Buffer%20Pool%20Management%20-%20Page%20Table,%20Replacement%20Policies%20and%20Direct%20I-O.md) | Frame table, pin counts, `O_DIRECT` vs. OS page cache, Clock-Sweep, LRU-K, 2Q, S3-FIFO | PostgreSQL `shared_buffers`, InnoDB Buffer Pool, DuckDB |
| **16** | [**Concurrency Control and Latching**](./Part-3-DBMS-Engine-Extras/16.%20Concurrency%20Control%20and%20Latching%20-%20Latch%20Crabbing,%202PL,%20OCC%20and%20MVCC.md) | Latch crabbing, B-Link latch-free reads, 2PL & deadlocks, OCC, MVCC (append vs. undo), SSI | PostgreSQL (Heap + Vacuum + SSI), InnoDB (Undo + Gap Locks) |
| **17** | [**ARIES Crash Recovery**](./Part-3-DBMS-Engine-Extras/17.%20ARIES%20Crash%20Recovery%20-%20LSNs,%20Dirty%20Page%20Table,%20Redo-Undo%20and%20CLRs.md) | `pageLSN`/`flushedLSN`/`recLSN`, DPT & TT, Fuzzy Checkpoints, Analysis/Redo/Undo, CLRs | IBM DB2, PostgreSQL WAL, InnoDB Redo/Undo |
| **18** | [**Query Processing and Optimization**](./Part-3-DBMS-Engine-Extras/18.%20Query%20Processing%20and%20Optimization%20-%20Volcano,%20Vectorized%20Execution%20and%20Cost%20Models.md) | System R vs. Cascades, histograms & cardinality, Volcano vs. Vectorized vs. JIT, Grace Hash Join | PostgreSQL, DuckDB, HyPer, SQL Server |
| **19** | [**Columnar, HTAP and Cloud-Native Storage**](./Part-3-DBMS-Engine-Extras/19.%20Columnar,%20HTAP%20and%20Cloud-Native%20Storage%20-%20PAX,%20Compression%20and%20Disaggregation.md) | PAX layout, RLE/Dictionary/Bit-Packing, Late Materialization, Zone Maps, HTAP, Disaggregated Storage | Parquet, DuckDB, Amazon Aurora, Neon, Snowflake |

---

## 🔗 Related Modules in This Knowledge Base

- [**Designing Data-Intensive Applications (DDIA)**](../Distributed-Designing-Data-Intensive-Applications/README.md) — Higher-level distributed data systems architecture, stream processing, and unbundled databases.
- [**Operating Systems Engineering**](../Systems-Operating-System/README.md) — OS virtual memory, I/O hardware, `io_uring`, file systems, and crash consistency foundations.
