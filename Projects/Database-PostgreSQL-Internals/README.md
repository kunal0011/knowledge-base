# PostgreSQL Internals — Complete Engineering & Architecture Reference

> **An exhaustive, first-principles deep dive into PostgreSQL's process model, heap/TOAST storage, MVCC, WAL, VACUUM/HOT, query planner, index access methods, and replication.**  
> Synthesized from the **Official PostgreSQL Documentation**, ***The Internals of PostgreSQL*** (Hironobu Suzuki), ***PostgreSQL 14 Internals*** (Egor Rogov), ***PostgreSQL: Up and Running*** (O'Reilly), and ***PostgreSQL Query Optimization*** (Dombrovskaya et al.).

---

## 🏛️ Module Architecture & Visual Sitemap

```mermaid
flowchart TD
    subgraph Part1 ["Part 1: Architecture & Storage (Ch 01-04)"]
        P01["01. Process & Memory Architecture"]
        P02["02. Physical Storage, Heap Pages & TOAST"]
        P03["03. Buffer Manager, Clock-Sweep & Ring Buffers"]
        P04["04. MVCC, Tuple Visibility & pg_xact"]
        P01 --> P02 --> P03 --> P04
    end

    subgraph Part2 ["Part 2: Concurrency, Recovery & Maintenance (Ch 05-08)"]
        P05["05. Locks, LWLocks, Spinlocks & SSI"]
        P06["06. Write-Ahead Logging (pg_wal) & FPW"]
        P07["07. Checkpoints, bgwriter & Crash Recovery"]
        P08["08. VACUUM, Autovacuum, HOT & XID Freeze"]
        P05 --> P06 --> P07 --> P08
    end

    subgraph Part3 ["Part 3: Query Engine & Indexing (Ch 09-12)"]
        P09["09. Query Pipeline, Parser & Rewriter"]
        P10["10. Cost-Based Planner, Histograms & Stats"]
        P11["11. Execution Engine, Joins & Parallel Query"]
        P12["12. Indexes: nbtree, GIN, GiST, SP-GiST & BRIN"]
        P09 --> P10 --> P11 --> P12
    end

    subgraph Part4 ["Part 4: Replication, Partitioning & Ops (Ch 13-16)"]
        P13["13. Physical Streaming Replication & Slots"]
        P14["14. Logical Replication & Decoding (pgoutput)"]
        P15["15. Declarative Partitioning & FDWs"]
        P16["16. EXPLAIN ANALYZE, pg_stat & Pooling"]
        P13 --> P14 --> P15 --> P16
    end

    P04 ==> P05
    P08 ==> P09
    P06 ==> P13
    P12 ==> P15
```

---

## 📚 Core Books & Documentation Referenced

| Source | Authors / Publisher | Primary Focus |
| :--- | :--- | :--- |
| **PostgreSQL Official Documentation** | PostgreSQL Global Development Group | Authoritative reference for Internals (Ch. 52–74), MVCC, WAL, Indexes, Planner, and Replication |
| **The Internals of PostgreSQL** | Hironobu Suzuki | Deep structural diagrams of Heap pages, MVCC snapshots, `pg_wal`, checkpoints, `VACUUM`, and `HOT` |
| **PostgreSQL 14 Internals** | Egor Rogov | Comprehensive internals of isolation, buffer cache, locking, WAL, B-Trees, GiST, GIN, and query execution |
| **PostgreSQL: Up and Running** | Regina Obe & Leo Hsu (O'Reilly) | Practical architecture, indexing strategies, partitioning, FDWs, and production administration |
| **PostgreSQL Query Optimization** | Henrietta Dombrovskaya et al. | Cost model, selectivity estimation, join ordering, and `EXPLAIN ANALYZE` tuning |

---

## 📑 Complete Chapter Index

### Part 1: Architecture & Storage (Ch. 01–04)
| Ch | Title | Core Concepts |
| :--- | :--- | :--- |
| **01** | [**Process and Memory Architecture**](./Part-1-Architecture-and-Storage/01.%20Process%20and%20Memory%20Architecture%20-%20Postmaster,%20Backends%20and%20Shared%20Memory.md) | `postmaster`, backend processes, `shared_buffers`, `wal_buffers`, `work_mem`, `maintenance_work_mem` |
| **02** | [**Physical Storage, Heap Pages and TOAST**](./Part-1-Architecture-and-Storage/02.%20Physical%20Storage,%20Heap%20Pages%20and%20TOAST%20-%20PGDATA,%20Forks%20and%20Slotted%20Pages.md) | `PGDATA`, `pg_tblspc`, Forks (`_fsm`, `_vm`), 8 KiB `PageHeaderData`, `ItemIdData`, `HeapTupleHeaderData`, `TOAST` |
| **03** | [**Buffer Manager and Page Replacement**](./Part-1-Architecture-and-Storage/03.%20Buffer%20Manager%20and%20Page%20Replacement%20-%20Buffer%20Descriptors,%20Clock-Sweep%20and%20Ring%20Buffers.md) | Buffer Table, Buffer Descriptors, `usage_count`, Clock-Sweep algorithm, Bulk Ring Buffers |
| **04** | [**MVCC, Tuple Visibility and pg_xact**](./Part-1-Architecture-and-Storage/04.%20MVCC,%20Tuple%20Visibility%20and%20pg_xact%20-%20xmin,%20xmax,%20Hint%20Bits%20and%20Snapshots.md) | `txid` / `xid8`, `xmin`/`xmax`, `t_infomask` Hint Bits, `pg_xact` (CLOG), Snapshot `xmin`/`xmax`/`xip_list` |

### Part 2: Concurrency, Recovery & Maintenance (Ch. 05–08)
| Ch | Title | Core Concepts |
| :--- | :--- | :--- |
| **05** | [**Locks, LWLocks, Spinlocks and SSI**](./Part-2-Concurrency-Recovery-and-Maintenance/05.%20Locks,%20LWLocks,%20Spinlocks%20and%20SSI%20-%20Lock%20Modes,%20Deadlocks%20and%20SIREAD.md) | Spinlocks, LWLocks, Heavyweight Locks (8 table modes), Row Locks (`FOR UPDATE`), Deadlock Detector, `SSI` (`SIREAD`) |
| **06** | [**Write-Ahead Logging (pg_wal) and Full-Page Writes**](./Part-2-Concurrency-Recovery-and-Maintenance/06.%20Write-Ahead%20Logging%20%28pg_wal%29%20and%20Full-Page%20Writes%20-%20XLogRecord,%20LSN%20and%20Group%20Commit.md) | `pg_wal` 16 MiB segments, `XLogRecord`, `LSN`, `full_page_writes` (FPW), `wal_level`, Group Commit |
| **07** | [**Checkpoints, bgwriter and Crash Recovery**](./Part-2-Concurrency-Recovery-and-Maintenance/07.%20Checkpoints,%20bgwriter%20and%20Crash%20Recovery%20-%20Checkpointer,%20Redo%20and%20Timeline%20IDs.md) | `checkpointer`, `checkpoint_completion_target`, `bgwriter`, Redo from `REDO` pointer, `pg_control`, Timelines |
| **08** | [**VACUUM, Autovacuum, HOT and XID Wraparound**](./Part-2-Concurrency-Recovery-and-Maintenance/08.%20VACUUM,%20Autovacuum,%20HOT%20and%20XID%20Wraparound%20-%20Dead%20Tuples,%20Visibility%20Map%20and%20Freeze.md) | `VACUUM` vs. `VACUUM FULL`, Visibility Map (`_vm`), `HOT` (Heap-Only Tuples), 32-bit XID Wraparound & `VACUUM FREEZE` |

### Part 3: Query Engine & Indexing (Ch. 09–12)
| Ch | Title | Core Concepts |
| :--- | :--- | :--- |
| **09** | [**Query Pipeline, Parser and Rewriter**](./Part-3-Query-Engine-and-Indexing/09.%20Query%20Pipeline,%20Parser%20and%20Rewriter%20-%20Parse%20Tree,%20Views%20and%20Rule%20System.md) | Lexer/Parser, Analyzer (`Query` tree), Rewriter (Views & Rules), Plan Cache (`PREPARE`/Generic vs. Custom) |
| **10** | [**Cost-Based Planner, Histograms and Statistics**](./Part-3-Query-Engine-and-Indexing/10.%20Cost-Based%20Planner,%20Histograms%20and%20Statistics%20-%20pg_statistic,%20Join%20Order%20and%20GEQO.md) | `ANALYZE`, `pg_statistic` (MCV, Histograms, `correlation`), `CREATE STATISTICS`, System R DP vs. `GEQO` |
| **11** | [**Execution Engine, Joins and Parallel Query**](./Part-3-Query-Engine-and-Indexing/11.%20Execution%20Engine,%20Joins%20and%20Parallel%20Query%20-%20Volcano,%20Hash%20Join,%20JIT%20and%20Workers.md) | Volcano `ExecProcNode`, Seq/Index/Index-Only/Bitmap Scans, Nested Loop/Hash/Merge Joins, Parallel Workers, LLVM JIT |
| **12** | [**Index Access Methods: nbtree, GIN, GiST, SP-GiST and BRIN**](./Part-3-Query-Engine-and-Indexing/12.%20Index%20Access%20Methods%20-%20nbtree,%20Hash,%20GiST,%20SP-GiST,%20GIN%20and%20BRIN.md) | `nbtree` (B-Link + Deduplication), `Hash`, `GiST`, `SP-GiST`, `GIN` (Inverted Posting Trees + Pending List), `BRIN` |

### Part 4: Replication, Partitioning & Operations (Ch. 13–16)
| Ch | Title | Core Concepts |
| :--- | :--- | :--- |
| **13** | [**Physical Streaming Replication and Slots**](./Part-4-Replication-Partitioning-and-Operations/13.%20Physical%20Streaming%20Replication%20and%20Slots%20-%20walsender,%20walreceiver%20and%20Sync%20Standbys.md) | `pg_basebackup`, `walsender`/`walreceiver`, `synchronous_commit`, Replication Slots, `hot_standby_feedback` |
| **14** | [**Logical Replication and Decoding**](./Part-4-Replication-Partitioning-and-Operations/14.%20Logical%20Replication%20and%20Decoding%20-%20pgoutput,%20ReorderBuffer%20and%20Publications.md) | Logical Decoding, `ReorderBuffer`, `pgoutput`, `REPLICA IDENTITY`, Publications/Subscriptions, CDC |
| **15** | [**Declarative Partitioning and Foreign Data Wrappers**](./Part-4-Replication-Partitioning-and-Operations/15.%20Declarative%20Partitioning%20and%20Foreign%20Data%20Wrappers%20-%20Pruning,%20Partitionwise%20Joins%20and%20FDW.md) | Range/List/Hash Partitioning, Static & Runtime Partition Pruning, Partitionwise Joins, `postgres_fdw` Pushdown |
| **16** | [**Observability, EXPLAIN ANALYZE and Connection Pooling**](./Part-4-Replication-Partitioning-and-Operations/16.%20Observability,%20EXPLAIN%20ANALYZE%20and%20Connection%20Pooling%20-%20pg_stat,%20Wait%20Events%20and%20PgBouncer.md) | `EXPLAIN (ANALYZE, BUFFERS)`, `pg_stat_statements`, `pg_stat_activity` Wait Events, PgBouncer Transaction Pooling |

---

## 🔗 Related Modules in This Knowledge Base

- [**Database Internals (General Theory & Distributed Systems)**](../Database-Internals/README.md) — Foundational B-Tree, LSM-Tree, ARIES, Raft/Paxos, and distributed transaction theory.
- [**Operating Systems Engineering**](../Systems-Operating-System/README.md) — OS page cache, `fsync`, processes, shared memory, and I/O hardware.
