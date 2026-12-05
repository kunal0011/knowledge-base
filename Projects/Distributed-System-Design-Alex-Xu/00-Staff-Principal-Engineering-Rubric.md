# Staff & Principal (L6/L7) System Design Rubric & Cross-Cutting Playbook

> **Navigation:** [HLD Home](./README.md) | [Master System Catalog](./System%20Design%20Interview%20-%20Alex%20Xu%20Index.md)

---

## 1. What Separates Senior (L5) from Staff (L6) & Principal (L7)?

At L5, interviewers check whether you can assemble standard components (Load Balancer + App + Cache + DB + Queue) into a working design. At **L6/L7**, the baseline design is assumed—you are graded on **ambiguity resolution, quantitative tradeoffs, failure/blast-radius isolation, operational reality, and organizational leverage**.

| Dimension | Senior (L5) | Staff (L6) | Principal (L7) |
|:---|:---|:---|:---|
| **Scope & Ambiguity** | Asks basic QPS/storage questions | Drives requirements around **business invariants, SLOs, and cost ceilings** | Refames the problem if assumptions are flawed; aligns architecture with **multi-year product roadmap** |
| **Data & Consistency** | "Use SQL for ACID, NoSQL for scale" | Explicitly chooses **isolation levels, quorum ($W + R > N$), outbox/CDC, idempotency** | Designs **multi-region active-active**, bounded staleness, and split-brain recovery |
| **Tail Latency ($P_{99}$)** | Mentions caching & indexing | Quantifies **fan-out $P_{99}$ amplification**, hedged requests, adaptive concurrency | Models **hardware/kernel bottlenecks** (NUMA, zero-copy `sendfile`, L1/L2 cache, GC pauses) |
| **Failure & Blast Radius** | Adds replicas and retries with backoff | Designs **cell-based architecture, shuffle sharding, load shedding, circuit breakers** | Defines **automated failover, chaos testing, and degraded-mode UX contracts** |
| **Migrations & Ops** | "Deploy the new service" | Plans **dual-write, shadow reads, Strangler Fig, backfill verification** | Balances **FinOps ($\$ / \text{req}$)**, team ownership boundaries, and on-call cognitive load |

---

## 2. The 45-Minute Staff/Principal Execution Script

1. **Minutes 0–5 — Frame Constraints & Invariants (Don't just list QPS):**
   - Establish **2–3 non-negotiable invariants** (e.g., *"no double-spend"*, *"bounded staleness $\le 2\text{ s}$"*, *"P99 < 50 ms"*).
   - Clarify **read/write ratio**, **payload size**, **multi-region vs. single-region**, and **cost vs. latency priority**.
2. **Minutes 5–10 — Quantitative Back-of-the-Envelope:**
   - Compute **Peak QPS** ($3\times$–$5\times$ average), **Write Bandwidth (MB/s)**, **Working Set RAM** (hot 20% of keys), and **Storage over 5 years**.
   - Identify the **true bottleneck** upfront (is it IOPS, network egress, lock contention, or fan-out?).
3. **Minutes 10–25 — Core Architecture & Data Model:**
   - Draw the clean **read path** and **write path** separately.
   - Specify exact **partition keys / sort keys** (and check for hot-key skew!).
4. **Minutes 25–38 — Staff Deep Dives (Proactively Lead 2–3):**
   - Pick the hardest parts of *this* system: hot-partition mitigation, idempotency + outbox, tail-latency hedging, or consensus/lease management.
5. **Minutes 38–45 — Failure Modes, SLOs, FinOps & Evolution:**
   - Cover **degraded mode** (fail-open vs. fail-closed), **cell/region failover**, **monitoring/SLOs**, and **zero-downtime migration**.

---

## 3. Essential Staff-Level Quantitative Formulas

### 3.1 Tail-Latency Amplification in Fan-Out Systems
If a single user request fans out in parallel to $N$ backend shards, each with probability $p$ of being slow ($P_{99}$ means $p = 0.01$), the probability that the **entire** request hits at least one slow shard is:
$$P(\text{slow}) = 1 - (1 - p)^N$$
- For $N = 100$ shards and per-shard $P_{99}$ ($p = 0.01$): $1 - 0.99^{100} \approx \mathbf{63.4\%}$ of user requests experience tail latency!
- **Staff Mitigations:** **Hedged requests** (fire backup request after $P_{95}$ delay), **tied requests**, **deadline propagation** (cancel downstream work when caller budget expires), and **shuffle sharding**.

### 3.2 Little's Law & Queueing Saturation
$$L = \lambda \cdot W$$
- $L$: concurrent in-flight requests, $\lambda$: arrival rate (QPS), $W$: average latency (seconds).
- Example: $50{,}000\text{ QPS}$ with $20\text{ ms}$ ($0.02\text{ s}$) latency requires **$1{,}000$ concurrent connections/workers**. If a downstream DB slows to $200\text{ ms}$, concurrency spikes to $10{,}000$—exhausting thread/connection pools unless **bounded queues + load shedding** drop excess work fast.

---

## 4. Cross-Cutting Staff Architecture Patterns

### 4.1 Blast-Radius Isolation: Cell-Based Architecture & Shuffle Sharding
- **Problem:** A single bad tenant, poison-pill message, or config push takes down 100% of customers.
- **Solution:**
  - **Cells:** Partition users into independent fixed-size cells (e.g., 10k tenants/cell) behind a thin stateless **Cell Router**. A bad deploy or outage affects at most $1/C$ of traffic.
  - **Shuffle Sharding:** Assign each tenant a random subset of $k$ workers out of $N$ total workers ($\binom{N}{k}$ combinations). Two tenants rarely share more than 1 worker, isolating noisy neighbors mathematically.

### 4.2 Multi-Region Active-Active & Consistency Matrix
| Requirement | Recommended Pattern | RPO / RTO | Example Systems |
|:---|:---|:---|:---|
| **Global strong consistency** (financial ledger, inventory) | Partitioned Raft / Spanner (TrueTime) or single-leader-per-shard with regional pinning | RPO $= 0$, RTO $\sim$ seconds | Payment System, Digital Wallet, Hotel Reservation |
| **Ultra-low latency, eventual consistency** (feeds, likes, presence) | Active-active local writes + async cross-region CDC + **CRDTs / LWW** | RPO $\sim$ seconds, RTO $\approx 0$ | News Feed, Nearby Friends, Metrics TSDB |
| **Read-heavy global edge** (URLs, static assets, profiles) | Single primary write region + global CDN / read replicas + **versioned cache invalidation** | RPO $\sim$ ms–s, RTO $\sim$ seconds | URL Shortener, YouTube, S3 Object Storage |

### 4.3 Zero-Downtime Database / Service Migration (4-Phase Playbook)
1. **Expand:** Add new schema/store alongside old; keep reading/writing old.
2. **Dual-Write + Backfill:** Write to both old and new (via CDC/Outbox or app dual-write); backfill historical rows with idempotent batch jobs.
3. **Shadow Reads & Parity Diff:** Read from both asynchronously, log discrepancies (`diff == 0` over 7 days), and compare $P_{99}$ latency.
4. **Contract:** Flip read traffic via feature flag (1% → 10% → 100%), stop writing old, and decommission old store.

### 4.4 FinOps & Cost-Per-Request Levers
- **Cross-AZ Data Transfer:** Often exceeds compute cost in Kafka/microservices; use **AZ-aware routing** (consume from local AZ replica).
- **Storage Tiering:** Hot NVMe/RAM (last 24h) → Warm SSD (30d) → Cold Parquet on S3/GCS (5y).
- **Compression & Batching:** Zstd/LZ4 + micro-batching cuts network egress and IOPS by $5\times$–$10\times$.

---

## 5. Top-10 Staff-Level Follow-Up Questions (And What Interviewers Look For)
1. *"Your cache just cold-restarted at peak traffic. How do you prevent a thundering herd?"* → Request coalescing (`singleflight`), probabilistic early expiration, jittered TTLs, and circuit-breaker load shedding at the DB.
2. *"A single celebrity key gets 50% of all traffic. How do you fix hot-key skew?"* → Local L1 in-process cache (short TTL), key salting (`key#0..9` for reads/counters), and read-through request coalescing.
3. *"How do you guarantee exactly-once side effects across DB + Kafka?"* → **Transactional Outbox + CDC (Debezium)** on the producer + **idempotency key** / deduplication table on the consumer.
4. *"How do you know your architecture won't silently corrupt data during a network partition?"* → Fencing tokens on leases, monotonic versions/ETags, and **CRDTs or state-machine preconditions** (`WHERE version = old_version`).
5. *"Your $P_{99}$ jumped $10\times$ while CPU is at 30%. Where do you look?"* → Lock contention, thread-pool queueing, GC stop-the-world pauses, TCP SYN/ephemeral port exhaustion, or downstream connection pool starvation.
