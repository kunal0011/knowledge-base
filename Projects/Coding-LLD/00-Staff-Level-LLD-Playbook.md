# Staff-Level (L6) Low-Level Design (LLD) & Architecture Playbook

> **Navigation:** [LLD Home](./README.md) | [Master Index](./LLD%20-%20Design%20Patterns%20%26%20Interview%20Questions%20Index.md) | [Design Patterns Index](./01-Design-Patterns/Design%20Patterns%20-%20Index.md) | [Interview Questions Index](./02-LLD-Interview-Questions/LLD%20Interview%20Questions%20-%20Index.md)
> **Runnable Verification Lab:** [staff_lld_verification_lab.py](./staff_lld_verification_lab.py)

---

## 1. SDE-2 (L4) vs. Senior (L5) vs. Staff (L6) in LLD Interviews

In an L4/L5 LLD interview, listing entities, applying Strategy/State/Observer, and putting a `threading.Lock()` around methods is enough. At **Staff (L6)**, interviewers evaluate **production-grade engineering judgment**:

| Axis | Senior (L5) | Staff (L6) |
|:---|:---|:---|
| **Concurrency** | Coarse global `Lock` on the service | **Striped locks / lock sharding**, `RLock` vs `Semaphore`, non-blocking CAS, avoiding lock-order deadlocks |
| **Testability** | Hardcodes `time.time()`, `uuid4()`, concrete DB | **Dependency Injection** (`Clock`, `IdGenerator`, `Repository` Protocols) for deterministic unit & chaos testing |
| **State & Failures** | Happy-path state enum | **Explicit state-machine transition table**, idempotency keys, bounded queues & **backpressure** |
| **Extensibility** | Applies Strategy / Factory | Designs **stable public APIs / SPIs**, backward-compatible versioning, and avoids over-engineering |
| **Performance** | Correct Big-O | **Zero-allocation hot paths**, avoiding $O(N)$ scans under lock, segmented eviction (e.g., W-TinyLFU vs naive LRU) |

---

## 2. Staff-Level Code Patterns (Beyond Basic GoF)

### Pattern A: Striped Locking (Eliminating Global Lock Contention)
Putting a single `Lock()` on a `Cache`, `RateLimiter`, or `AccountManager` serializes all threads. **Lock Striping** hashes the key into $S$ independent shards (e.g., $S = 64$), cutting contention by $64\times$.
- **Deadlock Rule:** When locking *two* keys (e.g., `transfer(from_acc, to_acc)`), **always acquire shard locks in canonical index order** (`min(s1, s2)` then `max(s1, s2)`), and skip duplicate acquisition if `s1 == s2`.

### Pattern B: Deterministic Time & ID Injection (`Protocol`)
Never call `time.time()` directly inside business logic (like Rate Limiter, TTL Cache, or Hit Counter). Inject a `Clock` protocol:
```python
class Clock(Protocol):
    def now(self) -> float: ...
```
In production, pass `time.monotonic`; in tests, pass a `FakeClock` to verify boundary conditions (`t = 59.999` vs `t = 60.000`) deterministically in **0 ms** without `time.sleep()`.

### Pattern C: Explicit State Machine + Idempotency Guard
For Payment Systems, Elevator Controllers, Vending Machines, and Circuit Breakers, encode allowed transitions in an explicit `ALLOWED_TRANSITIONS: dict[State, set[State]]` table instead of scattered `if/elif` checks, and protect mutating operations with an `IdempotencyStore`.

### Pattern D: Bounded Queues & Backpressure
Unbounded in-memory queues (`queue.Queue()`) in Pub-Sub, Logging, or Task Schedulers cause **OOM crashes** when consumers lag. Staff-level designs specify **bounded capacity** + an explicit overflow policy (`BLOCK`, `DROP_OLDEST`, or `REJECT_FAST`).

---

## 3. When NOT to Use Design Patterns (Anti-Patterns)

| Pattern | Common Misuse | Staff-Level Alternative |
|:---|:---|:---|
| **Singleton** | Global mutable state hidden inside classes (breaks parallel unit tests) | **Dependency Injection** from the composition root (`main()`) |
| **Deep Inheritance** | `Vehicle -> FourWheeler -> ElectricCar -> LuxuryElectricCar` | **Composition + Strategy/Capabilities** (`has_charger`, `size_category`) |
| **Premature Abstract Factory** | Creating 6 factory interfaces for 1 concrete type | Plain constructor / simple factory function until 2+ families exist |
| **Synchronous Observer** | Running slow I/O inside `notify()` while holding a state lock | **Async event queue / snapshot copy** outside the lock |

---

## 4. Staff-Level Follow-Up Matrix Across Top LLD Questions

| Question | Baseline Pattern (L5) | Staff-Level Follow-Up (L6) |
|:---|:---|:---|
| [01. Parking Lot](./02-LLD-Interview-Questions/01-Parking-Lot/Design%20a%20Parking%20Lot.md) | Strategy + Factory | Concurrent entry gates reserving the same spot → **optimistic CAS / per-floor lock + min-heap of free spots** |
| [02. Elevator System](./02-LLD-Interview-Questions/02-Elevator-System/Design%20an%20Elevator%20System.md) | State + Strategy (LOOK) | Starvation prevention, overweight/emergency override, **decoupled dispatcher event loop** |
| [16. Cache](./02-LLD-Interview-Questions/16-Cache/Design%20a%20Cache.md) | Doubly Linked List + HashMap | **Sharded LRU** to remove global lock contention; **scan-resistant W-TinyLFU** |
| [17. Pub-Sub](./02-LLD-Interview-Questions/17-Pub-Sub/Design%20a%20Pub-Sub%20Messaging%20System.md) | Observer + Executor | **Per-subscriber offset + bounded queue + dead-letter queue (DLQ)** + slow-consumer isolation |
| [18. Task Scheduler](./02-LLD-Interview-Questions/18-Task-Scheduler/Design%20a%20Task%20Scheduler.md) | Min-Heap + Worker Pool | **Condition-variable wakeups** (no busy polling), cron jitter, graceful shutdown & task cancellation |
| [22. Rate Limiter](./02-LLD-Interview-Questions/22-Rate-Limiter/Design%20a%20Rate%20Limiter.md) | Token Bucket / Sliding Window | **Striped per-key locks**, `Clock` DI, lazy refill without background timer threads |
| [24. Payment System](./02-LLD-Interview-Questions/24-Payment-System/Design%20a%20Payment%20Processing%20System.md) | Strategy + State | **Idempotency key + transactional outbox**, double-entry ledger invariants, timeout reconciliation |
| [50. Circuit Breaker](./02-LLD-Interview-Questions/50-Circuit-Breaker/Design%20a%20Circuit%20Breaker.md) | State Pattern (Closed/Open/Half-Open) | **Sliding ring-buffer failure rate**, single-probe `HALF_OPEN` gate, bulkhead isolation |
