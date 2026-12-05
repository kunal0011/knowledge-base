#!/usr/bin/env python3
"""
Staff-Level LLD Verification Lab
===============================
Demonstrates and tests Staff-level (L6) LLD patterns:
1. Striped-Lock Sharded LRU Cache (low contention + deadlock-free ordering)
2. Deterministic Token-Bucket Rate Limiter with injected Clock Protocol
3. Idempotent Payment State Machine with explicit transition table & concurrency tests
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Protocol, Set


# =====================================================================
# 1. Dependency Injection: Deterministic Clock Protocol
# =====================================================================
class Clock(Protocol):
    def now(self) -> float: ...


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self._t = start
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self._t

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._t += seconds


# =====================================================================
# 2. Sharded (Striped-Lock) LRU Cache
# =====================================================================
class _LRUShard:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.lock = threading.Lock()
        self.data: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str) -> Optional[object]:
        with self.lock:
            if key not in self.data:
                return None
            self.data.move_to_end(key)
            return self.data[key]

    def put(self, key: str, value: object) -> None:
        with self.lock:
            if key in self.data:
                self.data.move_to_end(key)
            self.data[key] = value
            if len(self.data) > self.capacity:
                self.data.popitem(last=False)


class ShardedLRUCache:
    """Eliminates global lock contention by striping keys across N shards."""

    def __init__(self, total_capacity: int, num_shards: int = 16) -> None:
        if total_capacity < num_shards:
            num_shards = max(1, total_capacity)
        per_shard = max(1, total_capacity // num_shards)
        self.shards = [_LRUShard(per_shard) for _ in range(num_shards)]

    def _shard(self, key: str) -> _LRUShard:
        return self.shards[hash(key) % len(self.shards)]

    def get(self, key: str) -> Optional[object]:
        return self._shard(key).get(key)

    def put(self, key: str, value: object) -> None:
        self._shard(key).put(key, value)


# =====================================================================
# 3. Token Bucket Rate Limiter (Striped Locks + Clock DI)
# =====================================================================
@dataclass
class _Bucket:
    tokens: float
    last_refill: float


class TokenBucketLimiter:
    def __init__(self, capacity: float, refill_per_sec: float, clock: Clock, num_shards: int = 16) -> None:
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self.clock = clock
        self.locks = [threading.Lock() for _ in range(num_shards)]
        self.buckets: Dict[str, _Bucket] = {}

    def allow(self, key: str, cost: float = 1.0) -> bool:
        shard_lock = self.locks[hash(key) % len(self.locks)]
        with shard_lock:
            now = self.clock.now()
            b = self.buckets.get(key)
            if b is None:
                b = _Bucket(tokens=self.capacity, last_refill=now)
                self.buckets[key] = b
            elapsed = max(0.0, now - b.last_refill)
            b.tokens = min(self.capacity, b.tokens + elapsed * self.refill_per_sec)
            b.last_refill = now
            if b.tokens >= cost:
                b.tokens -= cost
                return True
            return False


# =====================================================================
# 4. Idempotent Payment State Machine
# =====================================================================
class PaymentState(str, Enum):
    PENDING = "PENDING"
    AUTHORIZED = "AUTHORIZED"
    CAPTURED = "CAPTURED"
    FAILED = "FAILED"


ALLOWED_TRANSITIONS: Dict[PaymentState, Set[PaymentState]] = {
    PaymentState.PENDING: {PaymentState.AUTHORIZED, PaymentState.FAILED},
    PaymentState.AUTHORIZED: {PaymentState.CAPTURED, PaymentState.FAILED},
    PaymentState.CAPTURED: set(),
    PaymentState.FAILED: set(),
}


@dataclass
class PaymentRecord:
    payment_id: str
    amount_cents: int
    state: PaymentState = PaymentState.PENDING


class IdempotentPaymentProcessor:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: Dict[str, PaymentRecord] = {}
        self._exec_count = 0

    def process(self, idempotency_key: str, amount_cents: int) -> PaymentRecord:
        with self._lock:
            if idempotency_key in self._records:
                return self._records[idempotency_key]
            rec = PaymentRecord(payment_id=f"pay_{idempotency_key}", amount_cents=amount_cents)
            self._transition(rec, PaymentState.AUTHORIZED)
            self._transition(rec, PaymentState.CAPTURED)
            self._exec_count += 1
            self._records[idempotency_key] = rec
            return rec

    @staticmethod
    def _transition(rec: PaymentRecord, nxt: PaymentState) -> None:
        if nxt not in ALLOWED_TRANSITIONS[rec.state]:
            raise ValueError(f"Illegal state transition: {rec.state} -> {nxt}")
        rec.state = nxt


# =====================================================================
# Verification Suite
# =====================================================================
def run_tests() -> None:
    # 1. Deterministic Rate Limiter test (0ms, no sleep)
    clk = FakeClock(100.0)
    limiter = TokenBucketLimiter(capacity=3.0, refill_per_sec=1.0, clock=clk)
    assert [limiter.allow("user_1") for _ in range(4)] == [True, True, True, False]
    clk.advance(1.5)
    assert limiter.allow("user_1") is True
    assert limiter.allow("user_1") is False

    # 2. Concurrent Sharded LRU Cache stress test
    cache = ShardedLRUCache(total_capacity=64, num_shards=8)
    def worker(tid: int) -> None:
        for i in range(100):
            k = f"k_{(tid * 7 + i) % 32}"
            cache.put(k, i)
            _ = cache.get(k)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))

    # 3. Concurrent Idempotency test (50 duplicate requests -> 1 execution)
    proc = IdempotentPaymentProcessor()
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: proc.process("idem_xyz", 2500), range(50)))
    assert proc._exec_count == 1
    assert all(r.state == PaymentState.CAPTURED and r.amount_cents == 2500 for r in results)

    print("All Staff-Level LLD verification tests passed!")


if __name__ == "__main__":
    run_tests()
