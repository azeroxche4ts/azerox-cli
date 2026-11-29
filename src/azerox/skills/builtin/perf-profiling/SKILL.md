---
name: perf-profiling
description: Profile CPU, memory, async event-loop, bundle, and query bottlenecks using cProfile, tracemalloc, and benchmarks before optimizing.
---

# Performance Profiling & Optimization

Use this skill when code is slow, high-memory, or hitting concurrency/latency bottlenecks.

## Workflow
1. **Measure first**: Profile with `cProfile`, `time.perf_counter`, `tracemalloc`, or benchmark scripts in `scratch/` before guessing where time goes.
2. **Target real bottlenecks**: Fix O(N²) loops, synchronous I/O inside `async` loops, redundant DB/API calls, unindexed lookups, or oversized payloads.
3. **Verify impact**: Re-run the exact benchmark and full test suite after optimizing to prove speedup with zero correctness regressions.
