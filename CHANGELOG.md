# Changelog

All notable changes to `github.com/google/go-lru` (`package lru`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

---

## [1.3.0] - 2026-12-16

### Changed
- **OpenTelemetry Submodule Dependency Update (`github.com/google/go-lru/otellru`)**:
  - Updated `go.opentelemetry.io/otel` modules (`otel`, `otel/metric`, `otel/sdk/metric`, `otel/sdk`, `otel/trace`, `otel/log`) from `v1.46.0` to `v1.47.0` and `golang.org/x/sys` from `v0.47.0` to `v0.48.0` (#34).
- **Strict `GOMEMLIMIT=0` Handling in `DefaultRuntimePressureFunc`**:
  - Updated `DefaultRuntimePressureFunc(0)` to return `+Inf` (sanitized to `max(1.0, CompactionThreshold, EvictionThreshold)`) when `GOMEMLIMIT=0` instead of `0.0`, while guarding against non-`KindUint64` runtime metric samples and uint64 subtraction underflow (#35).

### Fixed
- **Core Cache Engines, 32-Bit/64-Bit Bounds & Counter Saturation**:
  - Enforced 32-bit/64-bit physical bounds in `ArenaRadixCache` (`maxPrefixArenaBytes`, `maxPrefixMergeHeadroom`, `maxPrefixPreInsertLimit`, `maxHashSlotsCap`, `maxHashSlotsEntries`) and added single-pass prefix split/merge arena rebuilds while preserving exposed zero-copy string immutability and inline `hashTag21` bits (#35).
  - Aligned zero-weight `Put`/`Replace` watermark reconciliation (`reconcileZeroPutWatermarksAfterEvict`, `replaceResizeOrEvictLocked`, `onEntryDeleted`) across `MapCache`, `RadixCache`, and `ArenaRadixCache` (#35).
  - Saturated `EvictedWeight*`, `DeletedSinceCompact`, and `PeakEntryLen` counters across single-shard and `ShardedCache` aggregation to prevent counter wrap-around and preserve OpenTelemetry monotonic sum invariants (#35).
- **Pressure Coordination, Callback Re-Entrancy & Runtime Fast-Snap Hardening**:
  - Hardened in-hook seqlock/phase synchronization, cross-cache nested hook split resolution, abnormal-exit (`panic`/`runtime.Goexit`) fast-tag tainting and fail-closed reclamation, and Dekker pre-hook live-GID pruning (`preHookSnapWaiters`, `activeSnapSamplers`, exited/panicked sequence watermarks) (#35).
  - Failed closed on truncated 16 MiB all-stacks dumps across lineage-map pruning sites (with `exitedSamplerPruneThreshold` backoff), required exact runtime delimiters in stack GID parsing (`parseDelimitedUint64`), triggered elided-stack in-hook recapture even when an outer hook frame is visible, and switched `hasDeepLogicalOuterStack` to zero-allocation `runtime.Callers(2, pcs[:36])` (#35).
  - Hardened runtime struct offset discovery for 32-bit, big-endian, and `GOEXPERIMENT=staticlockranking` (including negative `sched.nmidlelocked`), refactored `goidFastSnap` to support up to 256 Ps with 32-bit unaligned fallback and pre-pin idle gating, cached `GOMAXPROCS > 256` fast-fail, and failed closed whenever `schedProcresizeWordIdx < 0` (#35).
- **`cmd/benchcheck` CLI & Validation**:
  - Rejected alias flag conflicts and explicit empty path flags/positional arguments (while permitting `-summary ""`), enforced strict JSON decoding (`DisallowUnknownFields`, trailing-token rejection, and target rule bound validation), reported `+Inf` for `0 -> >0` higher-is-better metric deltas, handled Go verbose benchmark headers and canonical benchmark names, and propagated write-mode `Close()` errors in `appendSummaryFile` (#35).

---

## [1.2.0] - 2026-11-02

### Added
- **Production Orbax Memory Footprint Benchmark & Target-Bounded Regression Verification (`cmd/benchcheck`)**:
  - Added `Benchmark_Production_MemoryFootprint` measuring live `heap-B/entry` across `MapCache`, `RadixCache`, and `ArenaRadixCache` at 32K 187-byte production Orbax checkpoint paths (#24).
  - Extended `./cmd/benchcheck` with `-allow-within-targets` (default `true`) and calibrated low-iteration noise floors across all 92 target-enforced `Benchmark_*` sub-benchmarks (#24, #25, #30).

### Changed
- **`ArenaRadixCache` Contiguous `prefixArena`, Open-Addressed `hashSlots`, and `hash/maphash` Lookup & Compaction Engine**:
  - Replaced per-node `string` headers and `map[uint64]uint32` node index with a contiguous `prefixArena []byte` (managed via a 32-slot `freePrefixSpans` table and 1-slot `putPrefixSpan` eviction handoff) and an open-addressed flat hash table `hashSlots []arenaHashSlot` indexed by seeded 64-bit `hash/maphash` (`arenaHashTag` + Robin Hood backshift deletion), shrinking `arenaRadixNode[V]` to 48 bytes (for 8-byte `V`) and making it 100% pointer-free (`noscan`) for scalar/pointer-free value types (#23, #24, #25, #28).
  - Packed a 21-bit `hashTag` and 17-bit saturating full-key byte length (`keyLen`) into `arenaRadixNode`, enabling `O(1)` length rejection and zero-allocation backward suffix verification (`verifyKey`), single-pass key reconstruction (`reconstructKey`), inlined `hashSlots` probe loops across `Get`/`Peek`/`Put`/`Replace` lookup helpers, single-walk sibling-chain insertion/splitting (`findChildWithPrev` / `linkChildAt`), and in-place parent-sibling prefix collapsing (`tryCollapseSiblingPrefixInPlaceLocked`) (#24, #25, #28, #31).
  - Added `compactHashSlotsLocked` fast path in `ArenaRadixCache.Compact()` to remap or re-index `hashSlots` directly via `slot.tag` when `collisionCount == 0` (~2x faster `Compact()` and up to 1.37x faster Tier 2 pressure shedding) (#29).
- **In-Place Node Recycling on Capacity Turnover & Single-Hash Sharded Routing**:
  - Added steady-state capacity-turnover node recycling in `MapCache` (`recycledEntry`) and `RadixCache` (`recycleNodes [2]*radixNode[V]`) to reuse evicted node structs in-place during `Put` (#25).
  - Switched `DefaultShardFunc` to seeded 64-bit `hash/maphash` and added single-hash `arenaShards` routing in `ShardedCache` (`arenaShardAndHash` -> `*WithHash`) so sharded `BackendArenaRadix` point operations hash each key once (#23, #25).
- **Zero-RMW Amortized Pressure Sampling (`lockWithPressure`)**:
  - Eliminated pre-lock atomic RMW operations on the 255/256 cached-write fast path in `lockWithPressure` by tracking per-shard write sequences (`localWriteSeq` / `windowSampleDue`) under `mu.Lock()` and adopting coordinator samples via seqlock reads (#26).
- **CI & Documentation Updates**:
  - Upgraded GitHub Actions workflow dependencies and synchronized architecture and performance documentation with empirical benchmarks (#27, #30).

### Fixed
- **Lock-Free `atomicPool` Fronting for Zero-Allocation Stack & Runtime Metrics Pools Under `-race`**:
  - Fronted stack-dump and `runtime/metrics` sample pools (`metricsSamplePool`, `gomemlimitSamplePool`, `stackBufPool`) with a 64-slot lock-free `atomicPool` (using a TTAS `Load() != nil` pre-check before `Swap(nil)`) backed by `sync.Pool`, preventing Go's race detector from randomly dropping 25% of pooled buffers in `sync.Pool.Put` (#32).

---

## [1.1.0] - 2026-10-27

### Added
- **Concurrency-Scalable Sharded LRU Cache (`NewShardedCache`, `WithShards`, `WithShardFunc`, `DefaultShardFunc`)**:
  - Added `NewShardedCache[V any](maxSize uint64, shards int, shardFn ShardFunc, opts ...Option) Cache[V]`, `WithShards(shards int)`, `WithShardFunc(fn ShardFunc)`, and `DefaultShardFunc(key string, numShards int) int` (zero-allocation 64-bit FNV-1a routing with a bitmask fast path for power-of-two shard counts) across `BackendMap`, `BackendRadix`, and `BackendArenaRadix` (#21).
  - Evenly partitions capacity (`maxSize`) and Tier 2 critical-pressure retention targets across `shards` independent LRU instances (`maxSize / shards`, with the first `maxSize % shards` shards receiving `+1` so shard capacities sum to `maxSize`).
  - Coordinates cross-shard memory-pressure sampling (`DeletePrefix` and `EvaluateMemoryPressure` share a single pressure sample across shards while tracking per-shard and coordinator reclamation epochs and causal sample sequences) and serializes `OnEvictValue` / `OnEvictEntry` callbacks per cache instance with full synchronous and spawned-descendant re-entrancy protection and panic isolation.
  - Aggregates point-in-time `Stats()` across shards with `0 allocs/op` and full `github.com/google/go-lru/otellru` compatibility.

### Changed
- **Benchmark Target Calibration & Noise Floors (`cmd/benchcheck`)**:
  - Recalibrated benchmark targets, added low-iteration allocation noise floors, and enforced `pipefail` in the CI benchmark workflow (#19).

### Fixed
- **Low-Pressure Epoch Fast-Forward Across Re-Entrant Reclamations**:
  - Avoids spurious `PressureFunc` resampling when concurrent overflow samplers perform re-entrant reclamations (`Delete` / `Compact`) during a low-pressure (`< CompactionThreshold`) sample window while preserving forced resampling on external reclamations (#20).

---

## [1.0.0] - 2026-10-22

### Added
- **Zero-Allocation `Stats()` Telemetry Snapshot (`Cache.Stats()`)**:
  - Extended `Cache[V any]` with `Stats() Stats` (and `StatsProvider` interface) across `MapCache`, `RadixCache`, and `ArenaRadixCache`, exposing `Get`/`Peek` hits & misses, eviction counts & weights by `EvictionReason` (`Evictions(reason)` and `EvictedWeight(reason)` helpers), capacity & zero-weight entry gauges, mutation outcomes (`Put`, `Replace`, `Delete`, `DeletePrefix`), two-tier memory pressure & compaction/shed triggers, watermark gauges (`DeletedSinceCompact`, `PeakEntryLen`), and `ArenaRadixCache` node state & FNV-1a hash-fallback counters with `0 allocs/op`.
- **Asynchronous OpenTelemetry Submodule (`github.com/google/go-lru/otellru`)**:
  - Added standalone `otellru` Go submodule registering 16 asynchronous/observable OTel counters and gauges (`lru.cache.requests`, `lru.cache.evictions`, `lru.cache.evicted_weight`, `lru.cache.size`, `lru.cache.max_size`, `lru.cache.entries`, `lru.cache.zero_weight_entries`, `lru.cache.mutations`, `lru.cache.memory_pressure`, `lru.cache.compactions`, `lru.cache.pressure_sheds`, `lru.cache.reclaim_epochs`, `lru.cache.deleted_since_compact`, `lru.cache.peak_entries`, `lru.cache.arena.nodes`, `lru.cache.arena.hash_fallbacks`) via a single batch `Meter.RegisterCallback` with pre-allocated `attribute.Set` options (`0 allocs/op` per scrape) while keeping the root `go.mod` zero-dependency.
- **Range-Over-Function Iterators (`All`, `Keys`, `Values`, Go 1.23+)**:
  - Extended `Cache[V any]` and implemented `All() iter.Seq2[string, V]`, `Keys() iter.Seq[string]`, and `Values() iter.Seq[V]` across `MapCache`, `RadixCache`, and `ArenaRadixCache`, traversing live entries in deterministic MRU-to-LRU order under `RLock` without altering recency (with `0 allocs/op` on `Values()` across all backends and `0 allocs/op` on `MapCache.All()` / `MapCache.Keys()`).
- **Eviction & Removal Callbacks (`WithOnEvictValue` & `WithOnEvictEntry`)**:
  - Added `EvictionReason` (`EvictionReasonCapacity`, `EvictionReasonPressure`, `EvictionReasonDeleted`, `EvictionReasonReplaced`) with `String()`.
  - Added `WithOnEvictValue[V any](func(value V, reason EvictionReason))` for zero-key-reconstruction value lifecycle notifications (e.g., buffer pool recycling) and `WithOnEvictEntry[V any](func(key string, value V, reason EvictionReason))` for full key+value notifications across `MapCache`, `RadixCache`, and `ArenaRadixCache`.
- **Automated Benchmark Regression & Target Verification (`cmd/benchcheck`)**:
  - Added `./cmd/benchcheck` CLI and CI enforcement for absolute performance targets and PR regression checks.

### Changed
- **Generic Intrusive Doubly-Linked List in `MapCache`**: Replaced `container/list` in `MapCache` with a strongly typed generic intrusive doubly-linked list (`entry[V]` / `entryList[V]`), eliminating `any` interface boxing, cutting new-entry node allocations in half (`1 alloc/entry`), and reducing `MapCache` 100K-entry live heap footprint by ~29.4% (`115.0 heap-B/entry`).
- **Hot-Path Locking, Inlining, Hashing & Reclamation Optimizations**: Placed `sync.RWMutex` after lookup-hot fields in `arenaRadix` to avoid cache-line false sharing; optimized `Peek` locking (`RLock` with atomic hit/miss counters), inlined hot LRU list & pressure reclamation helpers, vectorized FNV-1a hashing, and gated `Delete` / Tier 1 inline pressure checks on compaction slack.
- **Go 1.22–1.26 Language & Standard Library Modernization**: Adopted `sync.WaitGroup.Go`, `for range` over integers, `slices.Backward`, `slices.Concat`, `math/rand/v2` across tests and benchmarks, deduplicated reflection helpers (`isNilFunc`, `isZeroValue`), unified backend helpers, decomposed invariant checks, and enforced `gocyclo <= 15`.
- **Generic `Cache[V any]` & `PressureAwareCache[V any]` API**: Parameterized `Cache[V any]`, `PressureAwareCache[V any]`, `New[V any]`, `NewMapCache[V any]`, `NewRadixCache[V any]`, and `NewArenaRadixCache[V any]` by value type `V any`, eliminating wrapper interface boilerplate.
- **Configurable Entry Weighing (`WithWeigher`)**: Added `WithWeigher[V any](func(key string, value V) uint64)` with a default unit weight of `1` per entry when omitted.
- **Idiomatic Cache Method Vocabulary**: Standardized `Cache[V any]` operations to `Put`, `Delete`, `Get`, `Peek`, `Replace`, and `DeletePrefix`.

### Fixed
- **Callback & Pressure Re-Entrancy, Compaction, and Radix/OTel Invariants**: Hardened eviction and pressure callback re-entrancy, synchronized compaction with active iterators, and tightened radix tree and OpenTelemetry registration invariants.

---

## [0.0.1] - 2026-04-20

### Added
- **Standalone Module & Package Identity**: Published under `module github.com/google/go-lru` with idiomatic `package lru` import surface.
- **Unified Constructor & Configurable Backends**:
  - `lru.New(maxSize uint64, opts ...Option) Cache` entry point supporting `lru.WithBackend(backend)` across `BackendMap` (default), `BackendRadix`, and `BackendArenaRadix`.
  - Direct engine constructors `lru.NewMapCache`, `lru.NewRadixCache`, and `lru.NewArenaRadixCache`, with differential state-machine tests, multi-goroutine race stress tests, and `WithInvariantChecking` runtime structural verification.
- **Ergonomic `ValueType` Wrappers (`values.go`)**:
  - `StringValue` (`NewStringValue`), `BytesValue` (`NewBytesValue`), and generic `SizedValue[T]` (`NewSizedValue[T]`, `NewValue[T]`) so callers can cache `string`, `[]byte`, and arbitrary types without boilerplate struct definitions.
- **Two-Tier Memory-Pressure Reclamation (`PressureAwareCache`)**:
  - All three backends (`MapCache`, `RadixCache`, and `ArenaRadixCache`) implement `PressureAwareCache` (`Compact()` and `EvaluateMemoryPressure()`).
  - Configurable via `WithPressureFunc`, `WithMemoryBudget`, `WithCompactionThreshold` (Tier 1 lossless compaction), `WithEvictionThreshold` (Tier 2 proactive LRU tail shedding + compaction), `WithEvictionRetentionRatio`, and `DefaultRuntimePressureFunc`.
- **Documentation & Runnable Examples**:
  - `example_test.go` with `pkg.go.dev` runnable examples (`ExampleNew`, `ExampleNew_eviction`, `ExampleNew_backendsAndDeletePrefix`, `ExampleNew_memoryPressure`).
  - Concise user guide in `README.md` backed by `docs/architecture.md` and `docs/performance.md`.
- **Automated GitHub Actions CI**:
  - `.github/workflows/ci.yml`: formatting (`gofmt -s`, `goimports`), static analysis (`go vet`, `golangci-lint`), `go mod tidy` verification, `-race` unit/differential/concurrency tests, runnable examples, and statement coverage reporting.
  - `.github/workflows/benchmarks.yml`: automated performance and resource footprint benchmarking (`ns/op`, `B/op`, `allocs/op`, `heap-B/entry`, `reclaimed-B/op`) with `benchstat` PR regression comparison.

---

## Release & Versioning Workflow

To cut a new semantic version release (e.g. `v1.3.0` and `otellru/v1.3.0`):

```bash
# 1. Verify formatting, static analysis, race-enabled test suite, and examples (root and otellru)
test -z "$(gofmt -s -l .)"
test -z "$(goimports -l .)"
go vet ./...
golangci-lint run
go test -race ./...
go test -v -run=^Example ./...
(cd otellru && go vet ./... && golangci-lint run && go test -race ./... && go test -v -run=^Example ./...)

# 2. Verify benchmark & resource usage suite
go test -run=^$ -bench=. -benchmem -benchtime=10ms ./...
(cd otellru && go test -run=^$ -bench=. -benchmem -benchtime=10ms ./...)

# 3. Update otellru/go.mod to require github.com/google/go-lru v1.3.0 (if releasing together),
#    then create and push annotated semantic version tags
git tag -a v1.3.0 -m "Release v1.3.0"
git tag -a otellru/v1.3.0 -m "Release otellru/v1.3.0"
git push origin --tags
```
