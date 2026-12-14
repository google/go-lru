// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package lru

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"runtime"
	"runtime/metrics"
	"runtime/pprof"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func hasKey[V any](c Cache[V], key string) bool {
	_, ok := c.Peek(key)
	return ok
}

func TestPressure_CriticalPressureSheddingAndZeroSizeRetention(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("PreservesZeroSizeEntriesAfterByteTargetMet", func(t *testing.T) {
				// Arrange
				pressure := 0.0
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				// Put 1 positive-size entry (60B) at LRU tail, followed by 50 zero-size entries toward MRU.
				_, err := cache.Put("lru_60", testData{value: 1, dataSize: 60})
				require.NoError(t, err)
				for i := range 50 {
					_, err = cache.Put("zero_"+string(rune('A'+i)), testData{value: 0, dataSize: 0})
					require.NoError(t, err)
				}

				// Act: trigger critical-pressure shedding (targetSize = 50, targetZeroCount = 25).
				pressure = 0.95
				evicted := cache.EvaluateMemoryPressure()

				// Assert: "lru_60" plus the 25 oldest zero-size entries are shed (26 total),
				// while the 25 newest zero-size entries remain in the cache.
				require.Len(t, evicted, 26)
				assert.False(t, hasKey(cache, "lru_60"))
				assert.False(t, hasKey(cache, "zero_A"))
				assert.True(t, hasKey(cache, "zero_"+string(rune('A'+49))))
			})

			t.Run("ManyZeroPlusOneByteShedsZeroSizeEntries", func(t *testing.T) {
				// Arrange
				pressure := 0.0
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				for i := range 100 {
					_, err := cache.Put(fmt.Sprintf("z-%03d", i), testData{value: 0, dataSize: 0})
					require.NoError(t, err)
				}
				_, err := cache.Put("one_byte", testData{value: 1, dataSize: 1})
				require.NoError(t, err)

				// Act: Critical pressure must shed ~50 zero-size entries even though currentSize == 1 <= targetSize (50).
				pressure = 0.95
				evicted := cache.EvaluateMemoryPressure()

				// Assert
				assert.GreaterOrEqual(t, len(evicted), 50)
				assert.True(t, hasKey(cache, "one_byte"))
			})

			t.Run("ZeroAtTailPlusLargeMRU", func(t *testing.T) {
				// Arrange
				pressure := 0.0
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				for i := range 10 {
					_, err := cache.Put(fmt.Sprintf("z-%02d", i), testData{value: 0, dataSize: 0})
					require.NoError(t, err)
				}
				_, err := cache.Put("mru_60", testData{value: 1, dataSize: 60})
				require.NoError(t, err)

				// Act: Critical pressure (targetSize = 50, targetLen = 5) must shed mru_60 and retain 5 zero-size entries.
				pressure = 0.95
				evicted := cache.EvaluateMemoryPressure()

				// Assert
				assert.Len(t, evicted, 6)
				assert.False(t, hasKey(cache, "mru_60"))
				assert.True(t, hasKey(cache, "z-09"))
			})

			t.Run("ForegroundZeroSizeShedding", func(t *testing.T) {
				// Arrange: Configure critical pressure (0.95) and 50% retention.
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return 0.95 }),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				)

				// Act: Put 100 zero-size entries via foreground Put under critical pressure.
				totalEvicted := 0
				for i := range 100 {
					evicted, err := cache.Put(fmt.Sprintf("fg_zero_%03d", i), testData{value: 0, dataSize: 0})
					require.NoError(t, err)
					totalEvicted += len(evicted)
				}

				// Assert: Foreground writes shed 99 older zero-size entries, retaining only the latest MRU entry.
				assert.Equal(t, 99, totalEvicted)
				assert.False(t, hasKey(cache, "fg_zero_000"))
				assert.True(t, hasKey(cache, "fg_zero_099"))
			})

			t.Run("PositiveTailPlusZeroSizeEntriesShedTogether", func(t *testing.T) {
				// Arrange: Put 1 entry of 51B at tail (targetSize = 50B) followed by 100 zero-size entries.
				pressure := 0.0
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				_, err := cache.Put("tail_51", testData{value: 1, dataSize: 51})
				require.NoError(t, err)
				for i := range 100 {
					_, err = cache.Put(fmt.Sprintf("z_%03d", i), testData{value: 0, dataSize: 0})
					require.NoError(t, err)
				}

				// Act: EvaluateMemoryPressure under 0.95 must shed both "tail_51" and 50 zero-size entries (51 total).
				pressure = 0.95
				evicted := cache.EvaluateMemoryPressure()

				// Assert
				assert.Len(t, evicted, 51)
				assert.False(t, hasKey(cache, "tail_51"))
				assert.False(t, hasKey(cache, "z_000"))
				assert.True(t, hasKey(cache, "z_099"))
			})

			t.Run("PreservesPositiveEntriesBelowTargetSizeAndIsIdempotent", func(t *testing.T) {
				// Arrange: 50 positive-size 10B entries (500B == targetSize) + 2 zero-size entries at MRU.
				pressure := 0.0
				cache := b.fn(
					1000,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				for i := range 50 {
					_, err := cache.Put(fmt.Sprintf("pos_%02d", i), testData{value: 1, dataSize: 10})
					require.NoError(t, err)
				}
				_, err := cache.Put("zero_1", testData{value: 0, dataSize: 0})
				require.NoError(t, err)
				_, err = cache.Put("zero_2", testData{value: 0, dataSize: 0})
				require.NoError(t, err)

				// Act: Invoke EvaluateMemoryPressure() 6 times under sustained critical pressure (0.95).
				pressure = 0.95
				evicted1 := cache.EvaluateMemoryPressure()
				var subsequentEvicted int
				for range 5 {
					subsequentEvicted += len(cache.EvaluateMemoryPressure())
				}

				// Assert: Call 1 evicts only 1 zero-size entry (zero_1); Calls 2..6 evict 0 entries;
				// all 50 positive-size entries (500B) and zero_2 remain intact.
				assert.Len(t, evicted1, 1)
				assert.Zero(t, subsequentEvicted)
				assert.True(t, hasKey(cache, "pos_00"))
				assert.True(t, hasKey(cache, "pos_49"))
				assert.False(t, hasKey(cache, "zero_1"))
				assert.True(t, hasKey(cache, "zero_2"))
			})

			t.Run("SinglePassCursorSkipsRetainedZeroSizeTailEntries", func(t *testing.T) {
				// Arrange: Populate 1,000 zero-size entries at the LRU tail followed by 1x1B entry ("p_seed")
				// and 500x1B entries ("p_0000".."p_0499") toward MRU (501B total > targetSize 500B).
				pressure := 0.0
				cache := b.fn(
					1000,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				for i := range 1000 {
					_, err := cache.Put(fmt.Sprintf("z_%04d", i), testData{value: 0, dataSize: 0})
					require.NoError(t, err)
				}
				_, err := cache.Put("p_seed", testData{value: 1, dataSize: 1})
				require.NoError(t, err)
				for i := range 500 {
					_, err = cache.Put(fmt.Sprintf("p_%04d", i), testData{value: 1, dataSize: 1})
					require.NoError(t, err)
				}

				// First critical-pressure evaluation sheds "p_seed" (1B) + 500 oldest zero-size entries ("z_0000".."z_0499"),
				// naturally establishing the retained zero-size watermark at 500 while keeping "z_0500".."z_0999" at the LRU tail.
				pressure = 0.95
				evictedInitial := cache.EvaluateMemoryPressure()
				require.Len(t, evictedInitial, 501)

				// Grow the MRU entry by +100B under critical pressure (bringing currentSize to 600B > targetSize 500B),
				// which sheds 100x1B entries ("p_0000".."p_0099") past the 500 retained zero-size tail entries in a single pass.
				err = cache.Replace("p_0499", testData{value: 1, dataSize: 101})
				require.NoError(t, err)

				// Assert: All 500 retained zero-size tail entries survive while the 100 oldest 1B entries were evicted.
				assert.True(t, hasKey(cache, "z_0500"))
				assert.True(t, hasKey(cache, "z_0999"))
				assert.False(t, hasKey(cache, "p_0000"))
				assert.False(t, hasKey(cache, "p_0099"))
				assert.True(t, hasKey(cache, "p_0100"))
				assert.True(t, hasKey(cache, "p_0499"))
			})
		})
	}
}

func TestPressure_ForegroundMutations(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("ForegroundPutShedsOldestEntriesAcrossAllBackends", func(t *testing.T) {
				// Arrange: Configure critical pressure (0.95) and 50% retention (targetSize = 50B).
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return 0.95 }),
					WithEvictionRetentionRatio(0.50),
				)

				// Act: Put 4 entries of 20B each (80B total > 50B targetSize).
				_, err := cache.Put("k1", testData{value: 1, dataSize: 20})
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 20})
				require.NoError(t, err)
				_, err = cache.Put("k3", testData{value: 3, dataSize: 20})
				require.NoError(t, err)
				_, err = cache.Put("k4", testData{value: 4, dataSize: 20})
				require.NoError(t, err)

				// Assert: Foreground pressure reclamation sheds oldest entries (k1, k2) across all 3 backends.
				assert.False(t, hasKey(cache, "k1"))
				assert.False(t, hasKey(cache, "k2"))
				assert.True(t, hasKey(cache, "k3"))
				assert.True(t, hasKey(cache, "k4"))
			})

			t.Run("ForegroundDeleteTriggersTier2SheddingOfRemainingExcess", func(t *testing.T) {
				// Arrange: Put 4 entries of 20B (80B total) at 0.0 pressure, then raise pressure to 0.95 (targetSize = 50B).
				pressure := 0.0
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				)

				_, err := cache.Put("p/1", testData{value: 1, dataSize: 20})
				require.NoError(t, err)
				_, err = cache.Put("p/2", testData{value: 2, dataSize: 20})
				require.NoError(t, err)
				_, err = cache.Put("other/3", testData{value: 3, dataSize: 20})
				require.NoError(t, err)
				_, err = cache.Put("other/4", testData{value: 4, dataSize: 20})
				require.NoError(t, err)

				// Act: Delete "other/4" (leaving 60B > targetSize 50B) under 0.95 critical pressure.
				pressure = 0.95
				_, ok := cache.Delete("other/4")

				// Assert: Foreground Delete also triggers Tier 2 shedding of "p/1" (oldest 20B) so currentSize drops to 40B <= 50B.
				require.True(t, ok)
				assert.False(t, hasKey(cache, "p/1"))
				assert.True(t, hasKey(cache, "p/2"))
				assert.True(t, hasKey(cache, "other/3"))
			})

			t.Run("ReplaceProtectsUpdatedEntryUnderTier2Shedding", func(t *testing.T) {
				// Arrange: k1 (20B) at LRU tail, k2 (30B) at MRU head, maxSize = 100, targetSize = 50.
				pressure := 0.10
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				)

				_, err := cache.Put("k1", testData{value: 1, dataSize: 20})
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 30})
				require.NoError(t, err)

				// Act: Raise pressure to 0.95 and grow LRU tail entry k1 by +10 (20 -> 30, currentSize = 60 > 50).
				pressure = 0.95
				err = cache.Replace("k1", testData{value: 1, dataSize: 30})

				// Assert: Replace protects the updated entry k1 and sheds unprotected k2 to meet targetSize.
				require.NoError(t, err)
				assert.True(t, hasKey(cache, "k1"))
				assert.False(t, hasKey(cache, "k2"))
			})

			t.Run("ProtectedMRUEntryAboveTargetSizeDoesNotSpuriouslyAdvanceEpoch", func(t *testing.T) {
				// Arrange: Empty cache with maxSize=1000, retention=0.50 (targetSize=500), and critical pressure 0.95.
				probe := newPressureProbe(0.95)
				cache := b.fn(
					1000,
					WithInvariantChecking(true),
					WithEvictionRetentionRatio(0.50),
					probe.Option(),
				).(PressureAwareCache[testData])

				// Act: Put a single 800B entry (> targetSize 500B). Because it is the protected MRU head
				// and there are no older entries or dirty index buckets, 0 evictions and 0 compactions occur.
				var evicted []testData
				var err error
				advanced := observeEpochAdvance(t, probe, cache, func() {
					evicted, err = cache.Put("protected_jumbo", testData{value: 1, dataSize: 800})
				})

				// Assert: The reclamation epoch must not advance because no memory was evicted or compacted.
				require.NoError(t, err)
				assert.Empty(t, evicted)
				assert.False(t, advanced)
			})

			t.Run("ReplaceWithZeroDeltaProtectsMRUHeadUnderCriticalPressure", func(t *testing.T) {
				// Arrange: Put "head" (800B > targetSize 500B) under critical pressure (0.95).
				cache := b.fn(
					1000,
					WithInvariantChecking(true),
					WithEvictionRetentionRatio(0.50),
					WithPressureFunc(func() float64 { return 0.95 }),
				)
				_, err := cache.Put("head", testData{value: 1, dataSize: 800})
				require.NoError(t, err)
				require.True(t, hasKey(cache, "head"))

				// Act: Call Replace("head", 800B) on the MRU head entry.
				err = cache.Replace("head", testData{value: 2, dataSize: 800})

				// Assert: Updating the MRU head with sizeDelta == 0 must protect the MRU head just like sizeDelta > 0.
				require.NoError(t, err)
				assert.True(t, hasKey(cache, "head"))
			})

			t.Run("ZeroByteErasureAndSelfEvictionDoNotSpuriouslyAdvanceReclaimEpoch", func(t *testing.T) {
				// Arrange: Populate 100B cache with 3 zero-size tail entries and 1 100B MRU entry under Tier 1 pressure (0.80).
				probe := newPressureProbe(0.80)
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					probe.Option(),
				).(PressureAwareCache[testData])
				_, err := cache.Put("z_erase", testData{value: 0, dataSize: 0})
				require.NoError(t, err)
				_, err = cache.Put("z_prefix/1", testData{value: 0, dataSize: 0})
				require.NoError(t, err)
				_, err = cache.Put("z_self_evict", testData{value: 0, dataSize: 0})
				require.NoError(t, err)
				_, err = cache.Put("mru_full", testData{value: 1, dataSize: 100})
				require.NoError(t, err)

				// Act: Delete a 0B entry, prefix-erase a 0B entry, and self-evict a 0B entry via Replace (+10B when avail == 0).
				advanced := observeEpochAdvance(t, probe, cache, func() {
					_, _ = cache.Delete("z_erase")
					cache.DeletePrefix("z_prefix/")
					err = cache.Replace("z_self_evict", testData{value: 1, dataSize: 10})
				})
				require.NoError(t, err)

				// Assert: Because currentSize remained 100B (0 bytes freed) and no compaction ran, the reclamation epoch must not advance.
				assert.False(t, advanced)
				assert.True(t, hasKey(cache, "mru_full"))
			})

			t.Run("ReplaceNetByteGrowthUnderTier1PressureDoesNotAdvanceReclaimEpoch", func(t *testing.T) {
				// Arrange: Put "small" (10B) and "target" (20B) in a 100B cache under Tier 1 pressure (0.80).
				probe := newPressureProbe(0.80)
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					probe.Option(),
				).(PressureAwareCache[testData])

				_, err := cache.Put("small", testData{value: 1, dataSize: 10})
				require.NoError(t, err)
				_, err = cache.Put("target", testData{value: 1, dataSize: 20})
				require.NoError(t, err)

				// Act: Grow "target" by +80B (to 100B). This evicts "small" (10B), so net currentSize increases from 30B to 100B.
				advanced := observeEpochAdvance(t, probe, cache, func() {
					err = cache.Replace("target", testData{value: 1, dataSize: 100})
				})

				// Assert: Because net cache memory grew from 30B to 100B and no compaction occurred, the reclamation epoch must not advance.
				require.NoError(t, err)
				assert.False(t, advanced)
				assert.False(t, hasKey(cache, "small"))
				require.True(t, hasKey(cache, "target"))
				assert.NoError(t, cache.Replace("target", testData{value: 2, dataSize: 100}))
			})
		})
	}
}

func TestPressure_KeyAndPrefixMissesDoNotEvictLiveEntriesUnderCriticalPressure(t *testing.T) {
	missOps := []struct {
		name string
		act  func(t *testing.T, c Cache[testData])
	}{
		{
			name: "DeleteMiss",
			act: func(t *testing.T, c Cache[testData]) {
				t.Helper()
				_, ok := c.Delete("absent_key")
				assert.False(t, ok)
			},
		},
		{
			name: "ReplaceMiss",
			act: func(t *testing.T, c Cache[testData]) {
				t.Helper()
				err := c.Replace("absent_key", testData{value: 1, dataSize: 10})
				assert.ErrorIs(t, err, ErrEntryNotExist)
			},
		},
		{
			name: "DeletePrefixMiss",
			act: func(t *testing.T, c Cache[testData]) {
				t.Helper()
				c.DeletePrefix("absent_prefix/")
			},
		},
	}

	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			for _, op := range missOps {
				t.Run(op.name, func(t *testing.T) {
					// Arrange: Populate cache with "victim" (300B) and "protected_head" (500B) at low pressure (0.10)
					// so currentSize is 800B > targetSize (500B), then raise pressure to 0.95 before the miss operation.
					pressure := 0.10
					cache := b.fn(
						1000,
						WithInvariantChecking(true),
						WithEvictionRetentionRatio(0.50),
						WithPressureFunc(func() float64 { return pressure }),
					)

					_, err := cache.Put("victim", testData{value: 1, dataSize: 300})
					require.NoError(t, err)

					_, err = cache.Put("protected_head", testData{value: 2, dataSize: 500})
					require.NoError(t, err)
					require.True(t, hasKey(cache, "victim"))
					require.True(t, hasKey(cache, "protected_head"))

					// Act: Perform a key/prefix miss under critical pressure.
					pressure = 0.95
					op.act(t, cache)

					// Assert: A key or prefix miss must be a state no-op and must not evict live entries.
					assert.True(t, hasKey(cache, "victim"))
					assert.True(t, hasKey(cache, "protected_head"))
				})
			}
		})
	}
}

func TestPressure_ShedAndCompactZeroSizeWatermarkAccuracyWhenTargetLenStopsShedding(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("ProtectedMRUHeadPutThenEvaluate", func(t *testing.T) {
				// Arrange: Populate 100B cache at 0.10 pressure with 5x8B positive-size entries (40B total)
				// followed by 4 zero-size entries.
				pressure := 0.10
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
					WithPressureFunc(func() float64 { return pressure }),
				).(PressureAwareCache[testData])

				for i := range 5 {
					_, err := cache.Put(fmt.Sprintf("p8_%d", i), testData{value: 1, dataSize: 8})
					require.NoError(t, err)
				}
				for i := range 4 {
					_, err := cache.Put(fmt.Sprintf("z_%d", i), testData{value: 0, dataSize: 0})
					require.NoError(t, err)
				}

				// Act: Under critical pressure (0.95), insert "mru_60" (60B), then call EvaluateMemoryPressure().
				pressure = 0.95
				evicted1, err := cache.Put("mru_60", testData{value: 1, dataSize: 60})
				require.NoError(t, err)
				require.Len(t, evicted1, 5)

				evicted2 := cache.EvaluateMemoryPressure()

				// Assert: EvaluateMemoryPressure must evict "mru_60" plus 2 zero-size entries (3 total),
				// leaving 2 zero-size entries in the cache.
				assert.Len(t, evicted2, 3)
				assert.False(t, hasKey(cache, "z_0"))
				assert.False(t, hasKey(cache, "z_1"))
				assert.True(t, hasKey(cache, "z_2"))
				assert.True(t, hasKey(cache, "z_3"))
			})
		})
	}
}

func TestPressure_DeleteEmptyPrefixInvalidationAndEmptyNoOp(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("NonEmptyCacheDeleteEmptyPrefixInvalidatesStaleCachedPressure", func(t *testing.T) {
				// Arrange: Populate cache and seed critical pressure (0.95) before resetting via DeletePrefix("").
				probe := newPressureProbe(0.10)
				c := b.fn(
					200,
					WithInvariantChecking(true),
					WithEvictionRetentionRatio(0.50),
					probe.Option(),
				).(PressureAwareCache[testData])

				_, err := c.Put("pre_1", testData{value: 1, dataSize: 40})
				require.NoError(t, err)

				probe.Set(0.95)
				_ = c.EvaluateMemoryPressure()
				probe.Set(0.10)

				// Act: DeletePrefix("") on a non-empty cache must advance the reclamation epoch and invalidate cached pressure.
				advanced := observeEpochAdvance(t, probe, c, func() {
					c.DeletePrefix("")
				})

				// Assert
				assert.True(t, advanced)
				_, err = c.Put("post_1", testData{value: 1, dataSize: 60})
				require.NoError(t, err)
				_, err = c.Put("post_2", testData{value: 2, dataSize: 60})
				require.NoError(t, err)
				assert.True(t, hasKey(c, "post_1"))
				assert.True(t, hasKey(c, "post_2"))
			})

			t.Run("InFlightSampleAcrossReclamationDoesNotClearPressureNeedsRefresh", func(t *testing.T) {
				// Arrange: Goroutine 1 starts sampling 0.95 before DeletePrefix("") reclaims the cache
				// and pressure returns to 0.10.
				var blockSample atomic.Bool
				var currentPressure atomic.Uint64
				currentPressure.Store(math.Float64bits(0.10))
				inSample := make(chan struct{})
				releaseSample := make(chan struct{})

				c := b.fn(
					100,
					WithInvariantChecking(true),
					WithEvictionRetentionRatio(0.50),
					WithPressureFunc(func() float64 {
						if blockSample.CompareAndSwap(true, false) {
							close(inSample)
							<-releaseSample
							return 0.95
						}
						return math.Float64frombits(currentPressure.Load())
					}),
				).(PressureAwareCache[testData])

				_, err := c.Put("seed", testData{value: 1, dataSize: 20})
				require.NoError(t, err)

				blockSample.Store(true)
				done := make(chan struct{})
				go func() {
					defer close(done)
					_ = c.EvaluateMemoryPressure()
				}()
				<-inSample

				// Act: Reclaim all entries while the stale 0.95 sample is in-flight, then release the sampler.
				c.DeletePrefix("")
				close(releaseSample)
				<-done

				// Assert: Stale pre-reclamation 0.95 sample was rejected; subsequent inserts above targetSize (50B) at 0.10 survive.
				_, err = c.Put("k1", testData{value: 1, dataSize: 40})
				require.NoError(t, err)
				_, err = c.Put("k2", testData{value: 2, dataSize: 40})
				require.NoError(t, err)
				assert.True(t, hasKey(c, "k1"))
				assert.True(t, hasKey(c, "k2"))
			})
		})
	}
}

func TestPressure_EmptyPrefixOnAlreadyEmptyCacheDoesNotInvalidate(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("ZeroAllocsOnEmptyCache", func(t *testing.T) {
				// Arrange: Create a fresh empty cache.
				cache := b.fn(1000, WithInvariantChecking(true))

				// Act & Assert: Calling DeletePrefix("") on an already-empty cache must allocate 0 objects.
				allocs := testing.AllocsPerRun(20, func() {
					cache.DeletePrefix("")
				})
				assert.Zero(t, allocs,
					"%s.DeletePrefix(\"\") on an already-empty cache allocated memory on every call", b.name)
			})

			t.Run("DoesNotForceConcurrentWriterToResamplePressureOnEmptyCache", func(t *testing.T) {
				// Arrange: Empty cache where Goroutine A samples healthy 0.10 pressure for Put,
				// and while Goroutine A is about to return from PressureFunc, Goroutine B calls
				// DeletePrefix("") on the already-empty cache.
				var cache Cache[testData]
				var writerSamples atomic.Int32
				var interceptWriter atomic.Bool
				writerInSample := make(chan struct{})
				releaseWriter := make(chan struct{})

				cache = b.fn(
					1000,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if interceptWriter.CompareAndSwap(true, false) {
							writerSamples.Add(1)
							close(writerInSample)
							<-releaseWriter
							return 0.10
						}
						if writerSamples.Load() > 0 {
							writerSamples.Add(1)
						}
						return 0.10
					}),
				)

				interceptWriter.Store(true)
				insertDone := make(chan error, 1)
				go func() {
					_, err := cache.Put("k1", testData{value: 1, dataSize: 10})
					insertDone <- err
				}()
				<-writerInSample

				// Act: Call DeletePrefix("") on the already-empty cache while Goroutine A is in flight.
				cache.DeletePrefix("")
				close(releaseWriter)
				require.NoError(t, <-insertDone)

				// Assert: Because the cache was already empty and clean, DeletePrefix("") must not
				// advance the reclamation epoch or force Goroutine A to re-run PressureFunc.
				assert.Equal(t, int32(1), writerSamples.Load(),
					"%s.DeletePrefix(\"\") on an already-empty cache advanced the reclamation epoch and forced concurrent Put to re-sample PressureFunc", b.name)
			})
		})
	}
}

func TestPressure_ConcurrentColdStartZeroPressureAndPostReclamationSampling(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("ColdStartConcurrentCriticalPressure", func(t *testing.T) {
				// Arrange
				var blockFirst atomic.Bool
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.0))
				entered := make(chan struct{})
				release := make(chan struct{})

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if blockFirst.CompareAndSwap(true, false) {
							close(entered)
							<-release
						}
						return math.Float64frombits(pressureBits.Load())
					}),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				_, err := cache.Put("k1", testData{value: 1, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("tmp", testData{value: 3, dataSize: 10})
				require.NoError(t, err)
				_, _ = cache.Delete("tmp")

				// Invalidate cached pressure via Compact() to simulate cold uninitialized pressure before spike.
				cache.Compact()
				pressureBits.Store(math.Float64bits(0.95))
				blockFirst.Store(true)

				// Act: Goroutine 1 blocks inside PressureFunc() while Goroutine 2 calls EvaluateMemoryPressure().
				done1 := make(chan []testData, 1)
				go func() {
					done1 <- cache.EvaluateMemoryPressure()
				}()
				<-entered

				evicted2 := cache.EvaluateMemoryPressure()
				close(release)
				evicted1 := <-done1

				// Assert: Goroutine 2 itself sheds k1 (40B) down to targetSize (50B) while Goroutine 1 is blocked.
				assert.Len(t, evicted2, 1)
				assert.Empty(t, evicted1)
				assert.False(t, hasKey(cache, "k1"))
				assert.True(t, hasKey(cache, "k2"))
			})

			t.Run("ZeroPressureConcurrentNoFalseEviction", func(t *testing.T) {
				// Arrange
				var blockFirst atomic.Bool
				entered := make(chan struct{})
				release := make(chan struct{})

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if blockFirst.CompareAndSwap(true, false) {
							close(entered)
							<-release
						}
						return 0.0
					}),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				_, err := cache.Put("k0", testData{value: 0, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("k1", testData{value: 1, dataSize: 40})
				require.NoError(t, err)

				blockFirst.Store(true)

				// Act: Goroutine 1 blocks inside PressureFunc() returning 0.0 while Goroutine 2 evaluates pressure.
				done1 := make(chan []testData, 1)
				go func() {
					done1 <- cache.EvaluateMemoryPressure()
				}()
				<-entered

				evicted2 := cache.EvaluateMemoryPressure()
				close(release)
				evicted1 := <-done1

				// Assert: Zero pressure (0.0) must never fabricate EvictionThreshold or shed entries.
				assert.Empty(t, evicted2)
				assert.Empty(t, evicted1)
				assert.True(t, hasKey(cache, "k0"))
				assert.True(t, hasKey(cache, "k1"))
			})

			t.Run("ReentrantZeroPressureNoFalseEviction", func(t *testing.T) {
				// Arrange
				var cache PressureAwareCache[testData]
				reentrant := false
				cache = b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if reentrant && cache != nil {
							_ = cache.EvaluateMemoryPressure()
						}
						return 0.0
					}),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				_, err := cache.Put("k0", testData{value: 0, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("k1", testData{value: 1, dataSize: 40})
				require.NoError(t, err)

				// Act: Enable re-entrant EvaluateMemoryPressure() inside PressureFunc() returning 0.0.
				reentrant = true
				evicted := cache.EvaluateMemoryPressure()

				// Assert: Neither re-entrant nor outer call evicts entries when pressure is 0.0.
				assert.Empty(t, evicted)
				assert.True(t, hasKey(cache, "k0"))
				assert.True(t, hasKey(cache, "k1"))
			})

			t.Run("PostReclamationClearsLastSampledPressure", func(t *testing.T) {
				// Arrange
				var blockFirst atomic.Bool
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.95))
				entered := make(chan struct{})
				release := make(chan struct{})

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if blockFirst.CompareAndSwap(true, false) {
							close(entered)
							<-release
						}
						return math.Float64frombits(pressureBits.Load())
					}),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				// Seed high pressure (0.95) in cachedPressureBits, then reclaim and restore healthy pressure (0.10).
				_ = cache.EvaluateMemoryPressure()
				cache.DeletePrefix("")
				pressureBits.Store(math.Float64bits(0.10))

				_, err := cache.Put("k1", testData{value: 1, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("tmp", testData{value: 3, dataSize: 10})
				require.NoError(t, err)
				_, _ = cache.Delete("tmp")
				cache.Compact()

				blockFirst.Store(true)

				// Act: Goroutine 1 blocks sampling 0.10 while Goroutine 2 evaluates pressure after reclamation.
				done1 := make(chan []testData, 1)
				go func() {
					done1 <- cache.EvaluateMemoryPressure()
				}()
				<-entered

				evicted2 := cache.EvaluateMemoryPressure()
				close(release)
				evicted1 := <-done1

				// Assert: Post-reclamation writer must not read stale pre-reclamation 0.95 pressure and evict k1.
				assert.Empty(t, evicted2)
				assert.Empty(t, evicted1)
				assert.True(t, hasKey(cache, "k1"))
				assert.True(t, hasKey(cache, "k2"))
			})
		})
	}
}

func TestPressure_EpochInvalidationAndResamplingSynchronization(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("NoPostReclamationRepoisoningOfLastSampled", func(t *testing.T) {
				// Arrange
				var blockNext atomic.Bool
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				entered := make(chan struct{})
				release := make(chan struct{})

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if blockNext.CompareAndSwap(true, false) {
							close(entered)
							<-release
						}
						return math.Float64frombits(pressureBits.Load())
					}),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				_, err := cache.Put("k1", testData{value: 1, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 40})
				require.NoError(t, err)

				pressureBits.Store(math.Float64bits(0.95))
				_, err = cache.Put("k4", testData{value: 4, dataSize: 30})
				require.NoError(t, err)
				require.False(t, hasKey(cache, "k1"))
				require.False(t, hasKey(cache, "k2"))
				require.True(t, hasKey(cache, "k4"))

				// Restore healthy pressure (0.10) and block Goroutine 1 inside fresh pressure sampling.
				pressureBits.Store(math.Float64bits(0.10))
				blockNext.Store(true)
				done1 := make(chan []testData, 1)
				go func() {
					done1 <- cache.EvaluateMemoryPressure()
				}()
				<-entered

				// Act: While Goroutine 1 is in flight, Goroutine 2 inserts k5 and calls EvaluateMemoryPressure().
				evictedK5, err := cache.Put("k5", testData{value: 5, dataSize: 30})
				require.NoError(t, err)
				evicted2 := cache.EvaluateMemoryPressure()
				close(release)
				evicted1 := <-done1

				// Assert
				assert.Empty(t, evictedK5)
				assert.Empty(t, evicted2)
				assert.Empty(t, evicted1)
				assert.True(t, hasKey(cache, "k4"))
				assert.True(t, hasKey(cache, "k5"))
			})

			t.Run("SampledEpochMismatchResamplesFreshPressureOutsideLock", func(t *testing.T) {
				// Arrange: Create real reclaimable slack so a concurrent Compact() bumps the reclamation epoch while Put samples.
				inFirstSample := make(chan struct{})
				proceedSample := make(chan struct{})
				var armed atomic.Bool
				var trapFirst atomic.Bool

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if !armed.Load() {
							return 0.10
						}
						if trapFirst.CompareAndSwap(true, false) {
							close(inFirstSample)
							<-proceedSample
						}
						return 0.95
					}),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				_, err := cache.Put("keep_zero", testData{value: 0, dataSize: 0})
				require.NoError(t, err)
				_, err = cache.Put("scratch", testData{value: 1, dataSize: 10})
				require.NoError(t, err)
				_, ok := cache.Delete("scratch")
				require.True(t, ok)
				trapFirst.Store(true)
				armed.Store(true)

				donePut := make(chan error, 1)
				go func() {
					_, err := cache.Put("k1", testData{value: 1, dataSize: 60})
					donePut <- err
				}()
				<-inFirstSample

				// Bump the reclamation epoch via real compaction while Put's initial pressure sample is in flight.
				cache.Compact()
				close(proceedSample)

				// Act
				err = <-donePut
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 20})
				require.NoError(t, err)

				// Assert: Put re-sampled 0.95 outside lock instead of reading 0.0 from the invalidated pressure cache.
				assert.False(t, hasKey(cache, "k1"))
				assert.True(t, hasKey(cache, "k2"))
			})

			t.Run("NormalPressureDeletePreservesReclaimEpoch", func(t *testing.T) {
				// Arrange: Put 3 entries at normal 0.10 pressure (< CompactionThreshold 0.75).
				var samples atomic.Int32
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithEvictionRetentionRatio(0.50),
					WithPressureFunc(func() float64 {
						samples.Add(1)
						return 0.10
					}),
				)
				_, err := cache.Put("k1", testData{value: 1, dataSize: 20})
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("k3", testData{value: 3, dataSize: 40})
				require.NoError(t, err)
				samples.Store(0)

				// Act: Delete k1 at normal pressure while k2 and k3 (80B > targetSize 50B) remain in the cache.
				_, ok := cache.Delete("k1")

				// Assert: Normal-pressure Delete samples once, does not retry or shed remaining entries.
				require.True(t, ok)
				assert.Equal(t, int32(1), samples.Load())
				assert.False(t, hasKey(cache, "k1"))
				assert.True(t, hasKey(cache, "k2"))
				assert.True(t, hasKey(cache, "k3"))
			})

			t.Run("EvaluateMemoryPressureResamplesOnEpochAdvanceBeforeLock", func(t *testing.T) {
				// Arrange
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				var blockEval atomic.Bool
				evalSampled := make(chan struct{})
				releaseEval := make(chan struct{})

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						p := math.Float64frombits(pressureBits.Load())
						if blockEval.CompareAndSwap(true, false) {
							close(evalSampled)
							<-releaseEval
						}
						return p
					}),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				_, err := cache.Put("seed_1", testData{value: 1, dataSize: 5})
				require.NoError(t, err)
				_, err = cache.Put("seed_2", testData{value: 2, dataSize: 5})
				require.NoError(t, err)
				_, _ = cache.Delete("seed_1")

				pressureBits.Store(math.Float64bits(0.95))
				blockEval.Store(true)

				doneEval := make(chan []testData, 1)
				go func() {
					doneEval <- cache.EvaluateMemoryPressure()
				}()
				<-evalSampled

				pressureBits.Store(math.Float64bits(0.10))
				cache.Compact()
				_, err = cache.Put("live_1", testData{value: 1, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("live_2", testData{value: 2, dataSize: 40})
				require.NoError(t, err)

				// Act: Release Goroutine A so it acquires c.mu.Lock() in EvaluateMemoryPressure().
				close(releaseEval)
				evicted := <-doneEval

				// Assert
				assert.Empty(t, evicted)
				assert.True(t, hasKey(cache, "live_1"))
				assert.True(t, hasKey(cache, "live_2"))
			})

			t.Run("DeleteDuringInFlightSamplerInvalidatesReclaimEpoch", func(t *testing.T) {
				// Arrange
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				var blockSampler atomic.Bool
				samplerInFlight := make(chan struct{})
				releaseSampler := make(chan struct{})

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if blockSampler.CompareAndSwap(true, false) {
							close(samplerInFlight)
							<-releaseSampler
							return 0.95
						}
						return math.Float64frombits(pressureBits.Load())
					}),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
				)

				_, err := cache.Put("k1", testData{value: 1, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("k3", testData{value: 3, dataSize: 10})
				require.NoError(t, err)

				blockSampler.Store(true)
				donePut := make(chan []testData, 1)
				go func() {
					ev, _ := cache.Put("k4", testData{value: 4, dataSize: 20})
					donePut <- ev
				}()
				<-samplerInFlight

				// Act
				_, ok := cache.Delete("k1")
				require.True(t, ok)

				close(releaseSampler)
				evicted := <-donePut

				// Assert
				assert.Empty(t, evicted)
				assert.True(t, hasKey(cache, "k2"))
				assert.True(t, hasKey(cache, "k3"))
				assert.True(t, hasKey(cache, "k4"))
			})

			t.Run("PanicDuringEpochResampleDoesNotDoubleUnlockOrRunCheckInvariantsUnlocked", func(t *testing.T) {
				if b.name == "RadixCache" {
					t.Skip("RadixCache does not perform structural compaction on Compact() per M-03")
				}
				// Arrange
				var armed atomic.Bool
				var sampleCount atomic.Int32
				firstSampleReady := make(chan struct{})
				epochBumped := make(chan struct{})

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if !armed.Load() {
							return 0.10
						}
						n := sampleCount.Add(1)
						if n == 1 {
							close(firstSampleReady)
							<-epochBumped
							return 0.10
						}
						panic("synthetic PressureFunc failure during resample")
					}),
				).(PressureAwareCache[testData])

				_, err := cache.Put("k1", testData{value: 1, dataSize: 20})
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 20})
				require.NoError(t, err)
				_, _ = cache.Delete("k1")
				armed.Store(true)

				panicObserved := make(chan any, 1)
				go func() {
					defer func() {
						panicObserved <- recover()
					}()
					_ = cache.EvaluateMemoryPressure()
				}()

				<-firstSampleReady
				cache.Compact()
				close(epochBumped)

				// Act
				recovered := <-panicObserved

				// Assert
				require.Equal(t, "synthetic PressureFunc failure during resample", recovered)
				assert.True(t, hasKey(cache, "k2"))
			})

			t.Run("ChildGoroutineReclaimingInsidePressureFuncTerminatesInBoundedRetries", func(t *testing.T) {
				testChildGoroutineReclaimingInsidePressureFunc(t, b)
			})

			t.Run("ExhaustedEpochRetriesUseLatestEpochPressure", func(t *testing.T) {
				testExhaustedEpochRetriesUseLatestEpochPressure(t, b)
			})
		})
	}
}

func testChildGoroutineReclaimingInsidePressureFunc(t *testing.T, b backendDef) {
	t.Helper()
	// Arrange
	var cacheRef Cache[testData]
	var inChild atomic.Bool
	var parentSampleCalls atomic.Int32

	cache := b.fn(
		500,
		WithInvariantChecking(true),
		WithPressureFunc(func() float64 {
			if cacheRef != nil && inChild.CompareAndSwap(false, true) {
				parentSampleCalls.Add(1)
				done := make(chan struct{})
				go func() {
					defer func() {
						inChild.Store(false)
						close(done)
					}()
					_, _ = cacheRef.Put("tmp_item", testData{value: 1, dataSize: 1})
					cacheRef.DeletePrefix("tmp_")
				}()
				<-done
			}
			return 0.95
		}),
		WithEvictionRetentionRatio(0.50),
	)
	cacheRef = cache

	// Act
	parentSampleCalls.Store(0)
	_, err := cache.Put("target_key", testData{value: 1, dataSize: 10})
	_ = cache.(PressureAwareCache[testData]).EvaluateMemoryPressure()

	// Assert: Both Put and EvaluateMemoryPressure attribute child-goroutine reclamations to the parent sampler (1 parent sample each = 2 total).
	require.NoError(t, err)
	assert.True(t, hasKey(cache, "target_key"))
	assert.Equal(t, int32(2), parentSampleCalls.Load())
}

func testExhaustedEpochRetriesUseLatestEpochPressure(t *testing.T, b backendDef) {
	t.Helper()
	// Arrange
	var cache PressureAwareCache[testData]
	var currentPressure atomic.Uint64
	currentPressure.Store(math.Float64bits(0.10))

	var interceptCaller atomic.Bool
	sampleEntered := make(chan struct{}, 4)
	sampleProceed := make(chan struct{}, 4)

	cache = b.fn(
		1000,
		WithInvariantChecking(true),
		WithEvictionRetentionRatio(0.50),
		WithPressureFunc(func() float64 {
			if interceptCaller.Load() {
				sampleEntered <- struct{}{}
				<-sampleProceed
				return 0.95
			}
			return math.Float64frombits(currentPressure.Load())
		}),
	).(PressureAwareCache[testData])

	_, err := cache.Put("survivor", testData{value: 1, dataSize: 600})
	require.NoError(t, err)

	interceptCaller.Store(true)
	done := make(chan []testData, 1)
	go func() {
		done <- cache.EvaluateMemoryPressure()
	}()

	for attempt := range 3 {
		<-sampleEntered
		interceptCaller.Store(false)
		if attempt == 2 {
			currentPressure.Store(math.Float64bits(0.10))
		}
		_, _ = cache.Put("tmp", testData{value: 1, dataSize: 10})
		_, _ = cache.Delete("tmp")
		cache.Compact()
		if attempt == 2 {
			_ = cache.EvaluateMemoryPressure()
		}
		if attempt < 2 {
			interceptCaller.Store(true)
		}
		sampleProceed <- struct{}{}
	}

	// Act
	evicted := <-done

	// Assert
	assert.Empty(t, evicted)
	assert.True(t, hasKey(cache, "survivor"))
}

func TestPressure_ReentrancyAndOverflowSamplerCoordination(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("ReentrantPressureFuncDoesNotStackOverflow", func(t *testing.T) {
				// Arrange
				var pac PressureAwareCache[testData]
				reentered := false
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if !reentered && pac != nil {
							reentered = true
							_ = pac.EvaluateMemoryPressure()
						}
						return 0.95
					}),
				)
				pac = cache.(PressureAwareCache[testData])
				_, err := cache.Put("k1", testData{value: 1, dataSize: 80})
				require.NoError(t, err)

				// Act & Assert: EvaluateMemoryPressure must not infinitely recurse.
				evicted := pac.EvaluateMemoryPressure()
				assert.True(t, reentered)
				assert.Len(t, evicted, 1)
			})

			t.Run("ReentrantCompactFollowedByEvaluateDoesNotReinvokePressureFunc", func(t *testing.T) {
				// Arrange
				var pac PressureAwareCache[testData]
				reentrantCall := false
				invocations := 0

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						invocations++
						if reentrantCall && pac != nil {
							reentrantCall = false
							pac.Compact()
							_ = pac.EvaluateMemoryPressure()
						}
						return 0.50
					}),
				)
				pac = cache.(PressureAwareCache[testData])

				_, err := cache.Put("seed", testData{value: 1, dataSize: 10})
				require.NoError(t, err)
				invocations = 0
				reentrantCall = true

				// Act
				_ = pac.EvaluateMemoryPressure()

				// Assert
				assert.Equal(t, 1, invocations)
			})

			t.Run("ThreePlusConcurrentCallersReentrantPressureFuncNoStackOverflow", func(t *testing.T) {
				testThreePlusConcurrentCallersReentrant(t, b)
			})

			testOverflowAndWatermarkReentrancy(t, b)
		})
	}
}

func testThreePlusConcurrentCallersReentrant(t *testing.T, b backendDef) {
	t.Helper()
	// Arrange: 4 concurrent callers enter fresh pressure sampling during cold start in deterministic order
	// so G1 holds the primary sampler slot (order == 1), G2 holds the fallback sampler slot (order == 2), and G3 + G4
	// execute the 3rd+ overflow path (order == 3, 4).
	const numCallers = 4
	var pac PressureAwareCache[testData]
	var cache Cache[testData]
	var activeDepth sync.Map
	var maxDepth atomic.Int32
	var enteredCount atomic.Int32
	var overflowDone atomic.Int32
	firstEntered := make(chan struct{})
	secondEntered := make(chan struct{})
	allEntered := make(chan struct{})
	releaseHolders := make(chan struct{})

	cache = b.fn(
		100,
		WithInvariantChecking(true),
		WithPressureFunc(func() float64 {
			gid := testGoroutineID()
			val, _ := activeDepth.LoadOrStore(gid, new(atomic.Int32))
			depthPtr := val.(*atomic.Int32)
			d := depthPtr.Add(1)
			defer depthPtr.Add(-1)

			for {
				prev := maxDepth.Load()
				if d <= prev || maxDepth.CompareAndSwap(prev, d) {
					break
				}
			}
			if d > 1 {
				return 0.10
			}

			order := enteredCount.Add(1)
			switch order {
			case 1:
				close(firstEntered)
			case 2:
				close(secondEntered)
			case numCallers:
				close(allEntered)
			}
			<-allEntered

			// G3 and G4 (3rd+ overflow callers) make re-entrant cache calls while G1 and G2 are still inside PressureFunc.
			if (order == 3 || order == 4) && pac != nil {
				pac.Compact()
				_ = pac.EvaluateMemoryPressure()
				_, _ = cache.Put(fmt.Sprintf("reentrant_%d", order), testData{value: 1, dataSize: 10})
				_, _ = cache.Delete(fmt.Sprintf("reentrant_%d", order))
				if overflowDone.Add(1) == numCallers-2 {
					close(releaseHolders)
				}
			}
			if order <= 2 {
				<-releaseHolders
			}
			return 0.10
		}),
	)
	pac = cache.(PressureAwareCache[testData])

	// Act: Launch G1 first (primary), then G2 (fallback), then G3 and G4 (overflow).
	var wg sync.WaitGroup
	wg.Go(func() {
		_ = pac.EvaluateMemoryPressure()
	})
	<-firstEntered

	wg.Go(func() {
		_ = pac.EvaluateMemoryPressure()
	})
	<-secondEntered

	for range numCallers - 2 {
		wg.Go(func() {
			_ = pac.EvaluateMemoryPressure()
		})
	}
	wg.Wait()

	// Assert: Every goroutine's PressureFunc recursion depth stayed strictly 1 (no stack overflow)
	// and concurrent re-entrant reclamations inside G3/G4 did not force low-pressure retries (enteredCount == 4).
	assert.Equal(t, int32(1), maxDepth.Load())
	assert.Equal(t, int32(numCallers), enteredCount.Load())
	assert.False(t, hasKey(cache, "reentrant_3"))
	assert.False(t, hasKey(cache, "reentrant_4"))
}

func testOverflowAndWatermarkReentrancy(t *testing.T, b backendDef) {
	t.Helper()
	t.Run("ReentrantReclamationInsidePressureFuncNotOverwrittenByStoreSampledPressure", func(t *testing.T) {
		// Arrange: PressureFunc performs a re-entrant Compact() (which marks the cache reclaimed)
		// and returns the pre-reclamation reading 0.95 on that call while subsequent calls return 0.10.
		var pac PressureAwareCache[testData]
		var reentrantCompact atomic.Bool
		var currentPressure atomic.Uint64
		currentPressure.Store(math.Float64bits(0.10))

		cache := b.fn(
			200,
			WithInvariantChecking(true),
			WithEvictionRetentionRatio(0.50),
			WithPressureFunc(func() float64 {
				if reentrantCompact.CompareAndSwap(true, false) && pac != nil {
					pac.Compact()
					return 0.95
				}
				return math.Float64frombits(currentPressure.Load())
			}),
		)
		pac = cache.(PressureAwareCache[testData])

		for i := range 5 {
			_, err := cache.Put(fmt.Sprintf("k-%d", i), testData{value: int64(i), dataSize: 10})
			require.NoError(t, err)
		}
		_, _ = cache.Delete("k-0")

		// Act: Trigger fresh pressure sampling with reentrantCompact enabled, then insert 80B at 0.10 pressure
		// (bringing total occupancy to 130B > targetSize 100B).
		reentrantCompact.Store(true)
		_, err := cache.Put("k-after", testData{value: 10, dataSize: 10})
		require.NoError(t, err)
		evicted, err := cache.Put("k-large", testData{value: 11, dataSize: 80})
		require.NoError(t, err)

		// Assert: Because Compact() reclaimed memory during PressureFunc, the pre-reclamation 0.95 reading
		// did not overwrite the post-reclamation pressure state, so k-large and all surviving keys remain intact.
		assert.Empty(t, evicted)
		assert.True(t, hasKey(cache, "k-1"))
		assert.True(t, hasKey(cache, "k-after"))
		assert.True(t, hasKey(cache, "k-large"))
	})

	t.Run("SamplePressureFreshRetainsPostReclamationDirectReturnValue", func(t *testing.T) {
		// Arrange: Populate cache with 2 entries of 40B (80B > targetSize 50B) at healthy pressure (0.10)
		// and create slack via a temporary entry so Compact() reclaims memory across all backends.
		var pac PressureAwareCache[testData]
		reentrantCompact := false
		pressure := 0.10

		cache := b.fn(
			100,
			WithInvariantChecking(true),
			WithEvictionThreshold(0.90),
			WithEvictionRetentionRatio(0.50),
			WithPressureFunc(func() float64 {
				if reentrantCompact && pac != nil {
					reentrantCompact = false
					pac.Compact()
				}
				return pressure
			}),
		)
		pac = cache.(PressureAwareCache[testData])

		_, err := cache.Put("k1", testData{value: 1, dataSize: 40})
		require.NoError(t, err)
		_, err = cache.Put("k2", testData{value: 2, dataSize: 40})
		require.NoError(t, err)
		_, err = cache.Put("tmp", testData{value: 3, dataSize: 10})
		require.NoError(t, err)
		_, ok := cache.Delete("tmp")
		require.True(t, ok)

		// Act: Evaluate memory pressure when PressureFunc performs re-entrant Compact() before returning critical pressure (0.95).
		pressure = 0.95
		reentrantCompact = true
		evicted := pac.EvaluateMemoryPressure()

		// Assert: Because lossless Compact() does not reduce live byte occupancy (80B > 50B targetSize),
		// the 0.95 return value from PressureFunc must not be discarded as 0.0 and must shed LRU tail "k1".
		assert.Len(t, evicted, 1)
		assert.False(t, hasKey(cache, "k1"))
		assert.True(t, hasKey(cache, "k2"))
	})

	t.Run("ForegroundReclaimDuringOverflowSamplingAdvancesReclaimEpoch", func(t *testing.T) {
		if b.name == "RadixCache" {
			t.Skip("RadixCache does not perform structural compaction on Compact() per M-03")
		}
		// Arrange: Prepare a cache with two 40B live entries and dirty/fragmented state so Compact() reclaims.
		var pressureBits atomic.Uint64
		pressureBits.Store(math.Float64bits(0.10))
		var trapActive atomic.Bool
		enteredCh := make(chan struct{}, 3)
		releaseCh := make(chan struct{})

		cache := b.fn(100,
			WithInvariantChecking(true),
			WithEvictionThreshold(0.90),
			WithEvictionRetentionRatio(0.50),
			WithPressureFunc(func() float64 {
				p := math.Float64frombits(pressureBits.Load())
				if trapActive.Load() {
					enteredCh <- struct{}{}
					<-releaseCh
				}
				return p
			}),
		)
		pac, ok := cache.(PressureAwareCache[testData])
		require.True(t, ok)

		_, err := cache.Put("k1", testData{value: 1, dataSize: 40})
		require.NoError(t, err)
		_, err = cache.Put("k2", testData{value: 2, dataSize: 40})
		require.NoError(t, err)
		_, err = cache.Put("scratch", testData{value: 3, dataSize: 1})
		require.NoError(t, err)
		_, ok = cache.Delete("scratch")
		require.True(t, ok)

		pressureBits.Store(math.Float64bits(0.95))
		trapActive.Store(true)

		// Act: 3 concurrent samplers enter PressureFunc (primary + fallback + 1 overflow sampler).
		var wg sync.WaitGroup
		for range 3 {
			wg.Go(func() {
				pac.EvaluateMemoryPressure()
			})
		}
		for range 3 {
			<-enteredCh
		}
		trapActive.Store(false)
		pressureBits.Store(math.Float64bits(0.10))
		pac.Compact() // Foreground reclamation while an overflow sampler is in flight
		close(releaseCh)
		wg.Wait()

		// Assert: Stale 0.95 pre-Compact samples must be invalidated by Compact(), preserving both k1 and k2.
		assert.True(t, hasKey(cache, "k1"))
		assert.True(t, hasKey(cache, "k2"))
	})

	t.Run("ReentrantPutPreservesLastSampledPressureAndZeroWatermark", func(t *testing.T) {
		// Arrange: Populate 4 zero-size entries at 0.0 pressure, then shed 2 of them at 0.95 pressure
		// so 2 zero-size entries ("z-2", "z-3") remain with a zero-size watermark of 2.
		var cache Cache[testData]
		var reentrantPut atomic.Bool
		var pressure atomic.Uint64
		pressure.Store(math.Float64bits(0.0))

		cache = b.fn(
			1000,
			WithInvariantChecking(true),
			WithEvictionRetentionRatio(0.50),
			WithPressureFunc(func() float64 {
				if reentrantPut.CompareAndSwap(true, false) && cache != nil {
					_, _ = cache.Put("reentrant_key", testData{value: 1, dataSize: 10})
				}
				return math.Float64frombits(pressure.Load())
			}),
		)
		pac := cache.(PressureAwareCache[testData])

		for i := range 4 {
			_, err := cache.Put(fmt.Sprintf("z-%d", i), testData{value: int64(i), dataSize: 0})
			require.NoError(t, err)
		}
		pressure.Store(math.Float64bits(0.95))
		evicted := pac.EvaluateMemoryPressure()
		require.Len(t, evicted, 2)
		require.True(t, hasKey(cache, "z-2"))
		require.True(t, hasKey(cache, "z-3"))

		// Act: Put "trigger" under 0.95 while PressureFunc performs a re-entrant 10B Put.
		reentrantPut.Store(true)
		_, err := cache.Put("trigger", testData{value: 99, dataSize: 10})
		require.NoError(t, err)

		// Assert: Re-entrant Put at synthetic 0.0 pressure did not reset the zero-size watermark to 0,
		// so the retained zero-size entries ("z-2", "z-3") were not re-shed.
		assert.True(t, hasKey(cache, "z-2"))
		assert.True(t, hasKey(cache, "z-3"))
		assert.True(t, hasKey(cache, "reentrant_key"))
		assert.True(t, hasKey(cache, "trigger"))
	})
}

func TestPressure_ConcurrentReentrantSamplersAndOverflowEpochInvalidation(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("PrimaryAndFallbackReentrantCompactDoNotForceResample", func(t *testing.T) {
				// Arrange: Primary sampler G1 and fallback sampler G2 both call Compact() re-entrantly
				// inside PressureFunc. Each slot's self-reclamation must be isolated so neither G1 nor G2
				// is forced to retry PressureFunc in lockWithPressure.
				var pac PressureAwareCache[testData]
				var cache Cache[testData]
				var armed atomic.Bool
				var calls atomic.Int32
				primaryEntered := make(chan struct{})
				fallbackEntered := make(chan struct{})
				releasePrimary := make(chan struct{})
				releaseFallback := make(chan struct{})
				primaryCompacted := make(chan struct{})

				cache = b.fn(
					1000,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 {
						if !armed.Load() {
							return 0.10
						}
						n := calls.Add(1)
						switch n {
						case 1:
							// Primary sampler G1 compacts initial dirty slack from "k1".
							close(primaryEntered)
							<-releasePrimary
							pac.Compact()
							close(primaryCompacted)
							<-releaseFallback
							return 0.10
						case 2:
							// Fallback sampler G2 creates dirty slack and compacts it re-entrantly.
							close(fallbackEntered)
							<-primaryCompacted
							_, _ = cache.Put("k2", testData{value: 2, dataSize: 10})
							_, _ = cache.Delete("k2")
							pac.Compact()
							close(releaseFallback)
							return 0.10
						default:
							return 0.10
						}
					}),
				)
				pac = cache.(PressureAwareCache[testData])

				_, err := cache.Put("keep", testData{value: 1, dataSize: 10})
				require.NoError(t, err)
				_, err = cache.Put("k1", testData{value: 1, dataSize: 10})
				require.NoError(t, err)
				_, ok := cache.Delete("k1") // Leaves non-empty dirty slack so G1's Compact() reclaims
				require.True(t, ok)
				armed.Store(true)

				var wg sync.WaitGroup
				wg.Go(func() {
					_ = pac.EvaluateMemoryPressure()
				})
				<-primaryEntered

				wg.Go(func() {
					_ = pac.EvaluateMemoryPressure()
				})
				<-fallbackEntered

				// Act: Release G1 to run re-entrant Compact(), then G2 runs re-entrant Compact(), and both return.
				close(releasePrimary)
				wg.Wait()

				// Assert: Neither G1 nor G2 was forced to re-sample in lockWithPressure (exactly 2 PressureFunc calls).
				assert.Equal(t, int32(2), calls.Load())
			})

			testPostSamplePreLockEpochCoordination(t, b)

			t.Run("PrimaryReentrantCompactWhileOverflowActiveInvalidatesStaleSamples", func(t *testing.T) {
				if b.name == "RadixCache" {
					t.Skip("RadixCache does not perform structural compaction on Compact() per M-03")
				}
				// Arrange: Primary sampler G1, fallback sampler G2, and overflow sampler G3 are all in-flight.
				// When G1 performs a re-entrant Compact() on real dirty slack while G3 is in overflow,
				// the reclamation epoch must advance so G2 and G3's stale 0.95 readings from before G1's Compact() are discarded.
				var pac PressureAwareCache[testData]
				var cache Cache[testData]
				var armed atomic.Bool
				var orderCounter atomic.Int32
				g1Ready := make(chan struct{})
				g2Ready := make(chan struct{})
				g3Ready := make(chan struct{})
				releaseG1 := make(chan struct{})
				releaseG2AndG3 := make(chan struct{})
				g1Compacted := make(chan struct{})

				cache = b.fn(
					200,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
					WithPressureFunc(func() float64 {
						if !armed.Load() {
							return 0.10
						}
						order := orderCounter.Add(1)
						switch order {
						case 1:
							// Primary sampler G1
							close(g1Ready)
							<-releaseG1
							pac.Compact()
							close(g1Compacted)
							return 0.10
						case 2:
							// Fallback sampler G2
							close(g2Ready)
							<-releaseG2AndG3
							return 0.95
						case 3:
							// Overflow sampler G3
							close(g3Ready)
							<-releaseG2AndG3
							return 0.95
						default:
							return 0.10
						}
					}),
				)
				pac = cache.(PressureAwareCache[testData])

				// Populate two 60B live entries (120B > targetSize 100B) plus a deleted "tmp" entry at 0.10 pressure
				// so G1's re-entrant Compact() performs a real compaction (compactDataStructuresLocked() == true).
				_, err := cache.Put("k1", testData{value: 1, dataSize: 60})
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 60})
				require.NoError(t, err)
				_, err = cache.Put("tmp", testData{value: 3, dataSize: 10})
				require.NoError(t, err)
				_, ok := cache.Delete("tmp")
				require.True(t, ok)
				armed.Store(true)

				// Act: Launch G1 first (primary), then G2 (fallback), then G3 (overflow) deterministically.
				var wg sync.WaitGroup
				wg.Go(func() {
					_ = pac.EvaluateMemoryPressure()
				})
				<-g1Ready

				wg.Go(func() {
					_ = pac.EvaluateMemoryPressure()
				})
				<-g2Ready

				wg.Go(func() {
					_ = pac.EvaluateMemoryPressure()
				})
				<-g3Ready

				// Release G1 first so G1 calls pac.Compact() re-entrantly while G3 is still in overflow,
				// then release G2 and G3 which return stale 0.95 from the pre-Compact epoch.
				close(releaseG1)
				<-g1Compacted
				close(releaseG2AndG3)
				wg.Wait()

				// Assert: Because G1's re-entrant Compact() advanced the reclamation epoch even while G3 was in overflow,
				// G2 and G3's stale 0.95 readings were invalidated and neither k1 nor k2 was evicted.
				assert.True(t, hasKey(cache, "k1"))
				assert.True(t, hasKey(cache, "k2"))
			})
			t.Run("ExternalReclamationBeforeReentrantCompactInvalidatesEpoch", func(t *testing.T) {
				// Arrange: Sampler G1 is in flight. An external goroutine G2 reclaims.
				// Then G1 performs a re-entrant Compact() and returns a stale 0.95 reading.
				// The sampler must detect the external reclamation, retry PressureFunc,
				// get 0.10, and NOT evict entries.
				var pac PressureAwareCache[testData]
				var cache Cache[testData]
				var calls atomic.Int32
				var armed atomic.Bool
				g1Entered := make(chan struct{})
				releaseG1Compact := make(chan struct{})
				releaseG1Finish := make(chan struct{})

				cache = b.fn(
					200,
					WithInvariantChecking(true),
					WithCompactionThreshold(0.90),
					WithEvictionThreshold(0.90),
					WithPressureFunc(func() float64 {
						if !armed.Load() {
							return 0.10
						}
						n := calls.Add(1)
						if n == 1 {
							// G1 in-flight
							close(g1Entered)
							// Wait for G2 external reclamation
							<-releaseG1Compact
							// Perform re-entrant Compact
							_, _ = cache.Put("k_scratch", testData{value: 1, dataSize: 10})
							_, _ = cache.Delete("k_scratch")
							pac.Compact()
							<-releaseG1Finish
							return 0.95 // Stale pre-reclamation reading
						}
						// Retry should occur, returning 0.10
						return 0.10
					}),
				)
				pac = cache.(PressureAwareCache[testData])

				_, err := cache.Put("k1", testData{value: 1, dataSize: 100})
				require.NoError(t, err)

				armed.Store(true)
				var wg sync.WaitGroup
				wg.Go(func() {
					_ = pac.EvaluateMemoryPressure()
				})

				<-g1Entered

				// External reclamation G2
				_, _ = cache.Put("k_ext", testData{value: 1, dataSize: 10})
				_, _ = cache.Delete("k_ext")
				pac.Compact() // This increments externalReclaimEpoch

				close(releaseG1Compact)
				close(releaseG1Finish)
				wg.Wait()

				// Assert: The sampler detected the external reclamation across its own reentrant compaction,
				// retried, got 0.10, and did not shed k1.
				assert.GreaterOrEqual(t, calls.Load(), int32(2), "Should retry PressureFunc due to intervening external reclamation")
				assert.True(t, hasKey(cache, "k1"), "k1 should not be shed because pressure dropped to 0.10")
			})
		})
	}
}

func testPostSamplePreLockEpochCoordination(t *testing.T, b backendDef) {
	t.Helper()
	t.Run("PostSampleReentrantReclaimBeforeLockDoesNotForceLowPressureResample", func(t *testing.T) {
		testPostSampleReentrantReclaimBeforeLock(t, b)
	})
	t.Run("PostSampleOverflowReentrantReclaimBeforeLockDoesNotForceLowPressureResample", func(t *testing.T) {
		testPostSampleOverflowReentrantReclaimBeforeLock(t, b)
	})
	t.Run("PostSampleExternalReclaimBeforeLockForcesResampleEvenAtLowPressure", func(t *testing.T) {
		testPostSampleExternalReclaimBeforeLock(t, b)
	})
	t.Run("PostSampleElevatedConcurrentSampleBlocksLowPressureFastForward", func(t *testing.T) {
		testPostSampleElevatedSampleBlocksFastForward(t, b)
	})
}

func isGoroutineParkedInFrame(targetGID uint64, frameSubstr string) bool {
	allStacks, bufPtr := captureAllGoroutineStacks()
	defer releaseAllGoroutineStacks(bufPtr)
	for rem := allStacks; len(rem) > 0; {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		gid, _ := parseStackGoroutineAndParentID(blk)
		if gid != targetGID {
			continue
		}
		blkStr := string(blk)
		header := blkStr
		if before, _, ok := strings.Cut(blkStr, "\n"); ok {
			header = before
		}
		if strings.Contains(header, "[running]") || strings.Contains(header, "[runnable]") {
			return false
		}
		return strings.Contains(blkStr, frameSubstr)
	}
	return false
}

func waitForGoroutineParkedInFrame(t *testing.T, targetGID uint64, frameSubstr string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if isGoroutineParkedInFrame(targetGID, frameSubstr) {
			return
		}
		runtime.Gosched()
	}
	assert.Failf(t, "timeout", "goroutine %d did not park in %s within 5s", targetGID, frameSubstr)
}

func waitForGoroutineParkedInRWMutexLock(t *testing.T, targetGID uint64) {
	t.Helper()
	waitForGoroutineParkedInFrame(t, targetGID, "(*RWMutex).Lock")
}

func waitForGoroutineParkedInRWMutexRLock(t *testing.T, targetGID uint64) {
	t.Helper()
	waitForGoroutineParkedInFrame(t, targetGID, "(*RWMutex).RLock")
}

func holdCacheRLock(wg *sync.WaitGroup, cache Cache[testData]) func() {
	rlockHeld := make(chan struct{})
	releaseRLock := make(chan struct{})
	wg.Go(func() {
		for range cache.All() {
			close(rlockHeld)
			<-releaseRLock
			break
		}
	})
	<-rlockHeld
	return func() {
		close(releaseRLock)
	}
}

func queueBlockedCacheRLock(t *testing.T, wg *sync.WaitGroup, cache Cache[testData]) (<-chan struct{}, func()) {
	t.Helper()
	var readerGID atomic.Uint64
	started := make(chan struct{})
	rlockHeld := make(chan struct{})
	releaseRLock := make(chan struct{})
	wg.Go(func() {
		readerGID.Store(testGoroutineID())
		close(started)
		for range cache.All() {
			close(rlockHeld)
			<-releaseRLock
			break
		}
	})
	<-started
	waitForGoroutineParkedInRWMutexRLock(t, readerGID.Load())
	return rlockHeld, func() {
		close(releaseRLock)
	}
}

func testPostSampleReentrantReclaimBeforeLock(t *testing.T, b backendDef) {
	t.Helper()
	// Arrange: Deterministically reproduce the window where G1 finishes PressureFunc (0.10) and
	// storeSampledPressureWithSeq at epoch 1, then concurrent sampler G2 executes a re-entrant Delete
	// (advancing reclaimEpoch to 2 with externalReclaimEpoch unchanged) BEFORE G1 acquires c.mu.Lock().
	var pac PressureAwareCache[testData]
	var cache Cache[testData]
	var armed atomic.Bool
	var calls atomic.Int32
	var g1GID, g2GID atomic.Uint64
	g1ReadyToReturn := make(chan struct{})
	releaseG1Return := make(chan struct{})
	g2ReadyToDelete := make(chan struct{})
	releaseG2Delete := make(chan struct{})

	cache = b.fn(
		1000,
		WithInvariantChecking(true),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			switch calls.Add(1) {
			case 1:
				g1GID.Store(testGoroutineID())
				_, _ = cache.Put("tmp1", testData{value: 1, dataSize: 10})
				_, _ = cache.Delete("tmp1") // Advances reclaimEpoch 0 -> 1
				close(g1ReadyToReturn)
				<-releaseG1Return
				return 0.10
			case 2:
				g2GID.Store(testGoroutineID())
				_, _ = cache.Put("tmp2", testData{value: 2, dataSize: 10})
				close(g2ReadyToDelete)
				<-releaseG2Delete
				_, _ = cache.Delete("tmp2") // Advances reclaimEpoch 1 -> 2 ahead of G1's mu.Lock()
				return 0.10
			default:
				return 0.10
			}
		}),
	)
	pac = cache.(PressureAwareCache[testData])

	_, err := cache.Put("anchor", testData{value: 1, dataSize: 10})
	require.NoError(t, err)
	armed.Store(true)

	var wg sync.WaitGroup
	wg.Go(func() {
		_ = pac.EvaluateMemoryPressure()
	})
	<-g1ReadyToReturn

	wg.Go(func() {
		_ = pac.EvaluateMemoryPressure()
	})
	<-g2ReadyToDelete

	// Hold RLock via All() so G2 queues first on c.mu.Lock() (for Delete("tmp2")), followed by G1 (after returning 0.10).
	releaseRLock := holdCacheRLock(&wg, cache)

	// Act: Queue G2 on c.mu.Lock() first, then let G1 return 0.10 (storing epoch 1) and queue behind G2, then release RLock.
	close(releaseG2Delete)
	waitForGoroutineParkedInRWMutexLock(t, g2GID.Load())

	close(releaseG1Return)
	waitForGoroutineParkedInRWMutexLock(t, g1GID.Load())

	releaseRLock()
	wg.Wait()

	// Assert: G1 fast-forwarded its low-pressure sample across G2's re-entrant reclamation under mu.Lock() with zero retries.
	assert.Equal(t, int32(2), calls.Load())
	assert.Equal(t, uint64(2), cache.Stats().ReclaimEpoch)
	assert.True(t, hasKey(cache, "anchor"))
	assert.False(t, hasKey(cache, "tmp1"))
	assert.False(t, hasKey(cache, "tmp2"))
}

func testPostSampleOverflowReentrantReclaimBeforeLock(t *testing.T, b backendDef) {
	t.Helper()
	// Arrange: 4 concurrent samplers enter PressureFunc in deterministic slot order:
	// G1 (primary), G2 (fallback), G3 (overflow), and G4 (overflow).
	// G3 advances reclaimEpoch 0 -> 1 re-entrantly, then G1, G2, and G3 all finish storeSampledPressureWithSeq (0.10)
	// and park before mu.Lock() behind G4's re-entrant Delete("tmp4"), which advances reclaimEpoch 1 -> 2.
	var pac PressureAwareCache[testData]
	var cache Cache[testData]
	var armed atomic.Bool
	var calls atomic.Int32
	var g1GID, g2GID, g3GID, g4GID atomic.Uint64
	g1Entered := make(chan struct{})
	g2Entered := make(chan struct{})
	g3Entered := make(chan struct{})
	allOverflowEntered := make(chan struct{})
	g3Deleted := make(chan struct{})
	g4ReadyToDelete := make(chan struct{})
	releaseG4Delete := make(chan struct{})
	releaseParkCallers := make(chan struct{})

	cache = b.fn(
		1000,
		WithInvariantChecking(true),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			switch calls.Add(1) {
			case 1:
				g1GID.Store(testGoroutineID())
				close(g1Entered)
				<-releaseParkCallers
				return 0.10
			case 2:
				g2GID.Store(testGoroutineID())
				close(g2Entered)
				<-releaseParkCallers
				return 0.10
			case 3:
				g3GID.Store(testGoroutineID())
				close(g3Entered)
				<-allOverflowEntered
				_, _ = cache.Delete("tmp3") // Advances reclaimEpoch 0 -> 1 while overflow active
				close(g3Deleted)
				<-releaseParkCallers
				return 0.10
			case 4:
				g4GID.Store(testGoroutineID())
				close(allOverflowEntered)
				<-g3Deleted
				close(g4ReadyToDelete)
				<-releaseG4Delete
				_, _ = cache.Delete("tmp4") // Advances reclaimEpoch 1 -> 2 ahead of G1/G2/G3 mu.Lock()
				return 0.10
			default:
				return 0.10
			}
		}),
	)
	pac = cache.(PressureAwareCache[testData])

	for _, k := range []string{"anchor", "tmp3", "tmp4"} {
		_, err := cache.Put(k, testData{value: 1, dataSize: 10})
		require.NoError(t, err)
	}
	armed.Store(true)

	var wg sync.WaitGroup
	wg.Go(func() { _ = pac.EvaluateMemoryPressure() })
	<-g1Entered

	wg.Go(func() { _ = pac.EvaluateMemoryPressure() })
	<-g2Entered

	wg.Go(func() { _ = pac.EvaluateMemoryPressure() })
	<-g3Entered

	wg.Go(func() { _ = pac.EvaluateMemoryPressure() })
	<-g4ReadyToDelete

	releaseRLock := holdCacheRLock(&wg, cache)

	// Act: Queue overflow sampler G4 on c.mu.Lock() first, then let primary (G1), fallback (G2),
	// and overflow (G3) complete storeSampledPressureWithSeq at epoch 1 and park behind G4.
	close(releaseG4Delete)
	waitForGoroutineParkedInRWMutexLock(t, g4GID.Load())

	close(releaseParkCallers)
	waitForGoroutineParkedInRWMutexLock(t, g1GID.Load())
	waitForGoroutineParkedInRWMutexLock(t, g2GID.Load())
	waitForGoroutineParkedInRWMutexLock(t, g3GID.Load())

	releaseRLock()
	wg.Wait()

	// Assert: Primary, fallback, and overflow low-pressure callers all fast-forwarded to epoch 2 with zero retries.
	assert.Equal(t, int32(4), calls.Load())
	assert.Equal(t, uint64(2), cache.Stats().ReclaimEpoch)
	assert.True(t, hasKey(cache, "anchor"))
	assert.False(t, hasKey(cache, "tmp3"))
	assert.False(t, hasKey(cache, "tmp4"))
}

func testPostSampleExternalReclaimBeforeLock(t *testing.T, b backendDef) {
	t.Helper()
	// Arrange: G1 completes PressureFunc (0.10) and storeSampledPressureWithSeq at (epoch=0, extEpoch=0),
	// then parks before mu.Lock() behind an EXTERNAL Delete("ext_reclaim") that advances externalReclaimEpoch 0 -> 1.
	// Even though G1's initial sample was 0.10, tryFastForwardSampledEpochLocked must reject fast-forwarding
	// and force G1 to resample PressureFunc.
	var pac PressureAwareCache[testData]
	var cache Cache[testData]
	var armed atomic.Bool
	var entryOrder, g1Calls atomic.Int32
	var g1GID, gExtGID atomic.Uint64
	var resamplePressureBits atomic.Uint64
	resamplePressureBits.Store(math.Float64bits(0.10))

	g1Entered := make(chan struct{})
	releaseG1Return := make(chan struct{})
	gHoldEntered := make(chan struct{})
	releaseGHold := make(chan struct{})
	gExtSampled := make(chan struct{})

	cache = b.fn(
		200,
		WithInvariantChecking(true),
		WithEvictionThreshold(0.90),
		WithEvictionRetentionRatio(0.50),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			gid := testGoroutineID()
			if target := g1GID.Load(); target != 0 && gid == target {
				g1Calls.Add(1)
				return math.Float64frombits(resamplePressureBits.Load())
			}
			switch entryOrder.Add(1) {
			case 1:
				g1GID.Store(gid)
				g1Calls.Add(1)
				close(g1Entered)
				<-releaseG1Return
				return 0.10
			case 2:
				// Keep an active sampler so external Delete("ext_reclaim") at 0.10 marks reclaimed across all backends.
				close(gHoldEntered)
				<-releaseGHold
				return 0.10
			case 3:
				gExtGID.Store(gid)
				close(gExtSampled)
				return 0.10
			default:
				return 0.10
			}
		}),
	)
	pac = cache.(PressureAwareCache[testData])

	_, err := cache.Put("victim", testData{value: 1, dataSize: 60})
	require.NoError(t, err)
	_, err = cache.Put("keep", testData{value: 2, dataSize: 60})
	require.NoError(t, err)
	_, err = cache.Put("ext_reclaim", testData{value: 3, dataSize: 10})
	require.NoError(t, err)
	armed.Store(true)

	var wg sync.WaitGroup
	g1Done := make(chan struct{})
	wg.Go(func() {
		defer close(g1Done)
		_ = pac.EvaluateMemoryPressure()
	})
	<-g1Entered

	wg.Go(func() { _ = pac.EvaluateMemoryPressure() })
	<-gHoldEntered

	releaseRLock := holdCacheRLock(&wg, cache)

	// Queue external caller G_ext on c.mu.Lock() first (after G_ext exits its sampler slot).
	wg.Go(func() {
		_, _ = cache.Delete("ext_reclaim")
	})
	<-gExtSampled
	waitForGoroutineParkedInRWMutexLock(t, gExtGID.Load())

	// Let G1 complete storeSampledPressureWithSeq (0.10, epoch=0, extEpoch=0) and park behind G_ext on c.mu.Lock().
	close(releaseG1Return)
	waitForGoroutineParkedInRWMutexLock(t, g1GID.Load())

	// Act: Release RLock so G_ext runs markReclaimedLocked() externally ahead of G1's mu.Lock(), forcing G1 to resample 0.95.
	resamplePressureBits.Store(math.Float64bits(0.95))
	releaseRLock()
	<-g1Done

	resamplePressureBits.Store(math.Float64bits(0.10))
	close(releaseGHold)
	wg.Wait()

	// Assert: G1 did not fast-forward its 0.10 sample across external reclamation; it resampled 0.95 and shed "victim".
	assert.Equal(t, int32(2), g1Calls.Load())
	assert.False(t, hasKey(cache, "ext_reclaim"))
	assert.False(t, hasKey(cache, "victim"))
	assert.True(t, hasKey(cache, "keep"))
}

func testPostSampleElevatedSampleBlocksFastForward(t *testing.T, b backendDef) {
	t.Helper()
	// Arrange: G1 completes storeSampledPressureWithSeq (0.10) at (epoch=1, extEpoch=0) and parks before mu.Lock().
	// Before G1 acquires mu.Lock(), concurrent sampler G2 advances reclaimEpoch 1 -> 2 via re-entrant Delete("tmp2")
	// (keeping externalReclaimEpoch == 0) AND stores an elevated pressure (0.95 >= CompactionThreshold) in epoch 2.
	// Using a queued second RLock keeps G1 holding RWMutex.w across G2's storeSampledPressureWithSeq so G1 acquires
	// mu.Lock() first with externalReclaimEpoch == 0 and hits canFastForwardLowPressureEpochLocked directly.
	var pac PressureAwareCache[testData]
	var cache Cache[testData]
	var armed atomic.Bool
	var entryOrder, g1Calls atomic.Int32
	var g1GID, g2GID atomic.Uint64

	g1ReadyToReturn := make(chan struct{})
	releaseG1Return := make(chan struct{})
	g2ReadyToDelete := make(chan struct{})
	releaseG2Delete := make(chan struct{})
	g2Deleted := make(chan struct{})

	cache = b.fn(
		200,
		WithInvariantChecking(true),
		WithCompactionThreshold(0.80),
		WithEvictionThreshold(0.90),
		WithEvictionRetentionRatio(0.50),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			gid := testGoroutineID()
			if target := g1GID.Load(); target != 0 && gid == target {
				g1Calls.Add(1)
				return 0.95
			}
			switch entryOrder.Add(1) {
			case 1:
				g1GID.Store(gid)
				g1Calls.Add(1)
				_, _ = cache.Delete("tmp1") // Advances reclaimEpoch 0 -> 1 (extEpoch stays 0)
				close(g1ReadyToReturn)
				<-releaseG1Return
				return 0.10
			case 2:
				g2GID.Store(gid)
				close(g2ReadyToDelete)
				<-releaseG2Delete
				_, _ = cache.Delete("tmp2") // Advances reclaimEpoch 1 -> 2 (extEpoch stays 0)
				close(g2Deleted)
				return 0.95
			default:
				return 0.95
			}
		}),
	)
	pac = cache.(PressureAwareCache[testData])

	_, err := cache.Put("victim", testData{value: 1, dataSize: 60})
	require.NoError(t, err)
	_, err = cache.Put("keep", testData{value: 2, dataSize: 60})
	require.NoError(t, err)
	_, err = cache.Put("tmp1", testData{value: 3, dataSize: 10})
	require.NoError(t, err)
	_, err = cache.Put("tmp2", testData{value: 4, dataSize: 10})
	require.NoError(t, err)
	armed.Store(true)

	var wg sync.WaitGroup
	wg.Go(func() { _ = pac.EvaluateMemoryPressure() })
	<-g1ReadyToReturn

	wg.Go(func() { _ = pac.EvaluateMemoryPressure() })
	<-g2ReadyToDelete

	releaseRLock1 := holdCacheRLock(&wg, cache)

	// Queue G2's re-entrant Delete("tmp2") on c.mu.Lock() first, then park G1 (after storing 0.10 at epoch 1) behind G2.
	close(releaseG2Delete)
	waitForGoroutineParkedInRWMutexLock(t, g2GID.Load())

	close(releaseG1Return)
	waitForGoroutineParkedInRWMutexLock(t, g1GID.Load())

	// Queue a second reader behind G2 so when G2 unlocks Delete("tmp2"), G1 acquires RWMutex.w but stays parked on writerSem
	// while G2 stores 0.95 in epoch 2 and queues behind G1 on c.mu.Lock().
	rlock2Held, releaseRLock2 := queueBlockedCacheRLock(t, &wg, cache)

	// Act: Hand c.mu from RLock1 -> G2 Delete("tmp2") -> RLock2, let G2 store 0.95 in epoch 2, then release RLock2 to G1.
	releaseRLock1()
	<-g2Deleted
	<-rlock2Held
	waitForGoroutineParkedInRWMutexLock(t, g2GID.Load())
	waitForGoroutineParkedInRWMutexLock(t, g1GID.Load())

	releaseRLock2()
	wg.Wait()

	// Assert: canFastForwardLowPressureEpochLocked blocked G1 from fast-forwarding 0.10 over epoch 2's 0.95 sample.
	assert.GreaterOrEqual(t, g1Calls.Load(), int32(2))
	assert.False(t, hasKey(cache, "tmp1"))
	assert.False(t, hasKey(cache, "tmp2"))
	assert.False(t, hasKey(cache, "victim"))
	assert.True(t, hasKey(cache, "keep"))
}

func TestPressure_PreSampleEpochLoadAndConcurrentSamplerOrdering(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("PreSampleEpochLoadUsesActualSampledEpoch", func(t *testing.T) {
				// Arrange: Populate two 40B entries (80B > targetSize 50B) plus a deleted scratch entry
				// so Compact() can advance the reclamation epoch while G1 holds the primary sampler slot.
				var armed atomic.Bool
				var blockG1 atomic.Bool
				var g2SampleCalls atomic.Int32
				g1InSample := make(chan struct{})
				releaseG1 := make(chan struct{})

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
					WithPressureFunc(func() float64 {
						if !armed.Load() {
							return 0.10
						}
						if blockG1.CompareAndSwap(true, false) {
							close(g1InSample)
							<-releaseG1
							return 0.10
						}
						g2SampleCalls.Add(1)
						return 0.95
					}),
				)
				pac := cache.(PressureAwareCache[testData])

				_, err := cache.Put("k1", testData{value: 1, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("k2", testData{value: 2, dataSize: 40})
				require.NoError(t, err)
				_, err = cache.Put("scratch", testData{value: 3, dataSize: 10})
				require.NoError(t, err)
				_, ok := cache.Delete("scratch")
				require.True(t, ok)

				// G1 enters PressureFunc at epoch 0 and holds the primary sampler slot.
				armed.Store(true)
				blockG1.Store(true)
				g1Done := make(chan struct{})
				go func() {
					defer close(g1Done)
					_ = pac.EvaluateMemoryPressure()
				}()
				<-g1InSample

				// Advance the reclamation epoch to 1 via Compact() while G1 still holds the primary sampler slot from epoch 0.
				pac.Compact()

				// Act: G2 inserts k3 (10B), spins against G1's primary sampler slot, and samples 0.95 via the fallback slot in epoch 1.
				evicted, err := cache.Put("k3", testData{value: 3, dataSize: 10})
				g2Calls := g2SampleCalls.Load()
				close(releaseG1)
				<-g1Done

				// Assert: G2 used the actual epoch (1) at which its fallback sample was taken (1 sample call, no false retry)
				// and shed k1 under 0.95 pressure.
				require.NoError(t, err)
				assert.Equal(t, int32(1), g2Calls)
				assert.Len(t, evicted, 1)
				assert.False(t, hasKey(cache, "k1"))
				assert.True(t, hasKey(cache, "k2"))
				assert.True(t, hasKey(cache, "k3"))
			})

			t.Run("OlderInFlightSamplerDoesNotOverwriteNewerCompletedSample", func(t *testing.T) {
				testOlderInFlightSamplerDoesNotOverwrite(t, b)
			})

			t.Run("ReentrantReclamationInsidePressureFuncInvalidatesConcurrentCallerEpoch", func(t *testing.T) {
				testReentrantReclamationInvalidatesConcurrentCaller(t, b)
			})

			testOverflowAndExternalReclamationResampling(t, b)
		})
	}
}

func testOlderInFlightSamplerDoesNotOverwrite(t *testing.T, b backendDef) {
	t.Helper()
	// Arrange
	var mode atomic.Int32
	g1Entered := make(chan struct{})
	releaseG1 := make(chan struct{})

	cache := b.fn(1000,
		WithInvariantChecking(true),
		WithEvictionRetentionRatio(0.50),
		WithPressureFunc(func() float64 {
			m := mode.Load()
			if m == 0 {
				return 0.10
			}
			if m == 1 && mode.CompareAndSwap(1, 2) {
				close(g1Entered)
				<-releaseG1
				return 0.10
			}
			return 0.95
		}),
	)

	for i := range 80 {
		_, err := cache.Put(fmt.Sprintf("k/%02d", i), testData{value: int64(i), dataSize: 10})
		require.NoError(t, err)
	}

	// Act
	mode.Store(1)

	var wg sync.WaitGroup
	wg.Go(func() {
		_, _ = cache.Delete("nonexistent-1")
	})
	<-g1Entered

	_, _ = cache.Delete("nonexistent-2")
	close(releaseG1)
	wg.Wait()

	_, err := cache.Put("post-spike", testData{value: 99, dataSize: 10})
	require.NoError(t, err)

	// Assert: Compute surviving byte total solely via the public Peek API.
	var survivingBytes uint64
	for i := range 80 {
		if v, ok := cache.Peek(fmt.Sprintf("k/%02d", i)); ok {
			survivingBytes += v.dataSize
		}
	}
	if v, ok := cache.Peek("post-spike"); ok {
		survivingBytes += v.dataSize
	}
	assert.LessOrEqual(t, survivingBytes, uint64(500))
	assert.False(t, hasKey(cache, "k/00"))
	assert.True(t, hasKey(cache, "post-spike"))
}

func testReentrantReclamationInvalidatesConcurrentCaller(t *testing.T, b backendDef) {
	t.Helper()
	// Arrange
	var phase atomic.Int32
	g2Sampled := make(chan struct{})
	g1Reclaimed := make(chan struct{})

	var pac PressureAwareCache[testData]
	cache := b.fn(1000,
		WithInvariantChecking(true),
		WithEvictionRetentionRatio(0.50),
		WithPressureFunc(func() float64 {
			switch phase.Load() {
			case 1:
				if phase.CompareAndSwap(1, 2) {
					close(g2Sampled)
					<-g1Reclaimed
					return 0.95
				}
				phase.Store(3)
				pac.Compact()
				return 0.10
			case 2:
				phase.Store(3)
				pac.Compact()
				return 0.10
			default:
				return 0.10
			}
		}),
	)
	pac = cache.(PressureAwareCache[testData])

	for i := range 85 {
		_, err := cache.Put(fmt.Sprintf("k/%02d", i), testData{value: int64(i), dataSize: 10})
		require.NoError(t, err)
	}
	_, err := cache.Put("scratch", testData{value: 1, dataSize: 10})
	require.NoError(t, err)
	_, ok := cache.Delete("scratch")
	require.True(t, ok)

	// Act
	phase.Store(1)

	var wg sync.WaitGroup
	wg.Go(func() {
		_, err := cache.Put("g2-key", testData{value: 1, dataSize: 10})
		assert.NoError(t, err) //nolint:testifylint // wg.Go runs in a child goroutine where require.* (t.FailNow) is invalid
	})

	<-g2Sampled
	pac.EvaluateMemoryPressure()
	close(g1Reclaimed)
	wg.Wait()

	// Assert: Verify all 85 original entries plus "g2-key" (860B total) survived via public API.
	var survivingBytes uint64
	for i := range 85 {
		v, ok := cache.Peek(fmt.Sprintf("k/%02d", i))
		if assert.True(t, ok) {
			survivingBytes += v.dataSize
		}
	}
	vG2, ok := cache.Peek("g2-key")
	if assert.True(t, ok) {
		survivingBytes += vG2.dataSize
	}
	assert.Equal(t, uint64(860), survivingBytes)
}

func testOverflowAndExternalReclamationResampling(t *testing.T, b backendDef) {
	t.Helper()
	t.Run("OverflowSamplerReentrantCompactAdvancesEpochAndInvalidatesPrimaryAndFallback", func(t *testing.T) {
		if b.name == "RadixCache" {
			t.Skip("RadixCache does not perform structural compaction on Compact() per M-03")
		}
		// Arrange: Primary sampler G1, fallback sampler G2, and overflow sampler G3 all enter PressureFunc.
		// When the 3rd (overflow) sampler G3 calls pac.Compact() re-entrantly on dirty slack,
		// markReclaimedLocked() must unconditionally advance reclaimEpoch so G1 and G2's stale 0.95
		// readings are invalidated and resampled as 0.10.
		var pac PressureAwareCache[testData]
		var cache Cache[testData]
		var armed atomic.Bool
		var orderCounter atomic.Int32
		g1Ready := make(chan struct{})
		g2Ready := make(chan struct{})
		g3Ready := make(chan struct{})
		releaseG3 := make(chan struct{})
		g3Compacted := make(chan struct{})
		releaseG1AndG2 := make(chan struct{})

		cache = b.fn(
			200,
			WithInvariantChecking(true),
			WithEvictionThreshold(0.90),
			WithEvictionRetentionRatio(0.50),
			WithPressureFunc(func() float64 {
				if !armed.Load() {
					return 0.10
				}
				switch orderCounter.Add(1) {
				case 1:
					// Primary sampler G1
					close(g1Ready)
					<-releaseG1AndG2
					return 0.95
				case 2:
					// Fallback sampler G2
					close(g2Ready)
					<-releaseG1AndG2
					return 0.95
				case 3:
					// Overflow sampler G3 performs re-entrant Compact()
					close(g3Ready)
					<-releaseG3
					pac.Compact()
					close(g3Compacted)
					return 0.10
				default:
					return 0.10
				}
			}),
		)
		pac = cache.(PressureAwareCache[testData])

		_, err := cache.Put("k1", testData{value: 1, dataSize: 60})
		require.NoError(t, err)
		_, err = cache.Put("k2", testData{value: 2, dataSize: 60})
		require.NoError(t, err)
		_, err = cache.Put("tmp", testData{value: 3, dataSize: 10})
		require.NoError(t, err)
		_, ok := cache.Delete("tmp")
		require.True(t, ok)
		armed.Store(true)

		var wg sync.WaitGroup
		wg.Go(func() {
			_ = pac.EvaluateMemoryPressure()
		})
		<-g1Ready

		wg.Go(func() {
			_ = pac.EvaluateMemoryPressure()
		})
		<-g2Ready

		wg.Go(func() {
			_ = pac.EvaluateMemoryPressure()
		})
		<-g3Ready

		// Act: Release overflow sampler G3 to run re-entrant Compact(), then release G1 and G2.
		close(releaseG3)
		<-g3Compacted
		close(releaseG1AndG2)
		wg.Wait()

		// Assert: Neither k1 nor k2 was shed because G3's overflow re-entrant Compact() invalidated G1 and G2's epochs.
		assert.True(t, hasKey(cache, "k1"))
		assert.True(t, hasKey(cache, "k2"))
	})

	t.Run("ExternalReclamationAfterSamplerReentrantCompactClearsExemptionAndForcesResample", func(t *testing.T) {
		// Arrange: Primary sampler G1 performs a re-entrant reclamation inside PressureFunc, and before G1 returns 0.95,
		// an external caller reclaims memory and compacts. The external reclamation must clear G1's
		// re-entrant exemption so G1 is forced to resample (0.10) in lockWithPressure.
		var pac PressureAwareCache[testData]
		var cache Cache[testData]
		var armed atomic.Bool
		var calls atomic.Int32
		g1AfterReentrantCompact := make(chan struct{})
		releaseG1 := make(chan struct{})

		cache = b.fn(
			200,
			WithInvariantChecking(true),
			WithEvictionThreshold(0.90),
			WithEvictionRetentionRatio(0.50),
			WithPressureFunc(func() float64 {
				if !armed.Load() {
					return 0.10
				}
				if calls.Add(1) == 1 {
					_, _ = cache.Delete("tmp1")
					pac.Compact() // G1's own re-entrant reclamation
					close(g1AfterReentrantCompact)
					<-releaseG1
					return 0.95
				}
				return 0.10
			}),
		)
		pac = cache.(PressureAwareCache[testData])

		_, err := cache.Put("k1", testData{value: 1, dataSize: 60})
		require.NoError(t, err)
		_, err = cache.Put("k2", testData{value: 2, dataSize: 60})
		require.NoError(t, err)
		_, err = cache.Put("tmp1", testData{value: 3, dataSize: 10})
		require.NoError(t, err)
		_, err = cache.Put("tmp2", testData{value: 4, dataSize: 10})
		require.NoError(t, err)
		armed.Store(true)

		g1Done := make(chan struct{})
		go func() {
			defer close(g1Done)
			_ = pac.EvaluateMemoryPressure()
		}()
		<-g1AfterReentrantCompact

		// External caller reclaims tmp2 and compacts while G1 is still inside PressureFunc.
		armed.Store(false)
		_, ok := cache.Delete("tmp2")
		require.True(t, ok)
		pac.Compact()
		armed.Store(true)

		// Act: Release G1 to return stale 0.95; lockWithPressure must reject the cleared exemption and resample 0.10.
		close(releaseG1)
		<-g1Done

		// Assert: G1 resampled (calls >= 2) and both k1 and k2 survived.
		assert.GreaterOrEqual(t, calls.Load(), int32(2))
		assert.True(t, hasKey(cache, "k1"))
		assert.True(t, hasKey(cache, "k2"))
	})

	t.Run("ContendedEvaluateMemoryPressureDoesNotHijackOlderPreSpikeSample", func(t *testing.T) {
		// Arrange: G1 holds the primary sampler slot prepared to return a pre-spike 0.10 reading,
		// while G2 completes a fallback 0.95 sample. When G3 subsequently calls EvaluateMemoryPressure()
		// while G1 is still holding the primary slot, G3 must invoke PressureFunc itself (0.95) and shed k1
		// rather than hijacking G1's stale 0.10 sample.
		var armed atomic.Bool
		var calls atomic.Int32
		g1Entered := make(chan struct{})
		releaseG1 := make(chan struct{})

		cache := b.fn(
			100,
			WithInvariantChecking(true),
			WithEvictionThreshold(0.90),
			WithEvictionRetentionRatio(0.50),
			WithPressureFunc(func() float64 {
				if !armed.Load() {
					return 0.10
				}
				if calls.Add(1) == 1 {
					close(g1Entered)
					<-releaseG1
					return 0.10
				}
				return 0.95
			}),
		)
		pac := cache.(PressureAwareCache[testData])

		_, err := cache.Put("k1", testData{value: 1, dataSize: 40})
		require.NoError(t, err)
		_, err = cache.Put("k2", testData{value: 2, dataSize: 40})
		require.NoError(t, err)
		armed.Store(true)

		g1Done := make(chan struct{})
		go func() {
			defer close(g1Done)
			_, _ = cache.Delete("miss-1")
		}()
		<-g1Entered

		// G2 completes a 0.95 sample via the fallback slot while G1 is blocked in the primary slot.
		_, _ = cache.Delete("miss-2")

		// Act: G3 calls EvaluateMemoryPressure() while G1 is still in the primary slot.
		evicted := pac.EvaluateMemoryPressure()
		callsWhileG1Blocked := calls.Load()
		close(releaseG1)
		<-g1Done

		// Assert: G3 sampled 0.95 while G1 was still blocked (3 calls before releasing G1) and shed k1.
		assert.Equal(t, int32(3), callsWhileG1Blocked)
		assert.Len(t, evicted, 1)
		assert.False(t, hasKey(cache, "k1"))
		assert.True(t, hasKey(cache, "k2"))
	})
}

func TestPressure_ZeroSizeWatermarksAndIdempotency(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("ProtectedZeroSizePutDoesNotLeakFloorOneIntoSubsequentEvaluateMemoryPressure", func(t *testing.T) {
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.0),
					WithPressureFunc(func() float64 {
						return math.Float64frombits(pressureBits.Load())
					}),
				)
				pac := cache.(PressureAwareCache[testData])

				for _, k := range []string{"z1", "z2", "z3"} {
					_, err := cache.Put(k, testData{value: 0, dataSize: 0})
					require.NoError(t, err)
				}

				// Act 1: Under Tier 2 (0.95) with RetentionRatio = 0.0, inserting "z4" (0B) protects the newly inserted
				// MRU entry ("z4") while shedding "z1", "z2", "z3".
				pressureBits.Store(math.Float64bits(0.95))
				evictedPut, err := cache.Put("z4", testData{value: 0, dataSize: 0})
				require.NoError(t, err)
				require.Len(t, evictedPut, 3)
				require.True(t, hasKey(cache, "z4"))

				// Act 2: Immediately call unprotected EvaluateMemoryPressure(). Because Put did not leak its
				// temporary floor of 1 into lastReclaimedZeroCount, "z4" must now be shed (RetentionRatio = 0.0 -> targetZero = 0).
				evictedEval := pac.EvaluateMemoryPressure()
				assert.Len(t, evictedEval, 1)
				assert.False(t, hasKey(cache, "z4"))
			})

			t.Run("TargetLenBoundedZeroSheddingIsIdempotentUntilPositiveSurvivorDeleted", func(t *testing.T) {
				// Arrange: 2 positive-size entries at LRU tail (p1, p2: 30B each) + 2 zero-size entries in middle (z1, z2: 0B)
				// + 1 positive-size entry at MRU head (p3: 40B). Total = 5 entries, 100B in 100B maxSize, RetentionRatio = 0.60.
				// Under Tier 2 (0.95), targetSize = 60B, targetLen = int(5 * 0.60) = 3, targetZero = int(2 * 0.60) = 1.
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.60),
					WithPressureFunc(func() float64 {
						return math.Float64frombits(pressureBits.Load())
					}),
				)
				pac := cache.(PressureAwareCache[testData])

				for _, k := range []string{"p1", "p2"} {
					_, err := cache.Put(k, testData{value: 1, dataSize: 30})
					require.NoError(t, err)
				}
				for _, k := range []string{"z1", "z2"} {
					_, err := cache.Put(k, testData{value: 0, dataSize: 0})
					require.NoError(t, err)
				}
				_, err := cache.Put("p3", testData{value: 3, dataSize: 40})
				require.NoError(t, err)

				// Act 1: First EvaluateMemoryPressure() at 0.95 sheds p1 and p2 (60B) to reach 40B <= targetSize (60B),
				// stopping at c.len == 3 == targetLen with z1, z2, p3 surviving (zeroCount = 2 > targetZero = 1).
				pressureBits.Store(math.Float64bits(0.95))
				evictedFirst := pac.EvaluateMemoryPressure()
				require.Len(t, evictedFirst, 2)
				require.True(t, hasKey(cache, "z1"))
				require.True(t, hasKey(cache, "z2"))
				require.True(t, hasKey(cache, "p3"))

				// Act 2: Immediate second EvaluateMemoryPressure() at 0.95 must be 100% idempotent (0 evictions).
				evictedSecond := pac.EvaluateMemoryPressure()
				assert.Empty(t, evictedSecond)
				assert.True(t, hasKey(cache, "z1"))
				assert.True(t, hasKey(cache, "z2"))
				assert.True(t, hasKey(cache, "p3"))

				// Act 3: Delete positive-size survivor "p3". Deferred zero-size entry "z1" is now shed, leaving "z2".
				_, ok := cache.Delete("p3")
				require.True(t, ok)
				_ = pac.EvaluateMemoryPressure()
				assert.False(t, hasKey(cache, "z1"))
				assert.True(t, hasKey(cache, "z2"))
			})

			t.Run("InterleavedZeroSizeAtTailShedsInTrueLRUOrderDuringByteShedding", func(t *testing.T) {
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
					WithPressureFunc(func() float64 {
						return math.Float64frombits(pressureBits.Load())
					}),
				)
				pac := cache.(PressureAwareCache[testData])

				// Populate in LRU-to-MRU order: z1 (0B), p1 (80B), p2 (20B).
				_, err := cache.Put("z1", testData{value: 0, dataSize: 0})
				require.NoError(t, err)
				_, err = cache.Put("p1", testData{value: 1, dataSize: 80})
				require.NoError(t, err)
				_, err = cache.Put("p2", testData{value: 2, dataSize: 20})
				require.NoError(t, err)

				// Act: EvaluateMemoryPressure() at 0.95 (targetSize = 50B) must evict z1 and p1 in True LRU order.
				pressureBits.Store(math.Float64bits(0.95))
				evicted := pac.EvaluateMemoryPressure()
				require.Len(t, evicted, 2)
				assert.False(t, hasKey(cache, "z1"))
				assert.False(t, hasKey(cache, "p1"))
				assert.True(t, hasKey(cache, "p2"))
			})

			t.Run("InterleavedZeroSizeDuringByteSheddingPreservesLRUOrderWithoutOverEviction", func(t *testing.T) {
				// Arrange: Populate in LRU-to-MRU order with maxSize = 100, retention = 0.60:
				// p1=5B, p2=5B, p3=5B, p4=5B, z1=0B, p5=25B, z2=0B, z3=0B, p6=55B (total 100B, 9 entries, 3 zero-size).
				// Under Tier 2 (0.95): targetSize = 60B, targetLen = int(9*0.60) = 5, targetZeroCount = int(3*0.60) = 1.
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.60),
					WithPressureFunc(func() float64 {
						return math.Float64frombits(pressureBits.Load())
					}),
				)
				pac := cache.(PressureAwareCache[testData])

				entries := []struct {
					key  string
					val  int64
					size uint64
				}{
					{"p1", 1, 5},
					{"p2", 2, 5},
					{"p3", 3, 5},
					{"p4", 4, 5},
					{"z1", 5, 0},
					{"p5", 6, 25},
					{"z2", 7, 0},
					{"z3", 8, 0},
					{"p6", 9, 55},
				}
				for _, e := range entries {
					_, err := cache.Put(e.key, testData{value: e.val, dataSize: e.size})
					require.NoError(t, err)
				}

				// Act: EvaluateMemoryPressure() at 0.95 must evict [p1, p2, p3, p4, z1, p5] in strict LRU order,
				// without evicting p5 before z1 and without over-evicting z2 after byte shedding reaches 55B <= 60B.
				pressureBits.Store(math.Float64bits(0.95))
				evicted := pac.EvaluateMemoryPressure()

				// Assert
				assertEvictedValues(t, evicted, []int64{1, 2, 3, 4, 5, 6})
				for _, k := range []string{"p1", "p2", "p3", "p4", "z1", "p5"} {
					assert.False(t, hasKey(cache, k))
				}
				for _, k := range []string{"z2", "z3", "p6"} {
					assert.True(t, hasKey(cache, k))
				}
			})

			t.Run("NoOpReplaceAfterEvaluateDoesNotRatchetZeroEntries", func(t *testing.T) {
				// Arrange: Populate [p1: 30B, p2: 30B, z1: 0B, z2: 0B, p3: 40B] (100B, 5 entries, retention = 0.60).
				// First EvaluateMemoryPressure() at 0.95 sheds p1, p2 and stops at targetLen = 3 with [z1, z2, p3] (40B <= 60B).
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.60),
					WithPressureFunc(func() float64 {
						return math.Float64frombits(pressureBits.Load())
					}),
				)
				pac := cache.(PressureAwareCache[testData])

				for _, k := range []string{"p1", "p2"} {
					_, err := cache.Put(k, testData{value: 1, dataSize: 30})
					require.NoError(t, err)
				}
				for _, k := range []string{"z1", "z2"} {
					_, err := cache.Put(k, testData{value: 0, dataSize: 0})
					require.NoError(t, err)
				}
				_, err := cache.Put("p3", testData{value: 3, dataSize: 40})
				require.NoError(t, err)

				pressureBits.Store(math.Float64bits(0.95))
				require.Len(t, pac.EvaluateMemoryPressure(), 2)

				// Act: Call Replace("p3", 40B) (no-op delta) and Replace("p3", 50B) (grows p3 to 50B <= targetSize 60B) under 0.95.
				require.NoError(t, cache.Replace("p3", testData{value: 3, dataSize: 40}))
				require.NoError(t, cache.Replace("p3", testData{value: 4, dataSize: 50}))

				// Assert: Protected mutation with protectedSize <= targetSize must not ratchet-evict z1 or z2.
				assert.True(t, hasKey(cache, "z1"))
				assert.True(t, hasKey(cache, "z2"))
				assert.True(t, hasKey(cache, "p3"))
			})

			t.Run("PositiveToZeroOverwriteResetsLastReclaimedLen", func(t *testing.T) {
				// Arrange: Populate [p1: 30B, p2: 30B, z1: 0B, z2: 0B, p3: 40B] (100B, 5 entries, retention = 0.60).
				// First EvaluateMemoryPressure() at 0.95 sheds p1, p2 and stops at targetLen = 3 with [z1, z2, p3]
				// (lastReclaimedLen = 3, lastReclaimedZeroCount = 1).
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				cache := b.fn(
					100,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.60),
					WithPressureFunc(func() float64 {
						return math.Float64frombits(pressureBits.Load())
					}),
				)
				pac := cache.(PressureAwareCache[testData])

				for _, k := range []string{"p1", "p2"} {
					_, err := cache.Put(k, testData{value: 1, dataSize: 30})
					require.NoError(t, err)
				}
				for _, k := range []string{"z1", "z2"} {
					_, err := cache.Put(k, testData{value: 0, dataSize: 0})
					require.NoError(t, err)
				}
				_, err := cache.Put("p3", testData{value: 3, dataSize: 40})
				require.NoError(t, err)

				pressureBits.Store(math.Float64bits(0.95))
				evictedFirst := pac.EvaluateMemoryPressure()
				require.Len(t, evictedFirst, 2)

				// Act: Convert positive survivor p3 (40B) into a 0B entry via overwrite under 0.95,
				// then verify EvaluateMemoryPressure() is idempotent.
				evictedOverwrite, err := cache.Put("p3", testData{value: 0, dataSize: 0})
				require.NoError(t, err)
				evictedSecond := pac.EvaluateMemoryPressure()

				// Assert: Overwriting p3 from 40B to 0B reset lastReclaimedLen from 3 to 0, allowing
				// the excess zero-size entries (z1, z2) to be shed down to targetZeroCount = 1 ("p3").
				assert.Len(t, evictedOverwrite, 2)
				assert.Empty(t, evictedSecond)
				assert.False(t, hasKey(cache, "z1"))
				assert.False(t, hasKey(cache, "z2"))
				assert.True(t, hasKey(cache, "p3"))
			})

			t.Run("ValidZeroPressureSampleWhileRefreshFlagSetResetsZeroWatermark", func(t *testing.T) {
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				cache := b.fn(
					1000,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
					WithPressureFunc(func() float64 {
						return math.Float64frombits(pressureBits.Load())
					}),
				)
				pac := cache.(PressureAwareCache[testData])

				for i := range 4 {
					_, err := cache.Put(fmt.Sprintf("z-%d", i), testData{value: int64(i), dataSize: 0})
					require.NoError(t, err)
				}

				// Shed 2 of 4 zero-size entries at 0.95 (sets lastReclaimedZeroCount = 2 and pressureNeedsRefresh = true).
				pressureBits.Store(math.Float64bits(0.95))
				require.Len(t, pac.EvaluateMemoryPressure(), 2)

				// Act: Drop pressure to exact 0.0 while pressureNeedsRefresh is set, and call EvaluateMemoryPressure().
				// Because 0.0 is a genuine sample (hasValidSample == true), lastReclaimedZeroCount must reset to 0.
				pressureBits.Store(math.Float64bits(0.0))
				assert.Empty(t, pac.EvaluateMemoryPressure())

				// Spike pressure back to 0.95: 1 of the 2 remaining zero-size entries ("z-2") must be shed.
				pressureBits.Store(math.Float64bits(0.95))
				evicted := pac.EvaluateMemoryPressure()
				assert.Len(t, evicted, 1)
				assert.False(t, hasKey(cache, "z-2"))
				assert.True(t, hasKey(cache, "z-3"))
			})
		})
	}
}

func TestPressure_TargetSizeBoundsAndSafeSizeCallbacks(t *testing.T) {
	for _, b := range allBackends[testData]() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("ReplaceSamplesValueSizeOutsideLock", func(t *testing.T) {
				// Arrange
				var c Cache[testData]
				var onWeigh func()
				c = b.fn(
					100,
					WithInvariantChecking(true),
					WithWeigher(func(_ string, v testData) uint64 {
						if onWeigh != nil {
							onWeigh()
						}
						return v.dataSize
					}),
				)
				_, err := c.Put("k1", testData{value: 1, dataSize: 10})
				require.NoError(t, err)

				readSucceededInsideWeigher := false
				onWeigh = func() {
					_, ok1 := c.Peek("k1")
					_, ok2 := c.Get("k1")
					if ok1 && ok2 {
						readSucceededInsideWeigher = true
					}
				}

				// Act
				err = c.Replace("k1", testData{value: 2, dataSize: 10})

				// Assert
				require.NoError(t, err)
				assert.True(t, readSucceededInsideWeigher)
			})

			t.Run("SafeSizeCallbackAndPressureAwareCache", func(t *testing.T) {
				// Arrange
				pressure := 0.10
				var cache Cache[testData]
				var onWeigh func()
				cache = b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionRetentionRatio(0.50),
					WithWeigher(func(_ string, v testData) uint64 {
						if onWeigh != nil {
							onWeigh()
						}
						return v.dataSize
					}),
				)
				for i := range 10 {
					_, err := cache.Put(fmt.Sprintf("k-%d", i), testData{value: int64(i), dataSize: 10})
					require.NoError(t, err)
				}

				// Act: Re-entrant Peek inside Weigher and PressureAwareCache evaluation.
				onWeigh = func() {
					_, _ = cache.Peek("k-0")
				}
				err := cache.Replace("k-0", testData{value: 10, dataSize: 10})
				onWeigh = nil
				pac, ok := cache.(PressureAwareCache[testData])
				require.True(t, ok)
				pac.Compact()
				pressure = 0.95
				evicted := pac.EvaluateMemoryPressure()

				// Assert
				require.NoError(t, err)
				assert.Len(t, evicted, 5)
			})

			t.Run("ComputeTargetSizeBoundsAndZeroSizeEntryShedding", func(t *testing.T) {
				// Arrange & Act 1: Zero-size entry shedding at 50% retention.
				pressure := 0.10
				c := b.fn(
					100,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionRetentionRatio(0.50),
					testDataWeigher,
				).(PressureAwareCache[testData])
				for i := range 10 {
					_, err := c.Put(fmt.Sprintf("zero-%d", i), testData{value: int64(i), dataSize: 0})
					require.NoError(t, err)
				}
				pressure = 0.95
				evicted := c.EvaluateMemoryPressure()

				// Assert 1
				assert.Len(t, evicted, 5)
				for i := range 5 {
					assert.False(t, hasKey(c, fmt.Sprintf("zero-%d", i)))
				}
				for i := 5; i < 10; i++ {
					assert.True(t, hasKey(c, fmt.Sprintf("zero-%d", i)))
				}

				// Arrange & Act 2: maxSize == 1 with positive retention (0.50) clamps targetSize to 1
				// instead of truncating to 0, so a 1-byte entry survives EvaluateMemoryPressure().
				minCache := b.fn(
					1,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return 0.95 }),
					WithEvictionRetentionRatio(0.50),
					testDataWeigher,
				).(PressureAwareCache[testData])
				_, err := minCache.Put("one-byte", testData{value: 1, dataSize: 1})
				require.NoError(t, err)
				assert.Empty(t, minCache.EvaluateMemoryPressure())
				assert.True(t, hasKey(minCache, "one-byte"))

				// Arrange & Act 3: maxSize == math.MaxUint64 with retention 1.0, 0.50, and Nextafter(1.0, 0.0)
				// avoids float64-to-uint64 overflow in targetSize calculation.
				for _, retention := range []float64{1.0, 0.50, math.Nextafter(1.0, 0.0)} {
					maxCache := b.fn(
						math.MaxUint64,
						WithInvariantChecking(true),
						WithPressureFunc(func() float64 { return 0.95 }),
						WithEvictionRetentionRatio(retention),
						testDataWeigher,
					).(PressureAwareCache[testData])
					_, err := maxCache.Put("large", testData{value: 1, dataSize: 1 << 62})
					require.NoError(t, err)
					assert.Empty(t, maxCache.EvaluateMemoryPressure())
					assert.True(t, hasKey(maxCache, "large"))
				}
			})

			t.Run("EvaluateMemoryPressureWithZeroRetentionFlushesAllEntries", func(t *testing.T) {
				// Arrange
				pressure := 0.10
				c := b.fn(
					1000,
					WithInvariantChecking(true),
					WithPressureFunc(func() float64 { return pressure }),
					WithEvictionRetentionRatio(0.0),
					testDataWeigher,
				).(PressureAwareCache[testData])
				_, err := c.Put("only-key", testData{value: 1, dataSize: 100})
				require.NoError(t, err)

				// Act: EvaluateMemoryPressure passes the unprotected sentinel so all entries are shed when retention == 0.0.
				pressure = 0.95
				evicted := c.EvaluateMemoryPressure()

				// Assert
				assert.Len(t, evicted, 1)
				assert.False(t, hasKey(c, "only-key"))
			})
		})
	}
}

func TestPressure_BelowTier2ResetsZeroWatermarks(t *testing.T) {
	for _, b := range testBackends() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("SingleSurvivorDeletionResetsWatermarks", func(t *testing.T) {
				probe := newPressureProbe(0.10)
				cache := b.fn(
					200,
					WithInvariantChecking(true),
					probe.Option(),
					WithCompactionThreshold(0.70),
					WithEvictionThreshold(0.80),
					WithEvictionRetentionRatio(0.50),
				).(PressureAwareCache[testData])

				for i := range 127 {
					_, err := cache.Put(fmt.Sprintf("p-%03d", i), testData{value: int64(i), dataSize: 0})
					require.NoError(t, err)
				}
				_, err := cache.Put("survivor", testData{value: 999, dataSize: 0})
				require.NoError(t, err)

				// At pressure 0.80 (retention 0.50), 64 of 128 zero-size entries survive,
				// setting lastReclaimedZeroCount = 64, lastReclaimedLen = 64, peakEntryLen = 64.
				probe.Set(0.80)
				evicted := cache.EvaluateMemoryPressure()
				require.Len(t, evicted, 64)
				require.True(t, hasKey(cache, "survivor"))

				// Drop below Tier 2 and delete all 63 remaining "p-" entries in one operation,
				// triggering shouldReclaimSingleSurvivorOnDelete == true with "survivor" as the sole entry.
				probe.Set(0.10)
				cache.DeletePrefix("p-")
				require.True(t, hasKey(cache, "survivor"))

				// Return to Tier 2 (retention 0.75 => int(1 * 0.75) == 0).
				// Because the single-survivor deletion below Tier 2 reset lastReclaimedZeroCount to 0,
				// "survivor" must now be shed.
				probe.Set(0.875)
				evictedAfter := cache.EvaluateMemoryPressure()
				assert.Len(t, evictedAfter, 1)
				assert.False(t, hasKey(cache, "survivor"))
			})

			t.Run("MissedMutationsBelowTier2ResetsWatermarks", func(t *testing.T) {
				ops := []struct {
					name string
					act  func(c Cache[testData])
				}{
					{"DeleteMiss", func(c Cache[testData]) { _, _ = c.Delete("non-existent-key") }},
					{"DeletePrefixMiss", func(c Cache[testData]) { c.DeletePrefix("non-existent-prefix") }},
					{"ReplaceMiss", func(c Cache[testData]) {
						_ = c.Replace("non-existent-key", testData{value: 1, dataSize: 1})
					}},
				}

				for _, op := range ops {
					t.Run(op.name, func(t *testing.T) {
						probe := newPressureProbe(0.10)
						cache := b.fn(
							100,
							WithInvariantChecking(true),
							probe.Option(),
							WithCompactionThreshold(0.70),
							WithEvictionThreshold(0.80),
							WithEvictionRetentionRatio(0.50),
						).(PressureAwareCache[testData])

						_, err := cache.Put("z1", testData{value: 1, dataSize: 0})
						require.NoError(t, err)
						_, err = cache.Put("z2", testData{value: 2, dataSize: 0})
						require.NoError(t, err)

						probe.Set(0.875)
						evicted := cache.EvaluateMemoryPressure()
						require.Len(t, evicted, 1)
						require.True(t, hasKey(cache, "z2"))

						probe.Set(0.10)
						op.act(cache)

						probe.Set(0.875)
						evictedAfter := cache.EvaluateMemoryPressure()
						assert.Len(t, evictedAfter, 1)
						assert.False(t, hasKey(cache, "z2"))
					})
				}
			})

			t.Run("PostRetryPressureResolutionAndSamplingGoroutineWatermarkGuard", func(t *testing.T) {
				// Arrange: Seed 4 zero-size entries and shed 2 under Tier 2 (0.95) so lastReclaimedZeroCount == 2.
				// Then exercise post-retry pressure resolution when a re-entrant operation inside PressureFunc
				// runs while watermarks are active, followed by a non-sampling below-Tier-2 post-retry resolution.
				var cache Cache[testData]
				var pac PressureAwareCache[testData]
				var pressureBits atomic.Uint64
				pressureBits.Store(math.Float64bits(0.10))
				var reentrantMiss atomic.Bool

				cache = b.fn(
					1000,
					WithInvariantChecking(true),
					WithEvictionThreshold(0.90),
					WithEvictionRetentionRatio(0.50),
					WithPressureFunc(func() float64 {
						if reentrantMiss.CompareAndSwap(true, false) && cache != nil {
							_, _ = cache.Delete("absent-during-sampling")
						}
						return math.Float64frombits(pressureBits.Load())
					}),
				)
				pac = cache.(PressureAwareCache[testData])

				for i := range 4 {
					_, err := cache.Put(fmt.Sprintf("z-%d", i), testData{value: int64(i), dataSize: 0})
					require.NoError(t, err)
				}

				pressureBits.Store(math.Float64bits(0.95))
				require.Len(t, pac.EvaluateMemoryPressure(), 2)

				// Act 1: Re-entrant Delete("absent-during-sampling") inside PressureFunc while outer pressure is 0.95
				// must not clear lastReclaimedZeroCount, so EvaluateMemoryPressure() remains idempotent (0 evictions).
				reentrantMiss.Store(true)
				assert.Empty(t, pac.EvaluateMemoryPressure())
				assert.True(t, hasKey(cache, "z-2"))
				assert.True(t, hasKey(cache, "z-3"))

				// Act 2: Non-sampling operation below Tier 2 (0.10) resets the watermark so a subsequent 0.95 evaluation sheds z-2.
				pressureBits.Store(math.Float64bits(0.10))
				_, _ = cache.Delete("absent-below-tier2")
				pressureBits.Store(math.Float64bits(0.95))
				evictedAfterReset := pac.EvaluateMemoryPressure()
				assert.Len(t, evictedAfterReset, 1)
				assert.False(t, hasKey(cache, "z-2"))
				assert.True(t, hasKey(cache, "z-3"))
			})
		})
	}
}

func TestPressure_EvictionCallbacks_Tier2ExplicitAndForeground(t *testing.T) {
	for _, b := range allBackends[string]() {
		t.Run(b.name, func(t *testing.T) {
			t.Run("ExplicitEvaluateMemoryPressureAndZeroSizeShedding", func(t *testing.T) {
				// Arrange
				probe := newPressureProbe(0.10)
				var valEvents []recordedEvictValue
				var entryEvents []recordedEvictEntry

				cache := b.fn(
					100,
					WithInvariantChecking(true),
					probe.Option(),
					WithEvictionThreshold(0.80),
					WithEvictionRetentionRatio(0.50),
					WithWeigher(func(_ string, v string) uint64 { return uint64(len(v)) }),
					WithOnEvictValue(func(v string, r EvictionReason) {
						valEvents = append(valEvents, recordedEvictValue{val: v, reason: r})
					}),
					WithOnEvictEntry(func(k, v string, r EvictionReason) {
						entryEvents = append(entryEvents, recordedEvictEntry{key: k, val: v, reason: r})
					}),
				).(PressureAwareCache[string])

				_, err := cache.Put("pos1", "123456789012345678901234567890") // 30B (LRU)
				require.NoError(t, err)
				_, err = cache.Put("pos2", "123456789012345678901234567890") // 30B
				require.NoError(t, err)
				_, err = cache.Put("zero1", "") // 0B
				require.NoError(t, err)
				_, err = cache.Put("zero2", "") // 0B (MRU)
				require.NoError(t, err)
				require.Empty(t, valEvents)
				require.Empty(t, entryEvents)

				// Act: Spike pressure to 1.0 (retention ratio 0.50 -> targetSize=30B, targetZeroCount=1)
				probe.Set(1.0)
				evicted := cache.EvaluateMemoryPressure()

				// Assert
				assert.Equal(t, []string{"123456789012345678901234567890", ""}, evicted)
				assert.Equal(t, []recordedEvictValue{
					{val: "123456789012345678901234567890", reason: EvictionReasonPressure},
					{val: "", reason: EvictionReasonPressure},
				}, valEvents)
				assert.Equal(t, []recordedEvictEntry{
					{key: "pos1", val: "123456789012345678901234567890", reason: EvictionReasonPressure},
					{key: "zero1", val: "", reason: EvictionReasonPressure},
				}, entryEvents)
			})

			t.Run("ForegroundTier2SheddingOnPutReplaceDeleteAndDeletePrefix", func(t *testing.T) {
				// Arrange
				probe := newPressureProbe(0.10)
				var entryEvents []recordedEvictEntry

				cache := b.fn(
					30,
					WithInvariantChecking(true),
					probe.Option(),
					WithEvictionThreshold(0.80),
					WithEvictionRetentionRatio(0.50),
					WithWeigher(func(_ string, v string) uint64 { return uint64(len(v)) }),
					WithOnEvictEntry(func(k, v string, r EvictionReason) {
						entryEvents = append(entryEvents, recordedEvictEntry{key: k, val: v, reason: r})
					}),
				)

				// Seed 3 entries of 10B each (total 30B): k1 (LRU), k2, k3 (MRU)
				_, err := cache.Put("p/k1", "0123456789")
				require.NoError(t, err)
				_, err = cache.Put("p/k2", "abcdefghij")
				require.NoError(t, err)
				_, err = cache.Put("p/k3", "klmnopqrst")
				require.NoError(t, err)

				// 1. Replace LRU tail ("p/k1") while under Tier 2 (1.0 -> retention 0.50 -> targetSize=15B):
				// "p/k1" is replaced first (EvictionReasonReplaced with old value "0123456789") and protected,
				// and then Tier 2 pressure sheds unprotected "p/k2" and "p/k3" with EvictionReasonPressure!
				entryEvents = nil
				probe.Set(1.0)
				require.NoError(t, cache.Replace("p/k1", "BBBBBBBBBB"))
				assert.Equal(t, []recordedEvictEntry{
					{key: "p/k1", val: "0123456789", reason: EvictionReasonReplaced},
					{key: "p/k2", val: "abcdefghij", reason: EvictionReasonPressure},
					{key: "p/k3", val: "klmnopqrst", reason: EvictionReasonPressure},
				}, entryEvents)

				// 2. Re-populate at normal pressure (0.10): d1(10B), d2(10B), d3(10B)
				probe.Set(0.10)
				_, _ = cache.Delete("p/k1")
				_, err = cache.Put("p/d1", "1111111111")
				require.NoError(t, err)
				_, err = cache.Put("p/d2", "2222222222")
				require.NoError(t, err)
				_, err = cache.Put("p/d3", "3333333333")
				require.NoError(t, err)

				// Delete "p/d3" while under Tier 2 (1.0 -> retention 0.50 of remaining 20B = 10B -> sheds "p/d1")
				entryEvents = nil
				probe.Set(1.0)
				delVal, ok := cache.Delete("p/d3")
				require.True(t, ok)
				assert.Equal(t, "3333333333", delVal)
				assert.Equal(t, []recordedEvictEntry{
					{key: "p/d3", val: "3333333333", reason: EvictionReasonDeleted},
					{key: "p/d1", val: "1111111111", reason: EvictionReasonPressure},
				}, entryEvents)

				// 3. Re-populate at normal pressure (0.10): sub/1(10B), keep/1(10B), keep/2(10B)
				probe.Set(0.10)
				_, _ = cache.Delete("p/d2")
				_, err = cache.Put("keep/1", "aaaaaaaaaa")
				require.NoError(t, err)
				_, err = cache.Put("keep/2", "bbbbbbbbbb")
				require.NoError(t, err)
				_, err = cache.Put("sub/1", "cccccccccc")
				require.NoError(t, err)

				// DeletePrefix("sub/") while under Tier 2 (1.0 -> retention 0.50 of remaining 20B = 10B -> sheds "keep/1")
				entryEvents = nil
				probe.Set(1.0)
				cache.DeletePrefix("sub/")
				assert.Equal(t, []recordedEvictEntry{
					{key: "sub/1", val: "cccccccccc", reason: EvictionReasonDeleted},
					{key: "keep/1", val: "aaaaaaaaaa", reason: EvictionReasonPressure},
				}, entryEvents)

				// 4. Re-populate at normal pressure (0.10): keep/2(10B, LRU), f1(10B), f2(10B, MRU) = 30B
				probe.Set(0.10)
				_, err = cache.Put("p/f1", "dddddddddd")
				require.NoError(t, err)
				_, err = cache.Put("p/f2", "eeeeeeeeee")
				require.NoError(t, err)

				// Put new entry "p/f3" (10B) while under Tier 2 (1.0 -> retention 0.50 -> targetSize=15B):
				// First evicts LRU "keep/2" for capacity (EvictionReasonCapacity), then inline Tier 2
				// pressure shedding evicts "p/f1" and "p/f2" (EvictionReasonPressure) while protecting MRU "p/f3"!
				entryEvents = nil
				probe.Set(1.0)
				evictedPut, err := cache.Put("p/f3", "ffffffffff")
				require.NoError(t, err)
				assert.Equal(t, []string{"bbbbbbbbbb", "dddddddddd", "eeeeeeeeee"}, evictedPut)
				assert.Equal(t, []recordedEvictEntry{
					{key: "keep/2", val: "bbbbbbbbbb", reason: EvictionReasonCapacity},
					{key: "p/f1", val: "dddddddddd", reason: EvictionReasonPressure},
					{key: "p/f2", val: "eeeeeeeeee", reason: EvictionReasonPressure},
				}, entryEvents)
			})
		})
	}
}

func TestClonePrefix_AllByteValuesAndZeroAllocations(t *testing.T) {
	t.Run("All256SingleByteStringsPreserveExactByteAndBackingIsolation", func(t *testing.T) {
		// Arrange
		var raw [256]byte
		for i := range 256 {
			raw[i] = byte(i)
		}
		callerBacking := string(raw[:])

		// Act
		var cloned [256]string
		for i := range 256 {
			cloned[i] = clonePrefix(callerBacking[i : i+1])
		}
		clonedEmpty := clonePrefix("")
		clonedMulti := clonePrefix(callerBacking[128:132])

		// Assert
		assert.Empty(t, clonedEmpty)
		assert.Equal(t, callerBacking[128:132], clonedMulti)
		assert.NotSame(t, unsafe.StringData(callerBacking[128:132]), unsafe.StringData(clonedMulti))
		for i := range 256 {
			sub := callerBacking[i : i+1]
			require.Len(t, byteStrings[i], 1, "byteStrings[%d] must be 1 byte", i)
			require.Equal(t, byte(i), byteStrings[i][0], "byteStrings[%d] byte mismatch", i)
			require.Len(t, cloned[i], 1, "clonePrefix for byte 0x%02x must have length 1", i)
			require.Equal(t, sub, cloned[i], "clonePrefix for byte 0x%02x must equal input", i)
			assert.Equal(t, byte(i), cloned[i][0], "clonePrefix for byte 0x%02x must preserve exact raw byte", i)
			assert.NotSame(t, unsafe.StringData(callerBacking), unsafe.StringData(cloned[i]),
				"clonePrefix for byte 0x%02x must not alias callerBacking", i)
			assert.NotSame(t, unsafe.StringData(sub), unsafe.StringData(cloned[i]),
				"clonePrefix for byte 0x%02x must not alias substring slice data pointer", i)
		}
	})

	t.Run("ZeroAllocationsAcrossAll256SingleBytePrefixes", func(t *testing.T) {
		// Arrange
		var raw [256]byte
		for i := range 256 {
			raw[i] = byte(i)
		}
		callerBacking := string(raw[:])

		// Act
		var sink string
		allocsAll := testing.AllocsPerRun(100, func() {
			for i := range 256 {
				sink = clonePrefix(callerBacking[i : i+1])
			}
		})
		allocsHighBytes := testing.AllocsPerRun(100, func() {
			for i := 128; i < 256; i++ {
				sink = clonePrefix(callerBacking[i : i+1])
			}
		})
		_ = sink

		// Assert
		assert.Zero(t, allocsAll, "clonePrefix across all 256 1-byte strings (0x00..0xFF) must allocate 0 objects")
		assert.Zero(t, allocsHighBytes, "clonePrefix across high-bit 1-byte strings (0x80..0xFF) must allocate 0 objects")
	})

	t.Run("ZeroAllocationsOnHotPathsWithNonASCIIAndUTF8Keys", testZeroAllocationsOnHotPathsWithNonASCII)
}

func testZeroAllocationsOnHotPathsWithNonASCII(t *testing.T) {
	backends := []struct {
		name string
		newC func() Cache[int]
	}{
		{name: "MapCache", newC: func() Cache[int] { return NewMapCache[int](64) }},
		{name: "RadixCache", newC: func() Cache[int] { return NewRadixCache[int](64) }},
		{name: "ArenaRadixCache", newC: func() Cache[int] { return NewArenaRadixCache[int](64) }},
	}

	for _, b := range backends {
		t.Run(b.name, func(t *testing.T) {
			verifyBackendZeroAllocHotPaths(t, b.name, b.newC())
		})
	}
}

func verifyBackendZeroAllocHotPaths(t *testing.T, name string, cache Cache[int]) {
	t.Helper()
	// Arrange
	keys := []string{"\x80", "\xaf", "\xff", "café", "cafè"}
	for idx, k := range keys {
		_, err := cache.Put(k, idx+1)
		require.NoError(t, err)
	}
	valSeq := cache.Values()

	// Act
	getAllocs := testing.AllocsPerRun(100, func() {
		for _, k := range keys {
			v, ok := cache.Get(k)
			if !ok || v == 0 {
				panic("unexpected Get miss")
			}
		}
	})
	peekAllocs := testing.AllocsPerRun(100, func() {
		for _, k := range keys {
			v, ok := cache.Peek(k)
			if !ok || v == 0 {
				panic("unexpected Peek miss")
			}
		}
	})
	putInPlaceAllocs := testing.AllocsPerRun(100, func() {
		for _, k := range keys {
			if _, err := cache.Put(k, 42); err != nil {
				panic(err)
			}
		}
	})
	replaceAllocs := testing.AllocsPerRun(100, func() {
		for _, k := range keys {
			if err := cache.Replace(k, 99); err != nil {
				panic(err)
			}
		}
	})
	valuesAllocs := testing.AllocsPerRun(100, func() {
		valSeq(func(v int) bool {
			return v > 0
		})
	})
	statsAllocs := testing.AllocsPerRun(100, func() {
		st := cache.Stats()
		if st.Len != len(keys) {
			panic("unexpected Stats().Len")
		}
	})

	// Assert
	assert.Zero(t, getAllocs, "%s Get must be 0 allocs/op", name)
	assert.Zero(t, peekAllocs, "%s Peek must be 0 allocs/op", name)
	assert.Zero(t, putInPlaceAllocs, "%s in-place Put must be 0 allocs/op", name)
	assert.Zero(t, replaceAllocs, "%s Replace must be 0 allocs/op", name)
	assert.Zero(t, valuesAllocs, "%s Values() must be 0 allocs/op", name)
	assert.Zero(t, statsAllocs, "%s Stats() must be 0 allocs/op", name)
}

func waitForCrossCacheContention(t *testing.T, cacheA Cache[int], arenaA *arenaRadix[int]) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if hasKey(cacheA, "from_b") && arenaA.evictCallbackGID.Load() != 0 {
			if arenaA.evictPendingEnqueues.Load() != 0 || isGoroutineParkedInLockEvictCallbackSlow() {
				return
			}
		}
		runtime.Gosched()
	}
	assert.Fail(t, "timed out waiting for cross-cache contention on cacheA")
}

func TestPressure_MultiCacheAndCircularReentrancy(t *testing.T) {
	t.Run("CrossCacheOnEvictReentrancyUnderContention", func(t *testing.T) {
		// Arrange
		var cacheA, cacheB Cache[int]
		var activeInA, totalACallbacks atomic.Int32
		var concurrentOverlap atomic.Bool
		enteredFirstA := make(chan struct{})
		enteredB := make(chan struct{})
		releaseFirstA := make(chan struct{})
		var firstOnce, bOnce sync.Once

		cacheA = NewArenaRadixCache[int](1,
			WithInvariantChecking(true),
			WithOnEvictValue(func(_ int, _ EvictionReason) {
				if activeInA.Add(1) > 1 {
					concurrentOverlap.Store(true)
				}
				firstOnce.Do(func() {
					close(enteredFirstA)
					<-releaseFirstA
				})
				totalACallbacks.Add(1)
				activeInA.Add(-1)
			}),
		)
		cacheB = NewArenaRadixCache[int](1,
			WithInvariantChecking(true),
			WithOnEvictValue(func(_ int, _ EvictionReason) {
				bOnce.Do(func() {
					close(enteredB)
				})
				_, putErr := cacheA.Put("from_b", 20)
				assert.NoError(t, putErr)
			}),
		)

		_, err := cacheA.Put("a1", 1)
		require.NoError(t, err)
		_, err = cacheB.Put("b1", 1)
		require.NoError(t, err)

		// Act
		var wg sync.WaitGroup
		wg.Go(func() {
			_, putErr := cacheA.Put("a2", 2)
			assert.NoError(t, putErr)
		})

		<-enteredFirstA

		wg.Go(func() {
			var innerWG sync.WaitGroup
			innerWG.Go(func() {
				_, putErr := cacheB.Put("b2", 2)
				assert.NoError(t, putErr)
			})
			innerWG.Wait()
		})

		<-enteredB
		arenaA := cacheA.(*arenaRadix[int])
		waitForCrossCacheContention(t, cacheA, arenaA)
		assert.Zero(t, arenaA.evictPendingEnqueues.Load(), "cross-cache caller must block on evictCallbackMu rather than enqueueing as descendant")
		close(releaseFirstA)
		wg.Wait()

		// Assert
		assert.False(t, concurrentOverlap.Load(), "Cache A OnEvict callback must never execute concurrently across goroutines")
		assert.Equal(t, int32(2), totalACallbacks.Load())
	})

	t.Run("MultiCacheConcurrentPressureFuncSamplingIsolation", func(t *testing.T) {
		// Arrange
		var cacheA, cacheB PressureAwareCache[int]
		var callsA, callsB, nonPrimaryCallsA atomic.Int32
		inSamplerA := make(chan struct{})
		inSamplerB := make(chan struct{})
		contendDoneA := make(chan struct{})
		releaseSamplerB := make(chan struct{})

		cacheA = NewArenaRadixCache[int](10, WithPressureFunc(func() float64 {
			if callsA.Add(1) == 1 {
				close(inSamplerA)
				<-inSamplerB
				<-contendDoneA
				_, _ = cacheA.Delete("missing_key")
			} else {
				nonPrimaryCallsA.Add(1)
			}
			return 0.10
		})).(PressureAwareCache[int])

		cacheB = NewArenaRadixCache[int](10, WithPressureFunc(func() float64 {
			if callsB.Add(1) == 1 {
				close(inSamplerB)
				<-releaseSamplerB
			}
			return 0.10
		})).(PressureAwareCache[int])

		// Act
		var wg sync.WaitGroup
		wg.Go(func() {
			_, putErr := cacheA.Put("ka1", 1)
			assert.NoError(t, putErr)
		})

		<-inSamplerA

		wg.Go(func() {
			_, putErr := cacheB.Put("kb1", 1)
			assert.NoError(t, putErr)
		})

		<-inSamplerB

		// Contend on Cache A via public EvaluateMemoryPressure() while both Cache A and Cache B are sampling.
		_ = cacheA.EvaluateMemoryPressure()
		close(contendDoneA)
		close(releaseSamplerB)
		wg.Wait()

		// Assert: Only the contending EvaluateMemoryPressure() call invoked PressureFunc a second time;
		// the re-entrant Delete("missing_key") inside Cache A's primary sampler did not re-invoke PressureFunc.
		assert.Equal(t, int32(1), nonPrimaryCallsA.Load())
	})

	t.Run("CircularCrossCacheReentrancy_A_To_B_To_A", func(t *testing.T) {
		// Arrange
		var cacheA, cacheB Cache[int]
		var callsA, callsB atomic.Int32
		var pCallsA, pCallsB atomic.Int32

		cacheA = NewArenaRadixCache[int](1,
			WithInvariantChecking(true),
			WithPressureFunc(func() float64 {
				if pCallsA.Add(1) == 1 {
					_, _ = cacheB.Delete("missing_in_b")
				}
				return 0.10
			}),
			WithOnEvictValue(func(_ int, _ EvictionReason) {
				if callsA.Add(1) == 1 {
					_, putErr := cacheB.Put("b2", 2)
					assert.NoError(t, putErr)
				}
			}),
		)
		cacheB = NewArenaRadixCache[int](1,
			WithInvariantChecking(true),
			WithPressureFunc(func() float64 {
				if pCallsB.Add(1) == 1 {
					_, _ = cacheA.Delete("missing_in_a")
				}
				return 0.10
			}),
			WithOnEvictValue(func(_ int, _ EvictionReason) {
				if callsB.Add(1) == 1 {
					_, putErr := cacheA.Put("a3", 3)
					assert.NoError(t, putErr)
				}
			}),
		)

		_, err := cacheB.Put("b1", 1)
		require.NoError(t, err)
		_, err = cacheA.Put("a1", 1)
		require.NoError(t, err)

		// Act
		_, err = cacheA.Put("a2", 2)
		require.NoError(t, err)

		// Assert
		assert.Equal(t, int32(2), callsA.Load(), "Cache A OnEvict should execute for both initial eviction and circular A->B->A eviction")
		assert.Equal(t, int32(1), callsB.Load(), "Cache B OnEvict should execute once")
	})

	t.Run("GrandchildGoroutineReentrancyInPressureFuncAndOnEvict", func(t *testing.T) {
		// Arrange: G1 invokes PressureFunc and OnEvictValue, each spawning child G2 which spawns grandchild G3
		// while G1 blocks waiting for G2 and G2 blocks waiting for G3 to mutate the same cache.
		var cache Cache[int]
		var pressureCalls, evictCalls atomic.Int32

		cache = NewArenaRadixCache[int](1,
			WithInvariantChecking(true),
			WithPressureFunc(func() float64 {
				if pressureCalls.Add(1) == 1 {
					childDone := make(chan struct{})
					go func() {
						defer close(childDone)
						grandchildDone := make(chan struct{})
						go func() {
							defer close(grandchildDone)
							_, _ = cache.Delete("missing_from_grandchild")
						}()
						<-grandchildDone
					}()
					<-childDone
				}
				return 0.10
			}),
			WithOnEvictValue(func(_ int, _ EvictionReason) {
				if evictCalls.Add(1) == 1 {
					childDone := make(chan struct{})
					go func() {
						defer close(childDone)
						grandchildDone := make(chan struct{})
						go func() {
							defer close(grandchildDone)
							_, putErr := cache.Put("k3_from_grandchild", 3)
							assert.NoError(t, putErr)
						}()
						<-grandchildDone
					}()
					<-childDone
				}
			}),
		)

		_, err := cache.Put("k1", 1)
		require.NoError(t, err)
		require.Equal(t, int32(1), pressureCalls.Load())

		// Act: Put("k2", 2) evicts "k1", triggering OnEvictValue -> G2 -> G3 -> Put("k3_from_grandchild", 3).
		_, err = cache.Put("k2", 2)
		require.NoError(t, err)

		// Assert: Grandchild G3 bypassed recursive PressureFunc sampling during G1's sample and bypassed
		// self-deadlock on evictCallbackMu during G1's OnEvictValue callback.
		assert.Equal(t, int32(2), evictCalls.Load())
		val, ok := cache.Peek("k3_from_grandchild")
		require.True(t, ok)
		assert.Equal(t, 3, val)
	})

	t.Run("ZeroWatermarkShedResetsLastReclaimedLenWhenOnlyZeroRemain", func(t *testing.T) {
		// Arrange: maxSize = 60, EvictionRetentionRatio = 0.20 (targetSize = 12B).
		// Populate p_0 (20B) and p_1 (10B) at LRU tail (currentSize = 30B) + 8 zero-weight entries at MRU head.
		pressure := 0.10
		c := NewMapCache[int](60,
			WithInvariantChecking(true),
			WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
			WithPressureFunc(func() float64 { return pressure }),
			WithEvictionThreshold(0.90),
			WithEvictionRetentionRatio(0.20),
		).(*mapCache[int])

		_, err := c.Put("p_0", 20)
		require.NoError(t, err)
		_, err = c.Put("p_1", 10)
		require.NoError(t, err)
		for i := range 8 {
			_, err = c.Put(fmt.Sprintf("z_%d", i), 0)
			require.NoError(t, err)
		}

		// Act 1: Tier 2 shed (0.95) sheds p_0 (20B) and 7 zero-weight entries, leaving p_1 (10B) + z_7 (0B).
		// Because currentLen (2) > zeroSizeCount (1), lastReclaimedLen is set to 2.
		pressure = 0.95
		_ = c.EvaluateMemoryPressure()
		require.Equal(t, 2, c.Stats().Len)
		require.Equal(t, 1, c.Stats().ZeroSizeCount)
		require.Equal(t, 2, c.lastReclaimedLen)

		// Act 2: Grow p_1 at the LRU tail to 20B (> targetSize 12B), add 3 zero-weight entries at MRU,
		// and trigger Tier 2 shed so p_1 is evicted and only zero-weight entries survive.
		pressure = 0.10
		require.NoError(t, c.Replace("p_1", 20))
		for i := range 3 {
			_, err = c.Put(fmt.Sprintf("z2_%d", i), 0)
			require.NoError(t, err)
		}
		pressure = 0.95
		_ = c.EvaluateMemoryPressure()

		// Assert: Because only zero-weight entries remain (currentLen == zeroSizeCount), lastReclaimedLen is reset to 0.
		assert.Equal(t, c.Stats().Len, c.Stats().ZeroSizeCount)
		assert.Equal(t, 0, c.lastReclaimedLen)
	})

	t.Run("NestedCrossCacheHookChildGoroutineReentrancy", testNestedCrossCacheHookChildGoroutineReentrancy)
	t.Run("GoidBatchInversionAndSiblingWorkerExclusion", testGoidBatchInversionAndSiblingWorkerExclusion)
	t.Run("FindAncestorCreatorAboveHookDeepChainAndCycleFallback", testFindAncestorCreatorAboveHookDeepChainAndCycleFallback)
}

func testFindAncestorCreatorAboveHookDeepChainAndCycleFallback(t *testing.T) {
	// Arrange 1: Build a synthetic 20-hop goroutine stack snapshot rooted at goroutine 100
	// where goroutine 100 is executing inside deliverCallbacks above userCallback.func1.
	var sb strings.Builder
	sb.WriteString("goroutine 100 [running]:\n")
	sb.WriteString("github.com/google/go-lru.userCallback.func1()\n\t/app/cb.go:10 +0x20\n")
	sb.WriteString("github.com/google/go-lru.(*evictCallbackQueue[...]).deliverCallbacks(0x1, 0x2, 0x3, 0x4)\n\t/app/pressure.go:1900 +0x40\n")
	sb.WriteString("github.com/google/go-lru.(*mapCache[...]).Delete(0x1, {0x2, 0x3})\n\t/app/map_lru.go:480 +0x80\n\n")

	for hop := 1; hop < 20; hop++ {
		gid := 100 + hop
		parentGID := 100 + hop - 1
		creator := fmt.Sprintf("github.com/google/go-lru.hopFunc%d", hop-1)
		if hop == 1 {
			creator = "github.com/google/go-lru.userCallback.func1"
		}
		fmt.Fprintf(&sb, "goroutine %d [chan receive]:\n", gid)
		fmt.Fprintf(&sb, "github.com/google/go-lru.hopFunc%d()\n\t/app/cb.go:%d +0x20\n", hop, 20+hop)
		fmt.Fprintf(&sb, "created by %s in goroutine %d\n\t/app/cb.go:%d +0x10\n\n", creator, parentGID, 19+hop)
	}

	leafStack := []byte("goroutine 120 [running]:\ngithub.com/google/go-lru.leafFunc()\n\t/app/cb.go:99 +0x20\ncreated by github.com/google/go-lru.hopFunc19 in goroutine 119\n\t/app/cb.go:50 +0x10\n")
	allStacks := []byte(sb.String())

	// Act 1: Walk 20-hop synthetic chain.
	ancGID, ok := findAncestorCreatorAboveHook(allStacks, leafStack, 119, []byte("github.com/google/go-lru.hopFunc19"), []byte("deliverCallbacks"), func(id uint64) bool {
		return id == 100
	})

	// Assert 1
	assert.True(t, ok, "20-hop ancestor chain must resolve root holder goroutine 100")
	assert.Equal(t, uint64(100), ancGID)

	// Arrange 2: Build a malformed synthetic cycle (goroutine 201 <-> goroutine 202) in allStacks
	// alongside holder goroutine 200 to verify that exhausting maxAncestorHops falls back to
	// matchAncestorFallbackInAllStacks without infinite looping or false negatives.
	cycleStacks := []byte(
		"goroutine 200 [running]:\n" +
			"github.com/google/go-lru.cycleCallback.func1()\n\t/app/cb.go:10 +0x20\n" +
			"github.com/google/go-lru.(*evictCallbackQueue[...]).deliverCallbacks(0x1, 0x2, 0x3, 0x4)\n\t/app/pressure.go:1900 +0x40\n\n" +
			"goroutine 201 [chan receive]:\n" +
			"github.com/google/go-lru.cycleCallback.func1.1()\n\t/app/cb.go:12 +0x20\n" +
			"created by github.com/google/go-lru.cycleCallback.func1.2 in goroutine 202\n\t/app/cb.go:14 +0x10\n\n" +
			"goroutine 202 [chan receive]:\n" +
			"github.com/google/go-lru.cycleCallback.func1.2()\n\t/app/cb.go:14 +0x20\n" +
			"created by github.com/google/go-lru.cycleCallback.func1.1 in goroutine 201\n\t/app/cb.go:12 +0x10\n",
	)
	cycleLeaf := []byte(
		"goroutine 203 [running]:\n" +
			"github.com/google/go-lru.cycleCallback.func1.3()\n\t/app/cb.go:16 +0x20\n" +
			"created by github.com/google/go-lru.cycleCallback.func1.2 in goroutine 202\n\t/app/cb.go:14 +0x10\n",
	)

	// Act 2
	cycleAncGID, cycleOK := findAncestorCreatorAboveHook(cycleStacks, cycleLeaf, 202, []byte("github.com/google/go-lru.cycleCallback.func1.2"), []byte("deliverCallbacks"), func(id uint64) bool {
		return id == 200
	})

	// Assert 2
	assert.True(t, cycleOK, "exhausting maxAncestorHops on malformed synthetic cycle must fall back to matchAncestorFallbackInAllStacks")
	assert.Equal(t, uint64(200), cycleAncGID)
}

func testGoidBatchInversionAndSiblingWorkerExclusion(t *testing.T) {
	// Arrange: Model multi-P goid batch inversion (1491 -> holder 1483 -> child 1472 -> grandchild 1473)
	// and a worker pool spawned by G_pool (1491) with primary (1483), fallback (1484), and overflow (1485) samplers.
	var p pressureState
	p.samplingParentGID.Store(1491)
	p.samplingGID.Store(1483)
	p.fallbackParentGID.Store(1491)
	p.fallbackGID.Store(1484)
	p.overflowSamplingGIDs.Store(uint64(1485), uint64(1491))
	p.overflowSamplingCount.Store(1)

	// Act
	invertedGrandchildEvict := canBeDescendantOf(1473, 1472, 1483, 1491)
	invertedGrandchildSampler := p.canBeDescendantOfActiveSampler(1473, 1472)
	directChildSampler := p.canBeDescendantOfActiveSampler(1472, 1483)
	siblingWorkerRejected := p.canBeDescendantOfActiveSampler(1486, 1491)
	ownerParentRejected := canBeDescendantOf(1491, 100, 1483, 1491)
	mainRootChildRejected := canBeDescendantOf(1500, 1, 1483, 1491)
	zeroParentRejected := canBeDescendantOf(1501, 0, 1483, 1491)

	// Assert
	assert.True(t, invertedGrandchildEvict, "2-hop grandchild with lower per-P goid (parentGID 1472 < holder 1483) must be accepted")
	assert.True(t, invertedGrandchildSampler, "active sampler check must accept 2-hop grandchild with inverted per-P goid")
	assert.True(t, directChildSampler, "direct child of active sampler (parentGID == samplingGID) must be accepted")
	assert.False(t, siblingWorkerRejected, "sibling worker sharing parentGID == ownerParentGID (1491) must be rejected in O(1) even with overflow active")
	assert.False(t, ownerParentRejected, "parent goroutine (gid == ownerParentGID) can never be a descendant of its own child")
	assert.False(t, mainRootChildRejected, "goroutine spawned directly by main (parentGID == 1) cannot be 2+-hop descendant of non-main owner")
	assert.False(t, zeroParentRejected, "zero parentGID must be rejected")
}

func testNestedCrossCacheHookChildGoroutineReentrancy(t *testing.T) {
	// Arrange: G1 inside cacheA's PressureFunc spawns child G2 and then enters cacheB's PressureFunc
	// before blocking on G2; next, G1 inside cacheA's OnEvictValue spawns child G2 and then enters
	// cacheB's OnEvictValue before blocking on G2.
	var cacheA, cacheB Cache[int]
	var pressureCallsA, pressureCallsB, pressureCallsDuringNestedSample atomic.Int32
	var evictCallsA, evictCallsB atomic.Int32
	inPressureB := make(chan struct{})
	childPressureDone := make(chan struct{})
	inEvictB := make(chan struct{})
	childEvictDone := make(chan struct{})

	cacheA = NewArenaRadixCache[int](1,
		WithInvariantChecking(true),
		WithPressureFunc(func() float64 {
			if pressureCallsA.Add(1) == 1 {
				go func() {
					defer close(childPressureDone)
					<-inPressureB
					_, putErr := cacheA.Put("a_from_pressure_child", 10)
					assert.NoError(t, putErr)
				}()
				_, putErr := cacheB.Put("b1", 1)
				require.NoError(t, putErr)
				pressureCallsDuringNestedSample.Store(pressureCallsA.Load())
			}
			return 0.10
		}),
		WithOnEvictValue(func(_ int, _ EvictionReason) {
			if evictCallsA.Add(1) == 1 {
				go func() {
					defer close(childEvictDone)
					<-inEvictB
					_, deleted := cacheA.Delete("a1")
					assert.True(t, deleted)
					_, putErr := cacheA.Put("a2_from_evict_child", 20)
					assert.NoError(t, putErr)
				}()
				_, putErr := cacheB.Put("b2", 2)
				require.NoError(t, putErr)
			}
		}),
	)

	cacheB = NewArenaRadixCache[int](1,
		WithInvariantChecking(true),
		WithPressureFunc(func() float64 {
			if pressureCallsB.Add(1) == 1 {
				close(inPressureB)
				<-childPressureDone
			}
			return 0.10
		}),
		WithOnEvictValue(func(_ int, _ EvictionReason) {
			if evictCallsB.Add(1) == 1 {
				close(inEvictB)
				<-childEvictDone
			}
		}),
	)

	// Act: Put("a1", 1) on cacheA triggers nested A->B PressureFunc with child G2 mutating cacheA,
	// then evicts "a_from_pressure_child" and triggers nested A->B OnEvictValue with child G2 mutating cacheA.
	_, err := cacheA.Put("a1", 1)
	require.NoError(t, err)

	// Assert: Child G2 was detected as a re-entrant descendant on cacheA during both nested cross-cache hooks.
	assert.Equal(t, int32(1), pressureCallsDuringNestedSample.Load(),
		"child G2 spawned in cacheA PressureFunc must be detected as re-entrant even while G1 is nested in cacheB PressureFunc")
	assert.Equal(t, int32(2), evictCallsA.Load(),
		"cacheA OnEvictValue must execute for both initial eviction and child G2 deletion without deadlock")
	assert.Equal(t, int32(1), evictCallsB.Load(),
		"cacheB OnEvictValue must execute once")
	valA, okA := cacheA.Peek("a2_from_evict_child")
	require.True(t, okA)
	assert.Equal(t, 20, valA)
}

// TestPressure_ZeroWeightUnboundedGrowthRemediation verifies that when Weigher returns 0,
// inserting new zero-weight entries into a cache at capacity or when zeroSizeCount >= maxSize
// evicts at most 1 LRU tail entry per insert so entry count remains bounded by maxSize without
// wiping out positive-weight tail entries.
func TestPressure_ZeroWeightUnboundedGrowthRemediation(t *testing.T) {
	for _, b := range []Backend{BackendMap, BackendRadix, BackendArenaRadix} {
		t.Run(b.String(), func(t *testing.T) {
			// Arrange
			c := New[[]byte](10,
				WithBackend(b),
				WithInvariantChecking(true),
				WithWeigher(func(_ string, v []byte) uint64 { return uint64(len(v)) }),
				WithPressureFunc(func() float64 { return 0.0 }),
			)

			// Fill cache to 100% byte capacity (10 / 10 bytes).
			_, err := c.Put("full_capacity_key", make([]byte, 10))
			require.NoError(t, err)
			require.Equal(t, uint64(10), c.Stats().CurrentSize)

			// Act: Insert 5,000 zero-weight entries into a full cache (maxSize = 10).
			totalEvicted := 0
			for i := range 5000 {
				evicted, putErr := c.Put(fmt.Sprintf("zero_weight_key_%d", i), nil)
				require.NoError(t, putErr)
				totalEvicted += len(evicted)
			}

			// Assert
			st := c.Stats()
			assert.Equal(t, 10, st.Len)
			assert.Equal(t, 10, st.ZeroSizeCount)
			assert.Equal(t, 4991, totalEvicted)
			assert.Equal(t, uint64(4991), st.EvictionsCapacity)
		})

		t.Run(b.String()+"_SingleZeroWeightInsertDoesNotWipeWeightedTailEntries", func(t *testing.T) {
			// Arrange: Populate 3 weighted entries (size 1 each) at the LRU tail followed by
			// 5 zero-weight entries (zeroSizeCount == maxSize == 5).
			c := New[int](5,
				WithBackend(b),
				WithInvariantChecking(true),
				WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
				WithPressureFunc(func() float64 { return 0.0 }),
			)
			for i := range 3 {
				_, err := c.Put(fmt.Sprintf("weighted_%d", i), 1)
				require.NoError(t, err)
			}
			for i := range 5 {
				_, err := c.Put(fmt.Sprintf("zero_%d", i), 0)
				require.NoError(t, err)
			}
			require.Equal(t, 8, c.Stats().Len)
			require.Equal(t, 5, c.Stats().ZeroSizeCount)

			// Act: Insert 1 more zero-weight entry while weighted entries sit at the LRU tail.
			evicted, err := c.Put("zero_extra", 0)

			// Assert: At most 1 entry is evicted on this single insert, preserving the remaining weighted entries.
			require.NoError(t, err)
			assert.Len(t, evicted, 1)
			assert.Equal(t, 8, c.Stats().Len)
			assert.Equal(t, uint64(2), c.Stats().CurrentSize)
		})

		t.Run(b.String()+"_PositiveToZeroUpdateAndPumpingBounded", func(t *testing.T) {
			// Arrange
			c := New[int](10,
				WithBackend(b),
				WithInvariantChecking(true),
				WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
				WithPressureFunc(func() float64 { return 0.0 }),
			)

			// Act: Repeatedly insert a positive-weight entry and downgrade it to zero-weight via Put and Replace,
			// and alternate maxSize weighted inserts with zero-weight inserts.
			for i := range 500 {
				key := fmt.Sprintf("pump_%04d", i)
				_, err := c.Put(key, 1)
				require.NoError(t, err)
				if i%2 == 0 {
					_, err = c.Put(key, 0)
					require.NoError(t, err)
				} else {
					err = c.Replace(key, 0)
					require.NoError(t, err)
				}
			}
			for i := range 200 {
				_, err := c.Put(fmt.Sprintf("alt_pos_%04d", i), 10)
				require.NoError(t, err)
				for j := range 10 {
					_, err = c.Put(fmt.Sprintf("alt_zero_%04d_%02d", i, j), 0)
					require.NoError(t, err)
				}
			}

			// Assert: Entry count and zero-size count remain strictly bounded by 2*maxSize (and <= maxSize+1 here).
			st := c.Stats()
			assert.LessOrEqual(t, st.Len, 11)
			assert.LessOrEqual(t, st.ZeroSizeCount, 10)
		})
	}
}

// TestPressure_CallbackAndSamplerReentrancyHazards verifies that:
//  1. OnEvict* callbacks execute after c.mu.Unlock(), allowing re-entrant read and write calls
//     on the same cache instance without deadlocking.
//  2. PressureFunc re-entrancy detection inspects the parent creator GID and creator frame of child goroutines,
//     preventing recursive PressureFunc execution when a child goroutine touches the cache while allowing
//     pre-existing sibling worker goroutines spawned before PressureFunc to sample normally.
func TestPressure_CallbackAndSamplerReentrancyHazards(t *testing.T) {
	t.Run("OnEvictCallbackCallingCacheMethodsSucceedsWithoutDeadlock", func(t *testing.T) {
		for _, b := range []Backend{BackendMap, BackendRadix, BackendArenaRadix} {
			// Arrange
			var cache Cache[int]
			callbackDone := make(chan struct{})

			cache = New[int](1,
				WithBackend(b),
				WithInvariantChecking(true),
				WithOnEvictValue(func(_ int, r EvictionReason) {
					if r == EvictionReasonCapacity {
						st := cache.Stats()
						assert.Equal(t, 1, st.Len)
						val, ok := cache.Peek("k2")
						assert.True(t, ok)
						assert.Equal(t, 2, val)
						gotVal, gotOK := cache.Get("k2")
						assert.True(t, gotOK)
						assert.Equal(t, 2, gotVal)
						close(callbackDone)
					}
				}),
			)

			_, err := cache.Put("k1", 1)
			require.NoError(t, err)

			// Act
			putDone := make(chan struct{})
			go func() {
				_, putErr := cache.Put("k2", 2)
				assert.NoError(t, putErr)
				close(putDone)
			}()

			// Assert
			select {
			case <-putDone:
			case <-time.After(2 * time.Second):
				require.Failf(t, "deadlocked", "backend=%v OnEvictValue calling cache.Stats()/Peek()/Get() deadlocked", b)
			}
			select {
			case <-callbackDone:
			case <-time.After(2 * time.Second):
				require.Failf(t, "callback did not complete", "backend=%v OnEvictValue did not fire for EvictionReasonCapacity", b)
			}
		}
	})

	t.Run("PressureFuncChildGoroutineDetectedByParentGIDGuard", func(t *testing.T) {
		// Arrange
		var cache Cache[int]
		var depth atomic.Int32

		cache = NewArenaRadixCache[int](10, WithPressureFunc(func() float64 {
			if depth.Add(1) > 5 {
				return 0.0
			}
			done := make(chan struct{})
			go func() {
				defer close(done)
				_, _ = cache.Delete("missing")
			}()
			<-done
			return 0.10
		}))

		// Act
		_, err := cache.Put("k1", 1)

		// Assert
		require.NoError(t, err)
		observedDepth := depth.Load()
		assert.Equal(t, int32(1), observedDepth)
	})

	t.Run("PreExistingWorkerGoroutineNotMisclassifiedAsChildOfSampler", func(t *testing.T) {
		// Arrange: Spawn a worker goroutine BEFORE entering cache.Put so its parentGID is the
		// current test goroutine, but its creator frame lies below invokeAndStorePressure.
		var cache Cache[int]
		var calls atomic.Int32
		inPrimary := make(chan struct{})
		workerTrigger := make(chan struct{})
		workerSampled := make(chan struct{})
		workerDone := make(chan struct{})

		go func() {
			<-workerTrigger
			_, err := cache.Put("worker_key", 2)
			assert.NoError(t, err)
			close(workerDone)
		}()

		var primaryOnce, workerSampledOnce sync.Once
		cache = NewMapCache[int](10, WithPressureFunc(func() float64 {
			c := calls.Add(1)
			if c == 1 {
				primaryOnce.Do(func() {
					close(inPrimary)
					close(workerTrigger)
				})
				select {
				case <-workerSampled:
				case <-workerDone:
				}
			} else if c >= 2 {
				workerSampledOnce.Do(func() {
					close(workerSampled)
				})
			}
			return 0.10
		}))

		// Act
		_, err := cache.Put("parent_key", 1)
		<-inPrimary
		<-workerDone

		// Assert: Both the parent goroutine and the pre-existing worker goroutine sampled PressureFunc.
		require.NoError(t, err)
		assert.Equal(t, int32(2), calls.Load())
	})
}

// TestPressure_CustomPressureFuncAvoidsUncontendedStackDump verifies that custom WithPressureFunc
// is evaluated on every foreground write without invoking runtime.Stack on the uncontended primary
// sampler slot (leaving samplingGID == 0 while samplingPressure == true and achieving 0 allocs/op).
func TestPressure_CustomPressureFuncAvoidsUncontendedStackDump(t *testing.T) {
	// Arrange
	var calls atomic.Uint64
	var mc *mapCache[int]
	c := NewMapCache[int](1000, WithPressureFunc(func() float64 {
		calls.Add(1)
		assert.True(t, mc.samplingPressure.Load(), "primary sampler slot must be active during PressureFunc")
		assert.Zero(t, mc.samplingGID.Load(), "uncontended primary sampler must leave samplingGID == 0 without calling runtime.Stack")
		return 0.10
	}))
	mc = c.(*mapCache[int])

	// Act
	const numWrites = 1000
	for i := range numWrites {
		_, err := c.Put(fmt.Sprintf("k_%d", i%10), i)
		require.NoError(t, err)
	}

	// Assert
	actualCalls := calls.Load()
	assert.Equal(t, uint64(numWrites), actualCalls)

	allocs := testing.AllocsPerRun(50, func() {
		_, _ = c.Put("k_0", 42)
	})
	assert.Zero(t, allocs)
}

// TestPressure_ReplaceEvictsLRUInsteadOfMRUUnderTier2Pressure verifies across all 3 backends
// that under Tier 2 pressure (>= EvictionThreshold), Replace() protects the replaced entry even
// when it is not at the MRU head, shedding other unprotected entries instead of evicting the
// entry it just updated.
func TestPressure_ReplaceEvictsLRUInsteadOfMRUUnderTier2Pressure(t *testing.T) {
	for _, b := range []Backend{BackendMap, BackendRadix, BackendArenaRadix} {
		t.Run(b.String(), func(t *testing.T) {
			// Arrange
			pressure := 0.10
			c := New[string](100,
				WithBackend(b),
				WithInvariantChecking(true),
				WithWeigher(func(_, v string) uint64 { return uint64(len(v)) }),
				WithPressureFunc(func() float64 { return pressure }),
				WithEvictionThreshold(0.90),
				WithEvictionRetentionRatio(0.50),
			)

			_, _ = c.Put("lru_key", strings.Repeat("a", 20)) // 20B at LRU tail
			_, _ = c.Put("mru_key", strings.Repeat("b", 40)) // 40B at MRU head (total = 60B > target 50B)

			// Act
			pressure = 0.95 // Tier 2 critical pressure
			err := c.Replace("lru_key", strings.Repeat("x", 20))
			require.NoError(t, err)

			// Assert
			val, exists := c.Peek("lru_key")
			_, mruExists := c.Peek("mru_key")
			st := c.Stats()
			assert.True(t, exists, "replaced lru_key must be protected during its own Replace() under Tier 2 pressure")
			assert.Equal(t, strings.Repeat("x", 20), val)
			assert.False(t, mruExists, "unprotected mru_key must be shed to meet Tier 2 retention target")
			assert.Equal(t, uint64(1), st.ReplaceUpdated)
			assert.Equal(t, uint64(0), st.ReplaceSelfEvicted)
			assert.Equal(t, uint64(1), st.EvictionsPressure)
		})
	}
}

// TestPressure_ThresholdClampingAndEmptyEvaluationEdgeCases verifies:
// - DeletePrefix("") samples pressure via lockWithPressure and attributes compaction telemetry accurately.
// - ArenaRadixCache.Compact() on a pure-insert cache is a no-op when !isDirtyLocked().
// - RadixCache.Compact() resets watermarks without incrementing compaction counters or ReclaimEpoch.
// - reconcileThresholdWindow clamps derived EvictionThreshold to <= 1.0 and preserves valid explicit pairs.
func TestPressure_ThresholdClampingAndEmptyEvaluationEdgeCases(t *testing.T) {
	t.Run("DeletePrefixEmptySamplesPressureAndAttributesTelemetry", func(t *testing.T) {
		for _, b := range []Backend{BackendMap, BackendRadix, BackendArenaRadix} {
			// Arrange
			pressure := 0.10
			c := New[string](100,
				WithBackend(b),
				WithInvariantChecking(true),
				WithPressureFunc(func() float64 { return pressure }),
				WithCompactionThreshold(0.75),
				WithEvictionThreshold(0.90),
			)
			for i := range 10 {
				_, _ = c.Put(fmt.Sprintf("p/%d", i), "val")
			}

			// Act
			pressure = 0.95 // Tier 2 critical pressure
			c.DeletePrefix("")
			st := c.Stats()

			// Assert
			assert.InDelta(t, 0.95, st.MemoryPressure, 1e-9)
			assert.Equal(t, uint64(0), st.CompactionsAutoSlack)
			assert.Equal(t, uint64(1), st.CompactionsPressureTier2)
			assert.Equal(t, uint64(1), st.ReclaimEpoch)
		}
	})

	t.Run("PureInsertCompactParityAcrossBackends", func(t *testing.T) {
		// Arrange
		mapC := NewMapCache[int](100).(PressureAwareCache[int])
		radixC := NewRadixCache[int](100).(PressureAwareCache[int])
		arenaC := NewArenaRadixCache[int](100).(PressureAwareCache[int])

		for i := range 10 {
			k := fmt.Sprintf("key_%d", i)
			_, _ = mapC.Put(k, i)
			_, _ = radixC.Put(k, i)
			_, _ = arenaC.Put(k, i)
		}

		// Act
		mapC.Compact()
		radixC.Compact()
		arenaC.Compact()

		// Assert
		assert.Equal(t, uint64(0), mapC.Stats().CompactionsExplicit)
		assert.Equal(t, uint64(0), radixC.Stats().CompactionsExplicit)
		assert.Equal(t, uint64(0), arenaC.Stats().CompactionsExplicit)
		assert.Equal(t, uint64(0), arenaC.Stats().ReclaimEpoch)
	})

	t.Run("RadixCacheNoOpCompactionDoesNotIncrementTelemetry", func(t *testing.T) {
		// Arrange
		c := NewRadixCache[int](100).(PressureAwareCache[int])
		_, _ = c.Put("k1", 1)
		_, _ = c.Put("k2", 2)
		_, _ = c.Delete("k1")

		// Act
		c.Compact()
		st := c.Stats()

		// Assert
		assert.Equal(t, uint64(0), st.CompactionsExplicit)
		assert.Equal(t, uint64(0), st.ReclaimEpoch)
		assert.Equal(t, 0, st.DeletedSinceCompact)
	})

	t.Run("ThresholdReconciliationClampsEvictionThresholdToOne", func(t *testing.T) {
		// Arrange & Act
		opts1 := ApplyOptions(WithCompactionThreshold(0.95))
		opts2 := ApplyOptions(WithCompactionThreshold(0.95), WithEvictionThreshold(0.90))
		opts3 := ApplyOptions(WithCompactionThreshold(0.60), WithEvictionThreshold(0.85))

		// Assert
		assert.InDelta(t, 0.95, opts1.CompactionThreshold, 1e-9)
		assert.InDelta(t, 1.0, opts1.EvictionThreshold, 1e-9)

		assert.InDelta(t, 0.75, opts2.CompactionThreshold, 1e-9)
		assert.InDelta(t, 0.90, opts2.EvictionThreshold, 1e-9)

		assert.InDelta(t, 0.60, opts3.CompactionThreshold, 1e-9)
		assert.InDelta(t, 0.85, opts3.EvictionThreshold, 1e-9)
	})
}

// TestPressure_ZeroGlobalStackDumpContentionAndZeroAllocReclaim verifies that:
//  1. Independent cache instances executing OnEvict* or PressureFunc concurrently do not
//     contend on global singleton slots or allocate 64 KiB runtime.Stack(_, true) buffers.
//  2. Contended writers on the same cache instance do not repeatedly invoke captureAllGoroutineStacks
//     once the active primary sampler has been resolved.
//  3. Steady-state Put under Tier 2 pressure allocates <= 2 objects/op (restoring the PutUnderPressure target).
func TestPressure_ZeroGlobalStackDumpContentionAndZeroAllocReclaim(t *testing.T) {
	t.Run("IndependentCachesConcurrentOnEvictAndPressureFuncAllocateZeroStackBuffers", testMultiCacheConcurrentHooksZeroAllocs)

	t.Run("SameCacheContendedWritersResolvePrimarySamplerOnceWithZeroAllocs", func(t *testing.T) {
		// Arrange: Block primary sampler inside PressureFunc on cacheA, then run a contended writer
		// from the same parent goroutine (spawned before PressureFunc) in a loop and verify 0 allocs/op.
		inPrimary := make(chan struct{})
		releasePrimary := make(chan struct{})
		var armPrimary atomic.Bool

		c := NewMapCache[int](100, WithPressureFunc(func() float64 {
			if armPrimary.CompareAndSwap(true, false) {
				close(inPrimary)
				<-releasePrimary
			}
			return 0.10
		}))
		_, err := c.Put("seed", 1)
		require.NoError(t, err)

		armPrimary.Store(true)
		var wg sync.WaitGroup
		wg.Go(func() {
			_, _ = c.Put("primary_write", 2)
		})
		<-inPrimary

		// Act: Repeated contended writes on the same cache resolve the primary sampler once and allocate 0 objects/op.
		allocs := testing.AllocsPerRun(50, func() {
			_ = c.Replace("seed", 3)
		})

		close(releasePrimary)
		wg.Wait()

		// Assert
		assert.Zero(t, allocs, "contended writer on same cache must not allocate after primary sampler resolution")
	})

	t.Run("ArenaRadixPutUnderPressureMeetsTwoAllocsPerOpTarget", func(t *testing.T) {
		// Arrange
		c := NewArenaRadixCache[int](512,
			WithPressureFunc(func() float64 { return 0.95 }),
			WithCompactionThreshold(0.75),
			WithEvictionThreshold(0.90),
			WithEvictionRetentionRatio(0.50),
		)
		keys := make([]string, 1024)
		for i := range keys {
			keys[i] = fmt.Sprintf("service/instance/item/%06d", i)
		}
		for i := range 512 {
			_, err := c.Put(keys[i], i)
			require.NoError(t, err)
		}

		// Act: Measure allocations per Put under continuous Tier 2 pressure (0.95).
		idx := 512
		allocs := testing.AllocsPerRun(200, func() {
			_, _ = c.Put(keys[idx&1023], idx)
			idx++
		})

		// Assert: Must be <= 2.0 allocs/op (1 evicted slice + at most 1 prefix string clone, 0 sync.Map Clear allocs).
		assert.LessOrEqual(t, allocs, 2.0, "ArenaRadixCache PutUnderPressure must allocate <= 2 objects/op")
	})
}

func testMultiCacheConcurrentHooksZeroAllocs(t *testing.T) {
	t.Helper()
	// Arrange: Hold cachePressureA inside PressureFunc and cacheEvictA inside OnEvictValue concurrently,
	// while cacheB (with distinct hookTag) executes Replace with PressureFunc and OnEvictValue.
	inPressureA := make(chan struct{})
	releasePressureA := make(chan struct{})
	inEvictA := make(chan struct{})
	releaseEvictA := make(chan struct{})

	var armPressureA, armEvictA atomic.Bool
	cachePressureA := NewMapCache[int](2, WithPressureFunc(func() float64 {
		if armPressureA.CompareAndSwap(true, false) {
			close(inPressureA)
			<-releasePressureA
		}
		return 0.10
	}))
	cacheEvictA := NewMapCache[int](1, WithOnEvictValue(func(_ int, _ EvictionReason) {
		if armEvictA.CompareAndSwap(true, false) {
			close(inEvictA)
			<-releaseEvictA
		}
	}))
	_, err := cacheEvictA.Put("e1", 1)
	require.NoError(t, err)

	var sinkB int
	cacheB := NewMapCache[int](2,
		WithPressureFunc(func() float64 { return 0.10 }),
		WithOnEvictValue(func(v int, _ EvictionReason) { sinkB = v }),
	)
	_, err = cacheB.Put("b1", 1)
	require.NoError(t, err)

	armPressureA.Store(true)
	armEvictA.Store(true)
	var wg sync.WaitGroup
	wg.Go(func() {
		_, _ = cachePressureA.Put("p1", 1)
	})
	wg.Go(func() {
		_, _ = cacheEvictA.Put("e2", 2)
	})
	<-inPressureA
	<-inEvictA

	// Act: Measure allocations on cacheB while both cachePressureA and cacheEvictA are blocked in their hooks.
	allocsB := testing.AllocsPerRun(100, func() {
		_ = cacheB.Replace("b1", 2)
	})

	close(releasePressureA)
	close(releaseEvictA)
	wg.Wait()

	// Assert
	assert.Zero(t, allocsB, "independent cacheB must allocate 0 objects while other caches are in PressureFunc and OnEvictValue")
	assert.Equal(t, 2, sinkB)
}

func runMultiSamplerReentrantReclaimScenario(t *testing.T, b Backend, staleHasHigherSeq bool) {
	t.Helper()

	var cache PressureAwareCache[int]
	var enabled atomic.Bool
	g1Entered := make(chan struct{})
	g2Entered := make(chan struct{})
	staleSampledBeforePeerReclaim := make(chan struct{})
	peerReclaimed := make(chan struct{})

	var callNum atomic.Int32
	cache = New[int](10,
		WithBackend(b),
		WithInvariantChecking(true),
		WithPressureFunc(func() float64 {
			if !enabled.Load() {
				return 0.0
			}
			c := callNum.Add(1)
			if (!staleHasHigherSeq && c == 1) || (staleHasHigherSeq && c == 2) {
				if c == 1 {
					close(g1Entered)
					<-g2Entered
				} else {
					close(g2Entered)
				}
				_, _ = cache.Delete("reclaim_stale")
				val := 0.95
				close(staleSampledBeforePeerReclaim)
				<-peerReclaimed
				return val
			}
			if (!staleHasHigherSeq && c == 2) || (staleHasHigherSeq && c == 1) {
				if c == 1 {
					close(g1Entered)
					<-g2Entered
				} else {
					close(g2Entered)
				}
				<-staleSampledBeforePeerReclaim
				_, _ = cache.Delete("reclaim_fresh")
				close(peerReclaimed)
				return 0.10
			}
			return 0.10
		}),
	).(PressureAwareCache[int])

	for i := range 8 {
		_, err := cache.Put(fmt.Sprintf("k%d", i), i)
		require.NoError(t, err)
	}
	_, err := cache.Put("reclaim_stale", 100)
	require.NoError(t, err)
	_, err = cache.Put("reclaim_fresh", 200)
	require.NoError(t, err)

	enabled.Store(true)

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		_, putErr := cache.Put("new1", 1)
		assert.NoError(t, putErr)
	}()
	<-g1Entered
	go func() {
		defer wg.Done()
		_, putErr := cache.Put("new2", 2)
		assert.NoError(t, putErr)
	}()
	wg.Wait()

	st := cache.Stats()
	assert.Zero(t, st.PressureShedsInline, "backend %v must not shed on stale pre-peer-reclamation pressure sample", b)
	assert.Zero(t, st.EvictionsPressure, "backend %v must not evict entries under pressure after peer sampler reclaimed", b)
	assert.Equal(t, 10, st.Len, "all 8 base entries + new1 + new2 must remain live on %v", b)
	assert.InDelta(t, 0.10, st.MemoryPressure, 1e-9, "Stats().MemoryPressure must not be overwritten by rejected stale sample on %v", b)
}

// TestPressure_ConcurrentMultiSamplerReentrantReclaimInvalidatesStalePeerSample verifies
// that when one sampler performs an earlier re-entrant reclamation at t1 and samples high
// pressure (0.95) at t2, and a concurrent sampler performs a later re-entrant reclamation
// at t3 (after which pressure drops to 0.10), the stale 0.95 sample is invalidated regardless
// of invokeSeq ordering and never overwrites Stats().MemoryPressure or sheds the cache.
func TestPressure_ConcurrentMultiSamplerReentrantReclaimInvalidatesStalePeerSample(t *testing.T) {
	for _, b := range []Backend{BackendMap, BackendRadix, BackendArenaRadix} {
		t.Run(b.String()+"_StaleLowerSeq", func(t *testing.T) {
			runMultiSamplerReentrantReclaimScenario(t, b, false)
		})
		t.Run(b.String()+"_StaleHigherSeq", func(t *testing.T) {
			runMultiSamplerReentrantReclaimScenario(t, b, true)
		})
	}
	t.Run("NonReclaimingLowPressureSamplerDoesNotOverwriteElevatedReentrantEpoch", func(t *testing.T) {
		testNonReclaimingLowPressureDoesNotOverwriteElevatedEpoch(t)
	})
}

func testNonReclaimingLowPressureDoesNotOverwriteElevatedEpoch(t *testing.T) {
	t.Helper()
	for _, b := range []Backend{BackendMap, BackendRadix, BackendArenaRadix} {
		t.Run(b.String(), func(t *testing.T) {
			var cache Cache[int]
			var pac PressureAwareCache[int]
			var armed atomic.Bool
			var sampleSeq atomic.Int32
			g2Started := make(chan struct{})
			g1Entered := make(chan struct{})
			g2Stored := make(chan struct{})

			cache = New[int](100,
				WithBackend(b),
				WithInvariantChecking(true),
				WithCompactionThreshold(0.50),
				WithEvictionThreshold(0.80),
				WithEvictionRetentionRatio(0.50),
				WithPressureFunc(func() float64 {
					if !armed.Load() {
						return 0.10
					}
					seq := sampleSeq.Add(1)
					switch seq {
					case 1:
						// G2 (invokeSeq 1): wait for G1 (invokeSeq 2) to start at epoch 0, then perform re-entrant Delete and return 0.95.
						close(g2Started)
						<-g1Entered
						_, _ = cache.Delete("tmp")
						return 0.95
					case 2:
						// G1 (invokeSeq 2, non-reentrant): wait until G2 finishes storing 0.95 at epoch 1, then return stale 0.10.
						close(g1Entered)
						<-g2Stored
						return 0.10
					default:
						return 0.95
					}
				}),
			)
			pac = cache.(PressureAwareCache[int])

			for i := range 6 {
				_, err := cache.Put(fmt.Sprintf("k%d", i), i)
				require.NoError(t, err)
			}
			_, err := cache.Put("tmp", 99)
			require.NoError(t, err)
			armed.Store(true)

			g2Done := make(chan struct{})
			go func() {
				defer close(g2Done)
				_ = pac.EvaluateMemoryPressure()
				close(g2Stored)
			}()
			<-g2Started

			g1Done := make(chan struct{})
			go func() {
				defer close(g1Done)
				_, putErr := cache.Put("new_key", 100)
				assert.NoError(t, putErr)
			}()

			<-g2Done
			<-g1Done

			assert.InDelta(t, 0.95, cache.Stats().MemoryPressure, 1e-9, "non-reclaiming stale low-pressure sample must not overwrite elevated post-reclamation pressure")
			assert.GreaterOrEqual(t, sampleSeq.Load(), int32(3), "G1 must retry sampling after rejecting stale low-pressure reading")
		})
	}
}

func TestPressure_DefaultProbeFastPathWindowAndCrossShardAdoption(t *testing.T) {
	for _, b := range []Backend{BackendMap, BackendRadix, BackendArenaRadix} {
		t.Run("SingleShardWindow_"+b.String(), func(t *testing.T) {
			c := New[int](512, WithBackend(b), WithInvariantChecking(true))
			ps := c.(shardEngine[int]).pressureStatePtr()

			// Write 1: cold start samples once and populates cachedAppliedPubSeq.
			_, err := c.Put("k1", 1)
			require.NoError(t, err)
			assert.Equal(t, uint64(1), ps.pressureInvokeSeq.Load())
			assert.Equal(t, uint64(1), ps.localWriteSeq)
			assert.NotZero(t, ps.cachedAppliedPubSeq)
			assert.False(t, ps.windowSampleDue.Load())

			// Writes 2..255: reuse applied low-pressure sample without re-sampling.
			for i := 2; i <= 255; i++ {
				_, err = c.Put(fmt.Sprintf("k%d", i), i)
				require.NoError(t, err)
			}
			assert.Equal(t, uint64(1), ps.pressureInvokeSeq.Load())
			assert.Equal(t, uint64(255), ps.localWriteSeq)
			assert.False(t, ps.windowSampleDue.Load())

			// Write 256: still reuses sample and arms windowSampleDue for write 257.
			_, err = c.Put("k256", 256)
			require.NoError(t, err)
			assert.Equal(t, uint64(1), ps.pressureInvokeSeq.Load())
			assert.Equal(t, uint64(256), ps.localWriteSeq)
			assert.True(t, ps.windowSampleDue.Load())

			// Write 257: consumes windowSampleDue before mu.Lock() and refreshes sample.
			_, err = c.Put("k257", 257)
			require.NoError(t, err)
			assert.Equal(t, uint64(2), ps.pressureInvokeSeq.Load())
			assert.Equal(t, uint64(257), ps.localWriteSeq)
			assert.False(t, ps.windowSampleDue.Load())
			assert.NotZero(t, ps.cachedAppliedPubSeq)
		})

		t.Run("ShardedCrossShardAdoption_"+b.String(), func(t *testing.T) {
			c := NewShardedCache[int](1024, 2,
				func(key string, _ int) int {
					if strings.HasPrefix(key, "s0/") {
						return 0
					}
					return 1
				},
				WithBackend(b),
				WithInvariantChecking(true),
			)
			sc := c.(*shardedCache[int])
			s0PS := sc.shards[0].pressureStatePtr()
			s1PS := sc.shards[1].pressureStatePtr()

			// Shard 0 Write 1: initializes coordinator pressure sample.
			_, err := c.Put("s0/k1", 1)
			require.NoError(t, err)
			assert.Equal(t, uint64(1), sc.coord.pressureInvokeSeq.Load())
			assert.Equal(t, uint64(1), s0PS.localWriteSeq)
			assert.NotZero(t, s0PS.cachedAppliedPubSeq)

			// Shard 1 Write 1: adopts coordinator's cached sample under mu.Lock() without invoking PressureFunc.
			_, err = c.Put("s1/k1", 1)
			require.NoError(t, err)
			assert.Equal(t, uint64(1), sc.coord.pressureInvokeSeq.Load(), "Shard 1 must adopt coordinator sample without re-sampling")
			assert.Equal(t, uint64(1), s1PS.localWriteSeq)
			assert.Equal(t, s0PS.cachedAppliedPubSeq, s1PS.cachedAppliedPubSeq)

			// Shard 1 Writes 2..256: reuse applied sample and arm windowSampleDue on Write 256.
			for i := 2; i <= 256; i++ {
				_, err = c.Put(fmt.Sprintf("s1/k%d", i), i)
				require.NoError(t, err)
			}
			assert.Equal(t, uint64(1), sc.coord.pressureInvokeSeq.Load())
			assert.Equal(t, uint64(256), s1PS.localWriteSeq)
			assert.True(t, s1PS.windowSampleDue.Load())

			// Shard 1 Write 257: triggers fresh coordinator sample.
			_, err = c.Put("s1/k257", 257)
			require.NoError(t, err)
			assert.Equal(t, uint64(2), sc.coord.pressureInvokeSeq.Load())
			assert.Equal(t, uint64(257), s1PS.localWriteSeq)
			assert.False(t, s1PS.windowSampleDue.Load())
		})

		t.Run("ConcurrentBoundaryNoStampede_"+b.String(), func(t *testing.T) {
			c := New[int](2048, WithBackend(b), WithInvariantChecking(true))
			ps := c.(shardEngine[int]).pressureStatePtr()

			for i := 1; i <= 256; i++ {
				_, err := c.Put(fmt.Sprintf("k%d", i), i)
				require.NoError(t, err)
			}
			require.Equal(t, uint64(1), ps.pressureInvokeSeq.Load())
			require.True(t, ps.windowSampleDue.Load())

			const workers = 16
			start := make(chan struct{})
			var wg sync.WaitGroup
			wg.Add(workers)
			for g := range workers {
				go func(id int) {
					defer wg.Done()
					<-start
					_, putErr := c.Put(fmt.Sprintf("concurrent-%d", id), id)
					assert.NoError(t, putErr)
				}(g)
			}
			close(start)
			wg.Wait()

			assert.Equal(t, uint64(2), ps.pressureInvokeSeq.Load(), "only the single CAS winner at the 256-write boundary should sample")
			assert.Equal(t, uint64(256+workers), ps.localWriteSeq)
			assert.False(t, ps.windowSampleDue.Load())
		})
	}
}

func TestPressure_AtomicPool(t *testing.T) {
	t.Run("PutNilIsNoOp", func(t *testing.T) {
		pool := atomicPool[[64]byte]{
			pool: sync.Pool{
				New: func() any {
					return new([64]byte)
				},
			},
		}

		// Act: Put(nil) on an empty pool must not populate any slot or poison sync.Pool.
		pool.Put(nil)
		for i := range len(pool.slots) {
			assert.Nil(t, pool.slots[i].Load(), "slot %d must remain nil after Put(nil)", i)
		}

		ptr := pool.Get()
		require.NotNil(t, ptr)
		ptr[0] = 42
		pool.Put(ptr)
		pool.Put(nil)

		// Assert: Put(nil) with a populated slot preserves the existing entry and leaves other slots nil.
		assert.Same(t, ptr, pool.slots[0].Load())
		for i := 1; i < len(pool.slots); i++ {
			assert.Nil(t, pool.slots[i].Load(), "slot %d must remain nil after Put(nil)", i)
		}
		got := pool.Get()
		assert.Same(t, ptr, got)
		assert.Equal(t, byte(42), got[0])
		pool.Put(got)
	})

	t.Run("SlotSaturationOverflowToSyncPool", func(t *testing.T) {
		var created atomic.Int32
		pool := atomicPool[int]{
			pool: sync.Pool{
				New: func() any {
					v := int(created.Add(1))
					return &v
				},
			},
		}

		const total = len(pool.slots) + 16 // 80 > 64 slots
		items := make([]*int, total)
		seen := make(map[*int]struct{}, total)
		for i := range total {
			ptr := pool.Get()
			require.NotNil(t, ptr)
			seen[ptr] = struct{}{}
			items[i] = ptr
		}
		assert.Len(t, seen, total, "simultaneously checked-out pointers must be distinct")
		assert.Equal(t, int32(total), created.Load())

		// Return all 80 items: the first 64 saturate pool.slots[0..63] and the remaining 16 overflow to pool.pool.Put.
		for _, ptr := range items {
			pool.Put(ptr)
		}
		for i := range len(pool.slots) {
			assert.NotNil(t, pool.slots[i].Load(), "slot %d must be populated when saturated", i)
		}

		// Drain all 64 slots plus overflow items and verify valid pointers are returned.
		reacquired := make([]*int, total)
		for i := range total {
			ptr := pool.Get()
			require.NotNil(t, ptr)
			assert.Positive(t, *ptr)
			reacquired[i] = ptr
		}
		for i := range len(pool.slots) {
			assert.Nil(t, pool.slots[i].Load(), "slot %d must be empty after draining", i)
		}
		for _, ptr := range reacquired {
			pool.Put(ptr)
		}
	})

	t.Run("ConcurrentGetPutAndZeroAllocsSteadyState", func(t *testing.T) {
		pool := atomicPool[[256]byte]{
			pool: sync.Pool{
				New: func() any {
					return new([256]byte)
				},
			},
		}

		const workers = 32
		const iterations = 200
		start := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(workers)
		for g := range workers {
			go func(id int) {
				defer wg.Done()
				<-start
				for i := range iterations {
					buf := pool.Get()
					buf[0] = byte(id)
					buf[255] = byte(i)
					assert.Equal(t, byte(id), buf[0])
					pool.Put(buf)
				}
			}(g)
		}
		close(start)
		wg.Wait()

		allocs := testing.AllocsPerRun(100, func() {
			buf := pool.Get()
			buf[0] = 1
			pool.Put(buf)
		})
		assert.Zero(t, allocs, "steady-state atomicPool Get/Put must allocate 0 objects/op")
	})
}

func buildSyntheticSchedWords(t *testing.T, ptrWords int, listHeadManual bool, lockExtraWords int) ([256]uint32, int, int) {
	t.Helper()
	var w [256]uint32
	writeU64 := func(idx int, v uint64) {
		w[idx] = uint32(v)
		w[idx+1] = uint32(v >> 32)
	}
	writePtr := func(idx int, v uintptr) {
		if ptrWords == 2 {
			writeU64(idx, uint64(v))
			return
		}
		w[idx] = uint32(v)
	}

	// Place a decoy 10000 in goidgen (word 0) that must be ignored.
	writeU64(0, 10000)

	midleIdx := 10 + lockExtraWords
	if ptrWords == 1 {
		midleIdx = 8 + lockExtraWords
	}
	maxMIdx := midleIdx + ptrWords + 4
	if listHeadManual {
		maxMIdx = midleIdx + 3*ptrWords + 4
		writePtr(midleIdx, 0x10000)
		w[midleIdx+ptrWords] = 1
		writePtr(midleIdx+2*ptrWords, 256)
	} else {
		writePtr(midleIdx, 0x10000)
	}

	w[maxMIdx-4] = 1 // nmidle
	w[maxMIdx-3] = 0 // nmidlelocked
	writeU64(maxMIdx-2, 4)
	w[maxMIdx] = 10000 // maxmcount
	w[maxMIdx+1] = 1   // nmsys
	writeU64(maxMIdx+2, 0)
	w[maxMIdx+4] = 2 // ngsys

	pidleIdx := maxMIdx + 6
	if ptrWords == 1 && !listHeadManual {
		pidleIdx = maxMIdx + 5
	}
	writePtr(pidleIdx, 0x20000)
	w[pidleIdx+ptrWords] = 2   // npidle
	w[pidleIdx+ptrWords+1] = 0 // nmspinning
	w[pidleIdx+ptrWords+2] = 0 // needspinning

	procresizeDelta := 54
	if ptrWords == 2 && listHeadManual {
		procresizeDelta = 56
	} else if ptrWords == 1 {
		procresizeDelta = 29
		if listHeadManual {
			procresizeDelta = 30
		}
	}
	procresizeDelta += 3 * lockExtraWords
	procresizeIdx := pidleIdx + procresizeDelta
	writeU64(procresizeIdx, 123456789)
	writeU64(procresizeIdx+2, 0)
	return w, pidleIdx, procresizeIdx
}

func spawnWarmGoidBatch() {
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() {})
	}
	wg.Wait()
}

func captureWatchedGoidFastSnap(t *testing.T) goidFastSnap {
	t.Helper()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	// Ensure at least one live P holds cached unused goids.
	warm := make(chan struct{})
	go func() { close(warm) }()
	<-warm

	// Retry briefly until all other live Ps are idle so snap.watchedValid is true.
	deadline := time.Now().Add(5 * time.Second)
	for i := 0; time.Now().Before(deadline); i++ {
		s, ok := captureGoidFastSnap()
		if ok && s.watchedValid && s.watchedCount > 0 && matchesGoidFastSnap(&s) {
			return s
		}
		if !ok && i%16 == 15 {
			spawnWarmGoidBatch()
		} else if ok && s.watchedValid && s.watchedCount == 0 {
			w := make(chan struct{})
			go func() { close(w) }()
			<-w
		}
		if i < 64 {
			runtime.Gosched()
		} else {
			time.Sleep(time.Millisecond)
		}
	}
	require.Fail(t, "expected to capture a watched multi-P goidFastSnap")
	return goidFastSnap{}
}

func testDiscoverSchedWordOffsetsLayouts(t *testing.T) {
	t.Helper()
	if !isLittleEndianHost() {
		t.Skip("runtime goid fast-snap offsets are little-endian only")
	}
	ptrWords := int(unsafe.Sizeof(uintptr(0)) / 4)
	for _, tc := range []struct {
		name           string
		listHeadManual bool
		lockExtraWords int
	}{
		{name: "LegacyMuintptr", listHeadManual: false, lockExtraWords: 0},
		{name: "ListHeadManual", listHeadManual: true, lockExtraWords: 0},
		{name: "LegacyMuintptrStaticLockRanking", listHeadManual: false, lockExtraWords: 2},
		{name: "ListHeadManualStaticLockRanking", listHeadManual: true, lockExtraWords: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w, wantPidle, wantProcresize := buildSyntheticSchedWords(t, ptrWords, tc.listHeadManual, tc.lockExtraWords)
			gotPidle, gotProcresize := discoverSchedWordOffsetsFrom(&w, ptrWords, 4)
			assert.Equal(t, wantPidle, gotPidle)
			assert.Equal(t, wantProcresize, gotProcresize)

			// Zeroing midle.obj while nmidle == 1 simulates a concurrent M park/unpark read
			// and must not affect immutable layout detection.
			midleIdx := 10 + tc.lockExtraWords
			if ptrWords == 1 {
				midleIdx = 8 + tc.lockExtraWords
			}
			w[midleIdx] = 0
			if ptrWords == 2 {
				w[midleIdx+1] = 0
			}
			gotPidle, gotProcresize = discoverSchedWordOffsetsFrom(&w, ptrWords, 4)
			assert.Equal(t, wantPidle, gotPidle)
			assert.Equal(t, wantProcresize, gotProcresize)

			// Corrupt npidle > procs so candidate validation must reject the struct.
			w[wantPidle+ptrWords] = 99
			badPidle, badProcresize := discoverSchedWordOffsetsFrom(&w, ptrWords, 4)
			assert.Equal(t, -1, badPidle)
			assert.Equal(t, -1, badProcresize)
		})
	}

	t.Run("UnrecognizedLayoutFailsClosedWithoutMisbindingProfileHz", func(t *testing.T) {
		w, wantPidle, _ := buildSyntheticSchedWords(t, ptrWords, true, 0)
		// Simulate CPU profiling enabled: non-zero profilehz sits at the legacy procresizetime delta
		// (pidleIdx+54 on 64-bit, pidleIdx+29 on 32-bit) right before real procresizetime.
		legacyDelta := 54
		midleIdx := 10
		if ptrWords == 1 {
			legacyDelta = 29
			midleIdx = 8
		}
		w[wantPidle+legacyDelta] = 100

		// Corrupt listHeadManual.initialized so layout detection must fail closed instead of
		// falling back to the legacy delta and misbinding procresizeIdx to profilehz.
		w[midleIdx+ptrWords] = 0
		gotPidle, gotProcresize := discoverSchedWordOffsetsFrom(&w, ptrWords, 4)
		assert.Equal(t, -1, gotPidle)
		assert.Equal(t, -1, gotProcresize)

		// Restore initialized but set an unaligned nodeOffset; must also fail closed.
		w[midleIdx+ptrWords] = 1
		w[midleIdx+2*ptrWords] = 3
		gotPidle, gotProcresize = discoverSchedWordOffsetsFrom(&w, ptrWords, 4)
		assert.Equal(t, -1, gotPidle)
		assert.Equal(t, -1, gotProcresize)
	})

	t.Run("ShiftedUnknownLayoutFailsClosed", func(t *testing.T) {
		for _, listHeadManual := range []bool{false, true} {
			w, _, _ := buildSyntheticSchedWords(t, ptrWords, listHeadManual, 4)
			gotPidle, gotProcresize := discoverSchedWordOffsetsFrom(&w, ptrWords, 4)
			assert.Equal(t, -1, gotPidle)
			assert.Equal(t, -1, gotProcresize)
		}
	})

	t.Run("NegativeNmidlelockedBounds", func(t *testing.T) {
		const mnext = 4
		w, wantPidle, wantProcresize := buildSyntheticSchedWords(t, ptrWords, true, 0)
		maxMIdx := wantPidle - 6
		require.Equal(t, uint32(10000), w[maxMIdx])
		require.Equal(t, uint32(mnext), w[maxMIdx-2])
		nmidlelockedIdx := maxMIdx - 3

		for _, tc := range []struct {
			name           string
			nmidlelocked   int32
			wantPidle      int
			wantProcresize int
		}{
			{name: "MinusOneSysmonWindow", nmidlelocked: -1, wantPidle: wantPidle, wantProcresize: wantProcresize},
			{name: "MinusMnextLowerBound", nmidlelocked: -mnext, wantPidle: wantPidle, wantProcresize: wantProcresize},
			{name: "BelowMinusMnextFailsClosed", nmidlelocked: -mnext - 1, wantPidle: -1, wantProcresize: -1},
		} {
			t.Run(tc.name, func(t *testing.T) {
				words := w
				words[nmidlelockedIdx] = uint32(tc.nmidlelocked)
				gotPidle, gotProcresize := discoverSchedWordOffsetsFrom(&words, ptrWords, 4)
				assert.Equal(t, tc.wantPidle, gotPidle)
				assert.Equal(t, tc.wantProcresize, gotProcresize)
			})
		}
	})

	// A decoy 10000 at word 0 alone must not match.
	var decoyOnly [256]uint32
	decoyOnly[0] = 10000
	p, pr := discoverSchedWordOffsetsFrom(&decoyOnly, ptrWords, 4)
	assert.Equal(t, -1, p)
	assert.Equal(t, -1, pr)
}

func testDiscoverSchedWordOffsets32BitEdgeCases(t *testing.T) {
	t.Helper()
	if !isLittleEndianHost() {
		t.Skip("runtime goid fast-snap offsets are little-endian only")
	}

	t.Run("Legacy32BitNpidleZeroPidleZeroProcsOne", func(t *testing.T) {
		w, wantPidle, wantProcresize := buildSyntheticSchedWords(t, 1, false, 0)
		// Legacy 32-bit layout (midleIdx=8, maxMIdx=13): wantPidle=maxMIdx+5=18, wantProcresize=maxMIdx+34=47.
		require.Equal(t, 18, wantPidle)
		require.Equal(t, 47, wantProcresize)

		// Set pidle=0, npidle=0, nmspinning=0, needspinning=0 with procs=1 and a >2^32 procresizetime.
		// Previously checking maxMIdx+6 before layout detection matched +6/+35 instead of +5/+34.
		w[wantPidle] = 0
		w[wantPidle+1] = 0
		w[wantPidle+2] = 0
		w[wantPidle+3] = 0
		w[wantPidle+4] = 0
		w[wantProcresize+1] = 1

		gotPidle, gotProcresize := discoverSchedWordOffsetsFrom(&w, 1, 1)
		assert.Equal(t, wantPidle, gotPidle)
		assert.Equal(t, wantProcresize, gotProcresize)

		// Zero midle (concurrent M park/unpark) must still preserve exact +5/+34 binding.
		w[8] = 0
		gotPidle, gotProcresize = discoverSchedWordOffsetsFrom(&w, 1, 1)
		assert.Equal(t, wantPidle, gotPidle)
		assert.Equal(t, wantProcresize, gotProcresize)
	})

	t.Run("ListHeadManual32BitTransientPidlegetFailsClosed", func(t *testing.T) {
		for _, lockExtra := range []int{0, 2} {
			w, wantPidle, wantProcresize := buildSyntheticSchedWords(t, 1, true, lockExtra)
			// Simulate transient pidleget state: nGsyscallNoP=0 at wantPidle-1, pidle=0 at wantPidle, npidle=1 at wantPidle+1.
			// Also populate non-zero profilehz right before procresizetime so a -1 misbind would look non-zero.
			// Layout detection identifies listHeadManual, so it must ONLY validate wantPidle and fail closed (-1, -1)
			// rather than falling back to wantPidle-1 and misbinding procresizeIdx by -1 word.
			w[wantPidle-1] = 0
			w[wantPidle] = 0
			w[wantPidle+1] = 1
			w[wantPidle+2] = 0
			w[wantPidle+3] = 0
			w[wantProcresize-1] = 100

			gotPidle, gotProcresize := discoverSchedWordOffsetsFrom(&w, 1, 4)
			assert.Equal(t, -1, gotPidle)
			assert.Equal(t, -1, gotProcresize)
		}
	})

	t.Run("Shifted32BitTransientPidlegetFailsClosed", func(t *testing.T) {
		w, wantPidle, _ := buildSyntheticSchedWords(t, 1, true, 4)
		// Simulate transient pidleget on an unrecognized/shifted 32-bit layout:
		// nGsyscallNoP=0 at wantPidle-1, pidle=0 at wantPidle, npidle=1 at wantPidle+1.
		// Without failing closed when detectSchedMidleLayout returns !ok, a fallback probe
		// at maxMIdx+5 would misbind schedPidleWordIdx to nGsyscallNoP.
		w[wantPidle-1] = 0
		w[wantPidle] = 0
		w[wantPidle+1] = 1
		w[wantPidle+2] = 0
		w[wantPidle+3] = 0

		gotPidle, gotProcresize := discoverSchedWordOffsetsFrom(&w, 1, 4)
		assert.Equal(t, -1, gotPidle)
		assert.Equal(t, -1, gotProcresize)
	})
}

func TestPressure_RuntimeGoidFastSnapHardening(t *testing.T) {
	t.Run("SumActivePUnusedGoidsRejectsNilActivePSlot", func(t *testing.T) {
		if !isLittleEndianHost() {
			t.Skip("runtime goid fast-snap offsets are little-endian only")
		}
		if activePCount.Load() == 0 {
			orig := runtime.GOMAXPROCS(4)
			defer runtime.GOMAXPROCS(orig)
			registerCurrentPAndScanIdle()
		}
		origCount := activePCount.Load()
		require.Positive(t, origCount)
		if int(origCount) >= len(activePPtrs) {
			t.Skip("all activePPtrs slots are already populated")
		}
		if activePMaskPopcount() != int(origCount) {
			t.Skip("activePMask popcount does not match activePCount")
		}

		pid := -1
		for cand := len(activePPtrs) - 1; cand >= 0; cand-- {
			w, b := cand/64, uint64(1)<<(uint(cand)%64)
			if activePMask[w].Load()&b == 0 && activePReadyMask[w].Load()&b == 0 {
				pid = cand
				break
			}
		}
		if pid < 0 {
			t.Skip("no unused activePMask slot available")
		}
		word, bit := pid/64, uint64(1)<<(uint(pid)%64)

		// Simulate the transient window in markActiveP where activePMask and activePCount
		// have both updated before activePPtrs[idx].Store(pWords) completes.
		require.Nil(t, activePPtrs[origCount].Load())
		activePMask[word].Or(bit)
		defer activePMask[word].And(^bit)
		activePCount.Store(origCount + 1)
		defer activePCount.Store(origCount)

		require.True(t, isActivePCountConsistent(int(origCount+1), 0, false),
			"test setup must pass isActivePCountConsistent so the nil activePPtrs slot is reached")

		schedWords := &runtimeSched
		goidgen := loadWord64(schedWords, 0)
		_, ok := sumActivePUnusedGoids(schedWords, goidgen)
		assert.False(t, ok, "sumActivePUnusedGoids must fail closed when an activePPtrs slot is nil")
	})

	t.Run("MarkActivePPublicationWindowFailsClosed", func(t *testing.T) {
		if !isLittleEndianHost() {
			t.Skip("runtime goid fast-snap offsets are little-endian only")
		}
		pid := len(activePPtrs) - 1
		word, bit := pid/64, uint64(1)<<(uint(pid)%64)
		if activePMask[word].Load()&bit != 0 || activePReadyMask[word].Load()&bit != 0 {
			t.Skip("highest activePMask slot is already populated")
		}

		// Simulate another goroutine having claimed the activePMask bit before
		// incrementing activePCount, storing activePPtrs[idx], and setting activePReadyMask.
		activePMask[word].Or(bit)
		defer activePMask[word].And(^bit)

		var dummyP [256]uint32
		assert.False(t, markActiveP(pid, &dummyP),
			"markActiveP must return false until activePReadyMask bit is published")

		schedWords := &runtimeSched
		goidgen := loadWord64(schedWords, 0)
		_, ok := sumActivePUnusedGoids(schedWords, goidgen)
		assert.False(t, ok,
			"sumActivePUnusedGoids must fail closed while activePMask popcount disagrees with activePCount")
	})

	t.Run("MatchesGoidFastSnapDetectsAnyWatchedPGoidAdvance", func(t *testing.T) {
		if !isLittleEndianHost() {
			t.Skip("runtime goid fast-snap offsets are little-endian only")
		}
		orig := runtime.GOMAXPROCS(4)
		defer runtime.GOMAXPROCS(orig)
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()

		snap := captureWatchedGoidFastSnap(t)
		assert.True(t, snap.quiescent)
		assert.Positive(t, snap.activeCount)

		// Advancing any watched P's goidcache (even a non-head idle P while sched.goidgen
		// and sched.procresizetime remain unchanged) must invalidate matchesGoidFastSnap.
		tampered := snap
		if len(snap.watched) > 0 {
			tampered.watched = slices.Clone(snap.watched)
			tampered.watched[len(tampered.watched)-1].goid--
		} else {
			require.NotNil(t, snap.unaligned)
			require.NotEmpty(t, *snap.unaligned)
			u := slices.Clone(*snap.unaligned)
			u[len(u)-1].goid--
			tampered.unaligned = &u
		}
		assert.False(t, matchesGoidFastSnap(&tampered),
			"matchesGoidFastSnap must reject any watched P whose goidcache changed")

		// A snapshot whose activeCount differs from activePCount.Load() must also be rejected.
		wrongActiveInc := snap
		wrongActiveInc.activeCount++
		assert.False(t, matchesGoidFastSnap(&wrongActiveInc),
			"matchesGoidFastSnap must reject snapshot with activeCount > activePCount")
		wrongActiveDec := snap
		wrongActiveDec.activeCount--
		assert.False(t, matchesGoidFastSnap(&wrongActiveDec),
			"matchesGoidFastSnap must reject snapshot with activeCount < activePCount")

		// Spawning a real goroutine must also invalidate the captured snapshot.
		done := make(chan struct{})
		go func() { close(done) }()
		<-done
		assert.False(t, matchesGoidFastSnap(&snap),
			"matchesGoidFastSnap must detect real goroutine creation")
	})

	t.Run("MatchesQuiescentValidation", func(t *testing.T) {
		base := goidFastSnap{
			goidgen:     100,
			resizeTime:  123456789,
			goidSum:     90,
			activeCount: 4,
			quiescent:   true,
		}
		same := base
		assert.True(t, same.matchesQuiescent(&base))

		var zeroSnap goidFastSnap
		assert.False(t, base.matchesQuiescent(&zeroSnap))
		assert.False(t, zeroSnap.matchesQuiescent(&base))

		cases := []struct {
			name   string
			mutate func(*goidFastSnap)
		}{
			{name: "ReceiverNotQuiescent", mutate: func(s *goidFastSnap) { s.quiescent = false }},
			{name: "ResizeTimeChanged", mutate: func(s *goidFastSnap) { s.resizeTime++ }},
			{name: "ActiveCountChanged", mutate: func(s *goidFastSnap) { s.activeCount++ }},
			{name: "GoidgenChanged", mutate: func(s *goidFastSnap) { s.goidgen++ }},
			{name: "GoidSumChanged", mutate: func(s *goidFastSnap) { s.goidSum++ }},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				cur := base
				tc.mutate(&cur)
				assert.False(t, cur.matchesQuiescent(&base))
				assert.False(t, base.matchesQuiescent(&cur))
			})
		}
	})

	t.Run("DiscoverSchedWordOffsetsFromValidatesLayouts", testDiscoverSchedWordOffsetsLayouts)
	t.Run("DiscoverSchedWordOffsets32BitEdgeCases", testDiscoverSchedWordOffsets32BitEdgeCases)
}

func TestPressure_TracebackAncestorsTrimming(t *testing.T) {
	childWithAncestor := []byte(
		"goroutine 42 [running]:\n" +
			"example.com/pkg.childWorker()\n" +
			"\t/src/child.go:25 +0x30\n" +
			"created by example.com/pkg.parentSpawn in goroutine 17\n" +
			"\t/src/parent.go:12 +0x20\n" +
			"[originating from goroutine 17]:\n" +
			"github.com/google/go-lru.(*evictCallbackQueue[int]).deliverCallbacks(0xc0001, 0x0, 0x0)\n" +
			"\t/src/pressure.go:5311 +0x40\n" +
			"github.com/google/go-lru.(*evictCallbackQueue[int]).invokeFastEvictCallbacks0(0xc0001, 0x0, 0x0)\n" +
			"\t/src/pressure.go:5340 +0x18\n" +
			"github.com/google/go-lru.(*pressureState).invokeFastPrimaryPressure0(0xc0002)\n" +
			"\t/src/pressure.go:3775 +0x14\n" +
			"github.com/google/go-lru.(*pressureState).invokeAndStorePressure(0xc0002)\n" +
			"\t/src/pressure.go:3700 +0x22\n" +
			"created by example.com/pkg.grandparent in goroutine 1\n" +
			"\t/src/main.go:8 +0x10\n",
	)

	t.Run("TrimAndParseIgnoreAncestorTrailer", func(t *testing.T) {
		trimmed := trimGoroutineAncestors(childWithAncestor)
		assert.NotContains(t, string(trimmed), "[originating from goroutine ")
		assert.NotContains(t, string(trimmed), "invokeFastEvictCallbacks0(")
		assert.NotContains(t, string(trimmed), "invokeFastPrimaryPressure0(")

		gid, parentGID, creator := parseStackGoroutineParentAndCreator(childWithAncestor)
		assert.Equal(t, uint64(42), gid)
		assert.Equal(t, uint64(17), parentGID)
		assert.Equal(t, "example.com/pkg.parentSpawn", string(creator))

		gid2, parentGID2 := parseStackGoroutineAndParentID(childWithAncestor)
		assert.Equal(t, uint64(42), gid2)
		assert.Equal(t, uint64(17), parentGID2)
	})

	t.Run("NextGoroutineBlockAndFastTagScannersStripAncestors", func(t *testing.T) {
		holderBlock := []byte(
			"goroutine 17 [running]:\n" +
				"example.com/pkg.onEvictCallback()\n" +
				"\t/src/cb.go:10 +0x18\n" +
				"github.com/google/go-lru.(*evictCallbackQueue[int]).deliverCallbacks(0xc0001, 0x0, 0x0)\n" +
				"\t/src/pressure.go:5311 +0x40\n" +
				"github.com/google/go-lru.(*evictCallbackQueue[int]).invokeFastEvictCallbacks0(0xc0001, 0x0, 0x0)\n" +
				"\t/src/pressure.go:5340 +0x18\n" +
				"created by testing.tRunner in goroutine 1\n" +
				"\t/usr/local/go/src/testing/testing.go:1689 +0x100",
		)
		allStacks := append(append([]byte{}, childWithAncestor...), '\n')
		allStacks = append(allStacks, holderBlock...)

		blk1, rest := nextGoroutineBlock(allStacks)
		assert.NotContains(t, string(blk1), "invokeFastEvictCallbacks0(")
		assert.NotContains(t, string(blk1), "[originating from goroutine ")
		gid1, parent1 := parseStackGoroutineAndParentID(blk1)
		assert.Equal(t, uint64(42), gid1)
		assert.Equal(t, uint64(17), parent1)

		blk2, rest := nextGoroutineBlock(rest)
		assert.Empty(t, rest)
		gid2, parent2 := parseStackGoroutineAndParentID(blk2)
		assert.Equal(t, uint64(17), gid2)
		assert.Equal(t, uint64(1), parent2)
		assert.Contains(t, string(blk2), "invokeFastEvictCallbacks0(")

		// Child block appears first in allStacks with the fast tag only inside its ancestor
		// trailer; matchCandidateEvictCallbackGID must skip child 42 and bind real holder 17.
		var ps pressureState
		ps.evictCallbackActive.Store(true)
		matched := ps.matchCandidateEvictCallbackGID(allStacks, fastEvictCallbackMarkers[0])
		assert.Equal(t, uint64(17), matched)
		assert.Equal(t, uint64(17), ps.evictCallbackGID.Load())
		assert.Equal(t, uint64(1), ps.evictCallbackParentGID.Load())
	})

	t.Run("RawBlockHelpersIgnoreHooksInAncestorTrailer", func(t *testing.T) {
		assert.False(t, matchesTargetBlockAboveHook(childWithAncestor, []byte("deliverCallbacks")))
		assert.False(t, matchesTargetBlockAboveHook(childWithAncestor, []byte("invokeAndStorePressure")))

		var ps pressureState
		assert.Equal(t, -1, ps.resolveHolderEvictHookIdx(childWithAncestor, true))

		// Unrelated block should not be credited as owning childWithAncestor via ancestor frames.
		unrelatedBlk := []byte(
			"goroutine 99 [running]:\n" +
				"example.com/pkg.grandparent()\n" +
				"\t/src/main.go:8 +0x10\n" +
				"created by runtime.main in goroutine 1\n" +
				"\t/src/proc.go:1 +0x10",
		)
		assert.False(t, blockOwnsExitedChild(unrelatedBlk, []byte("example.com/pkg.parentSpawn"), childWithAncestor))
	})
}

func TestPressure_CounterSaturationAndOverflowSafeThreshold(t *testing.T) {
	t.Run("DeletedSinceCompactSaturatesAtMaxInt", func(t *testing.T) {
		var p pressureState
		p.deletedSinceCompact = math.MaxInt - 1
		p.onEntryDeleted(16, 0)
		assert.Equal(t, math.MaxInt, p.deletedSinceCompact)
		p.onEntryDeleted(16, 0)
		assert.Equal(t, math.MaxInt, p.deletedSinceCompact)
		assert.NotPanics(t, func() {
			p.checkWatermarkInvariants(0)
		})
	})

	t.Run("QuarterThresholdIsOverflowSafe", func(t *testing.T) {
		var p pressureState
		p.options.CompactionThreshold = 0.5
		p.peakEntryLen = 100

		// 1<<62 (on 64-bit) or math.MaxInt/2+1 (on 32-bit) would wrap uint64(count)*4 to 0.
		p.deletedSinceCompact = math.MaxInt/2 + 1
		assert.True(t, p.shouldCompactAfterMutation(false, true, true, 0.8))

		p.deletedSinceCompact = math.MaxInt
		assert.True(t, p.shouldCompactAfterMutation(false, true, true, 0.8))

		// Exact boundary around math.MaxInt/slackQuarterMultiplier against peakEntryLen == math.MaxInt.
		p.peakEntryLen = math.MaxInt
		p.deletedSinceCompact = math.MaxInt / slackQuarterMultiplier
		assert.False(t, p.shouldCompactAfterMutation(false, true, true, 0.8))

		p.deletedSinceCompact = math.MaxInt/slackQuarterMultiplier + 1
		assert.True(t, p.shouldCompactAfterMutation(false, true, true, 0.8))
	})

	t.Run("EvictedWeightCountersSaturateAtMaxUint64", func(t *testing.T) {
		var p pressureState
		p.evictedWeightCapacity = math.MaxUint64 - 5
		p.evictedWeightPressure = math.MaxUint64 - 5
		p.evictedWeightDeleted = math.MaxUint64 - 5
		p.evictedWeightReplaced = math.MaxUint64 - 5

		p.recordEviction(EvictionReasonCapacity, 10)
		p.recordEviction(EvictionReasonPressure, 10)
		p.recordEviction(EvictionReasonDeleted, 10)
		p.recordEviction(EvictionReasonReplaced, 10)

		assert.Equal(t, uint64(math.MaxUint64), p.evictedWeightCapacity)
		assert.Equal(t, uint64(math.MaxUint64), p.evictedWeightPressure)
		assert.Equal(t, uint64(math.MaxUint64), p.evictedWeightDeleted)
		assert.Equal(t, uint64(math.MaxUint64), p.evictedWeightReplaced)
	})
}

func warmMapCacheToFastEvictMode(t *testing.T, cache Cache[int]) *mapCache[int] {
	t.Helper()
	mc, ok := cache.(*mapCache[int])
	require.True(t, ok)
	for i := range 6 {
		_, err := cache.Put("warm", i)
		require.NoError(t, err)
	}
	require.True(t, mc.evictFastMode.Load(), "expected cache to enter fast evict mode after warmup")
	require.False(t, mc.evictExactSnap.Load(), "expected evictExactSnap to be false in fast evict mode")
	return mc
}

func testFastEvictDirectChildOtherCacheRingTag(t *testing.T) {
	t.Helper()
	var cA, cB Cache[int]
	var mcA *mapCache[int]
	var inTrigger atomic.Bool
	var childSawOtherRingTag atomic.Bool
	var nestedDelivered atomic.Bool
	var fastModeVerified atomic.Bool

	cB = NewMapCache[int](4, WithOnEvictEntry(func(k string, _ int, _ EvictionReason) {
		if k != "bkey" {
			return
		}
		lbl := runtimeGetProfLabel()
		if isAnyEvictRingTag(lbl) && !mcA.isEvictRingTag(lbl) {
			childSawOtherRingTag.Store(true)
		}
		_, _ = cA.Delete("nested")
	}))

	cA = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
		if k == "nested" && r == EvictionReasonDeleted {
			nestedDelivered.Store(true)
			return
		}
		if k != "trigger" || !inTrigger.CompareAndSwap(false, true) {
			return
		}
		if !mcA.evictExactSnap.Load() {
			fastModeVerified.Store(true)
		}
		// Clear H's active fast-mode ring label so C1 inherits nil and cB installs ringB[0].
		pprof.Do(context.Background(), pprof.Labels("scope", "clear"), func(context.Context) {})
		c1Done := make(chan struct{})
		go func() {
			defer close(c1Done)
			_, _ = cB.Delete("bkey")
		}()
		<-c1Done
	}))

	mcA = warmMapCacheToFastEvictMode(t, cA)
	_, err := cA.Put("nested", 1)
	require.NoError(t, err)
	_, err = cA.Put("trigger", 1)
	require.NoError(t, err)
	_, err = cB.Put("bkey", 10)
	require.NoError(t, err)

	done := make(chan bool, 1)
	go func() {
		_, putErr := cA.Put("trigger", 2)
		assert.NoError(t, putErr)
		done <- nestedDelivered.Load()
	}()

	select {
	case deliveredBeforeReturn := <-done:
		assert.True(t, fastModeVerified.Load(), "outer cA.OnEvict must run in fast mode")
		assert.True(t, childSawOtherRingTag.Load(), "C1 must carry cB's evict ring tag when re-entering cA")
		assert.True(t, deliveredBeforeReturn, "nested cA.Delete callback must be delivered synchronously before H exits cA eviction")
	case <-time.After(3 * time.Second):
		require.Fail(t, "deadlocked", "awaited child carrying cB ring tag deadlocked re-entering fast-mode cA")
	}
}

func testFastEvictGrandchildOtherCacheRingTag(t *testing.T) {
	t.Helper()
	var cA, cB Cache[int]
	var mcA *mapCache[int]
	var inTrigger atomic.Bool
	var grandchildSawOtherRingTag atomic.Bool
	var nestedDelivered atomic.Bool
	var fastModeVerified atomic.Bool

	cB = NewMapCache[int](4, WithOnEvictEntry(func(k string, _ int, _ EvictionReason) {
		if k != "bkey" {
			return
		}
		c2Done := make(chan struct{})
		go func() {
			defer close(c2Done)
			lbl := runtimeGetProfLabel()
			if isAnyEvictRingTag(lbl) && !mcA.isEvictRingTag(lbl) {
				grandchildSawOtherRingTag.Store(true)
			}
			_, _ = cA.Delete("nested")
		}()
		<-c2Done
	}))

	cA = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
		if k == "nested" && r == EvictionReasonDeleted {
			nestedDelivered.Store(true)
			return
		}
		if k != "trigger" || !inTrigger.CompareAndSwap(false, true) {
			return
		}
		if !mcA.evictExactSnap.Load() {
			fastModeVerified.Store(true)
		}
		c1Done := make(chan struct{})
		go func() {
			defer close(c1Done)
			pprof.Do(context.Background(), pprof.Labels("scope", "clear-c1"), func(context.Context) {})
			_, _ = cB.Delete("bkey")
		}()
		<-c1Done
	}))

	mcA = warmMapCacheToFastEvictMode(t, cA)
	_, err := cA.Put("nested", 1)
	require.NoError(t, err)
	_, err = cA.Put("trigger", 1)
	require.NoError(t, err)
	_, err = cB.Put("bkey", 10)
	require.NoError(t, err)

	done := make(chan bool, 1)
	go func() {
		_, putErr := cA.Put("trigger", 2)
		assert.NoError(t, putErr)
		done <- nestedDelivered.Load()
	}()

	select {
	case deliveredBeforeReturn := <-done:
		assert.True(t, fastModeVerified.Load(), "outer cA.OnEvict must run in fast mode")
		assert.True(t, grandchildSawOtherRingTag.Load(), "C2 must inherit cB's evict ring tag when re-entering cA")
		assert.True(t, deliveredBeforeReturn, "nested cA.Delete callback must be delivered synchronously before H exits cA eviction")
	case <-time.After(3 * time.Second):
		require.Fail(t, "deadlocked", "awaited grandchild inheriting cB ring tag deadlocked re-entering fast-mode cA")
	}
}

func TestPressure_FastEvictCrossCacheRingTagChildNoDeadlock(t *testing.T) {
	t.Run("DirectChildEntersOtherCacheEvictAndReentersHolderCache", testFastEvictDirectChildOtherCacheRingTag)
	t.Run("GrandchildInheritingOtherCacheRingTagReentersHolderCache", testFastEvictGrandchildOtherCacheRingTag)
}

//go:noinline
func sharedRecursiveEvictHelper(depth int, useWG bool, cache Cache[int]) {
	if depth == 0 {
		_, _ = cache.Put("trigger", 2)
		return
	}
	pprof.Do(context.Background(), pprof.Labels("scope", "shared-recursive"), func(context.Context) {})
	if useWG {
		var wg sync.WaitGroup
		wg.Go(func() {
			_, _ = cache.Delete("nested")
		})
		wg.Wait()
		return
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = cache.Delete("nested")
	}()
	<-done
}

func TestPressure_FastEvictSharedRecursiveCreatorFrameNoDeadlock(t *testing.T) {
	for _, tc := range []struct {
		name  string
		useWG bool
	}{
		{name: "RawGoFunc", useWG: false},
		{name: "WaitGroupGo", useWG: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var cache Cache[int]
			var mc *mapCache[int]
			var inTrigger atomic.Bool
			var nestedDelivered atomic.Bool
			var fastModeVerified atomic.Bool

			cache = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
				if k == "nested" && r == EvictionReasonDeleted {
					nestedDelivered.Store(true)
					return
				}
				if k != "trigger" || !inTrigger.CompareAndSwap(false, true) {
					return
				}
				if !mc.evictExactSnap.Load() {
					fastModeVerified.Store(true)
				}
				sharedRecursiveEvictHelper(1, tc.useWG, cache)
			}))

			mc = warmMapCacheToFastEvictMode(t, cache)
			_, err := cache.Put("nested", 1)
			require.NoError(t, err)
			_, err = cache.Put("trigger", 1)
			require.NoError(t, err)

			done := make(chan bool, 1)
			go func() {
				sharedRecursiveEvictHelper(0, tc.useWG, cache)
				done <- nestedDelivered.Load()
			}()

			select {
			case deliveredBeforeReturn := <-done:
				assert.True(t, fastModeVerified.Load(), "outer OnEvict must run in fast mode")
				assert.True(t, deliveredBeforeReturn, "nested Delete callback must be delivered synchronously before outer eviction returns")
			case <-time.After(3 * time.Second):
				require.Failf(t, "deadlocked", "shared recursive creator frame (%s) deadlocked in fast evict mode", tc.name)
			}
		})
	}
}

func TestPressure_ObservePreHookLiveGIDsPairedGCreated(t *testing.T) {
	t.Run("FastAndSlowPathsReturnPairedSnapshotAndGCreated", func(t *testing.T) {
		var p pressureState
		var sample [1]metrics.Sample

		// Cold slow path captures snap=1 paired with current goroutines-created counter.
		snap1, g1 := p.observePreHookLiveGIDsWithSample(false, false, false, &sample)
		assert.Equal(t, uint64(1), snap1)
		assert.Positive(t, g1)
		assert.Equal(t, snap1, p.preHookSnapSeq.Load())
		assert.Equal(t, g1, p.lastObservedGCreated.Load())

		// While no new goroutines have been created, fast path returns the exact same (snap1, g1).
		if readGoroutinesCreated() == g1 {
			fastSnap, fastG := p.observePreHookLiveGIDsWithSample(false, false, false, &sample)
			assert.Equal(t, snap1, fastSnap)
			assert.Equal(t, g1, fastG)
		}

		// Spawn a goroutine so a subsequent snapshot advances both snap and lastObservedGCreated,
		// and verify the earlier returned (snap1, g1) remains paired while the new call returns (snap2, g2).
		done := make(chan struct{})
		go func() { close(done) }()
		<-done

		snap2, g2 := p.observePreHookLiveGIDsWithSample(false, false, false, &sample)
		assert.Greater(t, snap2, snap1)
		assert.Greater(t, g2, g1)
		assert.Equal(t, g2, p.lastObservedGCreated.Load())

		// Verify initCoordinator, refreshEvictSnapLocked, and refreshFastEvictSnapLocked all pair
		// evictStartSnapSeq with evictSnapGCreated.
		var evP pressureState
		evP.initCoordinator(true)
		assert.Positive(t, evP.evictStartSnapSeq.Load())
		assert.Positive(t, evP.evictSnapGCreated)
		assert.Equal(t, evP.evictRingEpochGCreated, evP.evictSnapGCreated)

		evP.evictCallbackMu.Lock()
		evP.refreshEvictSnapLocked()
		assert.Positive(t, evP.evictStartSnapSeq.Load())
		assert.Positive(t, evP.evictSnapGCreated)
		evP.refreshFastEvictSnapLocked()
		assert.Positive(t, evP.evictStartSnapSeq.Load())
		assert.Positive(t, evP.evictSnapGCreated)
		evP.evictCallbackMu.Unlock()
	})

	t.Run("ConcurrentObserversSeeStrictlyPairedBijection", func(t *testing.T) {
		var p pressureState
		var mu sync.Mutex
		seen := make(map[uint64]uint64, 64)

		var stop atomic.Bool
		var wg sync.WaitGroup

		// Spawner goroutine advances goroutines-created while forcing fresh snapshots.
		wg.Go(func() {
			for range 40 {
				done := make(chan struct{})
				go func() { close(done) }()
				<-done
				snap, obsG := p.observePreHookLiveGIDsWithSample(false, false, false, nil)
				mu.Lock()
				if prev, ok := seen[snap]; ok {
					assert.Equal(t, prev, obsG, "same snap must always map to the same observedGCreated")
				} else {
					seen[snap] = obsG
				}
				mu.Unlock()
			}
			stop.Store(true)
		})

		// Concurrent observer exercises both fast and slow paths while lastObservedGCreated changes.
		for range 3 {
			wg.Go(func() {
				var sample [1]metrics.Sample
				for !stop.Load() {
					snap, obsG := p.observePreHookLiveGIDsWithSample(false, false, false, &sample)
					mu.Lock()
					if prev, ok := seen[snap]; ok {
						assert.Equal(t, prev, obsG, "concurrent observer saw torn (snap, observedGCreated) pair")
					} else {
						seen[snap] = obsG
					}
					mu.Unlock()
					runtime.Gosched()
				}
			})
		}

		wg.Wait()
		require.NotEmpty(t, seen)
		// Every strictly larger snap must have a strictly larger observedGCreated.
		for sA, gA := range seen {
			for sB, gB := range seen {
				if sA < sB {
					assert.Less(t, gA, gB, "snap %d (g=%d) must have strictly smaller gCreated than snap %d (g=%d)", sA, gA, sB, gB)
				}
			}
		}
	})
}

func buildSynthGoidFastSnapSched(goidgen, resizeTime uint64, npidle uint32) [256]uint32 {
	var w [256]uint32
	w[0] = uint32(goidgen)
	w[1] = uint32(goidgen >> 32)
	if schedProcresizeWordIdx >= 0 {
		w[schedProcresizeWordIdx] = uint32(resizeTime)
		w[schedProcresizeWordIdx+1] = uint32(resizeTime >> 32)
	}
	if schedPidleWordIdx >= 0 {
		ptrWords := int(unsafe.Sizeof(uintptr(0)) / 4)
		w[schedPidleWordIdx+ptrWords] = npidle
	}
	return w
}

func captureSyntheticWatchedSnap(t *testing.T, procs int32, npidle uint32) goidFastSnap {
	t.Helper()
	for range 500 {
		goidgen := loadWord64(&runtimeSched, 0)
		resizeTime := loadSchedResizeTime(&runtimeSched)
		synth := buildSynthGoidFastSnapSched(goidgen, resizeTime, npidle)
		if snap, ok := sumActivePUnusedGoidsWithWatch(&synth, goidgen, resizeTime, procs, true, true); ok {
			return snap
		}
		runtime.Gosched()
	}
	require.Fail(t, "expected sumActivePUnusedGoidsWithWatch to succeed against synthetic sched")
	return goidFastSnap{}
}

func TestPressure_GoidFastSnapPostScanIdleAndZeroGCreated(t *testing.T) {
	t.Run("PostScanIdleDropClearsWatchedAndQuiescent", func(t *testing.T) {
		if !isLittleEndianHost() {
			t.Skip("runtime goid fast-snap offsets are little-endian only")
		}
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		orig := runtime.GOMAXPROCS(4)
		defer runtime.GOMAXPROCS(orig)

		_ = captureWatchedGoidFastSnap(t)
		require.GreaterOrEqual(t, schedPidleWordIdx, 0)
		require.GreaterOrEqual(t, schedProcresizeWordIdx, 0)

		// Pre-scan saw all other Ps idle (watchIdle=true), but post-scan npidle dropped to procs-2.
		nonIdleSnap := captureSyntheticWatchedSnap(t, 4, 2)
		assert.False(t, nonIdleSnap.watchedValid, "post-scan npidle drop must invalidate watchedValid")
		assert.False(t, nonIdleSnap.quiescent, "post-scan npidle drop must clear quiescent")
		assert.Zero(t, nonIdleSnap.watchedCount, "post-scan npidle drop must clear watchedCount")

		// Positive control: post-scan npidle == procs-1 preserves watchedValid and quiescent.
		idleSnap := captureSyntheticWatchedSnap(t, 4, 3)
		assert.True(t, idleSnap.quiescent, "quiescent post-scan npidle must preserve quiescent")
		assert.True(t, idleSnap.watchedValid, "quiescent post-scan npidle must preserve watchedValid")
	})

	t.Run("ZeroEvictSnapGCreatedForcesExactMode", func(t *testing.T) {
		var p pressureState
		p.initCoordinator(true)
		require.Positive(t, p.evictSnapGCreated)

		p.evictSnapGCreated = 0
		p.evictProbedUnlabeledHolds = 4
		p.evictFastMode.Store(true)
		p.evictExactSnap.Store(false)

		assert.True(t, p.hasGoroutinesCreatedSinceEvictSnap(),
			"zero evictSnapGCreated must force slow refresh instead of matching 0==0")
		assert.True(t, p.needsExactEvictSnap(false, false, false, p.evictLabelRing.Load()),
			"zero evictSnapGCreated must force exact evict snapshot mode")
		assert.False(t, p.canEnterFastEvictHold(false, 1),
			"zero evictSnapGCreated must refuse fast evict hold entry")

		p.lastObservedGCreated.Store(0)
		snap, obsG := p.tryFastPreHookSnap(false, nil)
		assert.Zero(t, snap)
		assert.Zero(t, obsG)
	})
}

type fastEvictNamedTarget struct {
	c Cache[int]
}

//go:noinline
func (n *fastEvictNamedTarget) deleteNestedClearedLabel() {
	pprof.SetGoroutineLabels(context.Background())
	_, _ = n.c.Delete("nested")
}

//go:noinline
func invokeTriggerWithReturningOuterSpawner(cA Cache[int], setSpawn func(func(func()) <-chan struct{})) error {
	spawn := func(fn func()) <-chan struct{} {
		ch := make(chan struct{})
		go func() {
			defer close(ch)
			fn()
		}()
		return ch
	}
	setSpawn(spawn)
	_, err := cA.Put("trigger", 2)
	return err
}

func dispatchOuterHelperSpawn(mode string, spawn func(func()) <-chan struct{}, cA, cB Cache[int], target *fastEvictNamedTarget) {
	switch mode {
	case "PprofDoUserLabelClosure":
		<-spawn(func() {
			pprof.Do(context.Background(), pprof.Labels("scope", "outer-helper-closure"), func(context.Context) {
				_, _ = cA.Delete("nested")
			})
		})
	case "NamedHelperClearedPprofLabel":
		<-spawn(target.deleteNestedClearedLabel)
	case "CrossCacheRingTag":
		<-spawn(func() {
			pprof.SetGoroutineLabels(context.Background())
			_, _ = cB.Delete("bkey")
		})
	}
}

func runFastEvictReturningOuterHelperCase(t *testing.T, mode string) {
	t.Helper()
	var cA, cB Cache[int]
	var mcA *mapCache[int]
	var inTrigger, nestedDelivered, fastModeVerified, childSawOtherRingTag atomic.Bool
	var spawnFn atomic.Pointer[func(func()) <-chan struct{}]
	target := &fastEvictNamedTarget{}

	if mode == "CrossCacheRingTag" {
		cB = NewMapCache[int](4, WithOnEvictEntry(func(k string, _ int, _ EvictionReason) {
			if k != "bkey" {
				return
			}
			lbl := runtimeGetProfLabel()
			if isAnyEvictRingTag(lbl) && !mcA.isEvictRingTag(lbl) {
				childSawOtherRingTag.Store(true)
			}
			_, _ = cA.Delete("nested")
		}))
	}

	cA = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
		if k == "nested" && r == EvictionReasonDeleted {
			nestedDelivered.Store(true)
			return
		}
		if k != "trigger" || !inTrigger.CompareAndSwap(false, true) {
			return
		}
		if !mcA.evictExactSnap.Load() {
			fastModeVerified.Store(true)
		}
		dispatchOuterHelperSpawn(mode, *spawnFn.Load(), cA, cB, target)
	}))
	target.c = cA

	mcA = warmMapCacheToFastEvictMode(t, cA)
	_, err := cA.Put("nested", 1)
	require.NoError(t, err)
	_, err = cA.Put("trigger", 1)
	require.NoError(t, err)
	if cB != nil {
		_, err = cB.Put("bkey", 10)
		require.NoError(t, err)
	}

	done := make(chan bool, 1)
	go func() {
		putErr := invokeTriggerWithReturningOuterSpawner(cA, func(fn func(func()) <-chan struct{}) {
			spawnFn.Store(&fn)
		})
		assert.NoError(t, putErr)
		done <- nestedDelivered.Load()
	}()

	select {
	case deliveredBeforeReturn := <-done:
		assert.True(t, fastModeVerified.Load(), "outer cA.OnEvict must run in fast mode")
		assert.True(t, deliveredBeforeReturn, "nested cA.Delete callback must be delivered before outer eviction returns")
		if mode == "CrossCacheRingTag" {
			assert.True(t, childSawOtherRingTag.Load(), "child must carry cB evict ring tag when re-entering cA")
		}
	case <-time.After(3 * time.Second):
		require.Failf(t, "deadlocked", "returning outer helper closure (%s) deadlocked in fast evict mode", mode)
	}
}

func TestPressure_FastEvictReturningOuterHelperClosureNoDeadlock(t *testing.T) {
	for _, mode := range []string{
		"PprofDoUserLabelClosure",
		"NamedHelperClearedPprofLabel",
		"CrossCacheRingTag",
	} {
		t.Run(mode, func(t *testing.T) {
			runFastEvictReturningOuterHelperCase(t, mode)
		})
	}
}

func newConcurrentSoleReclaimerCache(sharded bool, pressureFn func() float64) Cache[testData] {
	opts := []Option{
		WithInvariantChecking(true),
		WithWeigher(func(_ string, v testData) uint64 { return v.dataSize }),
		WithCompactionThreshold(0.70),
		WithEvictionThreshold(0.90),
		WithEvictionRetentionRatio(0.50),
		WithPressureFunc(pressureFn),
	}
	if sharded {
		return NewShardedCache[testData](200, 2, func(key string, _ int) int {
			if strings.HasPrefix(key, "s1/") {
				return 1
			}
			return 0
		}, opts...)
	}
	return NewMapCache[testData](100, opts...)
}

func runConcurrentReentrantOverwriteCase(t *testing.T, sharded, g1HoldsBeforeReturn bool) {
	t.Helper()
	var (
		c            Cache[testData]
		pac          PressureAwareCache[testData]
		armed        atomic.Bool
		pressureBits atomic.Uint64
		g1GID        atomic.Uint64
		g2GID        atomic.Uint64
		g2Calls      atomic.Int32
	)
	pressureBits.Store(math.Float64bits(0.95))

	g1Entered := make(chan struct{})
	g2SampledStale := make(chan struct{})
	g1Reclaimed := make(chan struct{})
	g1Done := make(chan struct{})
	g2Retried := make(chan struct{})
	g2Done := make(chan struct{})
	var g2RetriedOnce sync.Once

	keyPrefix := ""
	if sharded {
		keyPrefix = "s0/"
	}

	c = newConcurrentSoleReclaimerCache(sharded, func() float64 {
		if !armed.Load() {
			return 0.10
		}
		gid := testGoroutineID()
		if g1GID.CompareAndSwap(0, gid) {
			close(g1Entered)
			<-g2SampledStale
			_, _ = c.Delete(keyPrefix + "g1_heavy")
			pressureBits.Store(math.Float64bits(0.10))
			close(g1Reclaimed)
			if g1HoldsBeforeReturn {
				select {
				case <-g2Retried:
				case <-g2Done:
				}
			}
			return 0.10
		}
		if gid == g1GID.Load() {
			return math.Float64frombits(pressureBits.Load())
		}
		g2GID.CompareAndSwap(0, gid)
		callNum := g2Calls.Add(1)
		if callNum == 1 {
			stale := math.Float64frombits(pressureBits.Load())
			close(g2SampledStale)
			if g1HoldsBeforeReturn {
				<-g1Reclaimed
			} else {
				<-g1Done
			}
			_, _ = c.Delete(keyPrefix + "g2_tiny")
			return stale
		}
		g2RetriedOnce.Do(func() { close(g2Retried) })
		return math.Float64frombits(pressureBits.Load())
	})
	pac = c.(PressureAwareCache[testData])

	for i := range 6 {
		_, err := c.Put(fmt.Sprintf("%sk%d", keyPrefix, i), testData{value: int64(i), dataSize: 10})
		require.NoError(t, err)
	}
	_, err := c.Put(keyPrefix+"g1_heavy", testData{value: 100, dataSize: 20})
	require.NoError(t, err)
	_, err = c.Put(keyPrefix+"g2_tiny", testData{value: 101, dataSize: 1})
	require.NoError(t, err)
	armed.Store(true)

	var wg sync.WaitGroup
	wg.Go(func() {
		defer close(g1Done)
		_ = pac.EvaluateMemoryPressure()
	})
	<-g1Entered

	wg.Go(func() {
		defer close(g2Done)
		_ = pac.EvaluateMemoryPressure()
	})
	wg.Wait()

	assert.GreaterOrEqual(t, g2Calls.Load(), int32(2),
		"G2 must retry sampling instead of fast-forwarding stale 0.95 after G1 reclaimed")
	assert.Zero(t, c.Stats().EvictionsPressure,
		"stale 0.95 from G2 must not trigger spurious Tier 2 pressure shedding")
	assert.InDelta(t, 0.10, c.Stats().MemoryPressure, 1e-9)
	for i := range 6 {
		assert.True(t, hasKey(c, fmt.Sprintf("%sk%d", keyPrefix, i)), "surviving entry k%d must not be shed", i)
	}
}

func TestPressure_ConcurrentReentrantReclaimDoesNotOverwriteSoleReclaimer(t *testing.T) {
	for _, tc := range []struct {
		name                string
		sharded             bool
		g1HoldsBeforeReturn bool
	}{
		{name: "MapCache/G1HoldsBeforeReturn", sharded: false, g1HoldsBeforeReturn: true},
		{name: "MapCache/G1CompletesBeforeG2Reclaims", sharded: false, g1HoldsBeforeReturn: false},
		{name: "ShardedCache/G1HoldsBeforeReturn", sharded: true, g1HoldsBeforeReturn: true},
		{name: "ShardedCache/G1CompletesBeforeG2Reclaims", sharded: true, g1HoldsBeforeReturn: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runConcurrentReentrantOverwriteCase(t, tc.sharded, tc.g1HoldsBeforeReturn)
		})
	}
}

func seedPrunablePreHookState(p *pressureState, ancestorGID uint64) {
	p.preHookMu.Lock()
	p.preHookLiveGIDs = make(map[uint64]uint64, 530)
	for i := range uint64(520) {
		p.preHookLiveGIDs[100000+i] = 1
	}
	p.preHookLiveGIDs[ancestorGID] = 1
	p.preHookMu.Unlock()
	p.preHookSnapSeq.Store(1)
	p.lastObservedGCreated.Store(1)
}

func activateSyntheticSamplerSlot(p *pressureState, slotKind int, samplerGID uint64) samplerSlotSnap {
	p.activeSnapSamplers.Add(1)
	switch slotKind {
	case samplerSlotPrimary:
		p.samplingGID.Store(samplerGID)
		p.primaryStartSnapSeq.Store(1)
		seq := beginSampleSeq(&p.primarySampleSeq)
		return samplerSlotSnap{sGID: samplerGID, snapSeq: 1, sampleSeq: seq, slot: samplerSlotPrimary}
	case samplerSlotFallback:
		p.fallbackGID.Store(samplerGID)
		p.fallbackStartSnapSeq.Store(1)
		seq := beginSampleSeq(&p.fallbackSampleSeq)
		return samplerSlotSnap{sGID: samplerGID, snapSeq: 1, sampleSeq: seq, slot: samplerSlotFallback}
	default:
		seq := p.overflowSampleSeq.Add(1)
		p.overflowSamplingCount.Add(1)
		p.overflowSamplingGIDs.Store(samplerGID, overflowSamplerInfo{startSnapSeq: 1, sampleSeq: seq})
		return samplerSlotSnap{sGID: samplerGID, snapSeq: 1, sampleSeq: seq, slot: samplerSlotOverflow}
	}
}

func deactivateSyntheticSamplerSlot(p *pressureState, slotKind int, samplerGID uint64) {
	switch slotKind {
	case samplerSlotPrimary:
		endSampleSeq(&p.primarySampleSeq)
		p.samplingGID.Store(0)
	case samplerSlotFallback:
		endSampleSeq(&p.fallbackSampleSeq)
		p.fallbackGID.Store(0)
	default:
		p.overflowSamplingGIDs.Delete(samplerGID)
		p.overflowSamplingCount.Add(-1)
	}
	p.activeSnapSamplers.Add(-1)
}

func TestPressure_SamplerSlotSequenceRejectsStaleMatchAfterPrune(t *testing.T) {
	const (
		samplerGID  = uint64(3000)
		ancestorGID = uint64(2000)
		childGID    = uint64(4000)
		directGID   = uint64(4001)
	)
	synthAllStacks := []byte(
		"goroutine 3000 [running]:\n" +
			"example.com/pkg.measure()\n" +
			"\t/src/m.go:10 +0x10\n" +
			"github.com/google/go-lru.(*pressureState).invokeAndStorePressure(0xc0001)\n" +
			"\t/src/pressure.go:3800 +0x20\n" +
			"created by example.com/pkg.root in goroutine 1\n" +
			"\t/src/main.go:5 +0x10\n\n" +
			"goroutine 2000 [chan receive]:\n" +
			"example.com/pkg.preExistingPeer()\n" +
			"\t/src/peer.go:12 +0x10\n" +
			"created by example.com/pkg.preHelper in goroutine 3000\n" +
			"\t/src/main.go:8 +0x10\n",
	)
	childStack := []byte(
		"goroutine 4000 [running]:\n" +
			"example.com/pkg.peerChild()\n" +
			"\t/src/child.go:20 +0x10\n" +
			"created by example.com/pkg.preExistingPeer in goroutine 2000\n" +
			"\t/src/peer.go:14 +0x10\n",
	)
	directStack := []byte(
		"goroutine 4001 [running]:\n" +
			"example.com/pkg.realChild()\n" +
			"\t/src/child.go:30 +0x10\n" +
			"created by example.com/pkg.measure in goroutine 3000\n" +
			"\t/src/m.go:11 +0x10\n",
	)

	for _, tc := range []struct {
		name     string
		slotKind int
	}{
		{name: "Primary", slotKind: samplerSlotPrimary},
		{name: "Fallback", slotKind: samplerSlotFallback},
		{name: "Overflow", slotKind: samplerSlotOverflow},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var p pressureState
			seedPrunablePreHookState(&p, ancestorGID)
			staleSlot := activateSyntheticSamplerSlot(&p, tc.slotKind, samplerGID)

			staleStacks := samplerStacksCache{
				allStacks:   synthAllStacks,
				primarySeq:  p.primarySampleSeq.Load(),
				fallbackSeq: p.fallbackSampleSeq.Load(),
				overflowSeq: p.overflowSampleSeq.Load(),
			}

			// Positive control while slot is active and pre-existing ancestor is present.
			assert.True(t, p.isDescendantOfSamplerSlot(directGID, samplerGID, []byte("example.com/pkg.measure"), directStack, &staleStacks, staleSlot),
				"genuine direct child of active sampler must match")
			assert.False(t, p.isDescendantOfSamplerSlot(childGID, ancestorGID, []byte("example.com/pkg.preExistingPeer"), childStack, &staleStacks, staleSlot),
				"child of pre-existing ancestor must be rejected before prune")

			// Sampler exits and preHookLiveGIDs (>512 entries) prunes ancestorGID.
			deactivateSyntheticSamplerSlot(&p, tc.slotKind, samplerGID)
			_, _ = p.observePreHookLiveGIDs(true)
			require.False(t, p.wasLiveAtOrBeforeSnap(ancestorGID, 1),
				"pruning must evict dead ancestorGID once activeSnapSamplers drops to 0")

			// Stale match with pre-exit slot sequence must be rejected even though ancestorGID was pruned.
			assert.False(t, p.isDescendantOfSamplerSlot(childGID, ancestorGID, []byte("example.com/pkg.preExistingPeer"), childStack, &staleStacks, staleSlot),
				"exited sampler sequence must reject stale stack match after preHook pruning")

			// Even if the same slot restarts with a newer sequence, the stale slot snapshot and stale stacks must not match.
			newSlot := activateSyntheticSamplerSlot(&p, tc.slotKind, samplerGID)
			defer deactivateSyntheticSamplerSlot(&p, tc.slotKind, samplerGID)
			assert.False(t, p.isDescendantOfSamplerSlot(childGID, ancestorGID, []byte("example.com/pkg.preExistingPeer"), childStack, &staleStacks, staleSlot),
				"restarted sampler must still reject stale slot sequence")
			assert.False(t, staleStacks.isFreshFor(newSlot),
				"stacks captured under previous sampler sequence must not be treated as fresh for restarted slot")
		})
	}
}

//go:noinline
func measureSharedPressureHelper(onMeasure func()) float64 {
	onMeasure()
	return 0.10
}

func runShortLivedPressureCompletions(pa PressureAwareCache[int], count int) {
	for range count {
		done := make(chan struct{})
		go func() {
			defer close(done)
			_ = pa.EvaluateMemoryPressure()
		}()
		<-done
	}
}

func isGIDInExitedSamplers(p *pressureState, gid uint64) bool {
	p.panickedMu.Lock()
	_, ok := p.exitedSamplers[gid]
	p.panickedMu.Unlock()
	return ok
}

func TestPressure_ExitedSamplersMapSurvivesOver64CompletionsWhileChildLive(t *testing.T) {
	var (
		c               Cache[int]
		pa              PressureAwareCache[int]
		mc              *mapCache[int]
		armed           atomic.Bool
		g1GID           atomic.Uint64
		g2GID           atomic.Uint64
		holdG2Flag      atomic.Bool
		holdPrimaryFlag atomic.Bool
	)
	g1InMeasure := make(chan struct{})
	releaseG1 := make(chan struct{})
	g2ChildStarted := make(chan struct{})
	runChildCheck := make(chan struct{})
	childCheckDone := make(chan struct{})
	releaseChild := make(chan struct{})
	childExited := make(chan struct{})
	holdPrimaryReady := make(chan struct{})
	releaseHoldPrimary := make(chan struct{})

	var childSawSampling atomic.Bool
	var childDeleted atomic.Bool

	c = NewMapCache[int](64,
		WithInvariantChecking(true),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			return measureSharedPressureHelper(func() {
				gid := testGoroutineID()
				if g1GID.CompareAndSwap(0, gid) {
					close(g1InMeasure)
					<-releaseG1
					return
				}
				if holdG2Flag.CompareAndSwap(true, false) {
					g2GID.Store(gid)
					go func() {
						defer close(childExited)
						close(g2ChildStarted)
						<-runChildCheck
						childSawSampling.Store(mc.isSamplingGoroutine())
						_, ok := c.Delete("victim")
						childDeleted.Store(ok)
						close(childCheckDone)
						<-releaseChild
					}()
					<-g2ChildStarted
					return
				}
				if holdPrimaryFlag.CompareAndSwap(true, false) {
					close(holdPrimaryReady)
					<-releaseHoldPrimary
				}
			})
		}),
	)
	pa = c.(PressureAwareCache[int])
	mc = c.(*mapCache[int])

	_, err := c.Put("victim", 1)
	require.NoError(t, err)
	armed.Store(true)

	// G1 enters measure() and blocks in primary slot.
	g1Done := make(chan struct{})
	go func() {
		defer close(g1Done)
		_ = pa.EvaluateMemoryPressure()
	}()
	<-g1InMeasure

	// G2 starts AFTER G1 entered measure(), spawns G2_child inside shared measure(), then exits completely.
	holdG2Flag.Store(true)
	g2Done := make(chan struct{})
	go func() {
		defer close(g2Done)
		_ = pa.EvaluateMemoryPressure()
	}()
	<-g2Done
	savedG2GID := g2GID.Load()
	require.Positive(t, savedG2GID)
	require.True(t, isGIDInExitedSamplers(&mc.pressureState, savedG2GID),
		"G2 must be recorded in exitedSamplers upon exiting PressureFunc")

	// Complete > 64 subsequent PressureFunc invocations while G1 is blocked and G2_child is still live.
	runShortLivedPressureCompletions(pa, 80)

	assert.True(t, isGIDInExitedSamplers(&mc.pressureState, savedG2GID),
		"G2 must not be evicted from exitedSamplers across >64 completions while G2_child is live")

	// While G1 is still blocked in measure(), G2_child must NOT be misclassified as G1's descendant.
	extBefore := mc.externalReclaimEpoch.Load()
	close(runChildCheck)
	<-childCheckDone
	assert.False(t, childSawSampling.Load(),
		"G2_child must not be falsely classified as a re-entrant descendant of G1")
	assert.True(t, childDeleted.Load())
	assert.Greater(t, mc.externalReclaimEpoch.Load(), extBefore,
		"G2_child reclamation must increment externalReclaimEpoch rather than crediting G1")

	close(releaseG1)
	<-g1Done
	close(releaseChild)
	<-childExited

	// Hold primary briefly so the next >64 completions take the fallback slot (non-zero exiting GID)
	// and trigger pruning once G2_child has exited.
	holdPrimaryFlag.Store(true)
	holdDone := make(chan struct{})
	go func() {
		defer close(holdDone)
		_ = pa.EvaluateMemoryPressure()
	}()
	<-holdPrimaryReady

	runShortLivedPressureCompletions(pa, 80)

	close(releaseHoldPrimary)
	<-holdDone

	assert.False(t, isGIDInExitedSamplers(&mc.pressureState, savedG2GID),
		"G2 must be pruned from exitedSamplers once both G2 and G2_child have exited")
	mc.panickedMu.Lock()
	remaining := len(mc.exitedSamplers)
	mc.panickedMu.Unlock()
	assert.LessOrEqual(t, remaining, 128, "exitedSamplers map must stay bounded after pruning")
}

func TestPressure_PrunePanickedMapsPreservesConcurrentLineage(t *testing.T) {
	var p pressureState
	p.panickedRootMap = make(map[uint64]panickedMapEntry, 48)
	p.panickedDescMap = make(map[uint64]panickedMapEntry, 48)
	p.exitedSamplers = make(map[uint64]uint64, 8)
	p.hasPanickedEntries.Store(true)

	const (
		liveRootGID             = uint64(5001)
		liveDescGID             = uint64(5002)
		reaffirmedRootGID       = uint64(5003)
		reaffirmedLowerDescGID  = uint64(5004)
		reaffirmedHigherDescGID = uint64(5005)
		concurrentRootGID       = uint64(6001)
		concurrentDescGID       = uint64(6002)
		staleExitedGID          = uint64(7001)
		concurrentExitedGID     = uint64(7002)
	)

	// Seed > 64 entries so prunePanickedMapsLocked executes pruning.
	for i := range uint64(40) {
		require.True(t, recordPanickedMapEntryLocked(p.panickedRootMap, &p.panickedRootSeq, 1000+i, 0))
		require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, 2000+i, 1))
	}
	require.True(t, recordPanickedMapEntryLocked(p.panickedRootMap, &p.panickedRootSeq, liveRootGID, 0))
	require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, liveDescGID, 2))
	require.True(t, recordPanickedMapEntryLocked(p.panickedRootMap, &p.panickedRootSeq, reaffirmedRootGID, 0))
	require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, reaffirmedLowerDescGID, 5))
	require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, reaffirmedHigherDescGID, 3))
	p.exitedSamplers[staleExitedGID] = p.exitedSamplerSeq.Add(1)

	// Stale snapshot taken by G_a BEFORE G_b records concurrent panicked lineage.
	rootSeqBefore := p.panickedRootSeq.Load()
	descSeqBefore := p.panickedDescendantSeq.Load()
	exitedSeqBefore := p.exitedSamplerSeq.Load()
	staleAllStacks := []byte(
		"goroutine 5002 [running]:\n" +
			"example.com/pkg.liveChild()\n" +
			"\t/src/child.go:10 +0x10\n" +
			"created by example.com/pkg.liveRoot in goroutine 5001\n" +
			"\t/src/root.go:5 +0x10\n",
	)

	// G_b concurrently inserts new entries and reaffirms existing entries after G_a's snapshot.
	require.True(t, recordPanickedMapEntryLocked(p.panickedRootMap, &p.panickedRootSeq, concurrentRootGID, 0))
	require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, concurrentDescGID, 4))
	require.False(t, recordPanickedMapEntryLocked(p.panickedRootMap, &p.panickedRootSeq, reaffirmedRootGID, 5))
	require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, reaffirmedLowerDescGID, 2))
	require.False(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, reaffirmedHigherDescGID, 7))
	p.exitedSamplers[concurrentExitedGID] = p.exitedSamplerSeq.Add(1)

	// G_a prunes using its stale snapshot and sequence watermarks.
	p.prunePanickedMapsLocked(staleAllStacks, rootSeqBefore, descSeqBefore, exitedSeqBefore)

	// Concurrently inserted and reaffirmed entries must survive with accurate epochs and seq > seqBefore.
	assert.Contains(t, p.panickedRootMap, concurrentRootGID, "concurrently recorded panicked root must survive stale prune")
	assert.Equal(t, uint64(0), p.panickedRootMap[concurrentRootGID].epoch)
	assert.Greater(t, p.panickedRootMap[concurrentRootGID].seq, rootSeqBefore)

	assert.Contains(t, p.panickedDescMap, concurrentDescGID, "concurrently recorded panicked descendant must survive stale prune")
	assert.Equal(t, uint64(4), p.panickedDescMap[concurrentDescGID].epoch)
	assert.Greater(t, p.panickedDescMap[concurrentDescGID].seq, descSeqBefore)

	assert.Contains(t, p.panickedRootMap, reaffirmedRootGID, "reaffirmed root entry must survive stale prune")
	assert.Equal(t, uint64(0), p.panickedRootMap[reaffirmedRootGID].epoch, "reaffirmation with higher epoch must preserve earlier epoch")
	assert.Greater(t, p.panickedRootMap[reaffirmedRootGID].seq, rootSeqBefore)

	assert.Contains(t, p.panickedDescMap, reaffirmedLowerDescGID, "reaffirmed desc entry (lower epoch) must survive stale prune")
	assert.Equal(t, uint64(2), p.panickedDescMap[reaffirmedLowerDescGID].epoch)
	assert.Greater(t, p.panickedDescMap[reaffirmedLowerDescGID].seq, descSeqBefore)

	assert.Contains(t, p.panickedDescMap, reaffirmedHigherDescGID, "reaffirmed desc entry (higher epoch) must survive stale prune")
	assert.Equal(t, uint64(3), p.panickedDescMap[reaffirmedHigherDescGID].epoch, "reaffirmation with higher epoch must preserve earlier epoch")
	assert.Greater(t, p.panickedDescMap[reaffirmedHigherDescGID].seq, descSeqBefore)

	assert.Contains(t, p.panickedRootMap, liveRootGID, "referenced live root must survive prune")
	assert.Contains(t, p.panickedDescMap, liveDescGID, "referenced live descendant must survive prune")
	assert.Contains(t, p.exitedSamplers, concurrentExitedGID, "concurrent exited sampler must survive stale prune")
	assert.NotContains(t, p.exitedSamplers, staleExitedGID, "stale exited sampler must be pruned")

	// Genuinely stale entries (seq <= seqBefore and absent from keep) must be pruned.
	for i := range uint64(40) {
		assert.NotContains(t, p.panickedRootMap, 1000+i, "genuinely stale root entry must be pruned")
		assert.NotContains(t, p.panickedDescMap, 2000+i, "genuinely stale desc entry must be pruned")
	}

	// Verify lookup helpers read epochs from panickedMapEntry accurately.
	rootEpoch, inRoot, descEpoch, inDesc := p.lookupPanickedEpoch(concurrentRootGID)
	assert.True(t, inRoot)
	assert.Equal(t, uint64(0), rootEpoch)
	assert.False(t, inDesc)
	assert.Equal(t, uint64(0), descEpoch)
	_, inRoot, descEpoch, inDesc = p.lookupPanickedEpoch(concurrentDescGID)
	assert.False(t, inRoot)
	assert.True(t, inDesc)
	assert.Equal(t, uint64(4), descEpoch)
	assert.True(t, p.isPanickedMatchLocked(concurrentDescGID, 4))
	assert.False(t, p.isPanickedMatchLocked(concurrentDescGID, 3))

	// Once a fresher snapshot is taken above the prune threshold, previously preserved entries absent from keep are pruned.
	for i := range uint64(40) {
		recordPanickedMapEntryLocked(p.panickedRootMap, &p.panickedRootSeq, 8000+i, 0)
		recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, 9000+i, 1)
	}
	p.prunePanickedMapsLocked(staleAllStacks, p.panickedRootSeq.Load(), p.panickedDescendantSeq.Load(), p.exitedSamplerSeq.Load())
	assert.NotContains(t, p.panickedRootMap, concurrentRootGID, "unreferenced root must be pruned once older than fresh snapshot")
	assert.NotContains(t, p.panickedDescMap, concurrentDescGID, "unreferenced desc must be pruned once older than fresh snapshot")
	assert.Contains(t, p.panickedRootMap, liveRootGID)
	assert.Contains(t, p.panickedDescMap, liveDescGID)
}

func TestPressure_PopulatePanickedLineageDowngradesDeepSubtreeEpoch(t *testing.T) {
	var p pressureState
	p.panickedRootMap = make(map[uint64]panickedMapEntry, 8)
	p.panickedDescMap = make(map[uint64]panickedMapEntry, 8)
	p.hasPanickedEntries.Store(true)

	const (
		parentGID = uint64(9000)
		c1GID     = uint64(9001)
		c2GID     = uint64(9002)
		c3GID     = uint64(9003)
	)

	// Pre-populate C1 -> C2 -> C3 in panickedDescMap at epoch 4 (e.g., earlier orphan tagging).
	require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, c1GID, 4))
	require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, c2GID, 4))
	require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, c3GID, 4))

	callerStack := []byte(
		"goroutine 9000 [running]:\n" +
			"example.com/pkg.panickingHook()\n" +
			"\t/src/hook.go:10 +0x10\n" +
			"github.com/google/go-lru.(*pressureState).invokeAndStorePressure(0xc0001)\n" +
			"\t/src/pressure.go:100 +0x10\n",
	)
	hookIdx := bytes.LastIndex(callerStack, []byte("invokeAndStorePressure"))
	require.Positive(t, hookIdx)

	// Reverse order (C3, C2, C1) forces multi-hop fixed-point propagation across iterations.
	allStacks := []byte(
		"goroutine 9003 [running]:\n" +
			"example.com/pkg.workerC3()\n" +
			"\t/src/c3.go:10 +0x10\n" +
			"created by example.com/pkg.workerC2 in goroutine 9002\n" +
			"\t/src/c2.go:20 +0x10\n\n" +
			"goroutine 9002 [running]:\n" +
			"example.com/pkg.workerC2()\n" +
			"\t/src/c2.go:10 +0x10\n" +
			"created by example.com/pkg.workerC1 in goroutine 9001\n" +
			"\t/src/c1.go:20 +0x10\n\n" +
			"goroutine 9001 [running]:\n" +
			"example.com/pkg.workerC1()\n" +
			"\t/src/c1.go:10 +0x10\n" +
			"created by example.com/pkg.panickingHook in goroutine 9000\n" +
			"\t/src/hook.go:15 +0x10\n",
	)

	p.panickedMu.Lock()
	p.populatePanickedLineageLocked(allStacks, callerStack, hookIdx, parentGID, 0, 5, 0, 0, 0)
	p.panickedMu.Unlock()

	assert.Equal(t, uint64(0), p.panickedRootMap[parentGID].epoch)
	assert.Equal(t, uint64(0), p.panickedDescMap[c1GID].epoch, "C1 must be downgraded from epoch 4 to 0")
	assert.Equal(t, uint64(0), p.panickedDescMap[c2GID].epoch, "C2 must be downgraded from epoch 4 to 0")
	assert.Equal(t, uint64(0), p.panickedDescMap[c3GID].epoch, "C3 must be downgraded from epoch 4 to 0")
	assert.True(t, p.isPanickedDescendantForEpoch(c1GID, 0))
	assert.True(t, p.isPanickedDescendantForEpoch(c2GID, 0))
	assert.True(t, p.isPanickedDescendantForEpoch(c3GID, 0))
}

func TestPressure_ActiveSamplerWalkersGuardsPruning(t *testing.T) {
	var p pressureState
	p.panickedRootMap = make(map[uint64]panickedMapEntry, 48)
	p.panickedDescMap = make(map[uint64]panickedMapEntry, 48)
	p.exitedSamplers = make(map[uint64]uint64, 80)
	p.exitedSamplerPruneThreshold = 64
	p.hasPanickedEntries.Store(true)
	p.hasExitedSamplers.Store(true)

	// Seed dead entries above the 64-entry threshold in all three maps using synthetic GIDs
	// that will never match any live goroutine in runtime.Stack.
	const (
		deadRootBase   = uint64(8_000_000)
		deadDescBase   = uint64(8_100_000)
		deadExitedBase = uint64(8_200_000)
	)
	for i := range uint64(40) {
		require.True(t, recordPanickedMapEntryLocked(p.panickedRootMap, &p.panickedRootSeq, deadRootBase+i, 0))
		require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, deadDescBase+i, 1))
	}
	for i := range uint64(70) {
		p.exitedSamplers[deadExitedBase+i] = p.exitedSamplerSeq.Add(1)
	}

	rootSeq := p.panickedRootSeq.Load()
	descSeq := p.panickedDescendantSeq.Load()
	exitedSeq := p.exitedSamplerSeq.Load()
	unrelatedStacks := []byte(
		"goroutine 9999999 [running]:\n" +
			"example.com/pkg.unrelated()\n" +
			"\t/src/other.go:10 +0x10\n",
	)

	// While an active sampler stack walker is in progress, neither pruneExitedSamplers nor
	// prunePanickedMapsLocked may delete any entries or advance exitedSamplerPruneThreshold.
	p.activeSamplerWalkers.Add(1)

	p.pruneExitedSamplers()
	p.panickedMu.Lock()
	assert.Len(t, p.exitedSamplers, 70, "pruneExitedSamplers must preserve all entries while activeSamplerWalkers > 0")
	assert.Equal(t, 64, p.exitedSamplerPruneThreshold, "skipped pruneExitedSamplers must not raise prune threshold")
	assert.True(t, p.hasExitedSamplers.Load())

	p.prunePanickedMapsLocked(unrelatedStacks, rootSeq, descSeq, exitedSeq)
	assert.Len(t, p.panickedRootMap, 40, "prunePanickedMapsLocked must preserve panickedRootMap while activeSamplerWalkers > 0")
	assert.Len(t, p.panickedDescMap, 40, "prunePanickedMapsLocked must preserve panickedDescMap while activeSamplerWalkers > 0")
	assert.Len(t, p.exitedSamplers, 70, "prunePanickedMapsLocked must preserve exitedSamplers while activeSamplerWalkers > 0")
	assert.Equal(t, 64, p.exitedSamplerPruneThreshold, "skipped prunePanickedMapsLocked must not raise prune threshold")
	p.panickedMu.Unlock()

	// Once activeSamplerWalkers drops back to 0, prunePanickedMapsLocked prunes all dead entries cleanly.
	p.activeSamplerWalkers.Add(-1)
	require.Zero(t, p.activeSamplerWalkers.Load())

	p.panickedMu.Lock()
	p.prunePanickedMapsLocked(unrelatedStacks, rootSeq, descSeq, exitedSeq)
	assert.Empty(t, p.panickedRootMap, "panickedRootMap must prune cleanly once activeSamplerWalkers == 0")
	assert.Empty(t, p.panickedDescMap, "panickedDescMap must prune cleanly once activeSamplerWalkers == 0")
	assert.Empty(t, p.exitedSamplers, "exitedSamplers must prune cleanly once activeSamplerWalkers == 0")
	assert.False(t, p.hasExitedSamplers.Load())
	p.panickedMu.Unlock()

	// Re-seed dead exitedSamplers and verify pruneExitedSamplers also prunes cleanly once activeSamplerWalkers == 0.
	p.panickedMu.Lock()
	for i := range uint64(70) {
		p.exitedSamplers[deadExitedBase+1000+i] = p.exitedSamplerSeq.Add(1)
	}
	p.hasExitedSamplers.Store(true)
	p.exitedSamplerPruneThreshold = 64
	p.panickedMu.Unlock()

	p.pruneExitedSamplers()
	p.panickedMu.Lock()
	assert.Empty(t, p.exitedSamplers, "pruneExitedSamplers must prune dead entries once activeSamplerWalkers == 0")
	assert.False(t, p.hasExitedSamplers.Load())
	assert.Equal(t, 64, p.exitedSamplerPruneThreshold)
	p.panickedMu.Unlock()

	// Verify walker refcount stays balanced across checkSamplingGoroutineOrChildSlow and isDescendantOfSamplerSlot.
	p.samplingPressure.Store(true)
	p.samplingGID.Store(1)
	_, _, _ = p.checkSamplingGoroutineOrChildSlow()
	assert.Zero(t, p.activeSamplerWalkers.Load())

	var stacks samplerStacksCache
	assert.False(t, p.isDescendantOfSamplerSlot(10, 2, nil, nil, &stacks, samplerSlotSnap{}))
	assert.Zero(t, p.activeSamplerWalkers.Load())
}

func currentTestGoroutineID() uint64 {
	stack, bufPtr := captureCurrentGoroutineStack()
	gid, _ := parseStackGoroutineAndParentID(stack)
	releaseCurrentGoroutineStack(bufPtr)
	return gid
}

func waitUntilGoroutineExited(targetGID uint64) bool {
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		allStacks, bufPtr := captureAllGoroutineStacks()
		_, _, _, found := findGoroutineBlockByID(allStacks, targetGID)
		releaseAllGoroutineStacks(bufPtr)
		if !found {
			return true
		}
		runtime.Gosched()
	}
	return false
}

func waitUntilEvictSlowWaiters(p *pressureState) bool {
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if p.evictSlowWaiters.Load() > 0 {
			return true
		}
		runtime.Gosched()
	}
	return false
}

func rotateEvictRingsPastPrev(t *testing.T, c Cache[int], mc *mapCache[int], detTag unsafe.Pointer) {
	t.Helper()
	_, err := c.Put("rot_key", 0)
	require.NoError(t, err)
	for batch := range 3 {
		done := make(chan struct{})
		go func() { close(done) }()
		<-done
		for i := range evictLabelRingSize + 8 {
			require.NoError(t, c.Replace("rot_key", batch*2000+i+1))
		}
	}
	curRing := mc.evictLabelRing.Load()
	prevRing := mc.prevEvictLabelRing.Load()
	require.NotNil(t, curRing)
	require.NotNil(t, prevRing)
	require.False(t, slices.Contains(curRing[:], detTag), "detTag must have rotated out of current evictLabelRing")
	require.False(t, slices.Contains(prevRing[:], detTag), "detTag must have rotated out of prevEvictLabelRing")
	require.True(t, mc.isEvictRingTag(detTag), "globalEvictTags coordID lookup must still recognize detTag after >2048 rotations")
}

func runExactModeDetachedOnEvictCase(t *testing.T, rotateRings, clearDetLabel bool) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]

	detReady := make(chan unsafe.Pointer, 1)
	startMid := make(chan struct{})
	releaseDet := make(chan struct{})
	inHold2 := make(chan struct{})
	grandStarted := make(chan struct{})
	grandDone := make(chan struct{})
	var hold2Active atomic.Bool
	var grandEvictCount atomic.Int32
	var grandRanDuringHold2 atomic.Bool
	var grandReturnedBeforeHold2Exit atomic.Bool

	myOnEvict := func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		switch k {
		case "k1":
			go func() {
				detReady <- runtimeGetProfLabel()
				<-startMid
				if clearDetLabel {
					pprof.Do(context.Background(), pprof.Labels("det", "cleared"), func(context.Context) {
						midGIDCh := make(chan uint64, 1)
						go func() {
							midGIDCh <- currentTestGoroutineID()
							go func() {
								midGID := <-midGIDCh
								assert.True(t, waitUntilGoroutineExited(midGID))
								close(grandStarted)
								_, ok := c.Delete("k_grand")
								assert.True(t, ok)
								if hold2Active.Load() {
									grandReturnedBeforeHold2Exit.Store(true)
								}
								close(grandDone)
							}()
						}()
						<-releaseDet
					})
					return
				}
				midGIDCh := make(chan uint64, 1)
				go func() {
					midGIDCh <- currentTestGoroutineID()
					go func() {
						midGID := <-midGIDCh
						assert.True(t, waitUntilGoroutineExited(midGID))
						close(grandStarted)
						_, ok := c.Delete("k_grand")
						assert.True(t, ok)
						if hold2Active.Load() {
							grandReturnedBeforeHold2Exit.Store(true)
						}
						close(grandDone)
					}()
				}()
				<-releaseDet
			}()
		case "k2":
			hold2Active.Store(true)
			defer hold2Active.Store(false)
			close(inHold2)
			<-grandStarted
			assert.True(t, waitUntilEvictSlowWaiters(&mc.pressureState))
			panic("hold2 intentional panic")
		case "k_grand":
			if hold2Active.Load() {
				grandRanDuringHold2.Store(true)
			}
			grandEvictCount.Add(1)
		}
	}

	c = NewMapCache[int](64, WithOnEvictEntry(myOnEvict))
	mc = c.(*mapCache[int])
	for _, k := range []string{"k1", "k2", "k_grand"} {
		_, err := c.Put(k, 1)
		require.NoError(t, err)
	}

	// Hold #1 (exact-mode Delete) spawns detached G_det and exits.
	_, ok := c.Delete("k1")
	require.True(t, ok)
	detTag := <-detReady
	require.NotNil(t, detTag, "Hold #1 must install an evict ring tag inherited by G_det")

	if rotateRings {
		rotateEvictRingsPastPrev(t, c, mc, detTag)
	}

	// Hold #2 (exact-mode Delete) starts, blocks waiting for G_grand to serialize, then panics.
	hold2Done := make(chan struct{})
	go func() {
		defer close(hold2Done)
		assert.PanicsWithValue(t, "hold2 intentional panic", func() {
			_, _ = c.Delete("k2")
		})
	}()
	<-inHold2
	close(startMid)

	<-hold2Done
	<-grandDone
	close(releaseDet)

	assert.False(t, grandReturnedBeforeHold2Exit.Load(),
		"detached G_grand must serialize behind Hold #2 rather than enqueuing onto Hold #2's pending queue")
	assert.False(t, grandRanDuringHold2.Load(),
		"detached G_grand callback must not overlap with Hold #2")
	assert.Equal(t, int32(1), grandEvictCount.Load(),
		"detached G_grand callback must still be delivered and not dropped when Hold #2 panics")
}

func TestPressure_OnEvictExactModeDetachedDescendantHardening(t *testing.T) {
	t.Run("ExactModeDetachedGrandchildSerializesAndSurvivesHolderPanic", func(t *testing.T) {
		runExactModeDetachedOnEvictCase(t, false, false)
	})

	t.Run("ExactModeDetachedGrandchildRejectedAfter2048RingRotations", func(t *testing.T) {
		runExactModeDetachedOnEvictCase(t, true, false)
	})

	t.Run("ExactModeDetachedLiveClosureOwnerWithClearedLabelRejected", func(t *testing.T) {
		runExactModeDetachedOnEvictCase(t, false, true)
	})

	t.Run("DetachedGoroutineWithRetiredRingTagBecomingHold2DoesNotDeadlock", func(t *testing.T) {
		var c Cache[int]
		detReady := make(chan struct{})
		hold1Done := make(chan struct{})
		detDone := make(chan struct{})
		var evictKeys []string
		var mu sync.Mutex

		c = NewMapCache[int](16, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
			if r != EvictionReasonDeleted {
				return
			}
			mu.Lock()
			evictKeys = append(evictKeys, k)
			mu.Unlock()
			switch k {
			case "k1":
				go func() {
					defer close(detDone)
					close(detReady)
					<-hold1Done
					// G_det still carries Hold #1's retired ring tag when it becomes Hold #2.
					_, ok := c.Delete("k2")
					assert.True(t, ok)
				}()
			case "k2":
				// Synchronous genuine child inside Hold #2 must enqueue and not deadlock.
				childDone := make(chan struct{})
				go func() {
					defer close(childDone)
					_, ok := c.Delete("k_child2")
					assert.True(t, ok)
				}()
				<-childDone
			}
		}))
		for _, k := range []string{"k1", "k2", "k_child2"} {
			_, err := c.Put(k, 1)
			require.NoError(t, err)
		}

		_, ok := c.Delete("k1")
		require.True(t, ok)
		<-detReady
		close(hold1Done)
		<-detDone

		mu.Lock()
		got := append([]string(nil), evictKeys...)
		mu.Unlock()
		assert.ElementsMatch(t, []string{"k1", "k2", "k_child2"}, got)
	})
}

func runConcurrentSamplerExitedIntermediateTriggerA(t *testing.T, useCustomLabels bool) {
	t.Helper()
	var c PressureAwareCache[int]
	var armed atomic.Bool
	var roleSeq atomic.Int32
	g2InPressure := make(chan struct{})
	releaseG2 := make(chan struct{})
	g1Done := make(chan struct{})

	pressureFn := func() float64 {
		if !armed.Load() {
			return 0.10
		}
		role := roleSeq.Add(1)
		if role == 1 {
			// Primary sampler G2: blocks with stale Tier 2 pressure 0.95.
			close(g2InPressure)
			<-releaseG2
			return 0.95
		}
		if role == 2 {
			// Fallback sampler G1: spawns G_mid [exited] -> G_grand which reclaims "k0".
			grandDone := make(chan struct{})
			midGIDCh := make(chan uint64, 1)
			go func() {
				midGIDCh <- currentTestGoroutineID()
				go func() {
					defer close(grandDone)
					midGID := <-midGIDCh
					assert.True(t, waitUntilGoroutineExited(midGID))
					_, ok := c.Delete("k0")
					assert.True(t, ok)
				}()
			}()
			<-grandDone
			return 0.10
		}
		return 0.10
	}

	c = NewMapCache[int](100,
		WithInvariantChecking(true),
		WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
		WithPressureFunc(pressureFn),
		WithCompactionThreshold(0.75),
		WithEvictionThreshold(0.90),
		WithEvictionRetentionRatio(0.50),
	).(PressureAwareCache[int])

	for i := range 8 {
		_, err := c.Put(fmt.Sprintf("k%d", i), 10)
		require.NoError(t, err)
	}
	armed.Store(true)

	runWithOptLabel := func(labelVal string, fn func()) {
		if useCustomLabels {
			pprof.Do(context.Background(), pprof.Labels("req", labelVal), func(context.Context) {
				fn()
			})
			return
		}
		fn()
	}

	g2Done := make(chan struct{})
	go func() {
		defer close(g2Done)
		runWithOptLabel("g2", func() {
			_, err := c.Put("p_g2", 10)
			assert.NoError(t, err)
		})
	}()
	<-g2InPressure

	go func() {
		defer close(g1Done)
		runWithOptLabel("g1", func() {
			_, err := c.Put("p_g1", 0)
			assert.NoError(t, err)
		})
	}()
	<-g1Done

	close(releaseG2)
	<-g2Done

	st := c.Stats()
	assert.Zero(t, st.EvictionsPressure, "G2 must not falsely pass isSoleReentrantReclaimer and run spurious Tier 2 shedding")
	assert.Zero(t, st.PressureShedsInline)
	for i := 1; i < 8; i++ {
		_, exists := c.Peek(fmt.Sprintf("k%d", i))
		assert.Truef(t, exists, "seeded key k%d must survive (no spurious Tier 2 shed)", i)
	}
}

func TestPressure_ConcurrentSamplerExitedIntermediateNoStaleShedding(t *testing.T) {
	t.Run("Unlabeled", func(t *testing.T) {
		runConcurrentSamplerExitedIntermediateTriggerA(t, false)
	})

	t.Run("CustomUserPprofLabels", func(t *testing.T) {
		runConcurrentSamplerExitedIntermediateTriggerA(t, true)
	})
}

func runDetachedGrandchildExitedSamplerTriggerB(t *testing.T, useCustomLabels, rotateRings bool) {
	t.Helper()
	var c PressureAwareCache[int]
	var mc *mapCache[int]
	var armed atomic.Bool
	var roleSeq atomic.Int32
	var grandPressureCalls atomic.Int32
	g2InPressure := make(chan struct{})
	releaseG2 := make(chan struct{})
	startGrandEval := make(chan struct{})
	grandReady := make(chan unsafe.Pointer, 1)
	grandDone := make(chan []int, 1)
	releaseDet := make(chan struct{})

	pressureFn := func() float64 {
		if !armed.Load() {
			return 0.10
		}
		role := roleSeq.Add(1)
		switch role {
		case 1:
			// Primary sampler G2 stays active throughout G_grand's EvaluateMemoryPressure().
			close(g2InPressure)
			<-releaseG2
			return 0.10
		case 2:
			// Fallback sampler G1 spawns detached lineage and exits normally.
			if useCustomLabels {
				detStarted := make(chan struct{})
				go func() {
					close(detStarted)
					midGIDCh := make(chan uint64, 1)
					go func() {
						midGIDCh <- currentTestGoroutineID()
						go func() {
							midGID := <-midGIDCh
							assert.True(t, waitUntilGoroutineExited(midGID))
							grandReady <- runtimeGetProfLabel()
							<-startGrandEval
							grandDone <- c.EvaluateMemoryPressure()
						}()
					}()
					<-releaseDet
				}()
				<-detStarted
				<-grandReady
			} else {
				midGIDCh := make(chan uint64, 1)
				go func() {
					midGIDCh <- currentTestGoroutineID()
					go func() {
						midGID := <-midGIDCh
						assert.True(t, waitUntilGoroutineExited(midGID))
						grandReady <- runtimeGetProfLabel()
						<-startGrandEval
						grandDone <- c.EvaluateMemoryPressure()
					}()
				}()
			}
			return 0.10
		default:
			grandPressureCalls.Add(1)
			return 0.95
		}
	}

	c = NewMapCache[int](100,
		WithInvariantChecking(true),
		WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
		WithPressureFunc(pressureFn),
		WithCompactionThreshold(0.75),
		WithEvictionThreshold(0.90),
		WithEvictionRetentionRatio(0.50),
	).(PressureAwareCache[int])
	mc = c.(*mapCache[int])

	for i := range 8 {
		_, err := c.Put(fmt.Sprintf("k%d", i), 10)
		require.NoError(t, err)
	}
	armed.Store(true)

	runWithOptLabel := func(labelVal string, fn func()) {
		if useCustomLabels {
			pprof.Do(context.Background(), pprof.Labels("req", labelVal), func(context.Context) {
				fn()
			})
			return
		}
		fn()
	}

	g2Done := make(chan struct{})
	go func() {
		defer close(g2Done)
		runWithOptLabel("g2", func() {
			_, err := c.Put("p_g2", 0)
			assert.NoError(t, err)
		})
	}()
	<-g2InPressure

	g1Done := make(chan struct{})
	go func() {
		defer close(g1Done)
		runWithOptLabel("g1", func() {
			_, err := c.Put("p_g1", 0)
			assert.NoError(t, err)
		})
	}()
	<-g1Done

	var grandTag unsafe.Pointer
	if !useCustomLabels {
		grandTag = <-grandReady
		require.NotNil(t, grandTag, "unlabeled G_grand must inherit G1's sampler ring tag")
		assert.False(t, isAnyEvictRingTag(grandTag), "sampler ring tag must stay isolated from globalEvictTags")
		assert.True(t, mc.isSamplerRingTag(grandTag))
	}

	if rotateRings {
		// Force many fallback tag allocations/retirements while G2 stays active and verify
		// grandTag stays recognized via globalSamplerTags coordID and is never reused.
		armed.Store(false)
		for range 2*evictLabelRingSize + 32 {
			require.NoError(t, c.Replace("k0", 10))
		}
		armed.Store(true)
		require.NotEqual(t, grandTag, mc.fallbackReusableTag)
		require.NotEqual(t, grandTag, mc.primaryReusableTag)
		require.True(t, mc.isSamplerRingTag(grandTag),
			"globalSamplerTags coordID lookup must still recognize retired sampler tag after >2048 invocations")
	}

	close(startGrandEval)
	evicted := <-grandDone
	close(releaseG2)
	close(releaseDet)
	<-g2Done

	assert.GreaterOrEqual(t, grandPressureCalls.Load(), int32(1),
		"detached G_grand from exited G1 must invoke PressureFunc rather than receiving 0.0")
	assert.NotEmpty(t, evicted, "detached G_grand EvaluateMemoryPressure must shed entries at 0.95 pressure")
	assert.Equal(t, uint64(1), c.Stats().PressureShedsExplicit)
	assert.LessOrEqual(t, c.Stats().CurrentSize, uint64(50))
}

func TestPressure_DetachedGrandchildOfExitedSamplerEvaluatesPressure(t *testing.T) {
	t.Run("Unlabeled", func(t *testing.T) {
		runDetachedGrandchildExitedSamplerTriggerB(t, false, false)
	})

	t.Run("UnlabeledAfterSamplerRingRotation", func(t *testing.T) {
		runDetachedGrandchildExitedSamplerTriggerB(t, false, true)
	})

	t.Run("CustomUserPprofLabelsLiveParent", func(t *testing.T) {
		runDetachedGrandchildExitedSamplerTriggerB(t, true, false)
	})

	t.Run("CustomUserPprofLabelsExitedIntermediateAfterPeerExit", func(t *testing.T) {
		runDetachedGrandchildExitedSamplerCustomLabelsAfterPeerExit(t, false)
	})

	t.Run("CustomUserPprofLabelsExitedIntermediateUnderSubsequentSampler", func(t *testing.T) {
		runDetachedGrandchildExitedSamplerCustomLabelsAfterPeerExit(t, true)
	})

	t.Run("ConcurrentUnlabeledSamplerAwaitingTaggedGrandchildUnaffectedByUntaggedExit", func(t *testing.T) {
		runConcurrentUnlabeledSamplerTaggedGrandchildUnaffected(t)
	})

	t.Run("PeerSamplerAwaitingOrphanGrandchildNoDeadlock", func(t *testing.T) {
		t.Run("BothUnderUserPprofLabels", func(t *testing.T) {
			runPeerSamplerOrphanGrandchildNoDeadlock(t, peerTriggerBothPprofLabels)
		})

		t.Run("BothInsideOtherCacheOnEvict", func(t *testing.T) {
			runPeerSamplerOrphanGrandchildNoDeadlock(t, peerTriggerBothOtherCacheOnEvict)
		})

		t.Run("UnlabeledPeerWithGrandchildUserPprofLabel", func(t *testing.T) {
			runPeerSamplerOrphanGrandchildNoDeadlock(t, peerTriggerGrandchildPprofLabel)
		})
	})

	t.Run("UnlabeledConcurrentExitGrandchildOverridesLabel", func(t *testing.T) {
		t.Run("LiveMidAtG1Exit", func(t *testing.T) {
			runUnlabeledExitedSamplerGrandchildOverridesLabel(t, false)
		})

		t.Run("LiveDetAtG1Exit", func(t *testing.T) {
			runUnlabeledExitedSamplerGrandchildOverridesLabel(t, true)
		})
	})
}

func runOnEvictOuterClosureHelperCase(t *testing.T, holderUserLabel, grandClearLabel, liveBgInMidClosure bool) {
	t.Helper()
	var c Cache[int]
	var mu sync.Mutex
	var evictedKeys []string
	bgReady := make(chan struct{})
	releaseBg := make(chan struct{})
	bgDone := make(chan struct{})

	// G_outer (test goroutine, live at startSnap) defines both spawnViaMid (func1 -> G_mid func1.1)
	// and onEvict (func2 -> G_grand func2.1).
	spawnViaMid := func(parkBeforeExit bool, fn func()) {
		midGIDCh := make(chan uint64, 1)
		go func() {
			if parkBeforeExit {
				defer close(bgDone)
				close(bgReady)
				<-releaseBg
				return
			}
			midGIDCh <- currentTestGoroutineID()
			go func() {
				midGID := <-midGIDCh
				assert.True(t, waitUntilGoroutineExited(midGID))
				fn()
			}()
		}()
	}

	onEvict := func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		mu.Lock()
		evictedKeys = append(evictedKeys, k)
		mu.Unlock()
		if k != "k1" {
			return
		}
		grandDone := make(chan struct{})
		spawnViaMid(false, func() {
			defer close(grandDone)
			if grandClearLabel {
				pprof.SetGoroutineLabels(context.Background())
			}
			_, ok := c.Delete("k2")
			assert.True(t, ok)
		})
		<-grandDone
	}

	c = NewMapCache[int](16, WithOnEvictEntry(onEvict))
	for _, k := range []string{"k1", "k2"} {
		_, err := c.Put(k, 1)
		require.NoError(t, err)
	}

	if liveBgInMidClosure {
		spawnViaMid(true, nil)
		<-bgReady
		defer func() {
			close(releaseBg)
			<-bgDone
		}()
	}

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		if holderUserLabel {
			pprof.Do(context.Background(), pprof.Labels("req", "holder"), func(context.Context) {
				_, ok := c.Delete("k1")
				assert.True(t, ok)
			})
			return
		}
		_, ok := c.Delete("k1")
		assert.True(t, ok)
	}()

	select {
	case <-holderDone:
	case <-time.After(5 * time.Second):
		require.FailNow(t, "deadlock waiting for holder OnEvict awaited grandchild via outer closure helper")
	}

	mu.Lock()
	got := append([]string(nil), evictedKeys...)
	mu.Unlock()
	assert.ElementsMatch(t, []string{"k1", "k2"}, got)
}

func TestPressure_OnEvictExactModeOuterClosureHelperNoDeadlock(t *testing.T) {
	t.Run("HolderUnderUserPprofLabel", func(t *testing.T) {
		runOnEvictOuterClosureHelperCase(t, true, false, false)
	})

	t.Run("GrandClearsPprofLabel", func(t *testing.T) {
		runOnEvictOuterClosureHelperCase(t, false, true, false)
	})

	t.Run("HolderUnderUserPprofLabelWithLiveBgInMidClosure", func(t *testing.T) {
		runOnEvictOuterClosureHelperCase(t, true, false, true)
	})

	t.Run("GrandClearsPprofLabelWithLiveBgInMidClosure", func(t *testing.T) {
		runOnEvictOuterClosureHelperCase(t, false, true, true)
	})
}

type peerDeadlockTriggerMode int

const (
	peerTriggerBothPprofLabels peerDeadlockTriggerMode = iota
	peerTriggerBothOtherCacheOnEvict
	peerTriggerGrandchildPprofLabel
)

func runSamplerWithTriggerMode(t *testing.T, mode peerDeadlockTriggerMode, label string, fn func()) error {
	t.Helper()
	switch mode {
	case peerTriggerBothPprofLabels:
		pprof.Do(context.Background(), pprof.Labels("req", label), func(context.Context) {
			fn()
		})
	case peerTriggerBothOtherCacheOnEvict:
		other := NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
			if r != EvictionReasonDeleted || k != "trigger" {
				return
			}
			assert.True(t, isAnyEvictRingTag(runtimeGetProfLabel()),
				"other cache OnEvict must install an evict ring tag without pprof.Do")
			fn()
		}))
		if _, err := other.Put("trigger", 1); err != nil {
			return err
		}
		_, ok := other.Delete("trigger")
		assert.True(t, ok)
	case peerTriggerGrandchildPprofLabel:
		if label == "g1" {
			pprof.Do(context.Background(), pprof.Labels("req", label), func(context.Context) {
				fn()
			})
			return nil
		}
		fn()
	}
	return nil
}

func runPeerSamplerOrphanGrandchildNoDeadlock(t *testing.T, mode peerDeadlockTriggerMode) {
	t.Helper()
	var c PressureAwareCache[int]
	var armed atomic.Bool
	var roleSeq atomic.Int32
	var reentrantCalls atomic.Int32
	var pfMu sync.Mutex
	g2InPressure := make(chan struct{})
	g1InPressure := make(chan struct{})
	releaseG1 := make(chan struct{})
	g1Done := make(chan struct{})
	g2GrandReady := make(chan struct{})
	startG2GrandEval := make(chan struct{})
	g2GrandEvicted := make(chan []int, 1)

	pressureFn := func() float64 {
		if !armed.Load() {
			return 0.10
		}
		switch roleSeq.Add(1) {
		case 1:
			pfMu.Lock()
			defer pfMu.Unlock()
			close(g2InPressure)
			<-g1InPressure
			midGIDCh := make(chan uint64, 1)
			go func() {
				midGIDCh <- currentTestGoroutineID()
				go func() {
					midGID := <-midGIDCh
					assert.True(t, waitUntilGoroutineExited(midGID))
					if mode == peerTriggerGrandchildPprofLabel {
						pprof.Do(context.Background(), pprof.Labels("grand", "g2"), func(context.Context) {
							close(g2GrandReady)
							<-startG2GrandEval
							g2GrandEvicted <- c.EvaluateMemoryPressure()
						})
						return
					}
					close(g2GrandReady)
					<-startG2GrandEval
					g2GrandEvicted <- c.EvaluateMemoryPressure()
				}()
			}()
			<-g2GrandReady
			close(releaseG1)
			<-g1Done
			close(startG2GrandEval)
			ev := <-g2GrandEvicted
			assert.Empty(t, ev, "G2's awaited orphan grandchild must skip re-entrant EvaluateMemoryPressure")
			return 0.10
		case 2:
			close(g1InPressure)
			<-releaseG1
			return 0.10
		default:
			reentrantCalls.Add(1)
			pfMu.Lock()
			defer pfMu.Unlock()
			return 0.95
		}
	}

	c = NewMapCache[int](100,
		WithInvariantChecking(true),
		WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
		WithPressureFunc(pressureFn),
		WithCompactionThreshold(0.75),
		WithEvictionThreshold(0.90),
		WithEvictionRetentionRatio(0.50),
	).(PressureAwareCache[int])

	for i := range 8 {
		_, err := c.Put(fmt.Sprintf("k%d", i), 10)
		require.NoError(t, err)
	}
	armed.Store(true)

	g2Done := make(chan struct{})
	go func() {
		defer close(g2Done)
		assert.NoError(t, runSamplerWithTriggerMode(t, mode, "g2", func() {
			_, err := c.Put("p_g2", 0)
			assert.NoError(t, err)
		}))
	}()
	<-g2InPressure

	go func() {
		defer close(g1Done)
		assert.NoError(t, runSamplerWithTriggerMode(t, mode, "g1", func() {
			_, err := c.Put("p_g1", 0)
			assert.NoError(t, err)
		}))
	}()

	select {
	case <-g2Done:
	case <-time.After(5 * time.Second):
		require.FailNow(t, "deadlock: concurrent untagged sampler exit poisoned peer sampler G2's orphan grandchild")
	}

	assert.Zero(t, reentrantCalls.Load(),
		"G2's awaited orphan grandchild must not invoke PressureFunc re-entrantly after concurrent untagged G1 exit")
	assert.Zero(t, c.Stats().PressureShedsExplicit)
}

func runDetachedGrandchildExitedSamplerCustomLabelsAfterPeerExit(t *testing.T, withSubsequentSampler bool) {
	t.Helper()
	var c PressureAwareCache[int]
	var armed atomic.Bool
	var roleSeq atomic.Int32
	var grandPressureCalls atomic.Int32
	g2InPressure := make(chan struct{})
	releaseG2 := make(chan struct{})
	g3InPressure := make(chan struct{})
	releaseG3 := make(chan struct{})
	grandReady := make(chan struct{})
	startGrandEval := make(chan struct{})
	grandDone := make(chan []int, 1)

	pressureFn := func() float64 {
		if !armed.Load() {
			return 0.10
		}
		switch roleSeq.Add(1) {
		case 1:
			close(g2InPressure)
			<-releaseG2
			return 0.10
		case 2:
			midGIDCh := make(chan uint64, 1)
			go func() {
				midGIDCh <- currentTestGoroutineID()
				go func() {
					midGID := <-midGIDCh
					assert.True(t, waitUntilGoroutineExited(midGID))
					close(grandReady)
					<-startGrandEval
					grandDone <- c.EvaluateMemoryPressure()
				}()
			}()
			<-grandReady
			return 0.10
		case 3:
			if withSubsequentSampler {
				close(g3InPressure)
				<-releaseG3
				return 0.10
			}
			grandPressureCalls.Add(1)
			return 0.95
		default:
			grandPressureCalls.Add(1)
			return 0.95
		}
	}

	c = NewMapCache[int](100,
		WithInvariantChecking(true),
		WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
		WithPressureFunc(pressureFn),
		WithCompactionThreshold(0.75),
		WithEvictionThreshold(0.90),
		WithEvictionRetentionRatio(0.50),
	).(PressureAwareCache[int])

	for i := range 8 {
		_, err := c.Put(fmt.Sprintf("k%d", i), 10)
		require.NoError(t, err)
	}
	armed.Store(true)

	g2Done := make(chan struct{})
	go func() {
		defer close(g2Done)
		pprof.Do(context.Background(), pprof.Labels("req", "g2"), func(context.Context) {
			_, err := c.Put("p_g2", 0)
			assert.NoError(t, err)
		})
	}()
	<-g2InPressure

	g1Done := make(chan struct{})
	go func() {
		defer close(g1Done)
		pprof.Do(context.Background(), pprof.Labels("req", "g1"), func(context.Context) {
			_, err := c.Put("p_g1", 0)
			assert.NoError(t, err)
		})
	}()
	<-g1Done

	// Once peer sampler G2 exits (and even while a subsequent sampler G3 starts after
	// G1_grand is already live), G1_grand must evaluate pressure and shed normally.
	close(releaseG2)
	<-g2Done

	var g3Done chan struct{}
	if withSubsequentSampler {
		g3Done = make(chan struct{})
		go func() {
			defer close(g3Done)
			pprof.Do(context.Background(), pprof.Labels("req", "g3"), func(context.Context) {
				_, err := c.Put("p_g3", 0)
				assert.NoError(t, err)
			})
		}()
		<-g3InPressure
	}

	close(startGrandEval)
	evicted := <-grandDone
	if withSubsequentSampler {
		close(releaseG3)
		<-g3Done
	}

	assert.GreaterOrEqual(t, grandPressureCalls.Load(), int32(1),
		"detached G1_grand must evaluate pressure after peer G2 exits")
	assert.NotEmpty(t, evicted, "detached G1_grand EvaluateMemoryPressure must shed entries at 0.95 pressure")
	assert.Equal(t, uint64(1), c.Stats().PressureShedsExplicit)
	assert.LessOrEqual(t, c.Stats().CurrentSize, uint64(50))
}

func runUnlabeledExitedSamplerGrandchildOverridesLabel(t *testing.T, liveDetAtG1Exit bool) {
	t.Helper()
	var c PressureAwareCache[int]
	var armed atomic.Bool
	var roleSeq atomic.Int32
	var grandPressureCalls atomic.Int32
	g2InPressure := make(chan struct{})
	releaseG2 := make(chan struct{})
	allowMidSpawn := make(chan struct{})
	releaseDet := make(chan struct{})
	detDone := make(chan struct{})
	grandReady := make(chan struct{})
	startGrandEval := make(chan struct{})
	grandDone := make(chan []int, 1)

	pressureFn := func() float64 {
		if !armed.Load() {
			return 0.10
		}
		switch roleSeq.Add(1) {
		case 1:
			close(g2InPressure)
			<-releaseG2
			return 0.10
		case 2:
			if !liveDetAtG1Exit {
				midStarted := make(chan struct{})
				go func() {
					midGID := currentTestGoroutineID()
					close(midStarted)
					<-allowMidSpawn
					go func() {
						assert.True(t, waitUntilGoroutineExited(midGID))
						pprof.Do(context.Background(), pprof.Labels("grand", "override"), func(context.Context) {
							close(grandReady)
							<-startGrandEval
							grandDone <- c.EvaluateMemoryPressure()
						})
					}()
				}()
				<-midStarted
				return 0.10
			}
			detStarted := make(chan struct{})
			go func() {
				defer close(detDone)
				close(detStarted)
				midGIDCh := make(chan uint64, 1)
				go func() {
					midGIDCh <- currentTestGoroutineID()
					go func() {
						midGID := <-midGIDCh
						assert.True(t, waitUntilGoroutineExited(midGID))
						pprof.Do(context.Background(), pprof.Labels("grand", "override"), func(context.Context) {
							close(grandReady)
							<-startGrandEval
							grandDone <- c.EvaluateMemoryPressure()
						})
					}()
				}()
				<-releaseDet
			}()
			<-detStarted
			<-grandReady
			return 0.10
		default:
			grandPressureCalls.Add(1)
			return 0.95
		}
	}

	c = NewMapCache[int](100,
		WithInvariantChecking(true),
		WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
		WithPressureFunc(pressureFn),
		WithCompactionThreshold(0.75),
		WithEvictionThreshold(0.90),
		WithEvictionRetentionRatio(0.50),
	).(PressureAwareCache[int])

	for i := range 8 {
		_, err := c.Put(fmt.Sprintf("k%d", i), 10)
		require.NoError(t, err)
	}
	armed.Store(true)

	g2Done := make(chan struct{})
	go func() {
		defer close(g2Done)
		_, err := c.Put("p_g2", 0)
		assert.NoError(t, err)
	}()
	<-g2InPressure

	g1Done := make(chan struct{})
	go func() {
		defer close(g1Done)
		_, err := c.Put("p_g1", 0)
		assert.NoError(t, err)
	}()
	<-g1Done

	if !liveDetAtG1Exit {
		close(allowMidSpawn)
		<-grandReady
	}
	close(startGrandEval)
	evicted := <-grandDone
	close(releaseG2)
	<-g2Done
	if liveDetAtG1Exit {
		close(releaseDet)
		<-detDone
	}

	assert.GreaterOrEqual(t, grandPressureCalls.Load(), int32(1),
		"detached G1_grand overriding retired ring tag must invoke PressureFunc rather than matching peer G2")
	assert.NotEmpty(t, evicted, "detached G1_grand EvaluateMemoryPressure must shed entries at 0.95 pressure")
	assert.Equal(t, uint64(1), c.Stats().PressureShedsExplicit)
	assert.LessOrEqual(t, c.Stats().CurrentSize, uint64(50))
}

func runConcurrentUnlabeledSamplerTaggedGrandchildUnaffected(t *testing.T) {
	t.Helper()
	var c PressureAwareCache[int]
	var armed atomic.Bool
	var roleSeq atomic.Int32
	var reentrantCalls atomic.Int32
	g2InPressure := make(chan struct{})
	g1InPressure := make(chan struct{})
	releaseG1 := make(chan struct{})
	g2GrandReady := make(chan struct{})
	startG2GrandEval := make(chan struct{})
	g2GrandEvicted := make(chan []int, 1)

	pressureFn := func() float64 {
		if !armed.Load() {
			return 0.10
		}
		switch roleSeq.Add(1) {
		case 1:
			// Unlabeled primary sampler G2 waits until untagged G1 has captured its startSnap,
			// then spawns G2_mid (exits) -> G2_grand (tagged with G2's sampler ring tag).
			close(g2InPressure)
			<-g1InPressure
			midGIDCh := make(chan uint64, 1)
			go func() {
				midGIDCh <- currentTestGoroutineID()
				go func() {
					midGID := <-midGIDCh
					assert.True(t, waitUntilGoroutineExited(midGID))
					close(g2GrandReady)
					<-startG2GrandEval
					g2GrandEvicted <- c.EvaluateMemoryPressure()
				}()
			}()
			<-g2GrandReady
			close(releaseG1)
			ev := <-g2GrandEvicted
			assert.Empty(t, ev, "G2's tagged grandchild must skip re-entrant EvaluateMemoryPressure")
			return 0.10
		case 2:
			// Untagged fallback sampler G1 exits concurrently while G2_grand is alive with dead G2_mid.
			close(g1InPressure)
			<-releaseG1
			return 0.10
		default:
			reentrantCalls.Add(1)
			return 0.95
		}
	}

	c = NewMapCache[int](100,
		WithInvariantChecking(true),
		WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
		WithPressureFunc(pressureFn),
		WithCompactionThreshold(0.75),
		WithEvictionThreshold(0.90),
		WithEvictionRetentionRatio(0.50),
	).(PressureAwareCache[int])

	for i := range 8 {
		_, err := c.Put(fmt.Sprintf("k%d", i), 10)
		require.NoError(t, err)
	}
	armed.Store(true)

	g2Done := make(chan struct{})
	go func() {
		defer close(g2Done)
		_, err := c.Put("p_g2", 0)
		assert.NoError(t, err)
	}()
	<-g2InPressure

	g1Done := make(chan struct{})
	go func() {
		defer close(g1Done)
		pprof.Do(context.Background(), pprof.Labels("req", "g1"), func(context.Context) {
			_, err := c.Put("p_g1", 0)
			assert.NoError(t, err)
		})
	}()
	<-g1Done

	close(startG2GrandEval)
	<-g2Done

	assert.Zero(t, reentrantCalls.Load(),
		"unlabeled G2's tagged grandchild must not invoke PressureFunc re-entrantly after concurrent untagged G1 exit")
	assert.Zero(t, c.Stats().PressureShedsExplicit)
}

func TestPressure_SamplerSlotTagAddrRejectsUnregisteredUserPprofLabel(t *testing.T) {
	var c PressureAwareCache[int]
	var mc *mapCache[int]
	var armed atomic.Bool
	var roleSeq atomic.Int32
	var evalPressureCalls atomic.Int32
	g2InPressure := make(chan struct{})
	releaseG2 := make(chan struct{})

	pressureFn := func() float64 {
		if !armed.Load() {
			return 0.10
		}
		if roleSeq.Add(1) == 1 {
			close(g2InPressure)
			<-releaseG2
			return 0.10
		}
		evalPressureCalls.Add(1)
		return 0.95
	}

	c = NewMapCache[int](100,
		WithInvariantChecking(true),
		WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
		WithPressureFunc(pressureFn),
		WithCompactionThreshold(0.75),
		WithEvictionThreshold(0.90),
		WithEvictionRetentionRatio(0.50),
	).(PressureAwareCache[int])
	mc = c.(*mapCache[int])

	for i := range 8 {
		_, err := c.Put(fmt.Sprintf("k%d", i), 10)
		require.NoError(t, err)
	}
	armed.Store(true)

	g2Done := make(chan struct{})
	go func() {
		defer close(g2Done)
		_, err := c.Put("p_g2", 0)
		assert.NoError(t, err)
	}()
	<-g2InPressure

	probeDone := make(chan struct{})
	var evicted []int
	// Spawn via an intermediate goroutine created after G2 started so probe's parentGID
	// is neither G2's parent nor live at G2's startSnap, isolating isSamplerRingTag gating.
	go func() {
		go func() {
			defer close(probeDone)
			pprof.Do(context.Background(), pprof.Labels("user", "reused-addr"), func(context.Context) {
				userLabel := runtimeGetProfLabel()
				if !assert.NotNil(t, userLabel) || !assert.False(t, mc.isSamplerRingTag(userLabel)) {
					return
				}

				// Simulate GC address reuse where primarySlotTag still holds the raw address
				// now backing an unrelated user pprof.Do labelMap.
				origTag := mc.primarySlotTag.Swap(uintptr(userLabel))
				defer mc.primarySlotTag.Store(origTag)

				sampling, _, _, _ := mc.checkSamplingGoroutineOrChildSlowDetailed()
				assert.False(t, sampling, "unregistered user pprof label must not match slotTagAddr")

				// Also simulate a stale globalSamplerTags entry whose weak pointer is dead (nil)
				// before its cleanup runs.
				addr := uintptr(userLabel)
				globalSamplerTagsMu.Lock()
				prevEntry, hadPrev := globalSamplerTags[addr]
				globalSamplerTags[addr] = samplerTagEntry{coordID: mc.coordID()}
				globalSamplerTagsMu.Unlock()
				defer func() {
					globalSamplerTagsMu.Lock()
					if hadPrev {
						globalSamplerTags[addr] = prevEntry
					} else {
						delete(globalSamplerTags, addr)
					}
					globalSamplerTagsMu.Unlock()
				}()

				assert.False(t, mc.isSamplerRingTag(userLabel), "dead weak-pointer entry must not validate as sampler ring tag")
				sampling, _, _, _ = mc.checkSamplingGoroutineOrChildSlowDetailed()
				assert.False(t, sampling, "stale dead-weak-pointer slotTagAddr must not match user pprof label")

				evicted = c.EvaluateMemoryPressure()
			})
		}()
	}()
	<-probeDone

	close(releaseG2)
	<-g2Done

	assert.GreaterOrEqual(t, evalPressureCalls.Load(), int32(1))
	assert.NotEmpty(t, evicted)
	assert.LessOrEqual(t, c.Stats().CurrentSize, uint64(50))
}

func TestPressure_PreHookPruneThresholdAndDekkerGuard(t *testing.T) {
	t.Run("CanPrunePreHookNowThreshold", func(t *testing.T) {
		var p pressureState
		assert.True(t, p.canPrunePreHookNow(false))

		p.activeSnapSamplers.Store(1)
		assert.False(t, p.canPrunePreHookNow(false), "must not prune while 1 sampler holds an existing snapshot")

		p.preHookSnapWaiters.Store(1)
		assert.True(t, p.canPrunePreHookNow(false), "sole sampler waiting/inside preHookMu must be allowed to prune")

		p.activeSnapSamplers.Store(2)
		assert.False(t, p.canPrunePreHookNow(false), "must not prune while another sampler already holds an existing snapshot")

		p.preHookSnapWaiters.Store(2)
		assert.True(t, p.canPrunePreHookNow(false), "multiple samplers all blocked on preHookMu (zero existing holders) may prune")
	})

	t.Run("ObservePreHookPrunesOnlyWhenSoleSampler", func(t *testing.T) {
		const deadGID = uint64(900001)

		for _, tc := range []struct {
			name             string
			activeSamplers   int32
			initialWaiters   int32
			holdsSamplerSnap bool
			wantPruned       bool
		}{
			{name: "SoleSamplerPrunes", activeSamplers: 1, initialWaiters: 0, holdsSamplerSnap: true, wantPruned: true},
			{name: "ConcurrentWaitingSamplersPrune", activeSamplers: 2, initialWaiters: 1, holdsSamplerSnap: true, wantPruned: true},
			{name: "ConcurrentSnapshotHolderRefusesPrune", activeSamplers: 2, initialWaiters: 0, holdsSamplerSnap: true, wantPruned: false},
			{name: "NonSamplerWithActiveHolderRefusesPrune", activeSamplers: 1, initialWaiters: 0, holdsSamplerSnap: false, wantPruned: false},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var p pressureState
				seedPrunablePreHookState(&p, deadGID)
				p.activeSnapSamplers.Store(tc.activeSamplers)
				p.preHookSnapWaiters.Store(tc.initialWaiters)

				snap, _ := p.observePreHookLiveGIDsWithSample(true, false, tc.holdsSamplerSnap, nil)
				assert.Greater(t, snap, uint64(1))
				assert.Equal(t, tc.activeSamplers, p.activeSnapSamplers.Load(),
					"observePreHookLiveGIDsWithSample must not mutate activeSnapSamplers")
				assert.Equal(t, tc.initialWaiters, p.preHookSnapWaiters.Load(),
					"observePreHookLiveGIDsWithSample must restore preHookSnapWaiters before returning")
				assert.Equal(t, !tc.wantPruned, p.wasLiveAtOrBeforeSnap(deadGID, 1))
			})
		}
	})

	t.Run("FastSnapAndSkipProbeRejectWhilePreHookPruning", func(t *testing.T) {
		var p pressureState
		snap, obsG := p.observePreHookLiveGIDsWithSample(false, false, false, nil)
		require.Positive(t, snap)
		p.primaryStartSnapSeq.Store(snap)
		if fastSnap, ok := captureGoidFastSnap(); ok {
			p.primaryGoidSnap = fastSnap
		}

		p.preHookPruning.Store(true)
		fastSnapSeq, fastG := p.tryFastPreHookSnap(false, nil)
		assert.Zero(t, fastSnapSeq, "tryFastPreHookSnap must reject while preHookPruning is true")
		assert.Zero(t, fastG)
		p.preHookSnapWaiters.Store(1)
		fastSnapSeq, fastG = p.tryFastPreHookSnap(true, nil)
		assert.Zero(t, fastSnapSeq, "tryFastPreHookSnap(holdsSamplerSnap=true) must reject while preHookPruning is true")
		assert.Zero(t, fastG)
		assert.Equal(t, int32(1), p.preHookSnapWaiters.Load(), "rejected tryFastPreHookSnap must keep waiter count intact")
		assert.False(t, p.canSkipPrimaryPreHookProbe(), "canSkipPrimaryPreHookProbe must reject while preHookPruning is true")

		p.preHookPruning.Store(false)
		if readGoroutinesCreated() == obsG {
			gotSnap, gotG := p.tryFastPreHookSnap(false, nil)
			assert.Equal(t, snap, gotSnap)
			assert.Equal(t, obsG, gotG)

			gotSnap, gotG = p.tryFastPreHookSnap(true, nil)
			assert.Equal(t, snap, gotSnap)
			assert.Equal(t, obsG, gotG)
			assert.Zero(t, p.preHookSnapWaiters.Load(), "successful tryFastPreHookSnap(holdsSamplerSnap=true) must transition waiter to holder")
		} else {
			p.preHookSnapWaiters.Store(0)
		}

		p.preHookSnapSeq.Add(1)
		assert.False(t, p.canSkipPrimaryPreHookProbe(), "canSkipPrimaryPreHookProbe must reject when preHookSnapSeq advanced")
	})

	t.Run("TrySkipPrimaryQuiescentSnapDekkerGuard", func(t *testing.T) {
		var p pressureState
		qSnap := goidFastSnap{quiescent: true, resizeTime: 1, activeCount: 1, goidgen: 100, goidSum: 50}
		p.primaryStartSnapSeq.Store(3)
		p.preHookSnapSeq.Store(3)
		p.primaryGoidSnap = qSnap

		p.preHookSnapWaiters.Store(1)
		p.preHookPruning.Store(true)
		assert.False(t, p.trySkipPrimaryQuiescentSnap(qSnap, true), "must reject while preHookPruning is true")
		assert.Equal(t, int32(1), p.preHookSnapWaiters.Load(), "rejected trySkipPrimaryQuiescentSnap must restore waiter count")

		p.preHookPruning.Store(false)
		assert.True(t, p.trySkipPrimaryQuiescentSnap(qSnap, true), "quiescent snap must succeed when preHookPruning is false and snapSeq matches")
		assert.Zero(t, p.preHookSnapWaiters.Load(), "successful trySkipPrimaryQuiescentSnap must transition waiter to holder")

		p.preHookSnapWaiters.Store(1)
		p.preHookSnapSeq.Store(4)
		assert.False(t, p.trySkipPrimaryQuiescentSnap(qSnap, true), "must reject when preHookSnapSeq advanced")
		assert.Equal(t, int32(1), p.preHookSnapWaiters.Load())
	})
}

func waitForGoroutineBlockedInPreHookObserve(t *testing.T) {
	t.Helper()
	require.Eventually(t, func() bool {
		allStacks, bufPtr := captureAllGoroutineStacks()
		defer releaseAllGoroutineStacks(bufPtr)
		for rem := allStacks; len(rem) > 0; {
			var blk []byte
			blk, rem = nextGoroutineBlock(rem)
			if bytes.Contains(blk, []byte("observePreHookLiveGIDsWithWaiter")) &&
				(bytes.Contains(blk, []byte("Mutex")) || bytes.Contains(blk, []byte("semacquire"))) {
				return true
			}
		}
		return false
	}, 3*time.Second, time.Millisecond, "timed out waiting for sampler to block on preHookMu inside observePreHookLiveGIDsWithWaiter")
}

func newCustomSamplerTestState(fn func() float64) *pressureState {
	return &pressureState{
		options: Options{
			PressureFunc:           fn,
			hasCustomPressureFunc:  true,
			CompactionThreshold:    0.75,
			EvictionThreshold:      0.90,
			EvictionRetentionRatio: 0.50,
		},
	}
}

func runSamplerSlotMode(p *pressureState, slotKind int, slowPrimary bool) pressureSample {
	switch slotKind {
	case samplerSlotPrimary:
		p.samplingPressure.Store(true)
		if slowPrimary {
			gid, parentGID := p.ensureSamplingGID(0, 0)
			return p.sampleWithSlot(p, gid, parentGID, true)
		}
		return p.sampleWithSlot(p, 0, 0, true)
	case samplerSlotFallback:
		p.fallbackSampling.Store(true)
		return p.sampleWithFallbackSlot(p, 0, 0)
	default:
		return p.sampleWithOverflowSlot(p, 0, 0)
	}
}

func assertSamplerSlotIdle(t *testing.T, p *pressureState, slotKind int) {
	t.Helper()
	assert.Zero(t, p.activeSnapSamplers.Load(), "activeSnapSamplers must return to 0 after slot exit")
	assert.Zero(t, p.preHookSnapWaiters.Load(), "preHookSnapWaiters must return to 0 after slot exit")
	switch slotKind {
	case samplerSlotPrimary:
		assert.False(t, p.samplingPressure.Load(), "samplingPressure must be cleared after primary slot exit")
	case samplerSlotFallback:
		assert.False(t, p.fallbackSampling.Load(), "fallbackSampling must be cleared after fallback slot exit")
	default:
		assert.Zero(t, p.overflowSamplingCount.Load(), "overflowSamplingCount must return to 0 after overflow slot exit")
	}
}

func TestPressure_SamplerSlotsHoldActiveSnapBeforePrepareAndCleanupOnPanic(t *testing.T) {
	modes := []struct {
		name        string
		slotKind    int
		slowPrimary bool
	}{
		{name: "PrimaryFast", slotKind: samplerSlotPrimary, slowPrimary: false},
		{name: "PrimarySlow", slotKind: samplerSlotPrimary, slowPrimary: true},
		{name: "Fallback", slotKind: samplerSlotFallback},
		{name: "Overflow", slotKind: samplerSlotOverflow},
	}
	for _, mode := range modes {
		for _, shouldPanic := range []bool{false, true} {
			suffix := "Normal"
			if shouldPanic {
				suffix = "Panic"
			}
			t.Run(mode.name+"/"+suffix, func(t *testing.T) {
				p := newCustomSamplerTestState(func() float64 {
					if shouldPanic {
						panic("boom")
					}
					return 0.10
				})
				p.preHookMu.Lock()

				done := make(chan struct{})
				var recovered any
				go func() {
					defer close(done)
					defer func() {
						recovered = recover()
					}()
					_ = runSamplerSlotMode(p, mode.slotKind, mode.slowPrimary)
				}()

				waitForGoroutineBlockedInPreHookObserve(t)
				assert.Equal(t, int32(1), p.activeSnapSamplers.Load(),
					"activeSnapSamplers must be incremented strictly before preHook snapshot capture")
				assert.Equal(t, int32(1), p.preHookSnapWaiters.Load(),
					"preHookSnapWaiters must count sampler blocked on preHookMu")
				p.preHookMu.Unlock()

				<-done
				if shouldPanic {
					assert.Equal(t, "boom", recovered)
				} else {
					assert.Nil(t, recovered)
				}
				assertSamplerSlotIdle(t, p, mode.slotKind)
			})
		}
	}
}

func readActiveSlotEpochs(p *pressureState, slotKind int) (panicEpoch, exitedSeq uint64, ok bool) {
	switch slotKind {
	case samplerSlotPrimary:
		return p.primaryStartPanicEpoch.Load(), p.primaryStartExitedSeq.Load(), true
	case samplerSlotFallback:
		return p.fallbackStartPanicEpoch.Load(), p.fallbackStartExitedSeq.Load(), true
	default:
		p.overflowSamplingGIDs.Range(func(_, v any) bool {
			info := extractOverflowSamplerInfo(v)
			panicEpoch = info.startPanicEpoch
			exitedSeq = info.startExitedSeq
			ok = true
			return false
		})
		return panicEpoch, exitedSeq, ok
	}
}

func simulateSlotReentrantReclaim(p *pressureState, slotKind int) {
	p.reclaimEpoch.Add(1)
	switch slotKind {
	case samplerSlotPrimary:
		p.samplingReentrantReclaimCount.Add(1)
	case samplerSlotFallback:
		p.fallbackReentrantReclaimCount.Add(1)
	default:
		gid, _ := p.ensureSamplingGID(0, 0)
		p.reentrantReclaimGIDs.Store(gid, uint64(1))
		p.reentrantReclaimCount.Add(1)
	}
}

func runSamplerEpochOrderingCase(t *testing.T, slotKind int, slowPrimary, advanceEpochs bool) {
	t.Helper()
	const (
		initPanicEpoch   = uint64(10)
		initExitedSeq    = uint64(20)
		initReclaimEpoch = uint64(5)
	)
	var observedPanicEpoch, observedExitedSeq atomic.Uint64
	var observedOK atomic.Bool

	var p *pressureState
	p = newCustomSamplerTestState(func() float64 {
		pe, es, ok := readActiveSlotEpochs(p, slotKind)
		observedPanicEpoch.Store(pe)
		observedExitedSeq.Store(es)
		observedOK.Store(ok)
		simulateSlotReentrantReclaim(p, slotKind)
		return 0.95
	})
	p.panickedSamplerEpoch.Store(initPanicEpoch)
	p.exitedSamplerSeq.Store(initExitedSeq)
	p.reclaimEpoch.Store(initReclaimEpoch)
	p.preHookMu.Lock()

	done := make(chan pressureSample, 1)
	go func() {
		done <- runSamplerSlotMode(p, slotKind, slowPrimary)
	}()

	waitForGoroutineBlockedInPreHookObserve(t)
	assert.Equal(t, int32(1), p.activeSnapSamplers.Load())
	if advanceEpochs {
		p.panickedSamplerEpoch.Add(1)
		p.exitedSamplerSeq.Add(1)
	}
	p.preHookMu.Unlock()

	sample := <-done
	require.True(t, observedOK.Load(), "slot must publish start epochs before PressureFunc runs")
	assert.Equal(t, initPanicEpoch, observedPanicEpoch.Load(),
		"startPanicEpoch must be captured strictly before preHook snapshot")
	assert.Equal(t, initExitedSeq, observedExitedSeq.Load(),
		"startExitedSeq must be captured strictly before preHook snapshot")
	assertSamplerSlotIdle(t, p, slotKind)

	if advanceEpochs {
		assert.Equal(t, initReclaimEpoch, sample.epoch,
			"panickedSamplerEpoch advance after startPanicEpoch capture must disable noPeerPanic fast-forward")
		assert.NotEqual(t, initReclaimEpoch+1, p.cachedPressureEpoch.Load(),
			"stale Tier 2 pressure must not be cached at the new epoch when a peer panicked after startPanicEpoch")
		assert.True(t, p.pressureNeedsRefresh.Load())
		return
	}
	assert.Equal(t, initReclaimEpoch+1, sample.epoch,
		"positive control: sole reentrant reclaimer must fast-forward when panickedSamplerEpoch did not advance")
	assert.Equal(t, initReclaimEpoch+1, p.cachedPressureEpoch.Load())
	assert.False(t, p.pressureNeedsRefresh.Load())
}

func TestPressure_SamplerLineageCapturesEpochsBeforeSnapshot(t *testing.T) {
	modes := []struct {
		name        string
		slotKind    int
		slowPrimary bool
	}{
		{name: "PrimaryFast", slotKind: samplerSlotPrimary, slowPrimary: false},
		{name: "PrimarySlow", slotKind: samplerSlotPrimary, slowPrimary: true},
		{name: "Fallback", slotKind: samplerSlotFallback},
		{name: "Overflow", slotKind: samplerSlotOverflow},
	}
	for _, mode := range modes {
		t.Run(mode.name+"/PeerEpochAdvancesBeforeInvoke", func(t *testing.T) {
			runSamplerEpochOrderingCase(t, mode.slotKind, mode.slowPrimary, true)
		})
		t.Run(mode.name+"/NoPeerEpochAdvance", func(t *testing.T) {
			runSamplerEpochOrderingCase(t, mode.slotKind, mode.slowPrimary, false)
		})
	}

	t.Run("DeadParentFallbackAmbiguousWhenExitedSeqAdvancesAfterPrepare", func(t *testing.T) {
		const (
			samplerGID    = uint64(7000)
			deadParentGID = uint64(7001)
			childGID      = uint64(7002)
		)
		synthAllStacks := []byte(
			"goroutine 7000 [running]:\n" +
				"example.com/pkg.measureHelper()\n" +
				"\t/src/m.go:20 +0x10\n" +
				"example.com/pkg.measure()\n" +
				"\t/src/m.go:10 +0x10\n" +
				"github.com/google/go-lru.(*pressureState).invokeAndStorePressure(0xc0001)\n" +
				"\t/src/pressure.go:4510 +0x20\n" +
				"created by example.com/pkg.root in goroutine 1\n" +
				"\t/src/main.go:5 +0x10\n",
		)
		childStack := []byte(
			"goroutine 7002 [running]:\n" +
				"example.com/pkg.grandchild()\n" +
				"\t/src/g.go:30 +0x10\n" +
				"created by example.com/pkg.measureHelper in goroutine 7001\n" +
				"\t/src/m.go:22 +0x10\n",
		)

		for _, tc := range []struct {
			name     string
			slotKind int
		}{
			{name: "Primary", slotKind: samplerSlotPrimary},
			{name: "Fallback", slotKind: samplerSlotFallback},
			{name: "Overflow", slotKind: samplerSlotOverflow},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var p pressureState
				p.exitedSamplerSeq.Store(30)
				p.activeSnapSamplers.Store(1)

				var primSlot, fbSlot samplerSlotSnap
				var hasPrimary, hasFallback bool
				switch tc.slotKind {
				case samplerSlotPrimary:
					_ = p.preparePrimarySamplerLineage(false)
					p.samplingGID.Store(samplerGID)
					seq := beginSampleSeq(&p.primarySampleSeq)
					primSlot = samplerSlotSnap{
						sGID:           samplerGID,
						panicEpoch:     p.primaryStartPanicEpoch.Load(),
						snapSeq:        p.primaryStartSnapSeq.Load(),
						startExitedSeq: p.primaryStartExitedSeq.Load(),
						sampleSeq:      seq,
						slot:           samplerSlotPrimary,
					}
					hasPrimary = true
				case samplerSlotFallback:
					pe, es, snapSeq, _ := p.prepareSamplerLineageWithSample(false, &p.fallbackGCreatedSample)
					p.fallbackGID.Store(samplerGID)
					seq := beginSampleSeq(&p.fallbackSampleSeq)
					fbSlot = samplerSlotSnap{
						sGID:           samplerGID,
						panicEpoch:     pe,
						snapSeq:        snapSeq,
						startExitedSeq: es,
						sampleSeq:      seq,
						slot:           samplerSlotFallback,
					}
					hasFallback = true
				default:
					pe, es, snapSeq := p.prepareSamplerLineage(false)
					seq := p.overflowSampleSeq.Add(1)
					p.overflowSamplingCount.Store(1)
					p.overflowSamplingGIDs.Store(samplerGID, overflowSamplerInfo{
						startPanicEpoch: pe,
						startSnapSeq:    snapSeq,
						startExitedSeq:  es,
						sampleSeq:       seq,
					})
				}

				stacks := samplerStacksCache{
					allStacks:   synthAllStacks,
					primarySeq:  p.primarySampleSeq.Load(),
					fallbackSeq: p.fallbackSampleSeq.Load(),
					overflowSeq: p.overflowSampleSeq.Load(),
				}
				// Positive control: exitedSamplerSeq unchanged -> dead-parent fallback is unambiguous.
				sampling, rootGID, amb := p.checkActiveSamplerSlotsStackWalk(
					childGID, deadParentGID, []byte("example.com/pkg.measureHelper"), childStack,
					&stacks, primSlot, hasPrimary, fbSlot, hasFallback,
				)
				require.True(t, sampling)
				assert.Equal(t, samplerGID, rootGID)
				assert.False(t, amb, "dead-parent fallback must be unambiguous when exitedSamplerSeq has not advanced")

				// Advance exitedSamplerSeq after prepare* captured startExitedSeq -> must mark ambiguous.
				p.exitedSamplerSeq.Add(1)
				sampling, rootGID, amb = p.checkActiveSamplerSlotsStackWalk(
					childGID, deadParentGID, []byte("example.com/pkg.measureHelper"), childStack,
					&stacks, primSlot, hasPrimary, fbSlot, hasFallback,
				)
				require.True(t, sampling)
				assert.Equal(t, samplerGID, rootGID)
				assert.True(t, amb, "dead-parent fallback must be ambiguous when exitedSamplerSeq advanced after prepare*")
			})
		}
	})
}

func waitTaintTestChan(t *testing.T, ch <-chan struct{}, timeout time.Duration, desc string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(timeout):
		require.FailNowf(t, "timed out", "timed out waiting for %s", desc)
	}
}

func waitTaintTestCond(t *testing.T, timeout time.Duration, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for !cond() {
		if time.Now().After(deadline) {
			require.FailNowf(t, "timed out", "timed out waiting for %s", desc)
		}
		runtime.Gosched()
		time.Sleep(time.Millisecond)
	}
}

func runFastEvictTagTaintPathA(t *testing.T, useGoexit bool) {
	t.Helper()
	g1InOuterDefer := make(chan struct{})
	startG1DeferDelete := make(chan struct{})
	defer closeChanOnce(startG1DeferDelete)
	g1Done := make(chan struct{})
	g2InCallback := make(chan struct{})
	allowG2Reentrant := make(chan struct{})
	defer closeChanOnce(allowG2Reentrant)
	g2Done := make(chan struct{})

	var (
		c                          Cache[int]
		mc                         *mapCache[int]
		g1Tag, g2Tag               atomic.Uint32
		g1HadFast, g2HadFast       atomic.Bool
		g1DeferDelivered           atomic.Bool
		g1SawDeliveredBeforeReturn atomic.Bool
		g2ReentrantDelivered       atomic.Bool
	)

	c = NewMapCache[int](16, WithOnEvictEntry(func(k string, _ int, _ EvictionReason) {
		switch k {
		case "g1-panic":
			tag, ok := mc.activeFastEvictTag()
			g1Tag.Store(tag)
			g1HadFast.Store(ok)
			if useGoexit {
				runtime.Goexit()
			}
			panic("evict-boom")
		case "g2-outer":
			tag, ok := mc.activeFastEvictTag()
			g2Tag.Store(tag)
			g2HadFast.Store(ok)
			close(g2InCallback)
			<-allowG2Reentrant
			_, _ = c.Delete("g2-reentrant")
		case "g2-reentrant":
			g2ReentrantDelivered.Store(true)
		case "g1-defer":
			g1DeferDelivered.Store(true)
		}
	}))
	mc = c.(*mapCache[int])

	for _, k := range []string{"g1-panic", "g1-defer", "g2-outer", "g2-reentrant"} {
		_, err := c.Put(k, 1)
		require.NoError(t, err)
	}

	go func() {
		defer close(g1Done)
		defer func() {
			if !useGoexit {
				_ = recover()
			}
			close(g1InOuterDefer)
			<-startG1DeferDelete
			_, _ = c.Delete("g1-defer")
			g1SawDeliveredBeforeReturn.Store(g1DeferDelivered.Load())
		}()
		_, _ = c.Delete("g1-panic")
	}()

	waitTaintTestChan(t, g1InOuterDefer, 5*time.Second, "G1 to enter outer defer")
	require.True(t, g1HadFast.Load(), "G1 must have used a fast evict tag")

	go func() {
		defer close(g2Done)
		_, _ = c.Delete("g2-outer")
	}()

	waitTaintTestChan(t, g2InCallback, 5*time.Second, "G2 to enter OnEvictEntry")
	require.True(t, g2HadFast.Load(), "G2 must acquire an untainted fast evict tag")
	require.NotEqual(t, g1Tag.Load(), g2Tag.Load(), "G2 must not reuse G1's live-tainted fast evict tag")

	close(startG1DeferDelete)
	waitTaintTestCond(t, 5*time.Second, "G1 to block on evictCallbackMu in outer defer", func() bool {
		select {
		case <-g1Done:
			require.FailNow(t, "G1 returned early from outer defer Delete without waiting for G2")
		default:
		}
		return mc.evictSlowWaiters.Load() > 0
	})

	close(allowG2Reentrant)
	waitTaintTestChan(t, g2Done, 5*time.Second, "G2 re-entrant Delete to finish without deadlock")
	waitTaintTestChan(t, g1Done, 5*time.Second, "G1 outer defer Delete to finish")

	assert.True(t, g2ReentrantDelivered.Load(), "G2 re-entrant OnEvict must run")
	assert.True(t, g1DeferDelivered.Load(), "G1 outer defer OnEvict must run")
	assert.True(t, g1SawDeliveredBeforeReturn.Load(), "G1 synchronous OnEvict must run before Delete returns")
}

func runFastEvictTagTaintPathB(t *testing.T, useGoexit bool) {
	t.Helper()
	g1InOuterDefer := make(chan struct{})
	releaseG1 := make(chan struct{})
	defer closeChanOnce(releaseG1)
	g1Done := make(chan struct{})
	g2InCallback := make(chan struct{})
	allowG2Reentrant := make(chan struct{})
	defer closeChanOnce(allowG2Reentrant)
	g2Done := make(chan struct{})
	g3Done := make(chan struct{})

	var (
		c                    Cache[int]
		mc                   *mapCache[int]
		g1Tag, g2Tag         atomic.Uint32
		g1HadFast, g2HadFast atomic.Bool
		g2ReentrantDelivered atomic.Bool
		g2ChildDelivered     atomic.Bool
		g3Delivered          atomic.Bool
	)

	c = NewMapCache[int](16, WithOnEvictEntry(func(k string, _ int, _ EvictionReason) {
		switch k {
		case "g1-panic":
			tag, ok := mc.activeFastEvictTag()
			g1Tag.Store(tag)
			g1HadFast.Store(ok)
			if useGoexit {
				runtime.Goexit()
			}
			panic("evict-boom")
		case "g2-outer":
			tag, ok := mc.activeFastEvictTag()
			g2Tag.Store(tag)
			g2HadFast.Store(ok)
			close(g2InCallback)
			<-allowG2Reentrant
			_, _ = c.Delete("g2-reentrant")
			childDone := make(chan struct{})
			go func() {
				defer close(childDone)
				_, _ = c.Delete("g2-child")
			}()
			<-childDone
		case "g2-reentrant":
			g2ReentrantDelivered.Store(true)
		case "g2-child":
			g2ChildDelivered.Store(true)
		case "g3-bystander":
			g3Delivered.Store(true)
		}
	}))
	mc = c.(*mapCache[int])

	for _, k := range []string{"g1-panic", "g2-outer", "g2-reentrant", "g2-child", "g3-bystander"} {
		_, err := c.Put(k, 1)
		require.NoError(t, err)
	}

	go func() {
		defer close(g1Done)
		defer func() {
			if !useGoexit {
				_ = recover()
			}
			close(g1InOuterDefer)
			<-releaseG1
		}()
		_, _ = c.Delete("g1-panic")
	}()

	waitTaintTestChan(t, g1InOuterDefer, 5*time.Second, "G1 to park in outer defer")
	require.True(t, g1HadFast.Load(), "G1 must have used a fast evict tag")

	go func() {
		defer close(g2Done)
		_, _ = c.Delete("g2-outer")
	}()

	waitTaintTestChan(t, g2InCallback, 5*time.Second, "G2 to enter OnEvictEntry")
	require.True(t, g2HadFast.Load(), "G2 must acquire an untainted fast evict tag")
	require.NotEqual(t, g1Tag.Load(), g2Tag.Load(), "G2 must not reuse G1's live-tainted fast evict tag")

	go func() {
		defer close(g3Done)
		_, _ = c.Delete("g3-bystander")
	}()

	waitTaintTestCond(t, 5*time.Second, "bystander G3 to contend and block on evictCallbackMu", func() bool {
		return mc.evictSlowWaiters.Load() > 0
	})

	close(allowG2Reentrant)
	waitTaintTestChan(t, g2Done, 5*time.Second, "G2 and awaited child Delete to finish without deadlock")
	waitTaintTestChan(t, g3Done, 5*time.Second, "bystander G3 Delete to finish")
	close(releaseG1)
	waitTaintTestChan(t, g1Done, 5*time.Second, "G1 to exit outer defer")

	assert.True(t, g2ReentrantDelivered.Load(), "G2 re-entrant OnEvict must run")
	assert.True(t, g2ChildDelivered.Load(), "G2 awaited child OnEvict must run")
	assert.True(t, g3Delivered.Load(), "bystander G3 OnEvict must run")
}

func runFastPrimaryTagTaintPathA(t *testing.T, useGoexit bool) {
	t.Helper()
	g1InOuterDefer := make(chan struct{})
	startG1DeferPut := make(chan struct{})
	defer closeChanOnce(startG1DeferPut)
	g1EnteredPressure := make(chan struct{})
	g1Done := make(chan struct{})
	g2InPressure := make(chan struct{})
	allowG2Reentrant := make(chan struct{})
	defer closeChanOnce(allowG2Reentrant)
	g2Done := make(chan struct{})

	var (
		c                    Cache[int]
		mc                   *mapCache[int]
		pfMu                 sync.Mutex
		calls                atomic.Int32
		g1Tag, g2Tag         atomic.Uint32
		g1HadFast, g2HadFast atomic.Bool
		g1SampledInDefer     atomic.Bool
	)

	c = NewMapCache[int](100, WithPressureFunc(func() float64 {
		switch calls.Add(1) {
		case 1:
			tag, ok := mc.activeFastPrimaryTag()
			g1Tag.Store(tag)
			g1HadFast.Store(ok)
			if useGoexit {
				runtime.Goexit()
			}
			panic("pressure-boom")
		case 2:
			pfMu.Lock()
			defer pfMu.Unlock()
			tag, ok := mc.activeFastPrimaryTag()
			g2Tag.Store(tag)
			g2HadFast.Store(ok)
			close(g2InPressure)
			<-allowG2Reentrant
			_, _ = c.Put("g2-reentrant", 3)
			return 0.10
		case 3:
			g1SampledInDefer.Store(true)
			close(g1EnteredPressure)
			pfMu.Lock()
			pfMu.Unlock()
			return 0.10
		default:
			pfMu.Lock()
			pfMu.Unlock()
			return 0.10
		}
	}))
	mc = c.(*mapCache[int])

	go func() {
		defer close(g1Done)
		defer func() {
			if !useGoexit {
				_ = recover()
			}
			close(g1InOuterDefer)
			<-startG1DeferPut
			_, _ = c.Put("g1-defer", 2)
		}()
		_, _ = c.Put("g1-panic", 1)
	}()

	waitTaintTestChan(t, g1InOuterDefer, 5*time.Second, "G1 to enter outer defer")
	require.True(t, g1HadFast.Load(), "G1 must have used a fast primary tag")

	go func() {
		defer close(g2Done)
		_, _ = c.Put("g2-outer", 2)
	}()

	waitTaintTestChan(t, g2InPressure, 5*time.Second, "G2 to enter PressureFunc")
	require.True(t, g2HadFast.Load(), "G2 must acquire an untainted fast primary tag")
	require.NotEqual(t, g1Tag.Load(), g2Tag.Load(), "G2 must not reuse G1's live-tainted fast primary tag")

	close(startG1DeferPut)
	select {
	case <-g1EnteredPressure:
	case <-g1Done:
		require.FailNow(t, "G1 skipped PressureFunc in outer defer due to stale fast primary tag match")
	case <-time.After(5 * time.Second):
		require.FailNow(t, "timed out waiting for G1 to invoke PressureFunc in outer defer")
	}

	close(allowG2Reentrant)
	waitTaintTestChan(t, g2Done, 5*time.Second, "G2 re-entrant Put to complete without deadlocking on pfMu")
	waitTaintTestChan(t, g1Done, 5*time.Second, "G1 outer defer Put to complete")

	assert.True(t, g1SampledInDefer.Load(), "G1 must not skip PressureFunc in outer defer")
	assert.Equal(t, int32(3), calls.Load(), "G2 must not re-enter PressureFunc")
}

func runFastPrimaryTagTaintPathB(t *testing.T, useGoexit bool) {
	t.Helper()
	g1InOuterDefer := make(chan struct{})
	releaseG1 := make(chan struct{})
	defer closeChanOnce(releaseG1)
	g1Done := make(chan struct{})
	g2InPressure := make(chan struct{})
	allowG2Reentrant := make(chan struct{})
	defer closeChanOnce(allowG2Reentrant)
	g2Done := make(chan struct{})
	g3EnteredPressure := make(chan struct{})
	g3Done := make(chan struct{})

	var (
		c                    Cache[int]
		mc                   *mapCache[int]
		pfMu                 sync.Mutex
		calls                atomic.Int32
		g1Tag, g2Tag         atomic.Uint32
		g1HadFast, g2HadFast atomic.Bool
		g3Sampled            atomic.Bool
	)

	c = NewMapCache[int](100, WithPressureFunc(func() float64 {
		switch calls.Add(1) {
		case 1:
			tag, ok := mc.activeFastPrimaryTag()
			g1Tag.Store(tag)
			g1HadFast.Store(ok)
			if useGoexit {
				runtime.Goexit()
			}
			panic("pressure-boom")
		case 2:
			pfMu.Lock()
			defer pfMu.Unlock()
			tag, ok := mc.activeFastPrimaryTag()
			g2Tag.Store(tag)
			g2HadFast.Store(ok)
			close(g2InPressure)
			<-allowG2Reentrant
			_, _ = c.Put("g2-reentrant", 3)
			childDone := make(chan struct{})
			go func() {
				defer close(childDone)
				_, _ = c.Put("g2-child", 4)
			}()
			<-childDone
			return 0.10
		case 3:
			g3Sampled.Store(true)
			close(g3EnteredPressure)
			pfMu.Lock()
			pfMu.Unlock()
			return 0.10
		default:
			pfMu.Lock()
			pfMu.Unlock()
			return 0.10
		}
	}))
	mc = c.(*mapCache[int])

	go func() {
		defer close(g1Done)
		defer func() {
			if !useGoexit {
				_ = recover()
			}
			close(g1InOuterDefer)
			<-releaseG1
		}()
		_, _ = c.Put("g1-panic", 1)
	}()

	waitTaintTestChan(t, g1InOuterDefer, 5*time.Second, "G1 to park in outer defer")
	require.True(t, g1HadFast.Load(), "G1 must have used a fast primary tag")

	go func() {
		defer close(g2Done)
		_, _ = c.Put("g2-outer", 2)
	}()

	waitTaintTestChan(t, g2InPressure, 5*time.Second, "G2 to enter PressureFunc")
	require.True(t, g2HadFast.Load(), "G2 must acquire an untainted fast primary tag")
	require.NotEqual(t, g1Tag.Load(), g2Tag.Load(), "G2 must not reuse G1's live-tainted fast primary tag")

	go func() {
		defer close(g3Done)
		_, _ = c.Put("g3-bystander", 5)
	}()

	waitTaintTestChan(t, g3EnteredPressure, 5*time.Second, "bystander G3 to contend and enter fallback PressureFunc")
	require.NotZero(t, mc.samplingGID.Load(), "bystander G3 must have resolved primary samplingGID")

	close(allowG2Reentrant)
	waitTaintTestChan(t, g2Done, 5*time.Second, "G2 and awaited child Put to complete without deadlocking on pfMu")
	waitTaintTestChan(t, g3Done, 5*time.Second, "bystander G3 Put to complete")
	close(releaseG1)
	waitTaintTestChan(t, g1Done, 5*time.Second, "G1 to exit outer defer")

	assert.True(t, g3Sampled.Load(), "bystander G3 must run fallback PressureFunc")
	assert.Equal(t, int32(3), calls.Load(), "neither G2 nor awaited G2_child may re-enter PressureFunc")
}

func closeChanOnce(ch chan struct{}) {
	select {
	case <-ch:
	default:
		close(ch)
	}
}

func testFastEvictAllTagsTaintedFallbackAndReclaim(t *testing.T) {
	t.Helper()
	// Wait for any exiting Goexit goroutine from prior subtests to finish runtime exit and be reclaimable.
	waitTaintTestCond(t, 5*time.Second, "prior fast evict taints to clear", func() bool {
		fastEvictTagLeaseMu.Lock()
		defer fastEvictTagLeaseMu.Unlock()
		_ = reclaimTaintedFastEvictTagsLocked()
		return fastEvictTaintedMask == 0
	})

	releaseAll := make(chan struct{})
	defer closeChanOnce(releaseAll)

	doneChs := make([]chan struct{}, numPressureHookTags)
	for i := range numPressureHookTags {
		parked := make(chan struct{})
		done := make(chan struct{})
		doneChs[i] = done

		var hadFast atomic.Bool
		var mc *mapCache[int]
		c := NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, _ EvictionReason) {
			if k == "taint" {
				_, ok := mc.activeFastEvictTag()
				hadFast.Store(ok)
				panic("taint-evict")
			}
		}))
		mc = c.(*mapCache[int])
		_, err := c.Put("taint", 1)
		require.NoError(t, err)

		go func() {
			defer close(done)
			func() {
				defer func() {
					_ = recover()
					close(parked)
					<-releaseAll
				}()
				_, _ = c.Delete("taint")
			}()
		}()
		waitTaintTestChan(t, parked, 5*time.Second, "tainter goroutine to park in outer defer")
		require.True(t, hadFast.Load(), "tainter %d must have claimed a fast evict tag", i)
	}

	fastEvictTagLeaseMu.Lock()
	maskWhileLive := fastEvictTaintedMask
	fastEvictTagLeaseMu.Unlock()
	require.Equal(t, uint8((1<<numPressureHookTags)-1), maskWhileLive, "all 8 fast evict tags must be live-tainted")

	var (
		c9                  Cache[int]
		mc9                 *mapCache[int]
		fallbackHadFast     atomic.Bool
		fallbackHolderGID   atomic.Uint64
		reentrantDelivered  atomic.Bool
		afterReclaimHadFast atomic.Bool
	)
	c9 = NewMapCache[int](16, WithOnEvictEntry(func(k string, _ int, _ EvictionReason) {
		switch k {
		case "fallback":
			_, hasFast := mc9.activeFastEvictTag()
			fallbackHadFast.Store(hasFast)
			fallbackHolderGID.Store(mc9.evictCallbackGID.Load())
			_, _ = c9.Delete("reentrant")
		case "reentrant":
			reentrantDelivered.Store(true)
		case "after-reclaim":
			_, hasFast := mc9.activeFastEvictTag()
			afterReclaimHadFast.Store(hasFast)
		}
	}))
	mc9 = c9.(*mapCache[int])
	for _, k := range []string{"fallback", "reentrant", "after-reclaim"} {
		_, err := c9.Put(k, 1)
		require.NoError(t, err)
	}

	_, ok := c9.Delete("fallback")
	require.True(t, ok)
	assert.False(t, fallbackHadFast.Load(), "9th cache must fall back to slow evict path while all 8 tags are live-tainted")
	assert.NotZero(t, fallbackHolderGID.Load(), "slow evict fallback must eagerly publish evictCallbackGID")
	assert.True(t, reentrantDelivered.Load(), "re-entrant Delete under slow evict fallback must still succeed")

	close(releaseAll)
	for i, done := range doneChs {
		waitTaintTestChan(t, done, 5*time.Second, fmt.Sprintf("tainter %d to unwind outer defer", i))
	}

	_, ok = c9.Delete("after-reclaim")
	require.True(t, ok)
	assert.True(t, afterReclaimHadFast.Load(), "fast evict tag must be reclaimed once tainters unwind")

	fastEvictTagLeaseMu.Lock()
	maskAfterReclaim := fastEvictTaintedMask
	fastEvictTagLeaseMu.Unlock()
	assert.Zero(t, maskAfterReclaim, "all 8 reclaimed fast evict tags must be cleared from fastEvictTaintedMask")
}

func countTaintedFastPrimaryTags() int {
	n := 0
	for tag := range numPressureHookTags {
		if fastPrimaryTagOwner[tag].Load() == fastPrimaryTagTainted {
			n++
		}
	}
	return n
}

func testFastPrimaryAllTagsTaintedFallbackAndReclaim(t *testing.T) {
	t.Helper()
	waitTaintTestCond(t, 5*time.Second, "prior fast primary taints to clear", func() bool {
		_ = reclaimTaintedFastPrimaryTags()
		return countTaintedFastPrimaryTags() == 0
	})

	releaseAll := make(chan struct{})
	defer closeChanOnce(releaseAll)

	doneChs := make([]chan struct{}, numPressureHookTags)
	for i := range numPressureHookTags {
		parked := make(chan struct{})
		done := make(chan struct{})
		doneChs[i] = done

		var hadFast atomic.Bool
		var mc *mapCache[int]
		c := NewMapCache[int](100, WithPressureFunc(func() float64 {
			_, ok := mc.activeFastPrimaryTag()
			hadFast.Store(ok)
			panic("taint-primary")
		}))
		mc = c.(*mapCache[int])

		go func() {
			defer close(done)
			func() {
				defer func() {
					_ = recover()
					close(parked)
					<-releaseAll
				}()
				_, _ = c.Put("taint", 1)
			}()
		}()
		waitTaintTestChan(t, parked, 5*time.Second, "primary tainter goroutine to park in outer defer")
		require.True(t, hadFast.Load(), "primary tainter %d must have claimed a fast primary tag", i)
	}

	require.Equal(t, numPressureHookTags, countTaintedFastPrimaryTags(), "all 8 fast primary tags must be live-tainted")

	var (
		c9                  Cache[int]
		mc9                 *mapCache[int]
		pfMu                sync.Mutex
		calls               atomic.Int32
		fallbackHadFast     atomic.Bool
		fallbackSamplingGID atomic.Uint64
		afterReclaimHadFast atomic.Bool
	)
	c9 = NewMapCache[int](100, WithPressureFunc(func() float64 {
		pfMu.Lock()
		defer pfMu.Unlock()
		switch calls.Add(1) {
		case 1:
			_, hasFast := mc9.activeFastPrimaryTag()
			fallbackHadFast.Store(hasFast)
			fallbackSamplingGID.Store(mc9.samplingGID.Load())
			_, _ = c9.Put("reentrant", 2)
		case 2:
			_, hasFast := mc9.activeFastPrimaryTag()
			afterReclaimHadFast.Store(hasFast)
		}
		return 0.10
	}))
	mc9 = c9.(*mapCache[int])

	_, err := c9.Put("fallback", 1)
	require.NoError(t, err)
	assert.False(t, fallbackHadFast.Load(), "9th cache must fall back to slow primary path while all 8 tags are live-tainted")
	assert.NotZero(t, fallbackSamplingGID.Load(), "slow primary fallback must eagerly publish samplingGID")
	assert.Equal(t, int32(1), calls.Load(), "re-entrant Put under slow primary fallback must not re-enter PressureFunc")

	close(releaseAll)
	for i, done := range doneChs {
		waitTaintTestChan(t, done, 5*time.Second, fmt.Sprintf("primary tainter %d to unwind outer defer", i))
	}

	_, err = c9.Put("after-reclaim", 3)
	require.NoError(t, err)
	assert.True(t, afterReclaimHadFast.Load(), "fast primary tag must be reclaimed once tainters unwind")
	assert.Zero(t, countTaintedFastPrimaryTags(), "all 8 reclaimed fast primary tags must be cleared")
}

func testIsTaintedTagClearInStacks(t *testing.T) {
	t.Helper()
	marker := fastEvictCallbackMarkers[0]
	cleanBlock := "goroutine 42 [running]:\nexample.com/pkg.work()\n\t/src/w.go:10 +0x10\n"
	liveMarkerBlock := "goroutine 42 [running]:\ngithub.com/google/go-lru.(*evictCallbackQueue[int]).invokeFastEvictCallbacks0(0x0)\n\t/src/pressure.go:6072 +0x10\n"
	elidedBlock := "goroutine 42 [running]:\nexample.com/pkg.deep()\n\t/src/d.go:10 +0x10\n...12 frames elided...\n"
	unavailableBlock := "goroutine 42 [running]:\n\tstack unavailable\n"
	ancestorOnlyBlock := "goroutine 42 [running]:\nexample.com/pkg.child()\n\t/src/c.go:10 +0x10\n" +
		"[originating from goroutine 7]:\ngithub.com/google/go-lru.(*evictCallbackQueue[int]).invokeFastEvictCallbacks0(0x0)\n\t/src/pressure.go:6072 +0x10\n"
	otherCleanBlock := "goroutine 99 [running]:\nexample.com/pkg.other()\n\t/src/o.go:5 +0x10\n"

	cases := []struct {
		name       string
		allStacks  []byte
		tainterGID uint64
		wantClear  bool
	}{
		{name: "EmptyStacksFailsClosed", allStacks: nil, tainterGID: 42, wantClear: false},
		{name: "TruncatedAtMaxAllStacksSizeFailsClosed", allStacks: make([]byte, maxAllStacksSize), tainterGID: 42, wantClear: false},
		{name: "SpecificGIDExitedIsClear", allStacks: []byte(otherCleanBlock), tainterGID: 42, wantClear: true},
		{name: "SpecificGIDCleanIsClear", allStacks: []byte(cleanBlock + "\n" + otherCleanBlock), tainterGID: 42, wantClear: true},
		{name: "SpecificGIDLiveMarkerNotClear", allStacks: []byte(liveMarkerBlock + "\n" + otherCleanBlock), tainterGID: 42, wantClear: false},
		{name: "SpecificGIDFramesElidedFailsClosed", allStacks: []byte(elidedBlock + "\n" + otherCleanBlock), tainterGID: 42, wantClear: false},
		{name: "SpecificGIDStackUnavailableFailsClosed", allStacks: []byte(unavailableBlock + "\n" + otherCleanBlock), tainterGID: 42, wantClear: false},
		{name: "SpecificGIDAncestorOnlyMarkerTrimmedIsClear", allStacks: []byte(ancestorOnlyBlock + "\n" + otherCleanBlock), tainterGID: 42, wantClear: true},
		{name: "ZeroGIDAllCleanIsClear", allStacks: []byte(cleanBlock + "\n" + otherCleanBlock), tainterGID: 0, wantClear: true},
		{name: "ZeroGIDLiveMarkerNotClear", allStacks: []byte(otherCleanBlock + "\n" + liveMarkerBlock), tainterGID: 0, wantClear: false},
		{name: "ZeroGIDFramesElidedFailsClosed", allStacks: []byte(otherCleanBlock + "\n" + elidedBlock), tainterGID: 0, wantClear: false},
		{name: "ZeroGIDStackUnavailableFailsClosed", allStacks: []byte(otherCleanBlock + "\n" + unavailableBlock), tainterGID: 0, wantClear: false},
		{name: "ZeroGIDAncestorOnlyMarkerTrimmedIsClear", allStacks: []byte(otherCleanBlock + "\n" + ancestorOnlyBlock), tainterGID: 0, wantClear: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.wantClear, isTaintedTagClearInStacks(tc.allStacks, tc.tainterGID, marker))
		})
	}
}

func TestPressure_FastHookTagTaintingOnPanicAndGoexit(t *testing.T) {
	t.Run("FastEvictPathA_PanicRecover", func(t *testing.T) {
		runFastEvictTagTaintPathA(t, false)
	})
	t.Run("FastEvictPathA_Goexit", func(t *testing.T) {
		runFastEvictTagTaintPathA(t, true)
	})
	t.Run("FastEvictPathB_PanicRecover", func(t *testing.T) {
		runFastEvictTagTaintPathB(t, false)
	})
	t.Run("FastEvictPathB_Goexit", func(t *testing.T) {
		runFastEvictTagTaintPathB(t, true)
	})
	t.Run("FastEvictAllTagsTaintedFallbackAndReclaim", testFastEvictAllTagsTaintedFallbackAndReclaim)
	t.Run("FastPrimaryPathA_PanicRecover", func(t *testing.T) {
		runFastPrimaryTagTaintPathA(t, false)
	})
	t.Run("FastPrimaryPathA_Goexit", func(t *testing.T) {
		runFastPrimaryTagTaintPathA(t, true)
	})
	t.Run("FastPrimaryPathB_PanicRecover", func(t *testing.T) {
		runFastPrimaryTagTaintPathB(t, false)
	})
	t.Run("FastPrimaryPathB_Goexit", func(t *testing.T) {
		runFastPrimaryTagTaintPathB(t, true)
	})
	t.Run("FastPrimaryAllTagsTaintedFallbackAndReclaim", testFastPrimaryAllTagsTaintedFallbackAndReclaim)
	t.Run("IsTaintedTagClearInStacksHardening", testIsTaintedTagClearInStacks)
}

//go:noinline
func recurseOuterDeep(depth int, fn func()) int {
	if depth <= 0 {
		fn()
		return 1
	}
	return 1 + recurseOuterDeep(depth-1, fn)
}

//go:noinline
func recurseInnerDeep(depth int, fn func()) int {
	if depth <= 0 {
		fn()
		return 1
	}
	return 1 + recurseInnerDeep(depth-1, fn)
}

func currentTestGID() uint64 {
	stack, bufPtr := captureCurrentGoroutineStack()
	gid, _ := parseStackGoroutineAndParentID(stack)
	releaseCurrentGoroutineStack(bufPtr)
	return gid
}

func waitUntilGIDAbsent(t *testing.T, gid uint64) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		allStacks, bufPtr := captureAllGoroutineStacks()
		_, _, _, found := findGoroutineBlockByID(allStacks, gid)
		releaseAllGoroutineStacks(bufPtr)
		if !found {
			return
		}
		runtime.Gosched()
		time.Sleep(time.Millisecond)
	}
	assert.Failf(t, "timed out", "goroutine %d still present in runtime.Stack", gid)
}

func assertCurrentStackElidedWithoutMarker(t *testing.T, marker []byte) {
	t.Helper()
	stack, bufPtr := captureCurrentGoroutineStack()
	defer releaseCurrentGoroutineStack(bufPtr)
	assert.True(t, bytes.Contains(stack, framesElidedMarker), "expected runtime.Stack to elide middle frames at depth 55+55")
	assert.False(t, bytes.Contains(stack, marker), "expected marker %q to be elided from runtime.Stack", string(marker))
}

func waitDeepTestDone(t *testing.T, done <-chan struct{}, desc string) {
	t.Helper()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		require.FailNowf(t, "deadlocked", "timed out waiting for %s", desc)
	}
}

func testDeepStackOnEvictSameGoroutineUnlabeled(t *testing.T) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var mu sync.Mutex
	var evicted []string
	var inK1 atomic.Bool

	c = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		mu.Lock()
		evicted = append(evicted, k)
		mu.Unlock()
		if k != "k1" || !inK1.CompareAndSwap(false, true) {
			return
		}
		tag, hasFast := mc.activeFastEvictTag()
		assert.True(t, hasFast, "unlabeled OnEvict should use fast evict tag")
		_ = recurseInnerDeep(55, func() {
			assertCurrentStackElidedWithoutMarker(t, fastEvictCallbackMarkers[tag])
			_, ok := c.Delete("k2")
			assert.True(t, ok)
		})
	}))
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	done := make(chan struct{})
	var k2DeliveredBeforeReturn atomic.Bool
	go func() {
		defer close(done)
		_ = recurseOuterDeep(55, func() {
			_, ok := c.Delete("k1")
			assert.True(t, ok)
			mu.Lock()
			k2DeliveredBeforeReturn.Store(slices.Contains(evicted, "k2"))
			mu.Unlock()
		})
	}()
	waitDeepTestDone(t, done, "OnEvictSameGoroutine_Unlabeled")
	assert.True(t, k2DeliveredBeforeReturn.Load(), "nested OnEvict callback must run synchronously before outer Delete returns")
	mu.Lock()
	assert.Equal(t, []string{"k1", "k2"}, evicted)
	mu.Unlock()
}

func testDeepStackOnEvictAwaitedChild(t *testing.T, withUserLabel bool) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var mu sync.Mutex
	var evicted []string
	var inK1 atomic.Bool

	c = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		mu.Lock()
		evicted = append(evicted, k)
		mu.Unlock()
		if k != "k1" || !inK1.CompareAndSwap(false, true) {
			return
		}
		var elidedMarker []byte
		if withUserLabel {
			assert.NotZero(t, mc.evictCallbackGID.Load(), "user-labeled OnEvict holder must eagerly publish evictCallbackGID")
			elidedMarker = []byte("deliverCallbacks")
		} else {
			tag, hasFast := mc.activeFastEvictTag()
			assert.True(t, hasFast, "unlabeled OnEvict holder should use fast evict tag")
			assert.Zero(t, mc.evictCallbackGID.Load(), "unlabeled OnEvict holder should remain unresolved before contention")
			elidedMarker = fastEvictCallbackMarkers[tag]
		}
		_ = recurseInnerDeep(55, func() {
			assertCurrentStackElidedWithoutMarker(t, elidedMarker)
			childDone := make(chan struct{})
			go func() {
				defer close(childDone)
				_, ok := c.Delete("k2")
				assert.True(t, ok)
			}()
			<-childDone
		})
	}))
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	done := make(chan struct{})
	var k2DeliveredBeforeReturn atomic.Bool
	go func() {
		defer close(done)
		run := func() {
			_ = recurseOuterDeep(55, func() {
				_, ok := c.Delete("k1")
				assert.True(t, ok)
				mu.Lock()
				k2DeliveredBeforeReturn.Store(slices.Contains(evicted, "k2"))
				mu.Unlock()
			})
		}
		if withUserLabel {
			pprof.Do(context.Background(), pprof.Labels("req", "deep-evict-child"), func(context.Context) {
				run()
			})
			return
		}
		run()
	}()
	waitDeepTestDone(t, done, "OnEvictAwaitedChild")
	assert.True(t, k2DeliveredBeforeReturn.Load(), "awaited child OnEvict callback must drain synchronously before outer Delete returns")
	mu.Lock()
	assert.Equal(t, []string{"k1", "k2"}, evicted)
	mu.Unlock()
}

//go:noinline
func spawnDeepEvictExitedIntermediateGrandchild(t *testing.T, c Cache[int]) {
	t.Helper()
	grandDone := make(chan struct{})
	go func() {
		midGID := currentTestGID()
		go func() {
			defer close(grandDone)
			waitUntilGIDAbsent(t, midGID)
			_, ok := c.Delete("k2")
			assert.True(t, ok)
		}()
	}()
	<-grandDone
}

func testDeepStackOnEvictExitedIntermediateGrandchildUserLabel(t *testing.T) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var mu sync.Mutex
	var evicted []string
	var inK1 atomic.Bool

	c = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		mu.Lock()
		evicted = append(evicted, k)
		mu.Unlock()
		if k != "k1" || !inK1.CompareAndSwap(false, true) {
			return
		}
		assert.NotZero(t, mc.evictCallbackGID.Load(), "user-labeled OnEvict holder must eagerly publish evictCallbackGID")
		_ = recurseInnerDeep(55, func() {
			assertCurrentStackElidedWithoutMarker(t, []byte("deliverCallbacks"))
			spawnDeepEvictExitedIntermediateGrandchild(t, c)
		})
	}))
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	done := make(chan struct{})
	go func() {
		defer close(done)
		pprof.Do(context.Background(), pprof.Labels("req", "deep-evict-grandchild"), func(context.Context) {
			_ = recurseOuterDeep(55, func() {
				_, ok := c.Delete("k1")
				assert.True(t, ok)
			})
		})
	}()
	waitDeepTestDone(t, done, "OnEvictExitedIntermediateGrandchild_UserPprofLabel")
	mu.Lock()
	assert.Equal(t, []string{"k1", "k2"}, evicted)
	mu.Unlock()
}

func testDeepStackPressureFuncSameGoroutineUnlabeled(t *testing.T) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var pressureMu sync.Mutex
	var calls atomic.Int32

	c = NewMapCache[int](8, WithPressureFunc(func() float64 {
		pressureMu.Lock()
		defer pressureMu.Unlock()
		calls.Add(1)
		tag, hasFast := mc.activeFastPrimaryTag()
		assert.True(t, hasFast, "unlabeled primary sampler should use fast primary tag")
		_ = recurseInnerDeep(55, func() {
			assertCurrentStackElidedWithoutMarker(t, fastPrimarySamplerMarkers[tag])
			_ = mc.EvaluateMemoryPressure()
			_, err := c.Put("reentrant", 1)
			assert.NoError(t, err)
		})
		return 0.25
	}))
	mc = c.(*mapCache[int])

	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = recurseOuterDeep(55, func() {
			_ = mc.EvaluateMemoryPressure()
		})
	}()
	waitDeepTestDone(t, done, "PressureFuncSameGoroutine_Unlabeled")
	assert.Equal(t, int32(1), calls.Load(), "same-goroutine re-entrancy at 55+55 must not re-invoke PressureFunc")
}

func testDeepStackPressureFuncAwaitedChild(t *testing.T, withUserLabel bool) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var pressureMu sync.Mutex
	var calls atomic.Int32
	var armed atomic.Bool

	c = NewMapCache[int](8,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			pressureMu.Lock()
			defer pressureMu.Unlock()
			calls.Add(1)
			var elidedMarker []byte
			if withUserLabel {
				assert.NotZero(t, mc.samplingGID.Load(), "user-labeled primary sampler must eagerly publish samplingGID")
				elidedMarker = []byte("invokeAndStorePressure(")
			} else {
				tag, hasFast := mc.activeFastPrimaryTag()
				assert.True(t, hasFast, "unlabeled primary sampler should use fast primary tag")
				assert.Zero(t, mc.samplingGID.Load(), "unlabeled primary sampler should keep samplingGID==0 before contention")
				elidedMarker = fastPrimarySamplerMarkers[tag]
			}
			_ = recurseInnerDeep(55, func() {
				assertCurrentStackElidedWithoutMarker(t, elidedMarker)
				childDone := make(chan struct{})
				go func() {
					defer close(childDone)
					_ = mc.EvaluateMemoryPressure()
					_, ok := c.Delete("k1")
					assert.True(t, ok)
				}()
				<-childDone
			})
			return 0.25
		}),
	)
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	reclaimBefore := mc.reclaimEpoch.Load()
	extBefore := mc.externalReclaimEpoch.Load()
	armed.Store(true)

	done := make(chan struct{})
	go func() {
		defer close(done)
		run := func() {
			_ = recurseOuterDeep(55, func() {
				_ = mc.EvaluateMemoryPressure()
			})
		}
		if withUserLabel {
			pprof.Do(context.Background(), pprof.Labels("req", "deep-pressure-child"), func(context.Context) {
				run()
			})
			return
		}
		run()
	}()
	waitDeepTestDone(t, done, "PressureFuncAwaitedChild")
	assert.Equal(t, int32(1), calls.Load(), "awaited child at 55+55 must not re-invoke PressureFunc")
	assert.Equal(t, reclaimBefore+1, mc.reclaimEpoch.Load(), "awaited child Delete must increment reclaimEpoch")
	assert.Equal(t, extBefore, mc.externalReclaimEpoch.Load(), "awaited child Delete must be attributed to primary sampler, not externalReclaimEpoch")
	assert.True(t, mc.pressureInitialized.Load(), "primary sampler should coherently cache sampled pressure after sole re-entrant reclaim")
	assert.False(t, mc.pressureNeedsRefresh.Load())
	assert.InDelta(t, 0.25, math.Float64frombits(mc.cachedPressureBits.Load()), 1e-12)
}

//go:noinline
func spawnDeepPanickingOrphanGrandchild(t *testing.T, grandGIDCh chan<- uint64, releaseGrand <-chan struct{}, grandExited chan<- struct{}, useGoexit bool) {
	t.Helper()
	ready := make(chan struct{})
	go func() {
		midGID := currentTestGID()
		go func() {
			defer close(grandExited)
			waitUntilGIDAbsent(t, midGID)
			grandGIDCh <- currentTestGID()
			close(ready)
			<-releaseGrand
		}()
	}()
	<-ready
	if useGoexit {
		runtime.Goexit()
	}
	panic("deep pressure panic")
}

func testDeepStackPressureFuncAbnormalExitRecordsOrphanGrandchild(t *testing.T, useGoexit bool) {
	t.Helper()
	grandGIDCh := make(chan uint64, 1)
	releaseGrand := make(chan struct{})
	grandExited := make(chan struct{})
	defer func() {
		close(releaseGrand)
		<-grandExited
	}()

	c := NewMapCache[int](8, WithPressureFunc(func() float64 {
		_ = recurseInnerDeep(55, func() {
			assertCurrentStackElidedWithoutMarker(t, []byte("invokeAndStorePressure("))
			spawnDeepPanickingOrphanGrandchild(t, grandGIDCh, releaseGrand, grandExited, useGoexit)
		})
		return 0.1
	}))
	mc := c.(*mapCache[int])

	done := make(chan struct{})
	var sawPanic atomic.Bool
	go func() {
		defer close(done)
		if !useGoexit {
			defer func() {
				if r := recover(); r != nil {
					sawPanic.Store(true)
				}
			}()
		}
		_ = recurseOuterDeep(55, func() {
			_ = mc.EvaluateMemoryPressure()
		})
	}()
	waitDeepTestDone(t, done, "PressureFuncAbnormalExitAtDeepStack")
	if !useGoexit {
		assert.True(t, sawPanic.Load(), "expected panic from deep PressureFunc")
	}

	grandGID := <-grandGIDCh
	require.NotZero(t, grandGID)
	mc.panickedMu.Lock()
	_, inDesc := mc.panickedDescMap[grandGID]
	mc.panickedMu.Unlock()
	assert.True(t, inDesc, "orphan grandchild GID %d must be recorded in panickedDescMap after deep abnormal exit", grandGID)
	assert.True(t, mc.isPanickedDescendantForEpoch(grandGID, mc.panickedSamplerEpoch.Load()))
}

func testPopulatePanickedLineageHookNegativeDefensiveFallback(t *testing.T) {
	t.Helper()
	var p pressureState
	const (
		samplerGID = uint64(9100)
		childGID   = uint64(9101)
		grandGID   = uint64(9102)
		orphanGID  = uint64(9103)
		deadMidGID = uint64(9104)
	)
	allStacks := []byte(
		"goroutine 9102 [running]:\n" +
			"example.com/pkg.grand()\n\t/src/g.go:10 +0x10\n" +
			"created by example.com/pkg.child in goroutine 9101\n\t/src/c.go:12 +0x10\n\n" +
			"goroutine 9101 [running]:\n" +
			"example.com/pkg.child()\n\t/src/c.go:10 +0x10\n" +
			"created by example.com/pkg.sampler in goroutine 9100\n\t/src/s.go:12 +0x10\n\n" +
			"goroutine 9103 [running]:\n" +
			"example.com/pkg.orphan()\n\t/src/o.go:10 +0x10\n" +
			"created by example.com/pkg.mid in goroutine 9104\n\t/src/m.go:12 +0x10\n",
	)
	p.panickedMu.Lock()
	p.populatePanickedLineageLocked(allStacks, nil, -1, samplerGID, 0, 5, 0, 0, 0)
	p.panickedMu.Unlock()

	assert.Equal(t, uint64(0), p.panickedRootMap[samplerGID].epoch)
	assert.Contains(t, p.panickedDescMap, childGID, "hookIdx<0 fallback must still seed direct child at epoch 0")
	assert.Contains(t, p.panickedDescMap, grandGID, "hookIdx<0 fallback must still expand live descendant at epoch 0")
	assert.Equal(t, uint64(0), p.panickedDescMap[childGID].epoch)
	assert.Equal(t, uint64(0), p.panickedDescMap[grandGID].epoch)
	assert.NotContains(t, p.panickedDescMap, orphanGID, "hookIdx<0 fallback must skip orphan scan")
	assert.NotContains(t, p.panickedDescMap, deadMidGID)
}

func TestPressure_DeepStackFrameElisionReentrancy(t *testing.T) {
	t.Run("OnEvictSameGoroutine_Unlabeled", testDeepStackOnEvictSameGoroutineUnlabeled)
	t.Run("OnEvictAwaitedChild_Unlabeled", func(t *testing.T) {
		testDeepStackOnEvictAwaitedChild(t, false)
	})
	t.Run("OnEvictAwaitedChild_UserPprofLabel", func(t *testing.T) {
		testDeepStackOnEvictAwaitedChild(t, true)
	})
	t.Run("OnEvictExitedIntermediateGrandchild_UserPprofLabel", testDeepStackOnEvictExitedIntermediateGrandchildUserLabel)
	t.Run("PressureFuncSameGoroutine_Unlabeled", testDeepStackPressureFuncSameGoroutineUnlabeled)
	t.Run("PressureFuncAwaitedChild_Unlabeled", func(t *testing.T) {
		testDeepStackPressureFuncAwaitedChild(t, false)
	})
	t.Run("PressureFuncAwaitedChild_UserPprofLabel", func(t *testing.T) {
		testDeepStackPressureFuncAwaitedChild(t, true)
	})
	t.Run("PressureFuncPanicAtDeepStackRecordsOrphanGrandchild", func(t *testing.T) {
		t.Run("Panic", func(t *testing.T) {
			testDeepStackPressureFuncAbnormalExitRecordsOrphanGrandchild(t, false)
		})
		t.Run("Goexit", func(t *testing.T) {
			testDeepStackPressureFuncAbnormalExitRecordsOrphanGrandchild(t, true)
		})
		t.Run("HookNegativeDefensiveFallback", testPopulatePanickedLineageHookNegativeDefensiveFallback)
	})
}

func waitForEvictSlowWaiter(t *testing.T, mc *mapCache[int], done <-chan struct{}) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if mc.evictSlowWaiters.Load() > 0 {
			return
		}
		select {
		case <-done:
			require.FailNow(t, "unrelated WaitGroup.Go goroutine bypassed evictCallbackMu lock instead of blocking")
		default:
		}
		runtime.Gosched()
		time.Sleep(time.Millisecond)
	}
	require.FailNow(t, "timed out waiting for unrelated WaitGroup.Go goroutine to block on evictCallbackMu")
}

func runWaitGroupGoOnEvictIsolationCase(t *testing.T, holderPanics bool) {
	t.Helper()
	holderChildLive := make(chan struct{})
	releaseHolder := make(chan struct{})
	releaseHolderChild := make(chan struct{})
	var holderDoneFlag atomic.Bool
	var k2Evicted atomic.Bool
	var k2ObservedAfterHolder atomic.Bool

	c := NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		if k == "k1" {
			var wg1 sync.WaitGroup
			wg1.Go(func() {
				close(holderChildLive)
				<-releaseHolderChild
			})
			<-releaseHolder
			close(releaseHolderChild)
			wg1.Wait()
			holderDoneFlag.Store(true)
			if holderPanics {
				panic("holder boom")
			}
			return
		}
		if k == "k2" {
			k2ObservedAfterHolder.Store(holderDoneFlag.Load())
			k2Evicted.Store(true)
		}
	}))
	mc := c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		if holderPanics {
			defer func() { _ = recover() }()
		}
		pprof.Do(context.Background(), pprof.Labels("req", "wg-holder"), func(context.Context) {
			_, ok := c.Delete("k1")
			assert.True(t, ok)
		})
	}()
	waitDeepTestDone(t, holderChildLive, "holder WaitGroup.Go child to start")
	assert.True(t, mc.evictExactSnap.Load(), "user-labeled holder must run in exact-mode OnEvict")

	unrelDeleteDone := make(chan struct{})
	var k2EvictedBeforeDeleteReturn atomic.Bool
	var wg2 sync.WaitGroup
	// Spawn an unrelated parent goroutine that starts wg2.Go and exits immediately.
	go func() {
		unrelParentGID := currentTestGID()
		wg2.Go(func() {
			defer close(unrelDeleteDone)
			waitUntilGIDAbsent(t, unrelParentGID)
			_, ok := c.Delete("k2")
			assert.True(t, ok)
			k2EvictedBeforeDeleteReturn.Store(k2Evicted.Load())
		})
	}()

	waitForEvictSlowWaiter(t, mc, unrelDeleteDone)
	assert.False(t, k2Evicted.Load(), "unrelated k2 OnEvict must not execute while holder is still active")

	close(releaseHolder)
	waitDeepTestDone(t, holderDone, "holder OnEvict to finish")
	waitDeepTestDone(t, unrelDeleteDone, "unrelated WaitGroup.Go Delete to finish")
	wg2.Wait()

	assert.True(t, k2Evicted.Load(), "unrelated WaitGroup.Go OnEvict callback must execute (never dropped)")
	assert.True(t, k2EvictedBeforeDeleteReturn.Load(), "unrelated WaitGroup.Go OnEvict must execute synchronously before Delete returns")
	assert.True(t, k2ObservedAfterHolder.Load(), "unrelated WaitGroup.Go OnEvict must run strictly after holder finishes")
}

func testWaitGroupGoPressureFuncIsolation(t *testing.T) {
	t.Helper()
	holderChildLive := make(chan struct{})
	releaseHolder := make(chan struct{})
	releaseHolderChild := make(chan struct{})
	var armed atomic.Bool
	var shedMode atomic.Bool
	var holderEntered atomic.Bool
	var evalPressureCalls atomic.Int32

	c := NewMapCache[int](100,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			if holderEntered.CompareAndSwap(false, true) {
				var wg1 sync.WaitGroup
				wg1.Go(func() {
					close(holderChildLive)
					<-releaseHolderChild
				})
				<-releaseHolder
				close(releaseHolderChild)
				wg1.Wait()
				return 0.10
			}
			if shedMode.Load() {
				evalPressureCalls.Add(1)
				return 0.95
			}
			return 0.10
		}),
	)
	mc := c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)
	_, err = c.Put("k3", 3)
	require.NoError(t, err)
	armed.Store(true)

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		pprof.Do(context.Background(), pprof.Labels("req", "wg-sampler"), func(context.Context) {
			_ = mc.EvaluateMemoryPressure()
		})
	}()
	waitDeepTestDone(t, holderChildLive, "sampler WaitGroup.Go child to start")

	extBefore := mc.externalReclaimEpoch.Load()
	unrelDone := make(chan struct{})
	var wg2 sync.WaitGroup
	var extAfterDelete atomic.Uint64
	var lenBeforeEval atomic.Int64
	var lenAfterEval atomic.Int64
	go func() {
		unrelParentGID := currentTestGID()
		wg2.Go(func() {
			defer close(unrelDone)
			waitUntilGIDAbsent(t, unrelParentGID)
			_, deleted := c.Delete("k1")
			assert.True(t, deleted)
			extAfterDelete.Store(mc.externalReclaimEpoch.Load())
			lenBeforeEval.Store(int64(c.Stats().Len))
			shedMode.Store(true)
			_ = mc.EvaluateMemoryPressure()
			lenAfterEval.Store(int64(c.Stats().Len))
		})
	}()

	waitDeepTestDone(t, unrelDone, "unrelated WaitGroup.Go EvaluateMemoryPressure to finish")
	wg2.Wait()
	close(releaseHolder)
	waitDeepTestDone(t, holderDone, "holder sampler to finish")

	assert.Greater(t, extAfterDelete.Load(), extBefore, "unrelated WaitGroup.Go Delete must increment externalReclaimEpoch, not attribute to holder")
	assert.Equal(t, int64(2), lenBeforeEval.Load(), "only k1 should be deleted before EvaluateMemoryPressure")
	assert.Positive(t, evalPressureCalls.Load(), "unrelated WaitGroup.Go EvaluateMemoryPressure must invoke PressureFunc")
	assert.Zero(t, lenAfterEval.Load(), "unrelated WaitGroup.Go EvaluateMemoryPressure must shed entries under 0.95 pressure")
}

func testBlockOwnsExitedChildSkipsWaitGroupGoWrapper(t *testing.T) {
	t.Helper()
	holderChildBlk := []byte(
		"goroutine 200 [chan receive]:\n" +
			"example.com/pkg.holderWork()\n\t/src/h.go:20 +0x10\n" +
			"sync.(*WaitGroup).Go.func1()\n\t/usr/local/go/src/sync/waitgroup.go:239 +0x50\n" +
			"created by sync.(*WaitGroup).Go in goroutine 100\n\t/usr/local/go/src/sync/waitgroup.go:237 +0x90\n",
	)
	unrelatedChildStack := []byte(
		"goroutine 300 [running]:\n" +
			"example.com/pkg.unrelatedWork()\n\t/src/u.go:40 +0x10\n" +
			"sync.(*WaitGroup).Go.func1()\n\t/usr/local/go/src/sync/waitgroup.go:239 +0x50\n" +
			"created by sync.(*WaitGroup).Go in goroutine 299\n\t/usr/local/go/src/sync/waitgroup.go:237 +0x90\n",
	)
	assert.False(t, blockOwnsExitedChild(holderChildBlk, []byte("sync.(*WaitGroup).Go"), unrelatedChildStack),
		"blockOwnsExitedChild must not bridge unrelated WaitGroup.Go goroutines via shared sync.(*WaitGroup).Go.func1 frame")

	legitChildStack := []byte(
		"goroutine 301 [running]:\n" +
			"example.com/pkg.holderWork.func1()\n\t/src/h.go:25 +0x10\n" +
			"sync.(*WaitGroup).Go.func1()\n\t/usr/local/go/src/sync/waitgroup.go:239 +0x50\n" +
			"created by sync.(*WaitGroup).Go in goroutine 299\n\t/usr/local/go/src/sync/waitgroup.go:237 +0x90\n",
	)
	assert.True(t, blockOwnsExitedChild(holderChildBlk, []byte("sync.(*WaitGroup).Go"), legitChildStack),
		"blockOwnsExitedChild must still bridge legitimate WaitGroup.Go child owned by holderWork after skipping Go.func1")
}

func TestPressure_WaitGroupGoUnrelatedExitedParentIsolation(t *testing.T) {
	t.Run("OnEvict_UnrelatedWaitGroupGoNotBridgedToHoldersWaitGroupChild", func(t *testing.T) {
		t.Run("HolderCompletesNormally", func(t *testing.T) {
			runWaitGroupGoOnEvictIsolationCase(t, false)
		})
		t.Run("HolderPanicsDoesNotDropUnrelatedCallback", func(t *testing.T) {
			runWaitGroupGoOnEvictIsolationCase(t, true)
		})
	})
	t.Run("PressureFunc_UnrelatedWaitGroupGoNotBridgedToSamplersWaitGroupChild", testWaitGroupGoPressureFuncIsolation)
	t.Run("BlockOwnsExitedChildUnit", testBlockOwnsExitedChildSkipsWaitGroupGoWrapper)
}

func waitForGoroutineBlockCondition(t *testing.T, gid uint64, desc string, match func(blk []byte) bool) []byte {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		allStacks, bufPtr := captureAllGoroutineStacks()
		blk, _, _, found := findGoroutineBlockByID(allStacks, gid)
		var matchedBlk []byte
		if found && match(blk) {
			matchedBlk = append([]byte(nil), blk...)
		}
		releaseAllGoroutineStacks(bufPtr)
		if len(matchedBlk) > 0 {
			return matchedBlk
		}
		runtime.Gosched()
		time.Sleep(time.Millisecond)
	}
	require.FailNowf(t, "timed out", "timed out waiting for goroutine %d: %s", gid, desc)
	return nil
}

func waitForEvictSlowWaitersCount(t *testing.T, mc *mapCache[int], want int32, doneChans ...<-chan struct{}) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if mc.evictSlowWaiters.Load() >= want {
			return
		}
		for _, ch := range doneChans {
			select {
			case <-ch:
				require.FailNow(t, "caller bypassed evictCallbackMu lock instead of blocking")
			default:
			}
		}
		runtime.Gosched()
		time.Sleep(time.Millisecond)
	}
	require.FailNowf(t, "timed out", "timed out waiting for evictSlowWaiters >= %d (got %d)", want, mc.evictSlowWaiters.Load())
}

//go:noinline
func p14c1SharedPreEntryFrame(fn func()) {
	fn()
}

//go:noinline
func p14c1SpawnMidHelper(t *testing.T, depth int, onElidedAtBottom *atomic.Bool, hookMarker []byte, callFn func()) int {
	t.Helper()
	helperSym := funcSymbolBytes(p14c1SpawnMidHelper)
	return recurseInnerDeep(depth, func() {
		stack, bufPtr := captureCurrentGoroutineStack()
		if checkElidedHookWithSymbolAboveSplit(stack, hookMarker, helperSym) {
			onElidedAtBottom.Store(true)
		}
		releaseCurrentGoroutineStack(bufPtr)
		grandDone := make(chan struct{})
		go func() {
			midGID := currentTestGID()
			go func() {
				defer close(grandDone)
				waitUntilGIDAbsent(t, midGID)
				callFn()
			}()
		}()
		<-grandDone
	})
}

func checkElidedHookWithSymbolAboveSplit(stack, hookMarker, sym []byte) bool {
	if !bytes.Contains(stack, framesElidedMarker) || bytes.Contains(stack, hookMarker) {
		return false
	}
	splitIdx := findElidedLineStart(stack)
	if splitIdx <= 0 {
		return false
	}
	return containsCreatorCallFrame(stack[:splitIdx], sym)
}

func runElidedHookSharedOnEvictCase(t *testing.T, innerDepth int, pendingBatch bool) bool {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	holderDeep := make(chan struct{})
	releaseHolder := make(chan struct{})
	unrelFinished := make(chan struct{})
	var holderDoneFlag atomic.Bool
	var k2Evicted atomic.Bool
	var k2ObservedAfterHolder atomic.Bool
	var hitTargetWindow atomic.Bool
	var sharedCb func(string, int, EvictionReason)
	var cbSym []byte

	sharedCb = func(k string, _ int, r EvictionReason) {
		switch k {
		case "spawn_unrelated":
			unrelParentGID := currentTestGID()
			go func() {
				defer close(unrelFinished)
				waitUntilGIDAbsent(t, unrelParentGID)
				_, ok := c.Delete("k2")
				assert.True(t, ok)
			}()
			return
		case "k0":
			if r != EvictionReasonDeleted {
				return
			}
			_, ok := c.Delete("k1")
			assert.True(t, ok)
			return
		case "k1":
			if r != EvictionReasonDeleted {
				return
			}
			_ = recurseInnerDeep(innerDepth, func() {
				stack, bufPtr := captureCurrentGoroutineStack()
				if checkElidedHookWithSymbolAboveSplit(stack, []byte("deliverCallbacks"), cbSym) {
					hitTargetWindow.Store(true)
				}
				releaseCurrentGoroutineStack(bufPtr)
				close(holderDeep)
				<-releaseHolder
			})
			holderDoneFlag.Store(true)
		case "k2":
			if r == EvictionReasonDeleted {
				k2ObservedAfterHolder.Store(holderDoneFlag.Load())
				k2Evicted.Store(true)
			}
		}
	}
	cbSym = funcSymbolBytes(sharedCb)
	require.NotEmpty(t, cbSym)

	c = NewMapCache[int](8, WithOnEvictEntry(sharedCb))
	mc = c.(*mapCache[int])
	if pendingBatch {
		_, err := c.Put("k0", 0)
		require.NoError(t, err)
	}
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		pprof.Do(context.Background(), pprof.Labels("req", "p14c1-evict"), func(context.Context) {
			_ = recurseOuterDeep(55, func() {
				target := "k1"
				if pendingBatch {
					target = "k0"
				}
				_, ok := c.Delete(target)
				assert.True(t, ok)
			})
		})
	}()
	waitDeepTestDone(t, holderDeep, "holder to reach deep shared OnEvict")

	go func() {
		sharedCb("spawn_unrelated", 0, EvictionReasonDeleted)
	}()
	waitForEvictSlowWaitersCount(t, mc, 1, unrelFinished)
	assert.False(t, k2Evicted.Load(), "unrelated peer sharing OnEvict symbol must not bypass evictCallbackMu")

	close(releaseHolder)
	waitDeepTestDone(t, holderDone, "holder OnEvict to finish")
	waitDeepTestDone(t, unrelFinished, "unrelated OnEvict peer to finish")
	assert.True(t, k2Evicted.Load())
	assert.True(t, k2ObservedAfterHolder.Load())
	return hitTargetWindow.Load()
}

func runElidedHookSharedPressureFuncCase(t *testing.T, innerDepth int) bool {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	holderDeep := make(chan struct{})
	releaseHolder := make(chan struct{})
	unrelFinished := make(chan struct{})
	var armed atomic.Bool
	var mode atomic.Int32
	var shedCalls atomic.Int32
	var hitTargetWindow atomic.Bool
	var sharedPressure func() float64
	var cbSym []byte

	sharedPressure = func() float64 {
		if !armed.Load() {
			return 0.10
		}
		if mode.CompareAndSwap(0, 1) {
			_ = recurseInnerDeep(innerDepth, func() {
				stack, bufPtr := captureCurrentGoroutineStack()
				if checkElidedHookWithSymbolAboveSplit(stack, []byte("invokeAndStorePressure("), cbSym) {
					hitTargetWindow.Store(true)
				}
				releaseCurrentGoroutineStack(bufPtr)
				close(holderDeep)
				<-releaseHolder
			})
			return 0.10
		}
		if mode.CompareAndSwap(1, 2) {
			unrelParentGID := currentTestGID()
			go func() {
				defer close(unrelFinished)
				waitUntilGIDAbsent(t, unrelParentGID)
				extBefore := mc.externalReclaimEpoch.Load()
				_, deleted := c.Delete("k1")
				assert.True(t, deleted)
				assert.Greater(t, mc.externalReclaimEpoch.Load(), extBefore, "unrelated peer Delete must increment externalReclaimEpoch")
				_ = mc.EvaluateMemoryPressure()
			}()
			return 0.10
		}
		shedCalls.Add(1)
		return 0.95
	}
	cbSym = funcSymbolBytes(sharedPressure)
	require.NotEmpty(t, cbSym)

	c = NewMapCache[int](16,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(sharedPressure),
	)
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)
	armed.Store(true)

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		pprof.Do(context.Background(), pprof.Labels("req", "p14c1-pressure"), func(context.Context) {
			_ = recurseOuterDeep(55, func() {
				_ = mc.EvaluateMemoryPressure()
			})
		})
	}()
	waitDeepTestDone(t, holderDeep, "holder to reach deep shared PressureFunc")

	go func() {
		_ = sharedPressure()
	}()
	waitDeepTestDone(t, unrelFinished, "unrelated PressureFunc peer to finish")
	close(releaseHolder)
	waitDeepTestDone(t, holderDone, "holder PressureFunc to finish")

	assert.Positive(t, shedCalls.Load(), "unrelated peer EvaluateMemoryPressure must invoke PressureFunc")
	assert.Zero(t, c.Stats().Len, "unrelated peer EvaluateMemoryPressure must shed entries under 0.95 pressure")
	return hitTargetWindow.Load()
}

func runElidedHookPositiveOnEvictControl(t *testing.T) {
	t.Helper()
	var hitWindow atomic.Bool
	for innerDepth := 42; innerDepth <= 52; innerDepth++ {
		var c Cache[int]
		var inHook atomic.Bool
		c = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
			if r != EvictionReasonDeleted || k != "k1" || !inHook.CompareAndSwap(false, true) {
				return
			}
			_ = p14c1SpawnMidHelper(t, innerDepth, &hitWindow, []byte("deliverCallbacks"), func() {
				_, ok := c.Delete("k2")
				assert.True(t, ok)
			})
		}))
		_, err := c.Put("k1", 1)
		require.NoError(t, err)
		_, err = c.Put("k2", 2)
		require.NoError(t, err)

		done := make(chan struct{})
		go func() {
			defer close(done)
			pprof.Do(context.Background(), pprof.Labels("req", "p14c1-helper-evict"), func(context.Context) {
				_ = recurseOuterDeep(55, func() {
					_, ok := c.Delete("k1")
					assert.True(t, ok)
				})
			})
		}()
		waitDeepTestDone(t, done, "positive control OnEvict helper at elided split")
	}
	assert.True(t, hitWindow.Load(), "expected positive control sweep to place p14c1SpawnMidHelper above elided deliverCallbacks")
}

func runElidedHookPositivePressureControl(t *testing.T) {
	t.Helper()
	var hitWindow atomic.Bool
	for innerDepth := 42; innerDepth <= 52; innerDepth++ {
		var c Cache[int]
		var mc *mapCache[int]
		var mu sync.Mutex
		var calls atomic.Int32
		c = NewMapCache[int](8, WithPressureFunc(func() float64 {
			mu.Lock()
			defer mu.Unlock()
			calls.Add(1)
			_ = p14c1SpawnMidHelper(t, innerDepth, &hitWindow, []byte("invokeAndStorePressure("), func() {
				_ = mc.EvaluateMemoryPressure()
			})
			return 0.25
		}))
		mc = c.(*mapCache[int])

		done := make(chan struct{})
		go func() {
			defer close(done)
			pprof.Do(context.Background(), pprof.Labels("req", "p14c1-helper-pressure"), func(context.Context) {
				_ = recurseOuterDeep(55, func() {
					_ = mc.EvaluateMemoryPressure()
				})
			})
		}()
		waitDeepTestDone(t, done, "positive control PressureFunc helper at elided split")
		assert.Equal(t, int32(1), calls.Load())
	}
	assert.True(t, hitWindow.Load(), "expected positive control sweep to place p14c1SpawnMidHelper above elided invokeAndStorePressure")
}

func TestPressure_DeepStackElidedHookDirectCallbackEntryIsolation(t *testing.T) {
	t.Run("OnEvict_SingleEntry_SharedCallbackElidedHook", func(t *testing.T) {
		hitWindow := false
		for depth := 42; depth <= 50; depth++ {
			if runElidedHookSharedOnEvictCase(t, depth, false) {
				hitWindow = true
			}
		}
		assert.True(t, hitWindow, "sweep must hit elided deliverCallbacks with shared OnEvict above split")
	})

	t.Run("OnEvict_PendingBatch_SharedCallbackElidedHook", func(t *testing.T) {
		hitWindow := false
		for depth := 42; depth <= 50; depth++ {
			if runElidedHookSharedOnEvictCase(t, depth, true) {
				hitWindow = true
			}
		}
		assert.True(t, hitWindow, "sweep must hit elided deliverCallbacksPendingBatch with shared OnEvict above split")
	})

	t.Run("PressureFunc_SharedCallbackElidedHook", func(t *testing.T) {
		hitWindow := false
		for depth := 42; depth <= 50; depth++ {
			if runElidedHookSharedPressureFuncCase(t, depth) {
				hitWindow = true
			}
		}
		assert.True(t, hitWindow, "sweep must hit elided invokeAndStorePressure with shared PressureFunc above split")
	})

	t.Run("PositiveControl_SpawnMidHelperAtElidedSplit", func(t *testing.T) {
		t.Run("OnEvict", runElidedHookPositiveOnEvictControl)
		t.Run("PressureFunc", runElidedHookPositivePressureControl)
	})

	t.Run("Unit_DirectCallbackEntryAboveElidedSplit", func(t *testing.T) {
		var p pressureState
		sharedFn := func() float64 { return 0.1 }
		p.options.PressureFunc = sharedFn
		cbSym := funcSymbolBytes(sharedFn)
		require.NotEmpty(t, cbSym)

		blkWithCallbackAt50 := []byte(
			"goroutine 99 [chan receive]:\n" +
				"example.com/pkg.innerWork()\n\t/src/w.go:10 +0x10\n" +
				string(cbSym) + "()\n\t/src/cb.go:20 +0x10\n" +
				"...15 frames elided...\n" +
				"example.com/pkg.outer()\n\t/src/o.go:5 +0x10\n",
		)
		splitIdx := findElidedLineStart(blkWithCallbackAt50)
		require.Positive(t, splitIdx)
		assert.True(t, isOnlyDirectCallbackEntryAboveElidedSplit(blkWithCallbackAt50, splitIdx, cbSym, p.matchesRegisteredPressureFuncSym))
		assert.False(t, isOnlyDirectCallbackEntryAboveElidedSplit(blkWithCallbackAt50, splitIdx, []byte("example.com/pkg.spawnMid"), p.matchesRegisteredPressureFuncSym))

		blkWithHelperAt50 := []byte(
			"goroutine 99 [chan receive]:\n" +
				"example.com/pkg.innerWork()\n\t/src/w.go:10 +0x10\n" +
				"example.com/pkg.spawnMid()\n\t/src/m.go:20 +0x10\n" +
				"...15 frames elided...\n" +
				"example.com/pkg.outer()\n\t/src/o.go:5 +0x10\n",
		)
		splitIdx2 := findElidedLineStart(blkWithHelperAt50)
		require.Positive(t, splitIdx2)
		assert.False(t, isOnlyDirectCallbackEntryAboveElidedSplit(blkWithHelperAt50, splitIdx2, []byte("example.com/pkg.spawnMid"), p.matchesRegisteredPressureFuncSym))
	})
}

func assertSlotInHookEvenAndLoadSnap(t *testing.T, mc *mapCache[int], slotKind int, h1GID uint64) samplerSlotSnap {
	t.Helper()
	switch slotKind {
	case samplerSlotPrimary:
		assert.Zero(t, mc.primaryInHookSeq.Load()&1, "primaryInHookSeq must be even after PressureFunc returns")
		snap, ok := mc.loadPrimarySlotSnap(mc.activeSamplerSig())
		require.True(t, ok)
		return snap
	case samplerSlotFallback:
		assert.Zero(t, mc.fallbackInHookSeq.Load()&1, "fallbackInHookSeq must be even after PressureFunc returns")
		snap, ok := mc.loadFallbackSlotSnap()
		require.True(t, ok)
		return snap
	default:
		v, ok := mc.overflowSamplingGIDs.Load(h1GID)
		require.True(t, ok)
		info := extractOverflowSamplerInfo(v)
		require.NotNil(t, info.inHookSeq)
		assert.Zero(t, info.inHookSeq.Load()&1, "overflow inHookSeq must be even after PressureFunc returns")
		return samplerSlotSnap{
			sGID:        h1GID,
			sParentGID:  info.parentGID,
			panicEpoch:  info.startPanicEpoch,
			snapSeq:     info.startSnapSeq,
			sampleSeq:   info.sampleSeq,
			slotTagAddr: info.slotTagAddr,
			inHookSeq:   info.inHookSeq,
			slot:        samplerSlotOverflow,
		}
	}
}

func checkUnrelatedExitedPeerNotSampling(t *testing.T, mc *mapCache[int]) {
	t.Helper()
	unrelChildDone := make(chan struct{})
	var unrelMatched atomic.Bool
	go func() {
		p14c1SharedPreEntryFrame(func() {
			uParentGID := currentTestGID()
			go func() {
				defer close(unrelChildDone)
				waitUntilGIDAbsent(t, uParentGID)
				sampling, _, _ := mc.checkSamplingGoroutineOrChildSlow()
				unrelMatched.Store(sampling)
			}()
		})
	}()
	waitDeepTestDone(t, unrelChildDone, "unrelated exited-parent peer sampling check")
	assert.False(t, unrelMatched.Load(), "unrelated exited-parent peer sharing pre-entry frame must not match post-hook H1")
}

func queueStarvingPressureWriteLocker(t *testing.T, mc *mapCache[int], h1GID uint64, releaseH1 chan struct{}) (releaseW chan struct{}, wDone chan struct{}) {
	t.Helper()
	mc.pressureWriteMu.Lock()
	close(releaseH1)
	waitForGoroutineBlockCondition(t, h1GID, "H1 parked in storeSampledPressureWithSeq", func(blk []byte) bool {
		return bytes.Contains(blk, []byte("storeSampledPressureWithSeq")) && bytes.Contains(blk, []byte("sync.(*Mutex).Lock"))
	})

	wGIDCh := make(chan uint64, 1)
	wAcquired := make(chan struct{})
	releaseW = make(chan struct{})
	wDone = make(chan struct{})
	go func() {
		defer close(wDone)
		wGIDCh <- currentTestGID()
		mc.pressureWriteMu.Lock()
		close(wAcquired)
		<-releaseW
		mc.pressureWriteMu.Unlock()
	}()
	wGID := <-wGIDCh
	waitForGoroutineBlockCondition(t, wGID, "W queued on pressureWriteMu", func(blk []byte) bool {
		return bytes.Contains(blk, []byte("sync.(*Mutex).Lock"))
	})
	// Force sync.Mutex into starvation mode so H1's Unlock in storeSampledPressureWithSeq
	// performs a strict FIFO handoff to W instead of allowing H1 to barge in teardown.
	seqBefore := mc.lastSampledSeq.Load()
	time.Sleep(2 * time.Millisecond)
	mc.pressureWriteMu.Unlock()
	if mc.lastSampledSeq.Load() == seqBefore && mc.pressureWriteMu.TryLock() {
		time.Sleep(2 * time.Millisecond)
		mc.pressureWriteMu.Unlock()
	}
	waitDeepTestDone(t, wAcquired, "W to acquire pressureWriteMu")
	return releaseW, wDone
}

func isH1TeardownParkedBlk(blk, sharedSym []byte) bool {
	if bytes.Contains(blk, []byte("invokeAndStorePressure(")) ||
		!bytes.Contains(blk, framesElidedMarker) ||
		!bytes.Contains(blk, []byte("sync.(*Mutex).Lock")) {
		return false
	}
	splitIdx := findElidedLineStart(blk)
	return splitIdx > 0 && containsCreatorCallFrame(blk[:splitIdx], sharedSym)
}

func waitForH1TeardownPark(h1GID uint64, h1Done <-chan struct{}, sharedSym []byte) bool {
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		select {
		case <-h1Done:
			return false
		default:
		}
		allStacks, bufPtr := captureAllGoroutineStacks()
		blk, _, _, found := findGoroutineBlockByID(allStacks, h1GID)
		parked := found && isH1TeardownParkedBlk(blk, sharedSym)
		releaseAllGoroutineStacks(bufPtr)
		if parked {
			return true
		}
		runtime.Gosched()
		time.Sleep(time.Millisecond)
	}
	return false
}

func tryParkH1InPostHookTeardownOnce(t *testing.T, slotKind int) bool {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var armed atomic.Bool
	var h1Entered atomic.Bool
	h1InHook := make(chan struct{})
	releaseH1 := make(chan struct{})
	dReady := make(chan struct{})
	releaseD := make(chan struct{})
	dDone := make(chan struct{})
	var dMatched atomic.Bool
	var h1GID atomic.Uint64

	blockerEntered := make(chan struct{}, 2)
	releaseBlockers := make(chan struct{})
	var blockersRemaining atomic.Int32
	blockersRemaining.Store(int32(slotKind))

	c = NewMapCache[int](16, WithPressureFunc(func() float64 {
		if !armed.Load() {
			return 0.10
		}
		if blockersRemaining.Add(-1) >= 0 {
			blockerEntered <- struct{}{}
			<-releaseBlockers
			return 0.10
		}
		if h1Entered.CompareAndSwap(false, true) {
			h1GID.Store(currentTestGID())
			go func() {
				defer close(dDone)
				pprof.Do(context.Background(), pprof.Labels("req", "p14c1b-detached"), func(context.Context) {
					close(dReady)
					<-releaseD
					sampling, _, _ := mc.checkSamplingGoroutineOrChildSlow()
					dMatched.Store(sampling)
				})
			}()
			<-dReady
			close(h1InHook)
			<-releaseH1
			return 0.10
		}
		return 0.10
	}))
	mc = c.(*mapCache[int])
	_, err := c.Put("seed", 1)
	require.NoError(t, err)
	armed.Store(true)

	var blockerWG sync.WaitGroup
	for range slotKind {
		blockerWG.Go(func() {
			_ = mc.EvaluateMemoryPressure()
		})
		<-blockerEntered
	}

	h1Done := make(chan struct{})
	go func() {
		defer close(h1Done)
		pprof.Do(context.Background(), pprof.Labels("req", "p14c1b-h1-teardown"), func(context.Context) {
			_ = recurseOuterDeep(80, func() {
				p14c1SharedPreEntryFrame(func() {
					_ = recurseOuterDeep(25, func() {
						_ = mc.EvaluateMemoryPressure()
					})
				})
			})
		})
	}()
	waitDeepTestDone(t, h1InHook, "H1 to enter PressureFunc")

	releaseW, wDone := queueStarvingPressureWriteLocker(t, mc, h1GID.Load(), releaseH1)
	if !waitForH1TeardownPark(h1GID.Load(), h1Done, funcSymbolBytes(p14c1SharedPreEntryFrame)) {
		close(releaseW)
		close(releaseD)
		close(releaseBlockers)
		<-wDone
		<-dDone
		<-h1Done
		blockerWG.Wait()
		return false
	}

	_ = assertSlotInHookEvenAndLoadSnap(t, mc, slotKind, h1GID.Load())
	// 1. Live unrelated exited-parent peer sharing p14c1SharedPreEntryFrame must NOT match H1.
	checkUnrelatedExitedPeerNotSampling(t, mc)
	// 2. Live detached child of H1 must NOT match H1 after PressureFunc returned.
	close(releaseD)
	waitDeepTestDone(t, dDone, "detached child sampling check")
	assert.False(t, dMatched.Load(), "detached child must not match post-hook teardown H1 when inHookSeq is even")

	close(releaseW)
	close(releaseBlockers)
	waitDeepTestDone(t, wDone, "W to release pressureWriteMu")
	waitDeepTestDone(t, h1Done, "H1 teardown to finish")
	blockerWG.Wait()
	return true
}

func runOutsideHookPressureSlotLiveTeardown(t *testing.T, slotKind int) {
	t.Helper()
	for range 20 {
		if tryParkH1InPostHookTeardownOnce(t, slotKind) {
			return
		}
	}
	require.FailNowf(t, "failed to park H1", "failed to park H1 in post-hook teardown for slot %d after 20 attempts", slotKind)
}

func testOutsideHookEvictPostHookResolveMu(t *testing.T) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	h1InHook := make(chan struct{})
	releaseH1 := make(chan struct{})
	dReady := make(chan struct{})
	releaseD := make(chan struct{})
	dDone := make(chan struct{})
	var h1GID atomic.Uint64
	var h1DoneFlag atomic.Bool
	var k2AfterH1, k3AfterH1 atomic.Bool

	c = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		switch k {
		case "k1":
			h1GID.Store(currentTestGID())
			go func() {
				defer close(dDone)
				pprof.Do(context.Background(), pprof.Labels("req", "evict-detached-child"), func(context.Context) {
					close(dReady)
					<-releaseD
					_, ok := c.Delete("k3")
					assert.True(t, ok)
				})
			}()
			<-dReady
			close(h1InHook)
			<-releaseH1
			h1DoneFlag.Store(true)
		case "k2":
			k2AfterH1.Store(h1DoneFlag.Load())
		case "k3":
			k3AfterH1.Store(h1DoneFlag.Load())
		}
	}))
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)
	_, err = c.Put("k3", 3)
	require.NoError(t, err)

	h1Done := make(chan struct{})
	go func() {
		defer close(h1Done)
		pprof.Do(context.Background(), pprof.Labels("req", "p14c1b-evict-post"), func(context.Context) {
			_ = recurseOuterDeep(80, func() {
				p14c1SharedPreEntryFrame(func() {
					_ = recurseOuterDeep(25, func() {
						_, ok := c.Delete("k1")
						assert.True(t, ok)
					})
				})
			})
		})
	}()
	waitDeepTestDone(t, h1InHook, "H1 to enter OnEvict")

	mc.evictCallbackResolveMu.Lock()
	close(releaseH1)

	sharedSym := funcSymbolBytes(p14c1SharedPreEntryFrame)
	waitForGoroutineBlockCondition(t, h1GID.Load(), "H1 parked on evictCallbackResolveMu post-hook", func(blk []byte) bool {
		if bytes.Contains(blk, []byte("deliverCallbacks")) || !bytes.Contains(blk, framesElidedMarker) {
			return false
		}
		if !bytes.Contains(blk, []byte("drainAndFinalizeEvictCallbackSlow")) {
			return false
		}
		splitIdx := findElidedLineStart(blk)
		return splitIdx > 0 && containsCreatorCallFrame(blk[:splitIdx], sharedSym)
	})
	_, _, inHook := mc.currentEvictHookPhase()
	assert.False(t, inHook, "evict hook phase must be outside-hook while parked in unlockEvictCallbackSlow")

	unrelDone := make(chan struct{})
	go func() {
		p14c1SharedPreEntryFrame(func() {
			uParentGID := currentTestGID()
			go func() {
				defer close(unrelDone)
				waitUntilGIDAbsent(t, uParentGID)
				_, ok := c.Delete("k2")
				assert.True(t, ok)
			}()
		})
	}()
	close(releaseD)

	waitForEvictSlowWaitersCount(t, mc, 2, unrelDone, dDone)
	assert.Zero(t, mc.evictPendingEnqueues.Load(), "neither unrelated peer nor detached child may enqueue pending while H1 is outside hook")

	mc.evictCallbackResolveMu.Unlock()
	waitDeepTestDone(t, h1Done, "H1 evict post-hook to finish")
	waitDeepTestDone(t, unrelDone, "unrelated peer Delete to finish")
	waitDeepTestDone(t, dDone, "detached child Delete to finish")
	assert.True(t, k2AfterH1.Load())
	assert.True(t, k3AfterH1.Load())
}

func testOutsideHookEvictPreHookResolveMu(t *testing.T) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var h1GID atomic.Uint64

	c = NewMapCache[int](8, WithOnEvictEntry(func(_ string, _ int, _ EvictionReason) {}))
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)

	mc.evictCallbackResolveMu.Lock()
	h1Started := make(chan struct{})
	h1Done := make(chan struct{})
	go func() {
		defer close(h1Done)
		h1GID.Store(currentTestGID())
		close(h1Started)
		pprof.Do(context.Background(), pprof.Labels("req", "p14c1b-evict-pre"), func(context.Context) {
			_ = recurseOuterDeep(80, func() {
				p14c1SharedPreEntryFrame(func() {
					_ = recurseOuterDeep(25, func() {
						_, ok := c.Delete("k1")
						assert.True(t, ok)
					})
				})
			})
		})
	}()
	<-h1Started

	sharedSym := funcSymbolBytes(p14c1SharedPreEntryFrame)
	waitForGoroutineBlockCondition(t, h1GID.Load(), "H1 parked on evictCallbackResolveMu pre-hook", func(blk []byte) bool {
		if bytes.Contains(blk, []byte("deliverCallbacks")) || !bytes.Contains(blk, framesElidedMarker) {
			return false
		}
		if !bytes.Contains(blk, []byte("registerSlowEvictHolder")) {
			return false
		}
		splitIdx := findElidedLineStart(blk)
		return splitIdx > 0 && containsCreatorCallFrame(blk[:splitIdx], sharedSym)
	})

	allStacks, bufPtr, inHook := mc.captureAllStacksWithEvictInHook()
	assert.False(t, inHook, "captureAllStacksWithEvictInHook must report inHook==false pre-hook in invokeLockedNoFastTagSlow")
	peerStack := []byte(fmt.Sprintf(
		"goroutine 999990 [running]:\nexample.com/pkg.peer()\n\t/src/p.go:10 +0x10\ncreated by %s in goroutine 999989\n\t/src/pressure_test.go:10051 +0x10\n",
		string(sharedSym),
	))
	detachedStack := []byte(fmt.Sprintf(
		"goroutine 999991 [running]:\nexample.com/pkg.child()\n\t/src/c.go:10 +0x10\ncreated by %s in goroutine %d\n\t/src/pressure_test.go:10051 +0x10\n",
		string(sharedSym), h1GID.Load(),
	))
	holdSeq := mc.evictHoldSeq.Load()
	startSnap := mc.evictStartSnapSeq.Load()
	assert.False(t, mc.findExactEvictHolder(allStacks, peerStack, 999989, sharedSym, h1GID.Load(), holdSeq, startSnap, inHook))
	assert.False(t, mc.findExactEvictHolder(allStacks, detachedStack, h1GID.Load(), sharedSym, h1GID.Load(), holdSeq, startSnap, inHook))
	releaseAllGoroutineStacks(bufPtr)

	mc.evictCallbackResolveMu.Unlock()
	waitDeepTestDone(t, h1Done, "H1 pre-hook evict to finish")
}

func TestPressure_DeepStackOutsideHookPreEntryNoFalseMatch(t *testing.T) {
	t.Run("PressureFunc_PostHook_Primary", func(t *testing.T) {
		runOutsideHookPressureSlotLiveTeardown(t, samplerSlotPrimary)
	})
	t.Run("PressureFunc_PostHook_Fallback", func(t *testing.T) {
		runOutsideHookPressureSlotLiveTeardown(t, samplerSlotFallback)
	})
	t.Run("PressureFunc_PostHook_Overflow", func(t *testing.T) {
		runOutsideHookPressureSlotLiveTeardown(t, samplerSlotOverflow)
	})
	t.Run("OnEvict_PostHook_UnlockResolveMu", testOutsideHookEvictPostHookResolveMu)
	t.Run("OnEvict_PreHook_InvokeLockedResolveMu", testOutsideHookEvictPreHookResolveMu)
}

//go:noinline
func p14c2PanicInsideElidedBottom50(t *testing.T) {
	t.Helper()
	stack, bufPtr := captureCurrentGoroutineStack()
	assert.True(t, bytes.Contains(stack, framesElidedMarker), "expected elided stack with hook in bottom-50")
	assert.True(t, bytes.Contains(stack, []byte("invokeAndStorePressure(")), "expected invokeAndStorePressure in bottom-50")
	assert.False(t, bytes.Contains(stack, []byte("p14c2SpawnOrphanAboveHook")), "expected p14c2SpawnOrphanAboveHook elided above hook")
	releaseCurrentGoroutineStack(bufPtr)
	panic("p14c2 bottom-50 hook panic")
}

//go:noinline
func p14c2SpawnOrphanAboveHook(t *testing.T, grandGIDCh chan<- uint64, releaseGrand <-chan struct{}, grandExited chan<- struct{}, panicFn func()) {
	t.Helper()
	ready := make(chan struct{})
	go func() {
		midGID := currentTestGID()
		go func() {
			defer close(grandExited)
			waitUntilGIDAbsent(t, midGID)
			grandGIDCh <- currentTestGID()
			close(ready)
			<-releaseGrand
		}()
	}()
	<-ready
	_ = recurseInnerDeep(60, panicFn)
}

//go:noinline
func p14c2SharedFn(t *testing.T, spawnUnrelated bool, fn func(), unrelGIDCh chan<- uint64, ready chan<- struct{}, release <-chan struct{}, exited chan<- struct{}) {
	t.Helper()
	if spawnUnrelated {
		uParentGID := currentTestGID()
		go func() {
			defer close(exited)
			waitUntilGIDAbsent(t, uParentGID)
			unrelGIDCh <- currentTestGID()
			close(ready)
			<-release
		}()
		return
	}
	fn()
}

func testP14C2HookInBottom50RecordsElidedOrphan(t *testing.T) {
	t.Helper()
	grandGIDCh := make(chan uint64, 1)
	releaseGrand := make(chan struct{})
	grandExited := make(chan struct{})
	defer func() {
		close(releaseGrand)
		<-grandExited
	}()

	panicFn := func() {
		p14c2PanicInsideElidedBottom50(t)
	}
	c := NewMapCache[int](8, WithPressureFunc(func() float64 {
		// Place p14c2SpawnOrphanAboveHook >50 frames from bottom and >50 frames from top (elided),
		// while invokeAndStorePressure sits comfortably in the bottom-50.
		_ = recurseInnerDeep(25, func() {
			p14c2SpawnOrphanAboveHook(t, grandGIDCh, releaseGrand, grandExited, panicFn)
		})
		return 0.1
	}))
	mc := c.(*mapCache[int])

	done := make(chan struct{})
	var sawPanic atomic.Bool
	go func() {
		defer close(done)
		defer func() {
			if r := recover(); r != nil {
				sawPanic.Store(true)
			}
		}()
		_ = recurseOuterDeep(25, func() {
			_ = mc.EvaluateMemoryPressure()
		})
	}()
	waitDeepTestDone(t, done, "P14-C2 bottom-50 panic")
	assert.True(t, sawPanic.Load())

	grandGID := <-grandGIDCh
	require.NotZero(t, grandGID)
	mc.panickedMu.Lock()
	_, inDesc := mc.panickedDescMap[grandGID]
	mc.panickedMu.Unlock()
	assert.True(t, inDesc, "orphan grandchild GID %d must be recorded when invokeAndStorePressure is in bottom-50", grandGID)
	assert.True(t, mc.isPanickedDescendantForEpoch(grandGID, mc.panickedSamplerEpoch.Load()))
}

func testP14C2HookInTop50DoesNotTaintUnrelatedOrphan(t *testing.T) {
	t.Helper()
	unrelGIDCh := make(chan uint64, 1)
	releaseUnrel := make(chan struct{})
	unrelExited := make(chan struct{})
	inHook := make(chan struct{})
	unrelReady := make(chan struct{})
	defer func() {
		close(releaseUnrel)
		<-unrelExited
	}()

	c := NewMapCache[int](8, WithPressureFunc(func() float64 {
		p14c2SharedFn(t, false, func() {
			close(inHook)
			<-unrelReady
			stack, bufPtr := captureCurrentGoroutineStack()
			assert.True(t, bytes.Contains(stack, framesElidedMarker), "expected elided stack with hook in top-50")
			assert.True(t, bytes.Contains(stack, []byte("invokeAndStorePressure(")), "expected invokeAndStorePressure in top-50")
			assert.Equal(t, 1, bytes.Count(stack, []byte("p14c2SharedFn(")), "expected outer p14c2SharedFn below hook to be elided")
			releaseCurrentGoroutineStack(bufPtr)
			panic("p14c2 top-50 hook panic")
		}, nil, nil, nil, nil)
		return 0.1
	}))
	mc := c.(*mapCache[int])

	done := make(chan struct{})
	var sawPanic atomic.Bool
	go func() {
		defer close(done)
		defer func() {
			if r := recover(); r != nil {
				sawPanic.Store(true)
			}
		}()
		_ = recurseOuterDeep(55, func() {
			p14c2SharedFn(t, false, func() {
				_ = recurseOuterDeep(45, func() {
					_ = mc.EvaluateMemoryPressure()
				})
			}, nil, nil, nil, nil)
		})
	}()
	waitDeepTestDone(t, inHook, "P14-C2 top-50 sampler to enter PressureFunc")
	// Spawn an actually UNRELATED parent goroutine from the test goroutine (not from the sampler!)
	// calling p14c2SharedFn which spawns U_orphan directly and exits.
	go func() {
		p14c2SharedFn(t, true, nil, unrelGIDCh, unrelReady, releaseUnrel, unrelExited)
	}()
	waitDeepTestDone(t, done, "P14-C2 top-50 panic")
	assert.True(t, sawPanic.Load())

	unrelGID := <-unrelGIDCh
	require.NotZero(t, unrelGID)
	mc.panickedMu.Lock()
	_, inDesc := mc.panickedDescMap[unrelGID]
	mc.panickedMu.Unlock()
	assert.False(t, inDesc, "unrelated orphan GID %d must NOT be tainted when outer sharedFn below hook was elided", unrelGID)
	assert.False(t, mc.isPanickedDescendantForEpoch(unrelGID, mc.panickedSamplerEpoch.Load()))
}

func TestPressure_DeepStackAbnormalSamplerExitElidedCapture(t *testing.T) {
	t.Run("HookInBottom50_ElidedSpawnOrphanRecorded", testP14C2HookInBottom50RecordsElidedOrphan)
	t.Run("HookInTop50_ElidedSharedFnBelowHookNotTainted", testP14C2HookInTop50DoesNotTaintUnrelatedOrphan)
}

func runDeepStackOnEvictPprofDoCase(t *testing.T, pprofInCallback, exitedIntermediate bool) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var mu sync.Mutex
	var evicted []string
	var inK1 atomic.Bool

	c = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		mu.Lock()
		evicted = append(evicted, k)
		mu.Unlock()
		if k != "k1" || !inK1.CompareAndSwap(false, true) {
			return
		}
		tag, hasFast := mc.activeFastEvictTag()
		assert.True(t, hasFast, "unlabeled OnEvict holder should use fast evict tag")
		assert.Zero(t, mc.evictCallbackGID.Load(), "unlabeled OnEvict holder should keep evictCallbackGID==0 before contention")
		_ = recurseInnerDeep(55, func() {
			assertCurrentStackElidedWithoutMarker(t, fastEvictCallbackMarkers[tag])
			runSpawn := func() {
				if exitedIntermediate {
					spawnDeepEvictExitedIntermediateGrandchild(t, c)
					return
				}
				childDone := make(chan struct{})
				go func() {
					defer close(childDone)
					del := func() {
						_, ok := c.Delete("k2")
						assert.True(t, ok)
					}
					if !pprofInCallback {
						pprof.Do(context.Background(), pprof.Labels("child", "evict-p14c3"), func(context.Context) {
							del()
						})
						return
					}
					del()
				}()
				<-childDone
			}
			if pprofInCallback {
				pprof.Do(context.Background(), pprof.Labels("cb", "evict-p14c3"), func(context.Context) {
					runSpawn()
				})
				return
			}
			runSpawn()
		})
	}))
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	done := make(chan struct{})
	var k2DeliveredBeforeReturn atomic.Bool
	go func() {
		defer close(done)
		_ = recurseOuterDeep(55, func() {
			_, ok := c.Delete("k1")
			assert.True(t, ok)
			mu.Lock()
			k2DeliveredBeforeReturn.Store(slices.Contains(evicted, "k2"))
			mu.Unlock()
		})
	}()
	waitDeepTestDone(t, done, "OnEvict 55+55 pprof.Do")
	assert.True(t, k2DeliveredBeforeReturn.Load())
	mu.Lock()
	assert.Equal(t, []string{"k1", "k2"}, evicted)
	mu.Unlock()
}

//go:noinline
func spawnDeepPressureExitedIntermediateGrandchild(t *testing.T, c Cache[int], mc *mapCache[int], pprofInGrand bool) {
	t.Helper()
	grandDone := make(chan struct{})
	go func() {
		midGID := currentTestGID()
		go func() {
			defer close(grandDone)
			waitUntilGIDAbsent(t, midGID)
			run := func() {
				_ = mc.EvaluateMemoryPressure()
				_, ok := c.Delete("k1")
				assert.True(t, ok)
			}
			if pprofInGrand {
				pprof.Do(context.Background(), pprof.Labels("grand", "pressure-p14c4"), func(context.Context) {
					run()
				})
				return
			}
			run()
		}()
	}()
	<-grandDone
}

func runDeepStackPressureFuncPprofDoCase(t *testing.T, pprofInCallback, exitedIntermediate bool) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var pressureMu sync.Mutex
	var calls atomic.Int32
	var armed atomic.Bool

	c = NewMapCache[int](8,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			pressureMu.Lock()
			defer pressureMu.Unlock()
			calls.Add(1)
			tag, hasFast := mc.activeFastPrimaryTag()
			assert.True(t, hasFast, "unlabeled primary sampler should use fast primary tag")
			assert.Zero(t, mc.samplingGID.Load(), "unlabeled primary sampler should keep samplingGID==0 before contention")
			_ = recurseInnerDeep(55, func() {
				assertCurrentStackElidedWithoutMarker(t, fastPrimarySamplerMarkers[tag])
				runSpawn := func() {
					if exitedIntermediate {
						spawnDeepPressureExitedIntermediateGrandchild(t, c, mc, !pprofInCallback)
						return
					}
					childDone := make(chan struct{})
					go func() {
						defer close(childDone)
						run := func() {
							_ = mc.EvaluateMemoryPressure()
							_, ok := c.Delete("k1")
							assert.True(t, ok)
						}
						if !pprofInCallback {
							pprof.Do(context.Background(), pprof.Labels("child", "pressure-p14c4"), func(context.Context) {
								run()
							})
							return
						}
						run()
					}()
					<-childDone
				}
				if pprofInCallback {
					pprof.Do(context.Background(), pprof.Labels("cb", "pressure-p14c4"), func(context.Context) {
						runSpawn()
					})
					return
				}
				runSpawn()
			})
			return 0.25
		}),
	)
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	reclaimBefore := mc.reclaimEpoch.Load()
	extBefore := mc.externalReclaimEpoch.Load()
	armed.Store(true)

	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = recurseOuterDeep(55, func() {
			_ = mc.EvaluateMemoryPressure()
		})
	}()
	waitDeepTestDone(t, done, "PressureFunc 55+55 pprof.Do")
	assert.Equal(t, int32(1), calls.Load(), "awaited descendant at 55+55 with pprof.Do must not re-invoke PressureFunc")
	assert.Equal(t, reclaimBefore+1, mc.reclaimEpoch.Load())
	assert.Equal(t, extBefore, mc.externalReclaimEpoch.Load(), "re-entrant Delete must be attributed to primary sampler, not externalReclaimEpoch")
	assert.True(t, mc.pressureInitialized.Load())
	assert.False(t, mc.pressureNeedsRefresh.Load())
	assert.InDelta(t, 0.25, math.Float64frombits(mc.cachedPressureBits.Load()), 1e-12)
}

func TestPressure_DeepStackPprofDoReentrancy(t *testing.T) {
	t.Run("OnEvict_Unlabeled_55Plus55_PprofDoInCallbackBeforeSpawn", func(t *testing.T) {
		runDeepStackOnEvictPprofDoCase(t, true, false)
	})
	t.Run("OnEvict_Unlabeled_55Plus55_PprofDoInAwaitedChild", func(t *testing.T) {
		runDeepStackOnEvictPprofDoCase(t, false, false)
	})
	t.Run("OnEvict_Unlabeled_55Plus55_ExitedIntermediateGrandchild_PprofDoInCallback", func(t *testing.T) {
		runDeepStackOnEvictPprofDoCase(t, true, true)
	})
	t.Run("PressureFunc_Unlabeled_55Plus55_PprofDoInCallbackBeforeSpawn", func(t *testing.T) {
		runDeepStackPressureFuncPprofDoCase(t, true, false)
	})
	t.Run("PressureFunc_Unlabeled_55Plus55_PprofDoInAwaitedChild", func(t *testing.T) {
		runDeepStackPressureFuncPprofDoCase(t, false, false)
	})
	t.Run("PressureFunc_Unlabeled_55Plus55_ExitedIntermediateGrandchild_PprofDoInCallback", func(t *testing.T) {
		runDeepStackPressureFuncPprofDoCase(t, true, true)
	})
}

func testFailClosedFallbackOnEvictDeepStack(t *testing.T) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var inK1 atomic.Bool
	var evicted []string
	var mu sync.Mutex

	c = NewMapCache[int](8, WithOnEvictEntry(func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		mu.Lock()
		evicted = append(evicted, k)
		mu.Unlock()
		if k != "k1" || !inK1.CompareAndSwap(false, true) {
			return
		}
		assert.NotZero(t, mc.evictCallbackGID.Load(), "deep-stack !fastOK fallback must eagerly publish evictCallbackGID")
		_, hasFast := mc.activeFastEvictTag()
		assert.False(t, hasFast, "deep-stack !fastOK fallback must refuse fast evict tag")
		_ = recurseInnerDeep(55, func() {
			pprof.Do(context.Background(), pprof.Labels("fb", "evict"), func(context.Context) {
				childDone := make(chan struct{})
				go func() {
					defer close(childDone)
					_, ok := c.Delete("k2")
					assert.True(t, ok)
				}()
				<-childDone
			})
		})
	}))
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = recurseOuterDeep(55, func() {
			_, ok := c.Delete("k1")
			assert.True(t, ok)
		})
	}()
	waitDeepTestDone(t, done, "fail-closed !fastOK OnEvict deep stack")
	mu.Lock()
	assert.Equal(t, []string{"k1", "k2"}, evicted)
	mu.Unlock()
}

func testFailClosedFallbackPressureFuncDeepStack(t *testing.T) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var pressureMu sync.Mutex
	var calls atomic.Int32
	var armed atomic.Bool

	c = NewMapCache[int](8, WithPressureFunc(func() float64 {
		if !armed.Load() {
			return 0.10
		}
		pressureMu.Lock()
		defer pressureMu.Unlock()
		calls.Add(1)
		assert.NotZero(t, mc.samplingGID.Load(), "deep-stack !fastOK fallback must eagerly publish samplingGID")
		_, hasFast := mc.activeFastPrimaryTag()
		assert.False(t, hasFast, "deep-stack !fastOK fallback must refuse fast primary tag")
		_ = recurseInnerDeep(55, func() {
			pprof.Do(context.Background(), pprof.Labels("fb", "pressure"), func(context.Context) {
				childDone := make(chan struct{})
				go func() {
					defer close(childDone)
					_ = mc.EvaluateMemoryPressure()
					_, ok := c.Delete("k1")
					assert.True(t, ok)
				}()
				<-childDone
			})
		})
		return 0.25
	}))
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	armed.Store(true)

	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = recurseOuterDeep(55, func() {
			_ = mc.EvaluateMemoryPressure()
		})
	}()
	waitDeepTestDone(t, done, "fail-closed !fastOK PressureFunc deep stack")
	assert.Equal(t, int32(1), calls.Load())
}

//go:noinline
func recurseInlineChainOuter(blocks int, fn func()) {
	if blocks <= 0 {
		fn()
		return
	}
	inlineChainStep01(blocks-1, fn)
}

func inlineChainStep01(blocks int, fn func()) { inlineChainStep02(blocks, fn) }
func inlineChainStep02(blocks int, fn func()) { inlineChainStep03(blocks, fn) }
func inlineChainStep03(blocks int, fn func()) { inlineChainStep04(blocks, fn) }
func inlineChainStep04(blocks int, fn func()) { inlineChainStep05(blocks, fn) }
func inlineChainStep05(blocks int, fn func()) { inlineChainStep06(blocks, fn) }
func inlineChainStep06(blocks int, fn func()) { recurseInlineChainOuter(blocks, fn) }

func testFailClosedFallbackUncontendedZeroAllocs(t *testing.T) {
	t.Helper()

	// Under -d=checkptr=2, Go stdlib's inlined math.Float64bits escapes its
	// float64 argument to the heap. Still execute all Put/Replace paths under
	// checkptr=2 for pointer verification, and assert 0 allocs whenever
	// math.Float64bits itself is allocation-free.
	var floatBitsSink uint64
	floatBitsProbe := 0.10
	checkAllocs := testing.AllocsPerRun(10, func() {
		floatBitsSink = math.Float64bits(floatBitsProbe)
	}) == 0
	runtime.KeepAlive(floatBitsSink)

	for _, b := range []Backend{BackendMap, BackendRadix, BackendArenaRadix} {
		t.Run(b.String(), func(t *testing.T) {
			var pressureCalls atomic.Uint64
			var evictedVal int
			var evictedKey string
			var evictedReason EvictionReason

			valCache := New[int](8,
				WithBackend(b),
				WithPressureFunc(func() float64 {
					pressureCalls.Add(1)
					return 0.10
				}),
				WithOnEvictValue(func(v int, r EvictionReason) {
					evictedVal = v
					evictedReason = r
				}),
			)
			_, err := valCache.Put("alpha/beta/pin", 0)
			require.NoError(t, err)
			_, err = valCache.Put("alpha/beta/gamma/delta", 1)
			require.NoError(t, err)

			putValAllocs := testing.AllocsPerRun(50, func() {
				_, _ = valCache.Put("alpha/beta/gamma/delta", 2)
			})
			replaceValAllocs := testing.AllocsPerRun(50, func() {
				_ = valCache.Replace("alpha/beta/gamma/delta", 3)
			})
			if checkAllocs {
				assert.Zero(t, putValAllocs, "fallback uncontended Put with PressureFunc+OnEvictValue must allocate 0 objects")
				assert.Zero(t, replaceValAllocs, "fallback uncontended Replace with PressureFunc+OnEvictValue must allocate 0 objects")
			}
			assert.Equal(t, 3, evictedVal)
			assert.Equal(t, EvictionReasonReplaced, evictedReason)

			entryCache := New[int](8,
				WithBackend(b),
				WithPressureFunc(func() float64 {
					pressureCalls.Add(1)
					return 0.10
				}),
				WithOnEvictEntry(func(k string, v int, r EvictionReason) {
					evictedKey = k
					evictedVal = v
					evictedReason = r
				}),
			)
			_, err = entryCache.Put("alpha/beta/pin", 0)
			require.NoError(t, err)
			_, err = entryCache.Put("alpha/beta/gamma/delta", 10)
			require.NoError(t, err)

			putEntryAllocs := testing.AllocsPerRun(50, func() {
				_, _ = entryCache.Put("alpha/beta/gamma/delta", 20)
			})
			replaceEntryAllocs := testing.AllocsPerRun(50, func() {
				_ = entryCache.Replace("alpha/beta/gamma/delta", 30)
			})
			if checkAllocs {
				assert.Zero(t, putEntryAllocs, "fallback uncontended Put with PressureFunc+OnEvictEntry must allocate 0 objects")
				assert.Zero(t, replaceEntryAllocs, "fallback uncontended Replace with PressureFunc+OnEvictEntry must allocate 0 objects")
			}
			assert.Equal(t, "alpha/beta/gamma/delta", evictedKey)
			assert.Equal(t, 30, evictedVal)
			assert.Equal(t, EvictionReasonReplaced, evictedReason)
			assert.Positive(t, pressureCalls.Load())
		})
	}
}

func TestPressure_RuntimeCurrentGoidAndParentFastAndFallback(t *testing.T) {
	t.Run("FastDiscoveryAndAccuracy", func(t *testing.T) {
		if !isLittleEndianHost() {
			t.Skip("runtime goid discovery is little-endian only")
		}
		require.GreaterOrEqual(t, mCurgWordIdx, 0, "mCurgWordIdx must be discovered on little-endian")
		require.GreaterOrEqual(t, gGoidByteOff, 0, "gGoidByteOff must be discovered on little-endian")
		require.GreaterOrEqual(t, gParentGoidByteOff, 0, "gParentGoidByteOff must be discovered on little-endian")

		done := make(chan struct{})
		go func() {
			defer close(done)
			outerGID, outerParent := currentStackGoidAndParent()
			fastGID, fastParent, ok := currentGoidAndParentFast()
			assert.True(t, ok)
			assert.Equal(t, outerGID, fastGID)
			assert.Equal(t, outerParent, fastParent)

			innerDone := make(chan struct{})
			go func() {
				defer close(innerDone)
				inGID, inParent := currentStackGoidAndParent()
				fGID, fParent, fOK := currentGoidAndParentFast()
				assert.True(t, fOK)
				assert.Equal(t, inGID, fGID)
				assert.Equal(t, inParent, fParent)
				assert.Equal(t, outerGID, fParent)
			}()
			<-innerDone
		}()
		<-done

		allocs := testing.AllocsPerRun(50, func() {
			_, _, _ = currentGoidAndParentFast()
		})
		assert.Zero(t, allocs, "currentGoidAndParentFast must allocate 0 objects")
	})

	t.Run("HasDeepLogicalOuterStackThreshold", func(t *testing.T) {
		assert.False(t, hasDeepLogicalOuterStack(), "shallow stack should not trigger deep outer stack guard")
		var deepResult bool
		_ = recurseOuterDeep(55, func() {
			deepResult = hasDeepLogicalOuterStack()
		})
		assert.True(t, deepResult, "depth 55 stack must trigger deep outer stack guard")

		var inlinedDeepResult bool
		recurseInlineChainOuter(6, func() {
			inlinedDeepResult = hasDeepLogicalOuterStack()
		})
		assert.True(t, inlinedDeepResult, ">= 36-frame inlined call chain must trigger deep outer stack guard")

		shallowAllocs := testing.AllocsPerRun(50, func() {
			_ = hasDeepLogicalOuterStack()
		})
		assert.Zero(t, shallowAllocs, "hasDeepLogicalOuterStack must allocate 0 objects on shallow stack")

		var deepAllocs float64
		recurseInlineChainOuter(6, func() {
			deepAllocs = testing.AllocsPerRun(50, func() {
				_ = hasDeepLogicalOuterStack()
			})
		})
		assert.Zero(t, deepAllocs, "hasDeepLogicalOuterStack must allocate 0 objects on deep inlined stack")
	})

	t.Run("FailClosedFallbackWhenFastGoidDisabled", func(t *testing.T) {
		savedCurg := mCurgWordIdx
		savedGoid := gGoidByteOff
		savedParent := gParentGoidByteOff
		defer func() {
			mCurgWordIdx = savedCurg
			gGoidByteOff = savedGoid
			gParentGoidByteOff = savedParent
		}()
		mCurgWordIdx = -1
		gGoidByteOff = -1
		gParentGoidByteOff = -1

		gid, parentGID, ok := currentGoidAndParentFast()
		assert.False(t, ok)
		assert.Zero(t, gid)
		assert.Zero(t, parentGID)

		testFailClosedFallbackUncontendedZeroAllocs(t)
		testFailClosedFallbackOnEvictDeepStack(t)
		testFailClosedFallbackPressureFuncDeepStack(t)
	})
}

//go:noinline
func p15InvokeNoInline(fn func()) {
	fn()
}

type p15c1TriggerMode int

const (
	p15TriggerDirectGo p15c1TriggerMode = iota
	p15TriggerWrappedGo
	p15TriggerSyncClosure
)

func (m p15c1TriggerMode) String() string {
	switch m {
	case p15TriggerDirectGo:
		return "Trigger1a_DirectGo"
	case p15TriggerWrappedGo:
		return "Trigger1b_WrappedGo"
	case p15TriggerSyncClosure:
		return "Trigger1c_SyncClosure"
	default:
		return "Unknown"
	}
}

func checkElidedHookDirectEntryNoDispatch(stack, hookMarker, sym []byte) bool {
	if !bytes.Contains(stack, framesElidedMarker) || bytes.Contains(stack, hookMarker) {
		return false
	}
	splitIdx := findElidedLineStart(stack)
	if splitIdx <= 0 {
		return false
	}
	trimmed, _, sawDispatch := popDirectCallbackEntry(stack[:splitIdx], nil)
	return !sawDispatch && len(trimmed) > 0 && sameFuncSymbolIgnoringTypeArgs(trimmed, sym)
}

func launchP15C1OnEvictUnrelated(t *testing.T, mode p15c1TriggerMode, sharedCb func(string, int, EvictionReason), pGIDReady, unrelFinished chan struct{}, unrelParentGID *atomic.Uint64) {
	t.Helper()
	if mode == p15TriggerDirectGo {
		go func() {
			unrelParentGID.Store(currentTestGID())
			close(pGIDReady)
			go sharedCb("u_direct", 0, EvictionReasonDeleted)
		}()
		return
	}
	key := "u_wrapped"
	if mode == p15TriggerSyncClosure {
		key = "u_sync"
	}
	go func() {
		pGID := currentTestGID()
		go func() {
			defer close(unrelFinished)
			waitUntilGIDAbsent(t, pGID)
			sharedCb(key, 0, EvictionReasonDeleted)
		}()
	}()
}

func runP15C1OnEvictHolder(t *testing.T, c Cache[int], deep bool, holderDone chan struct{}, holderPanicked *atomic.Bool) {
	t.Helper()
	go func() {
		defer close(holderDone)
		defer func() {
			if r := recover(); r != nil {
				holderPanicked.Store(true)
			}
		}()
		invokeDelete := func() {
			_, ok := c.Delete("k1")
			assert.True(t, ok)
		}
		if deep {
			pprof.Do(context.Background(), pprof.Labels("req", "p15c1-evict-deep"), func(context.Context) {
				_ = recurseOuterDeep(55, invokeDelete)
			})
			return
		}
		invokeDelete()
	}()
}

func runP15C1OnEvictTrigger1Case(t *testing.T, mode p15c1TriggerMode, deep bool, innerDepth int, holderPanic bool) bool {
	t.Helper()
	var c Cache[int]
	holderInHook := make(chan struct{})
	releaseHolder := make(chan struct{})
	unrelFinished := make(chan struct{})
	pGIDReady := make(chan struct{})
	var unrelParentGID atomic.Uint64
	var holderDoneFlag, holderPanicked, k2Evicted, k2ObservedAfterHolder, hitTargetWindow atomic.Bool
	var sharedCb func(string, int, EvictionReason)
	var cbSym []byte

	runUnrelDelete := func() {
		_, ok := c.Delete("k2")
		assert.True(t, ok)
	}
	waitHolderBody := func() {
		if deep {
			stack, bufPtr := captureCurrentGoroutineStack()
			if checkElidedHookDirectEntryNoDispatch(stack, []byte("deliverCallbacks"), cbSym) {
				hitTargetWindow.Store(true)
			}
			releaseCurrentGoroutineStack(bufPtr)
		}
		close(holderInHook)
		<-releaseHolder
	}

	sharedCb = func(k string, _ int, r EvictionReason) {
		switch k {
		case "u_direct":
			defer close(unrelFinished)
			<-pGIDReady
			waitUntilGIDAbsent(t, unrelParentGID.Load())
			runUnrelDelete()
		case "u_wrapped":
			runUnrelDelete()
		case "u_sync":
			p15InvokeNoInline(func() {
				runUnrelDelete()
			})
		case "k1":
			if r != EvictionReasonDeleted {
				return
			}
			if deep {
				_ = recurseInnerDeep(innerDepth, waitHolderBody)
			} else {
				waitHolderBody()
			}
			holderDoneFlag.Store(true)
			if holderPanic {
				panic("p15c1 holder OnEvict panic")
			}
		case "k2":
			if r == EvictionReasonDeleted {
				k2ObservedAfterHolder.Store(holderDoneFlag.Load())
				k2Evicted.Store(true)
			}
		}
	}
	cbSym = funcSymbolBytes(sharedCb)
	require.NotEmpty(t, cbSym)

	c = NewMapCache[int](8, WithOnEvictEntry(sharedCb))
	mc := c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	holderDone := make(chan struct{})
	runP15C1OnEvictHolder(t, c, deep, holderDone, &holderPanicked)
	waitDeepTestDone(t, holderInHook, "holder to enter OnEvict")

	launchP15C1OnEvictUnrelated(t, mode, sharedCb, pGIDReady, unrelFinished, &unrelParentGID)
	waitForEvictSlowWaitersCount(t, mc, 1, unrelFinished)
	assert.False(t, k2Evicted.Load(), "unrelated exited-parent peer must not bypass evictCallbackMu")
	assert.Zero(t, mc.evictPendingEnqueues.Load(), "unrelated peer must not enqueue pending callback onto holder")

	close(releaseHolder)
	waitDeepTestDone(t, holderDone, "holder OnEvict to finish")
	waitDeepTestDone(t, unrelFinished, "unrelated OnEvict peer to finish")
	assert.Equal(t, holderPanic, holderPanicked.Load())
	assert.True(t, k2Evicted.Load(), "unrelated peer OnEvict callback must not be dropped")
	assert.True(t, k2ObservedAfterHolder.Load(), "unrelated peer OnEvict must run after holder finishes")
	return hitTargetWindow.Load()
}

func launchP15C1PressureUnrelated(t *testing.T, mode p15c1TriggerMode, sharedPressure func() float64, pGIDReady, unrelFinished chan struct{}, unrelParentGID *atomic.Uint64) {
	t.Helper()
	if mode == p15TriggerDirectGo {
		go func() {
			unrelParentGID.Store(currentTestGID())
			close(pGIDReady)
			go sharedPressure()
		}()
		return
	}
	go func() {
		pGID := currentTestGID()
		go func() {
			defer close(unrelFinished)
			waitUntilGIDAbsent(t, pGID)
			_ = sharedPressure()
		}()
	}()
}

func runP15C1PressureTrigger1Case(t *testing.T, mode p15c1TriggerMode, deep bool, innerDepth int) bool {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	holderInHook := make(chan struct{})
	releaseHolder := make(chan struct{})
	unrelFinished := make(chan struct{})
	pGIDReady := make(chan struct{})
	var unrelParentGID atomic.Uint64
	var armed, hitTargetWindow atomic.Bool
	var callSeq, shedCalls atomic.Int32
	var sharedPressure func() float64
	var cbSym []byte

	runUnrelOps := func() {
		extBefore := mc.externalReclaimEpoch.Load()
		_, deleted := c.Delete("k1")
		assert.True(t, deleted)
		assert.Greater(t, mc.externalReclaimEpoch.Load(), extBefore, "unrelated peer Delete must advance externalReclaimEpoch")
		_ = mc.EvaluateMemoryPressure()
	}
	waitHolderBody := func() {
		if deep {
			stack, bufPtr := captureCurrentGoroutineStack()
			if checkElidedHookDirectEntryNoDispatch(stack, []byte("invokeAndStorePressure("), cbSym) {
				hitTargetWindow.Store(true)
			}
			releaseCurrentGoroutineStack(bufPtr)
		}
		close(holderInHook)
		<-releaseHolder
	}

	sharedPressure = func() float64 {
		if !armed.Load() {
			return 0.10
		}
		switch callSeq.Add(1) {
		case 1:
			if deep {
				_ = recurseInnerDeep(innerDepth, waitHolderBody)
			} else {
				waitHolderBody()
			}
			return 0.10
		case 2:
			switch mode {
			case p15TriggerDirectGo:
				defer close(unrelFinished)
				<-pGIDReady
				waitUntilGIDAbsent(t, unrelParentGID.Load())
				runUnrelOps()
			case p15TriggerWrappedGo:
				runUnrelOps()
			case p15TriggerSyncClosure:
				p15InvokeNoInline(func() {
					runUnrelOps()
				})
			}
			return 0.10
		default:
			shedCalls.Add(1)
			return 0.95
		}
	}
	cbSym = funcSymbolBytes(sharedPressure)
	require.NotEmpty(t, cbSym)

	c = NewMapCache[int](16,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(sharedPressure),
	)
	mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)
	armed.Store(true)

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		if deep {
			pprof.Do(context.Background(), pprof.Labels("req", "p15c1-pressure-deep"), func(context.Context) {
				_ = recurseOuterDeep(55, func() {
					_ = mc.EvaluateMemoryPressure()
				})
			})
			return
		}
		_ = mc.EvaluateMemoryPressure()
	}()
	waitDeepTestDone(t, holderInHook, "holder to enter PressureFunc")

	launchP15C1PressureUnrelated(t, mode, sharedPressure, pGIDReady, unrelFinished, &unrelParentGID)
	waitDeepTestDone(t, unrelFinished, "unrelated PressureFunc peer to finish")
	close(releaseHolder)
	waitDeepTestDone(t, holderDone, "holder PressureFunc to finish")

	assert.Positive(t, shedCalls.Load(), "unrelated peer EvaluateMemoryPressure must invoke PressureFunc")
	assert.Zero(t, c.Stats().Len, "unrelated peer EvaluateMemoryPressure must shed entries under 0.95 pressure")
	return hitTargetWindow.Load()
}

func runP15C1Trigger2DistinctCallerOnEvict(t *testing.T, holderPanic bool) {
	t.Helper()
	var cacheA, cacheB Cache[int]
	var mcB *mapCache[int]
	holderInHook := make(chan struct{})
	releaseHolder := make(chan struct{})
	uDone := make(chan struct{})
	p1Done := make(chan struct{})
	var holderDoneFlag, holderPanicked, b2Evicted, b2ObservedAfterHolder atomic.Bool

	sharedCb := func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		switch k {
		case "b1":
			close(holderInHook)
			<-releaseHolder
			holderDoneFlag.Store(true)
			if holderPanic {
				panic("p15c1 trigger2 holder panic")
			}
		case "a1":
			go func() {
				defer close(uDone)
				_, ok := cacheB.Delete("b2")
				assert.True(t, ok)
			}()
			<-uDone
		case "b2":
			b2ObservedAfterHolder.Store(holderDoneFlag.Load())
			b2Evicted.Store(true)
		}
	}

	cacheA = NewMapCache[int](8, WithOnEvictEntry(sharedCb))
	cacheB = NewMapCache[int](8, WithOnEvictEntry(sharedCb))
	mcB = cacheB.(*mapCache[int])
	_, err := cacheA.Put("a1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b2", 2)
	require.NoError(t, err)

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		defer func() {
			if r := recover(); r != nil {
				holderPanicked.Store(true)
			}
		}()
		_, ok := cacheB.Delete("b1")
		assert.True(t, ok)
	}()
	waitDeepTestDone(t, holderInHook, "holder to enter cacheB OnEvict in fast mode")

	go func() {
		p0GID := currentTestGID()
		go func() {
			defer close(p1Done)
			waitUntilGIDAbsent(t, p0GID)
			_, ok := cacheA.Delete("a1")
			assert.True(t, ok)
		}()
	}()

	waitForEvictSlowWaitersCount(t, mcB, 1, uDone)
	assert.False(t, b2Evicted.Load(), "Trigger 2 unrelated peer U must not bypass cacheB evictCallbackMu")
	assert.Zero(t, mcB.evictPendingEnqueues.Load(), "Trigger 2 unrelated peer U must not enqueue onto cacheB holder")

	close(releaseHolder)
	waitDeepTestDone(t, holderDone, "cacheB holder to finish")
	waitDeepTestDone(t, p1Done, "P1 on cacheA to finish")
	assert.Equal(t, holderPanic, holderPanicked.Load())
	assert.True(t, b2Evicted.Load(), "Trigger 2 peer U OnEvict callback must not be dropped")
	assert.True(t, b2ObservedAfterHolder.Load(), "Trigger 2 peer U OnEvict must run after holder finishes")
}

func runP15C1Trigger2DistinctCallerPressure(t *testing.T) {
	t.Helper()
	var cacheA, cacheB Cache[int]
	var mcA, mcB *mapCache[int]
	holderInHook := make(chan struct{})
	releaseHolder := make(chan struct{})
	p1Done := make(chan struct{})
	var armed atomic.Bool
	var callSeq, shedCalls atomic.Int32

	sharedPressure := func() float64 {
		if !armed.Load() {
			return 0.10
		}
		switch callSeq.Add(1) {
		case 1:
			close(holderInHook)
			<-releaseHolder
			return 0.10
		case 2:
			uDone := make(chan struct{})
			go func() {
				defer close(uDone)
				extBefore := mcB.externalReclaimEpoch.Load()
				_, deleted := cacheB.Delete("b1")
				assert.True(t, deleted)
				assert.Greater(t, mcB.externalReclaimEpoch.Load(), extBefore, "Trigger 2 peer U Delete must advance cacheB externalReclaimEpoch")
				_ = mcB.EvaluateMemoryPressure()
			}()
			<-uDone
			return 0.10
		default:
			shedCalls.Add(1)
			return 0.95
		}
	}

	opts := []Option{
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(sharedPressure),
	}
	cacheA = NewMapCache[int](16, opts...)
	cacheB = NewMapCache[int](16, opts...)
	mcA = cacheA.(*mapCache[int])
	mcB = cacheB.(*mapCache[int])
	_, err := cacheB.Put("b1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b2", 2)
	require.NoError(t, err)
	armed.Store(true)

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		_ = mcB.EvaluateMemoryPressure()
	}()
	waitDeepTestDone(t, holderInHook, "holder to enter cacheB PressureFunc")

	go func() {
		p0GID := currentTestGID()
		go func() {
			defer close(p1Done)
			waitUntilGIDAbsent(t, p0GID)
			_ = mcA.EvaluateMemoryPressure()
		}()
	}()

	waitDeepTestDone(t, p1Done, "P1 and U to finish Trigger 2 PressureFunc")
	close(releaseHolder)
	waitDeepTestDone(t, holderDone, "cacheB holder PressureFunc to finish")

	assert.Positive(t, shedCalls.Load(), "Trigger 2 peer U EvaluateMemoryPressure must invoke PressureFunc")
	assert.Zero(t, cacheB.Stats().Len, "Trigger 2 peer U EvaluateMemoryPressure must shed cacheB entries under 0.95 pressure")
}

func TestPressure_P15C1DirectCallbackEntryIsolation(t *testing.T) {
	modes := []p15c1TriggerMode{p15TriggerDirectGo, p15TriggerWrappedGo, p15TriggerSyncClosure}
	for _, mode := range modes {
		t.Run("OnEvict_Shallow/"+mode.String()+"/Normal", func(t *testing.T) {
			runP15C1OnEvictTrigger1Case(t, mode, false, 0, false)
		})
		t.Run("OnEvict_Shallow/"+mode.String()+"/HolderPanic", func(t *testing.T) {
			runP15C1OnEvictTrigger1Case(t, mode, false, 0, true)
		})
		t.Run("OnEvict_DeepElided/"+mode.String(), func(t *testing.T) {
			hitWindow := false
			for depth := 42; depth <= 49; depth++ {
				if runP15C1OnEvictTrigger1Case(t, mode, true, depth, depth == 45) {
					hitWindow = true
				}
			}
			assert.True(t, hitWindow, "deep sweep must hit elided deliverCallbacks with shared callback directly above split (sawDispatch==false)")
		})
		t.Run("PressureFunc_Shallow/"+mode.String(), func(t *testing.T) {
			runP15C1PressureTrigger1Case(t, mode, false, 0)
		})
		t.Run("PressureFunc_DeepElided/"+mode.String(), func(t *testing.T) {
			hitWindow := false
			for depth := 42; depth <= 49; depth++ {
				if runP15C1PressureTrigger1Case(t, mode, true, depth) {
					hitWindow = true
				}
			}
			assert.True(t, hitWindow, "deep sweep must hit elided invokeAndStorePressure with shared callback directly above split (sawDispatch==false)")
		})
	}
	t.Run("Trigger2_DistinctCaller/OnEvict_Normal", func(t *testing.T) {
		runP15C1Trigger2DistinctCallerOnEvict(t, false)
	})
	t.Run("Trigger2_DistinctCaller/OnEvict_HolderPanic", func(t *testing.T) {
		runP15C1Trigger2DistinctCallerOnEvict(t, true)
	})
	t.Run("Trigger2_DistinctCaller/PressureFunc", runP15C1Trigger2DistinctCallerPressure)
}

type p15EvictEntryIface interface {
	Handle(key string, value int, reason EvictionReason)
}

type p15EvictEntryGenIface[T any] interface {
	Handle(key string, value T, reason EvictionReason)
}

type p15EvictValueIface interface {
	HandleVal(value int, reason EvictionReason)
}

type p15EvictValueGenIface[T any] interface {
	HandleVal(value T, reason EvictionReason)
}

type p15PressureIface interface {
	Sample() float64
}

type p15PressureGenIface[T any] interface {
	Sample() T
}

type p15EvictEntryState struct {
	t                     *testing.T
	c                     Cache[int]
	innerDepth            int
	methodSym             []byte
	holderDeep            chan struct{}
	releaseHolder         chan struct{}
	unrelFinished         chan struct{}
	holderDoneFlag        atomic.Bool
	k2Evicted             atomic.Bool
	k2ObservedAfterHolder atomic.Bool
	hitTargetWindow       atomic.Bool
}

type p15EvictEntryPtrImpl struct {
	s *p15EvictEntryState
}

//go:noinline
func (h *p15EvictEntryPtrImpl) Handle(k string, _ int, r EvictionReason) {
	s := h.s
	switch k {
	case "spawn_unrelated":
		unrelParentGID := currentTestGID()
		go func() {
			defer close(s.unrelFinished)
			waitUntilGIDAbsent(s.t, unrelParentGID)
			_, ok := s.c.Delete("k2")
			assert.True(s.t, ok)
		}()
	case "k1":
		if r != EvictionReasonDeleted {
			return
		}
		_ = recurseInnerDeep(s.innerDepth, func() {
			stack, bufPtr := captureCurrentGoroutineStack()
			if checkElidedHookDirectEntryNoDispatch(stack, []byte("deliverCallbacks"), s.methodSym) {
				s.hitTargetWindow.Store(true)
			}
			releaseCurrentGoroutineStack(bufPtr)
			close(s.holderDeep)
			<-s.releaseHolder
		})
		s.holderDoneFlag.Store(true)
	case "k2":
		if r == EvictionReasonDeleted {
			s.k2ObservedAfterHolder.Store(s.holderDoneFlag.Load())
			s.k2Evicted.Store(true)
		}
	}
}

type p15EvictEntryValImpl struct {
	s *p15EvictEntryState
}

//go:noinline
func (h p15EvictEntryValImpl) Handle(k string, _ int, r EvictionReason) {
	s := h.s
	switch k {
	case "spawn_unrelated":
		unrelParentGID := currentTestGID()
		go func() {
			defer close(s.unrelFinished)
			waitUntilGIDAbsent(s.t, unrelParentGID)
			_, ok := s.c.Delete("k2")
			assert.True(s.t, ok)
		}()
	case "k1":
		if r != EvictionReasonDeleted {
			return
		}
		_ = recurseInnerDeep(s.innerDepth, func() {
			stack, bufPtr := captureCurrentGoroutineStack()
			if checkElidedHookDirectEntryNoDispatch(stack, []byte("deliverCallbacks"), s.methodSym) {
				s.hitTargetWindow.Store(true)
			}
			releaseCurrentGoroutineStack(bufPtr)
			close(s.holderDeep)
			<-s.releaseHolder
		})
		s.holderDoneFlag.Store(true)
	case "k2":
		if r == EvictionReasonDeleted {
			s.k2ObservedAfterHolder.Store(s.holderDoneFlag.Load())
			s.k2Evicted.Store(true)
		}
	}
}

type p15EvictEntryGenPtrImpl[T any] struct {
	s *p15EvictEntryState
}

//go:noinline
func (h *p15EvictEntryGenPtrImpl[T]) Handle(k string, _ T, r EvictionReason) {
	s := h.s
	switch k {
	case "spawn_unrelated":
		unrelParentGID := currentTestGID()
		go func() {
			defer close(s.unrelFinished)
			waitUntilGIDAbsent(s.t, unrelParentGID)
			_, ok := s.c.Delete("k2")
			assert.True(s.t, ok)
		}()
	case "k1":
		if r != EvictionReasonDeleted {
			return
		}
		_ = recurseInnerDeep(s.innerDepth, func() {
			stack, bufPtr := captureCurrentGoroutineStack()
			if checkElidedHookDirectEntryNoDispatch(stack, []byte("deliverCallbacks"), s.methodSym) {
				s.hitTargetWindow.Store(true)
			}
			releaseCurrentGoroutineStack(bufPtr)
			close(s.holderDeep)
			<-s.releaseHolder
		})
		s.holderDoneFlag.Store(true)
	case "k2":
		if r == EvictionReasonDeleted {
			s.k2ObservedAfterHolder.Store(s.holderDoneFlag.Load())
			s.k2Evicted.Store(true)
		}
	}
}

type p15EvictValuePtrImpl struct {
	s *p15EvictEntryState
}

//go:noinline
func (h *p15EvictValuePtrImpl) HandleVal(v int, r EvictionReason) {
	s := h.s
	switch v {
	case 99:
		unrelParentGID := currentTestGID()
		go func() {
			defer close(s.unrelFinished)
			waitUntilGIDAbsent(s.t, unrelParentGID)
			_, ok := s.c.Delete("k2")
			assert.True(s.t, ok)
		}()
	case 1:
		if r != EvictionReasonDeleted {
			return
		}
		_ = recurseInnerDeep(s.innerDepth, func() {
			stack, bufPtr := captureCurrentGoroutineStack()
			if checkElidedHookDirectEntryNoDispatch(stack, []byte("deliverCallbacks"), s.methodSym) {
				s.hitTargetWindow.Store(true)
			}
			releaseCurrentGoroutineStack(bufPtr)
			close(s.holderDeep)
			<-s.releaseHolder
		})
		s.holderDoneFlag.Store(true)
	case 2:
		if r == EvictionReasonDeleted {
			s.k2ObservedAfterHolder.Store(s.holderDoneFlag.Load())
			s.k2Evicted.Store(true)
		}
	}
}

type p15EvictValueGenPtrImpl[T ~int] struct {
	s *p15EvictEntryState
}

//go:noinline
func (h *p15EvictValueGenPtrImpl[T]) HandleVal(v T, r EvictionReason) {
	s := h.s
	switch int(v) {
	case 99:
		unrelParentGID := currentTestGID()
		go func() {
			defer close(s.unrelFinished)
			waitUntilGIDAbsent(s.t, unrelParentGID)
			_, ok := s.c.Delete("k2")
			assert.True(s.t, ok)
		}()
	case 1:
		if r != EvictionReasonDeleted {
			return
		}
		_ = recurseInnerDeep(s.innerDepth, func() {
			stack, bufPtr := captureCurrentGoroutineStack()
			if checkElidedHookDirectEntryNoDispatch(stack, []byte("deliverCallbacks"), s.methodSym) {
				s.hitTargetWindow.Store(true)
			}
			releaseCurrentGoroutineStack(bufPtr)
			close(s.holderDeep)
			<-s.releaseHolder
		})
		s.holderDoneFlag.Store(true)
	case 2:
		if r == EvictionReasonDeleted {
			s.k2ObservedAfterHolder.Store(s.holderDoneFlag.Load())
			s.k2Evicted.Store(true)
		}
	}
}

type p15PressureState struct {
	t               *testing.T
	c               Cache[int]
	mc              *mapCache[int]
	innerDepth      int
	methodSym       []byte
	holderDeep      chan struct{}
	releaseHolder   chan struct{}
	unrelFinished   chan struct{}
	armed           atomic.Bool
	mode            atomic.Int32
	shedCalls       atomic.Int32
	hitTargetWindow atomic.Bool
}

type p15PressurePtrImpl struct {
	s *p15PressureState
}

//go:noinline
func (p *p15PressurePtrImpl) Sample() float64 {
	s := p.s
	if !s.armed.Load() {
		return 0.10
	}
	if s.mode.CompareAndSwap(0, 1) {
		_ = recurseInnerDeep(s.innerDepth, func() {
			stack, bufPtr := captureCurrentGoroutineStack()
			if checkElidedHookDirectEntryNoDispatch(stack, []byte("invokeAndStorePressure("), s.methodSym) {
				s.hitTargetWindow.Store(true)
			}
			releaseCurrentGoroutineStack(bufPtr)
			close(s.holderDeep)
			<-s.releaseHolder
		})
		return 0.10
	}
	if s.mode.CompareAndSwap(1, 2) {
		unrelParentGID := currentTestGID()
		go func() {
			defer close(s.unrelFinished)
			waitUntilGIDAbsent(s.t, unrelParentGID)
			extBefore := s.mc.externalReclaimEpoch.Load()
			_, deleted := s.c.Delete("k1")
			assert.True(s.t, deleted)
			assert.Greater(s.t, s.mc.externalReclaimEpoch.Load(), extBefore)
			_ = s.mc.EvaluateMemoryPressure()
		}()
		return 0.10
	}
	s.shedCalls.Add(1)
	return 0.95
}

type p15PressureGenPtrImpl[T ~float64] struct {
	s *p15PressureState
}

//go:noinline
func (p *p15PressureGenPtrImpl[T]) Sample() T {
	s := p.s
	if !s.armed.Load() {
		return 0.10
	}
	if s.mode.CompareAndSwap(0, 1) {
		_ = recurseInnerDeep(s.innerDepth, func() {
			stack, bufPtr := captureCurrentGoroutineStack()
			if checkElidedHookDirectEntryNoDispatch(stack, []byte("invokeAndStorePressure("), s.methodSym) {
				s.hitTargetWindow.Store(true)
			}
			releaseCurrentGoroutineStack(bufPtr)
			close(s.holderDeep)
			<-s.releaseHolder
		})
		return 0.10
	}
	if s.mode.CompareAndSwap(1, 2) {
		unrelParentGID := currentTestGID()
		go func() {
			defer close(s.unrelFinished)
			waitUntilGIDAbsent(s.t, unrelParentGID)
			extBefore := s.mc.externalReclaimEpoch.Load()
			_, deleted := s.c.Delete("k1")
			assert.True(s.t, deleted)
			assert.Greater(s.t, s.mc.externalReclaimEpoch.Load(), extBefore)
			_ = s.mc.EvaluateMemoryPressure()
		}()
		return 0.10
	}
	s.shedCalls.Add(1)
	return 0.95
}

type p15IfaceKind int

const (
	p15IfaceNamed p15IfaceKind = iota
	p15IfaceNamedValImpl
	p15IfaceGeneric
	p15IfaceAnonymous
)

func (k p15IfaceKind) String() string {
	switch k {
	case p15IfaceNamed:
		return "NamedInterface"
	case p15IfaceNamedValImpl:
		return "NamedInterface_ValImpl"
	case p15IfaceGeneric:
		return "GenericInterface"
	case p15IfaceAnonymous:
		return "AnonymousInterface"
	default:
		return "Unknown"
	}
}

func makeP15EvictEntryCallback(kind p15IfaceKind, st *p15EvictEntryState) (cb func(string, int, EvictionReason), concreteSym []byte) {
	switch kind {
	case p15IfaceNamed:
		impl := &p15EvictEntryPtrImpl{s: st}
		var ih p15EvictEntryIface = impl
		return ih.Handle, funcSymbolBytes(impl.Handle)
	case p15IfaceNamedValImpl:
		impl := p15EvictEntryValImpl{s: st}
		var ih p15EvictEntryIface = impl
		return ih.Handle, funcSymbolBytes(impl.Handle)
	case p15IfaceGeneric:
		impl := &p15EvictEntryGenPtrImpl[int]{s: st}
		var ih p15EvictEntryGenIface[int] = impl
		return ih.Handle, funcSymbolBytes(impl.Handle)
	default:
		impl := &p15EvictEntryPtrImpl{s: st}
		var ih interface {
			Handle(string, int, EvictionReason)
		} = impl
		return ih.Handle, funcSymbolBytes(impl.Handle)
	}
}

func makeP15EvictValueCallback(kind p15IfaceKind, st *p15EvictEntryState) (cb func(int, EvictionReason), concreteSym []byte) {
	switch kind {
	case p15IfaceNamed:
		impl := &p15EvictValuePtrImpl{s: st}
		var ih p15EvictValueIface = impl
		return ih.HandleVal, funcSymbolBytes(impl.HandleVal)
	case p15IfaceGeneric:
		impl := &p15EvictValueGenPtrImpl[int]{s: st}
		var ih p15EvictValueGenIface[int] = impl
		return ih.HandleVal, funcSymbolBytes(impl.HandleVal)
	default:
		impl := &p15EvictValuePtrImpl{s: st}
		var ih interface {
			HandleVal(int, EvictionReason)
		} = impl
		return ih.HandleVal, funcSymbolBytes(impl.HandleVal)
	}
}

func makeP15PressureCallback(kind p15IfaceKind, st *p15PressureState) (cb func() float64, concreteSym []byte) {
	switch kind {
	case p15IfaceNamed:
		impl := &p15PressurePtrImpl{s: st}
		var pm p15PressureIface = impl
		return pm.Sample, funcSymbolBytes(impl.Sample)
	case p15IfaceGeneric:
		impl := &p15PressureGenPtrImpl[float64]{s: st}
		var pm p15PressureGenIface[float64] = impl
		return pm.Sample, funcSymbolBytes(impl.Sample)
	default:
		impl := &p15PressurePtrImpl{s: st}
		var pm interface {
			Sample() float64
		} = impl
		return pm.Sample, funcSymbolBytes(impl.Sample)
	}
}

func runP15C2ElidedOnEvictCase(t *testing.T, kind p15IfaceKind, valueOnly bool, innerDepth int) bool {
	t.Helper()
	st := &p15EvictEntryState{
		t:             t,
		innerDepth:    innerDepth,
		holderDeep:    make(chan struct{}),
		releaseHolder: make(chan struct{}),
		unrelFinished: make(chan struct{}),
	}
	var opt Option
	var spawnUnrel func()
	if valueOnly {
		cb, sym := makeP15EvictValueCallback(kind, st)
		st.methodSym = sym
		opt = WithOnEvictValue(cb)
		spawnUnrel = func() { cb(99, EvictionReasonDeleted) }
	} else {
		cb, sym := makeP15EvictEntryCallback(kind, st)
		st.methodSym = sym
		opt = WithOnEvictEntry(cb)
		spawnUnrel = func() { cb("spawn_unrelated", 0, EvictionReasonDeleted) }
	}
	require.NotEmpty(t, st.methodSym)

	c := NewMapCache[int](8, opt)
	st.c = c
	mc := c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		pprof.Do(context.Background(), pprof.Labels("req", "p15c2-evict"), func(context.Context) {
			_ = recurseOuterDeep(55, func() {
				_, ok := c.Delete("k1")
				assert.True(t, ok)
			})
		})
	}()
	waitDeepTestDone(t, st.holderDeep, "holder to reach elided interface OnEvict")

	go spawnUnrel()
	waitForEvictSlowWaitersCount(t, mc, 1, st.unrelFinished)
	assert.False(t, st.k2Evicted.Load(), "unrelated peer sharing interface OnEvict impl must not bypass evictCallbackMu")

	close(st.releaseHolder)
	waitDeepTestDone(t, holderDone, "holder interface OnEvict to finish")
	waitDeepTestDone(t, st.unrelFinished, "unrelated interface OnEvict peer to finish")
	assert.True(t, st.k2Evicted.Load())
	assert.True(t, st.k2ObservedAfterHolder.Load())
	return st.hitTargetWindow.Load()
}

func runP15C2ElidedPressureCase(t *testing.T, kind p15IfaceKind, innerDepth int) bool {
	t.Helper()
	st := &p15PressureState{
		t:             t,
		innerDepth:    innerDepth,
		holderDeep:    make(chan struct{}),
		releaseHolder: make(chan struct{}),
		unrelFinished: make(chan struct{}),
	}
	cb, sym := makeP15PressureCallback(kind, st)
	st.methodSym = sym
	require.NotEmpty(t, st.methodSym)

	c := NewMapCache[int](16,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(cb),
	)
	st.c = c
	st.mc = c.(*mapCache[int])
	_, err := c.Put("k1", 1)
	require.NoError(t, err)
	_, err = c.Put("k2", 2)
	require.NoError(t, err)
	st.armed.Store(true)

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		pprof.Do(context.Background(), pprof.Labels("req", "p15c2-pressure"), func(context.Context) {
			_ = recurseOuterDeep(55, func() {
				_ = st.mc.EvaluateMemoryPressure()
			})
		})
	}()
	waitDeepTestDone(t, st.holderDeep, "holder to reach elided interface PressureFunc")

	go func() {
		_ = cb()
	}()
	waitDeepTestDone(t, st.unrelFinished, "unrelated interface PressureFunc peer to finish")
	close(st.releaseHolder)
	waitDeepTestDone(t, holderDone, "holder interface PressureFunc to finish")

	assert.Positive(t, st.shedCalls.Load(), "unrelated peer EvaluateMemoryPressure must invoke interface PressureFunc")
	assert.Zero(t, c.Stats().Len, "unrelated peer EvaluateMemoryPressure must shed entries under 0.95 pressure")
	return st.hitTargetWindow.Load()
}

type p15UnitPtrImpl struct{}

//go:noinline
func (*p15UnitPtrImpl) Handle(string, int, EvictionReason) {}

type p15UnitOtherPtrImpl struct{}

//go:noinline
func (*p15UnitOtherPtrImpl) Handle(string, int, EvictionReason) {}

type p15UnitValImpl struct{}

//go:noinline
func (p15UnitValImpl) Handle(string, int, EvictionReason) {}

type p15UnitGenPtrImpl[T any] struct{}

//go:noinline
func (*p15UnitGenPtrImpl[T]) Handle(string, T, EvictionReason) {}

//go:noinline
func p15UnitBareHandle(string, int, EvictionReason) {}

//go:noinline
func p15UnitBareGenHandle[T any](string, T, EvictionReason) {}

func testP15C2UnitHelpers(t *testing.T) {
	t.Helper()
	t.Run("interfaceMethodValueName", func(t *testing.T) {
		assert.Equal(t, []byte("Handle"), interfaceMethodValueName([]byte("pkg.Iface.Handle")))
		assert.Equal(t, []byte("Handle"), interfaceMethodValueName([]byte("github.com/a/b.GenIface[github.com/c/d.Bar].Handle")))
		assert.Equal(t, []byte("Handle"), interfaceMethodValueName([]byte("go:interface { Handle(string, int, github.com/google/go-lru.EvictionReason) }.Handle")))
		assert.Equal(t, []byte("Sample"), interfaceMethodValueName([]byte("go:interface { Sample() float64 }.Sample")))
		assert.Equal(t, []byte("Handle"), interfaceMethodValueName([]byte("pkg.ValRecv.Handle")))
		assert.Nil(t, interfaceMethodValueName([]byte("pkg.(*PtrRecv).Handle")))
		assert.Nil(t, interfaceMethodValueName([]byte("pkg.(*GenPtr[github.com/a/b.X]).Handle")))
		assert.Nil(t, interfaceMethodValueName([]byte("")))
		assert.Nil(t, interfaceMethodValueName([]byte("Handle")))
		assert.Nil(t, interfaceMethodValueName([]byte(".Handle")))
		assert.Nil(t, interfaceMethodValueName([]byte("pkg.Iface.")))
	})

	t.Run("matchesMethodSymbolName", func(t *testing.T) {
		positives := []string{
			"implpkg.(*T).Handle",
			"implpkg.T.Handle",
			"main.(*T).Handle",
			"main.T.Handle",
			"implpkg.(*T[github.com/a/b.X]).Handle",
			"implpkg.T[github.com/a/b.X].Handle",
			"github.com/org/implpkg.(*genPtrImpl[github.com/a/b.Bar]).Handle",
			"gopkg.in/yaml%2ev3.(*T).Handle",
			"gopkg.in/yaml%2ev3.T.Handle",
		}
		for _, sym := range positives {
			assert.True(t, matchesMethodSymbolName([]byte(sym), []byte("Handle")), "expected match for %s", sym)
		}
		negatives := []string{
			"implpkg.Handle",
			"main.Handle",
			"gopkg.in/yaml%2ev3.Handle",
			"github.com/a/b.Handle",
			"implpkg.(*T).Handle.func1",
			"implpkg.(*T[github.com/a/b.X]).Handle.func1",
			"implpkg.Handle[github.com/a/b.X]",
			"Handle",
			".Handle",
			"pkg/.Handle",
		}
		for _, sym := range negatives {
			assert.False(t, matchesMethodSymbolName([]byte(sym), []byte("Handle")), "expected reject for %s", sym)
		}
		assert.False(t, matchesMethodSymbolName([]byte("implpkg.(*T).Handle"), nil))
	})
}

func assertP15C2InterfaceMatcherRejectsNonMethods(t *testing.T, cb any) {
	t.Helper()
	rejected := []string{
		"implpkg.Handle",
		"main.Handle",
		"gopkg.in/yaml%2ev3.Handle",
		"pkg.Handle[a/b.T]",
		"implpkg.Handle[github.com/a/b.X]",
		"implpkg.(*T).Handle.func1",
		"implpkg.(*T[github.com/a/b.X]).Handle.func1",
	}
	for _, sym := range rejected {
		assert.False(t, matchesRegisteredCallbackFunc([]byte(sym), cb), "must reject %s", sym)
	}
	assert.False(t, matchesRegisteredCallbackFunc(funcSymbolBytes(p15UnitBareHandle), cb))
}

func testP15C2UnitRegisteredCallbackMatching(t *testing.T) {
	t.Helper()
	ptrImpl := &p15UnitPtrImpl{}
	otherPtrImpl := &p15UnitOtherPtrImpl{}
	valImpl := p15UnitValImpl{}
	genPtrImpl := &p15UnitGenPtrImpl[time.Duration]{}

	var namedPtrIface p15EvictEntryIface = ptrImpl
	var namedValIface p15EvictEntryIface = valImpl
	var genIface p15EvictEntryGenIface[time.Duration] = genPtrImpl
	var anonIface interface {
		Handle(string, int, EvictionReason)
	} = ptrImpl

	rawAnon := funcRawSymbolName(anonIface.Handle)
	assert.Contains(t, rawAnon, "interface {")
	assert.True(t, strings.HasSuffix(rawAnon, ".Handle-fm"))

	ifaceCallbacks := []struct {
		name string
		cb   any
	}{
		{"NamedInterface_PtrImpl", namedPtrIface.Handle},
		{"NamedInterface_ValImpl", namedValIface.Handle},
		{"GenericInterface", genIface.Handle},
		{"AnonymousInterface", anonIface.Handle},
	}
	for _, tc := range ifaceCallbacks {
		t.Run(tc.name, func(t *testing.T) {
			assert.True(t, matchesRegisteredCallbackFunc([]byte(funcRawSymbolName(tc.cb)), tc.cb))
			assert.True(t, matchesRegisteredCallbackFunc(funcSymbolBytes(ptrImpl.Handle), tc.cb))
			assert.True(t, matchesRegisteredCallbackFunc(funcSymbolBytes(valImpl.Handle), tc.cb))
			assert.True(t, matchesRegisteredCallbackFunc(funcSymbolBytes(genPtrImpl.Handle), tc.cb))
			assert.True(t, matchesRegisteredCallbackFunc([]byte("implpkg.(*genPtrImpl[github.com/a/b.Bar]).Handle"), tc.cb))
			assert.True(t, matchesRegisteredCallbackFunc([]byte("gopkg.in/yaml%2ev3.(*T).Handle"), tc.cb))
			assert.True(t, matchesRegisteredCallbackFunc([]byte("main.T.Handle"), tc.cb))
			assertP15C2InterfaceMatcherRejectsNonMethods(t, tc.cb)
		})
	}

	t.Run("ConcreteMethodValuesAndBareFunctions", func(t *testing.T) {
		assert.True(t, matchesRegisteredCallbackFunc(funcSymbolBytes(ptrImpl.Handle), ptrImpl.Handle))
		assert.False(t, matchesRegisteredCallbackFunc(funcSymbolBytes(otherPtrImpl.Handle), ptrImpl.Handle))
		assertP15C2InterfaceMatcherRejectsNonMethods(t, ptrImpl.Handle)

		assert.True(t, matchesRegisteredCallbackFunc(funcSymbolBytes(valImpl.Handle), valImpl.Handle))
		assertP15C2InterfaceMatcherRejectsNonMethods(t, valImpl.Handle)

		bareSym := funcSymbolBytes(p15UnitBareHandle)
		assert.True(t, matchesRegisteredCallbackFunc(bareSym, p15UnitBareHandle))
		assert.False(t, matchesRegisteredCallbackFunc([]byte("implpkg.(*T).p15UnitBareHandle"), p15UnitBareHandle))

		bareGenSym := funcSymbolBytes(p15UnitBareGenHandle[time.Duration])
		assert.True(t, matchesRegisteredCallbackFunc(bareGenSym, p15UnitBareGenHandle[time.Duration]))
		assert.False(t, matchesRegisteredCallbackFunc([]byte("implpkg.(*T).p15UnitBareGenHandle"), p15UnitBareGenHandle[time.Duration]))

		assert.False(t, matchesRegisteredCallbackFunc(nil, namedPtrIface.Handle))
		assert.False(t, matchesRegisteredCallbackFunc(bareSym, nil))
		assert.False(t, matchesRegisteredCallbackFunc(bareSym, 42))
	})
}

func TestPressure_P15C2InterfaceMethodValueCallbackMatching(t *testing.T) {
	t.Run("Unit_Helpers", testP15C2UnitHelpers)
	t.Run("Unit_MatchesRegisteredCallbackFunc", testP15C2UnitRegisteredCallbackMatching)

	entryKinds := []p15IfaceKind{p15IfaceNamed, p15IfaceNamedValImpl, p15IfaceGeneric, p15IfaceAnonymous}
	for _, kind := range entryKinds {
		t.Run("ElidedHook_OnEvictEntry/"+kind.String(), func(t *testing.T) {
			hitWindow := false
			for depth := 42; depth <= 49; depth++ {
				if runP15C2ElidedOnEvictCase(t, kind, false, depth) {
					hitWindow = true
				}
			}
			assert.True(t, hitWindow, "sweep must hit elided deliverCallbacks with interface OnEvictEntry impl directly above split (sawDispatch==false)")
		})
	}
	kinds := []p15IfaceKind{p15IfaceNamed, p15IfaceGeneric, p15IfaceAnonymous}
	for _, kind := range kinds {
		t.Run("ElidedHook_OnEvictValue/"+kind.String(), func(t *testing.T) {
			hitWindow := false
			for depth := 42; depth <= 49; depth++ {
				if runP15C2ElidedOnEvictCase(t, kind, true, depth) {
					hitWindow = true
				}
			}
			assert.True(t, hitWindow, "sweep must hit elided deliverCallbacks with interface OnEvictValue impl directly above split (sawDispatch==false)")
		})
		t.Run("ElidedHook_PressureFunc/"+kind.String(), func(t *testing.T) {
			hitWindow := false
			for depth := 42; depth <= 49; depth++ {
				if runP15C2ElidedPressureCase(t, kind, depth) {
					hitWindow = true
				}
			}
			assert.True(t, hitWindow, "sweep must hit elided invokeAndStorePressure with interface PressureFunc impl directly above split (sawDispatch==false)")
		})
	}
}

func testP16C4DeterministicNormalReturn(t *testing.T) {
	t.Helper()
	var mc *mapCache[int]
	inHook := make(chan struct{})
	exitHook := make(chan struct{})
	var usedFast atomic.Bool

	c := NewMapCache[int](8, WithPressureFunc(func() float64 {
		_, hasFast := mc.activeFastPrimaryTag()
		usedFast.Store(hasFast)
		close(inHook)
		<-exitHook
		return 0.10
	}))
	mc = c.(*mapCache[int])

	// Hold pressureWriteMu so G1 blocks inside storeSampledPressureWithSeq strictly
	// after its inline endSamplerInHook (primaryInHookSeq becomes even) and
	// completed = true, right before invokeAndStorePressure returns and runs defer.
	mc.pressureWriteMu.Lock()
	g1Done := make(chan struct{})
	go func() {
		defer close(g1Done)
		_ = mc.EvaluateMemoryPressure()
	}()

	waitDeepTestDone(t, inHook, "G1 to enter fast-primary PressureFunc")
	assert.True(t, usedFast.Load(), "G1 must run on fast-primary path")
	seqInHook := mc.primaryInHookSeq.Load()
	require.Equal(t, uint64(1), seqInHook&1, "primaryInHookSeq must be odd while inside hook")

	close(exitHook)
	waitTaintTestCond(t, 5*time.Second, "G1 to close primaryInHookSeq after hook return", func() bool {
		return mc.primaryInHookSeq.Load() == seqInHook+1
	})

	// Simulate G2 immediately claiming the fast-primary slot after G1 releases
	// samplingPressure and entering beginSamplerInHook (even -> odd).
	simOddSeq := beginSampleSeq(&mc.primaryInHookSeq)
	require.Equal(t, uint64(1), simOddSeq&1)

	mc.pressureWriteMu.Unlock()
	waitDeepTestDone(t, g1Done, "G1 fast-primary EvaluateMemoryPressure to finish")

	gotSeq := mc.primaryInHookSeq.Load()
	// Restore even parity before asserting so cache teardown is clean even on failure.
	endSampleSeq(&mc.primaryInHookSeq)
	assert.Equal(t, simOddSeq, gotSeq, "normal fast-primary completion defer must not clobber subsequent odd primaryInHookSeq")
}

func testP16C4AbnormalExitClosesInHookSeq(t *testing.T) {
	t.Helper()
	var mc *mapCache[int]
	var usedFast atomic.Bool
	var panicked atomic.Bool

	c := NewMapCache[int](8, WithPressureFunc(func() float64 {
		_, hasFast := mc.activeFastPrimaryTag()
		usedFast.Store(hasFast)
		assert.Equal(t, uint64(1), mc.primaryInHookSeq.Load()&1)
		panic("p16c4 fast-primary panic")
	}))
	mc = c.(*mapCache[int])

	func() {
		defer func() {
			if r := recover(); r != nil {
				panicked.Store(true)
			}
		}()
		_ = mc.EvaluateMemoryPressure()
	}()

	assert.True(t, usedFast.Load())
	assert.True(t, panicked.Load())
	assert.Zero(t, mc.primaryInHookSeq.Load()&1, "abnormal fast-primary exit must close primaryInHookSeq to even")
}

func testP16C4StressConcurrentFastPrimaryDeepStacks(t *testing.T) {
	t.Helper()
	var mc *mapCache[int]
	var c Cache[int]
	var sawClobber atomic.Bool
	var deepChecks atomic.Int32
	var iter atomic.Int32

	c = NewMapCache[int](16, WithPressureFunc(func() float64 {
		stack, bufPtr := captureCurrentGoroutineStack()
		tag, hasFast := mc.activeFastPrimaryTag()
		isFastPrimary := hasFast && currentStackHasFastPrimaryTag(stack, tag)
		releaseCurrentGoroutineStack(bufPtr)
		if !isFastPrimary {
			return 0.10
		}
		n := iter.Add(1)
		seqBefore := mc.primaryInHookSeq.Load()
		if seqBefore&1 == 0 {
			sawClobber.Store(true)
		}
		if n%8 == 0 {
			_ = recurseInnerDeep(55, func() {
				pprof.Do(context.Background(), pprof.Labels("p16c4", "stress"), func(context.Context) {
					childDone := make(chan struct{})
					go func() {
						defer close(childDone)
						_ = mc.EvaluateMemoryPressure()
					}()
					<-childDone
				})
			})
			deepChecks.Add(1)
		} else {
			runtime.Gosched()
		}
		seqAfter := mc.primaryInHookSeq.Load()
		if seqAfter != seqBefore || seqAfter&1 == 0 {
			sawClobber.Store(true)
		}
		return 0.10
	}))
	mc = c.(*mapCache[int])

	const workers = 4
	const perWorker = 40
	var wg sync.WaitGroup
	for range workers {
		wg.Go(func() {
			for range perWorker {
				_, _ = c.Put("k", 1)
				_, _ = c.Delete("k")
				_ = mc.EvaluateMemoryPressure()
			}
		})
	}
	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	waitDeepTestDone(t, done, "concurrent fast-primary deep-stack stress")
	assert.False(t, sawClobber.Load(), "primaryInHookSeq must remain odd and unchanged across active fast-primary hook")
	assert.Positive(t, deepChecks.Load(), "stress test must exercise deep-stack fast-primary samples")
}

func TestPressure_P16C4FastPrimaryDeferredEndInHookRace(t *testing.T) {
	t.Run("DeterministicNormalReturnDoesNotClobberSubsequentOddSeq", testP16C4DeterministicNormalReturn)
	t.Run("AbnormalExitClosesOddInHookSeq", testP16C4AbnormalExitClosesInHookSeq)
	t.Run("StressConcurrentFastPrimaryDeepStacks", testP16C4StressConcurrentFastPrimaryDeepStacks)
}

//go:noinline
func p16C2SharedMiddleware(t *testing.T, spawn bool, fn func()) {
	t.Helper()
	if spawn {
		pGID := currentTestGID()
		go func() {
			waitUntilGIDAbsent(t, pGID)
			fn()
		}()
		return
	}
	fn()
}

type p16C2EvictState struct {
	t                     *testing.T
	cacheB                Cache[int]
	mcB                   *mapCache[int]
	clearLabelForB        bool
	useMiddleware         bool
	holderInB             chan struct{}
	releaseHolder         chan struct{}
	unrelDone             chan struct{}
	panicH                bool
	holderDoneFlag        atomic.Bool
	b2Evicted             atomic.Bool
	b2ObservedAfterHolder atomic.Bool
}

//go:noinline
func (st *p16C2EvictState) onEvictA(k string, _ int, r EvictionReason) {
	if r != EvictionReasonDeleted || k != "a1" {
		return
	}
	if st.clearLabelForB {
		pprof.SetGoroutineLabels(context.Background())
	}
	callB := func() {
		_, ok := st.cacheB.Delete("b1")
		assert.True(st.t, ok)
	}
	if st.useMiddleware {
		p16C2SharedMiddleware(st.t, false, callB)
		return
	}
	callB()
}

//go:noinline
func (st *p16C2EvictState) onEvictB(k string, _ int, r EvictionReason) {
	switch k {
	case "spawn_unrelated":
		pGID := currentTestGID()
		go func() {
			defer close(st.unrelDone)
			waitUntilGIDAbsent(st.t, pGID)
			_, ok := st.cacheB.Delete("b2")
			assert.True(st.t, ok)
		}()
	case "b1":
		if r != EvictionReasonDeleted {
			return
		}
		close(st.holderInB)
		<-st.releaseHolder
		st.holderDoneFlag.Store(true)
		if st.panicH {
			panic("p16c2 holder panic in onEvictB")
		}
	case "b2":
		if r == EvictionReasonDeleted {
			st.b2ObservedAfterHolder.Store(st.holderDoneFlag.Load())
			st.b2Evicted.Store(true)
		}
	}
}

func runP16C2NestedOnEvictCase(t *testing.T, slowMode, panicH, useMiddleware bool) {
	t.Helper()
	st := &p16C2EvictState{
		t:              t,
		clearLabelForB: !slowMode,
		useMiddleware:  useMiddleware,
		holderInB:      make(chan struct{}),
		releaseHolder:  make(chan struct{}),
		unrelDone:      make(chan struct{}),
		panicH:         panicH,
	}
	cacheA := NewMapCache[int](8, WithOnEvictEntry(st.onEvictA))
	cacheB := NewMapCache[int](8, WithOnEvictEntry(st.onEvictB))
	mcA := cacheA.(*mapCache[int])
	mcB := cacheB.(*mapCache[int])
	st.cacheB = cacheB
	st.mcB = mcB
	_, err := cacheA.Put("a1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b2", 2)
	require.NoError(t, err)

	holderDone := make(chan struct{})
	var holderPanicked atomic.Bool
	var releaseOnce sync.Once
	release := func() {
		releaseOnce.Do(func() {
			close(st.releaseHolder)
		})
	}
	go func() {
		defer close(holderDone)
		defer func() {
			if r := recover(); r != nil {
				holderPanicked.Store(true)
			}
		}()
		runDelete := func() {
			_, ok := cacheA.Delete("a1")
			assert.True(t, ok)
		}
		if slowMode {
			pprof.Do(context.Background(), pprof.Labels("p16c2", "nested-slow"), func(context.Context) {
				runDelete()
			})
			return
		}
		runDelete()
	}()
	defer func() {
		release()
		<-holderDone
	}()

	waitDeepTestDone(t, st.holderInB, "holder H to enter nested cacheB OnEvict")
	_, hasFastA := mcA.activeFastEvictTag()
	_, hasFastB := mcB.activeFastEvictTag()
	assert.Equal(t, !slowMode, hasFastA, "cacheA activeFastEvictTag must match slowMode")
	assert.Equal(t, !slowMode, hasFastB, "cacheB activeFastEvictTag must match slowMode")

	go func() {
		if useMiddleware {
			p16C2SharedMiddleware(t, true, func() {
				defer close(st.unrelDone)
				_, ok := cacheB.Delete("b2")
				assert.True(t, ok)
			})
			return
		}
		st.onEvictB("spawn_unrelated", 0, EvictionReasonDeleted)
	}()

	waitForEvictSlowWaitersCount(t, mcB, 1, st.unrelDone)
	assert.False(t, st.b2Evicted.Load(), "unrelated peer U must block on cacheB evictCallbackMu while H holds cacheB")

	release()
	waitDeepTestDone(t, holderDone, "holder H to finish nested evict")
	waitDeepTestDone(t, st.unrelDone, "unrelated peer U to finish cacheB.Delete")
	assert.Equal(t, panicH, holderPanicked.Load())
	assert.True(t, st.b2Evicted.Load(), "cacheB b2 callback must be delivered and never dropped")
	if !panicH {
		assert.True(t, st.b2ObservedAfterHolder.Load(), "b2 callback must observe holder completion")
	}
}

type p16C2PressureState struct {
	t              *testing.T
	cacheB         Cache[int]
	mcB            *mapCache[int]
	clearLabelForB bool
	holderInB      chan struct{}
	releaseHolder  chan struct{}
	unrelDone      chan struct{}
	armed          atomic.Bool
	mode           atomic.Int32
	shedCalls      atomic.Int32
}

//go:noinline
func (st *p16C2PressureState) sampleA() float64 {
	if !st.armed.Load() {
		return 0.10
	}
	if st.clearLabelForB {
		pprof.SetGoroutineLabels(context.Background())
	}
	_ = st.mcB.EvaluateMemoryPressure()
	return 0.10
}

//go:noinline
func (st *p16C2PressureState) sampleB() float64 {
	if !st.armed.Load() {
		return 0.10
	}
	if st.mode.CompareAndSwap(0, 1) {
		close(st.holderInB)
		<-st.releaseHolder
		return 0.10
	}
	if st.mode.CompareAndSwap(1, 2) {
		pGID := currentTestGID()
		go func() {
			defer close(st.unrelDone)
			waitUntilGIDAbsent(st.t, pGID)
			_, deleted := st.cacheB.Delete("b1")
			assert.True(st.t, deleted)
			_ = st.mcB.EvaluateMemoryPressure()
		}()
		return 0.10
	}
	st.shedCalls.Add(1)
	return 0.95
}

func runP16C2NestedPressureCase(t *testing.T, fastPrimaryOnB bool) {
	t.Helper()
	st := &p16C2PressureState{
		t:              t,
		clearLabelForB: fastPrimaryOnB,
		holderInB:      make(chan struct{}),
		releaseHolder:  make(chan struct{}),
		unrelDone:      make(chan struct{}),
	}
	cacheA := NewMapCache[int](16, WithPressureFunc(st.sampleA))
	cacheB := NewMapCache[int](16,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(st.sampleB),
	)
	mcA := cacheA.(*mapCache[int])
	mcB := cacheB.(*mapCache[int])
	st.cacheB = cacheB
	st.mcB = mcB

	_, err := cacheB.Put("b1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b2", 2)
	require.NoError(t, err)

	st.armed.Store(true)
	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		_ = mcA.EvaluateMemoryPressure()
	}()
	waitDeepTestDone(t, st.holderInB, "holder H to enter nested cacheB PressureFunc")
	if fastPrimaryOnB {
		tagA, okA := mcA.activeFastPrimaryTag()
		tagB, okB := mcB.activeFastPrimaryTag()
		assert.True(t, okA && okB && tagA != tagB, "both caches must hold distinct active fast primary tags")
	} else {
		_, okB := mcB.activeFastPrimaryTag()
		assert.False(t, okB, "slow-primary case must test occurrence scan without fast primary tag on cacheB")
	}

	go func() {
		_ = st.sampleB()
	}()
	waitDeepTestDone(t, st.unrelDone, "unrelated peer U EvaluateMemoryPressure on cacheB")

	close(st.releaseHolder)
	waitDeepTestDone(t, holderDone, "holder H nested EvaluateMemoryPressure to finish")

	assert.Positive(t, st.shedCalls.Load(), "unrelated peer U must invoke cacheB PressureFunc instead of falsely matching H")
	assert.Zero(t, cacheB.Stats().Len, "unrelated peer U EvaluateMemoryPressure must shed cacheB entries under 0.95 pressure")
}

//go:noinline
func p16C2AbnormalOuterHelper(t *testing.T, spawn bool, fn func()) {
	t.Helper()
	if spawn {
		pGID := currentTestGID()
		go func() {
			waitUntilGIDAbsent(t, pGID)
			fn()
		}()
		return
	}
	fn()
}

func testP16C2AbnormalSamplerExitUsesInnerHook(t *testing.T) {
	t.Helper()
	holderInB := make(chan struct{})
	releasePanic := make(chan struct{})
	var cacheB Cache[int]
	var mcB *mapCache[int]
	var shedCalls atomic.Int32
	var armed atomic.Bool
	var mode atomic.Int32

	pressureA := func() float64 {
		if !armed.Load() {
			return 0.10
		}
		p16C2AbnormalOuterHelper(t, false, func() {
			defer func() {
				_ = recover()
			}()
			_ = mcB.EvaluateMemoryPressure()
		})
		return 0.10
	}
	pressureB := func() float64 {
		if !armed.Load() {
			return 0.10
		}
		if mode.CompareAndSwap(0, 1) {
			close(holderInB)
			<-releasePanic
			panic("p16c2 inner pressureB panic")
		}
		shedCalls.Add(1)
		return 0.95
	}

	cacheA := NewMapCache[int](16, WithPressureFunc(pressureA))
	cacheB = NewMapCache[int](16,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(pressureB),
	)
	mcA := cacheA.(*mapCache[int])
	mcB = cacheB.(*mapCache[int])
	_, err := cacheB.Put("b1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b2", 2)
	require.NoError(t, err)
	armed.Store(true)

	holderDone := make(chan struct{})
	go func() {
		defer close(holderDone)
		_ = mcA.EvaluateMemoryPressure()
	}()
	waitDeepTestDone(t, holderInB, "holder H to enter nested cacheB PressureFunc before panic")

	// Spawn unrelated goroutine U AFTER cacheB entered pressureB from an exited
	// parent running p16C2AbnormalOuterHelper. When pressureB panics, cacheB's
	// recordAbnormalSamplerExit must split at cacheB's inner invokeAndStorePressure
	// (NOT cacheA's outer one) so U is NOT poisoned into cacheB.panickedDescMap.
	unrelReady := make(chan struct{})
	unrelGo := make(chan struct{})
	unrelDone := make(chan struct{})
	var unrelGID atomic.Uint64
	go func() {
		p16C2AbnormalOuterHelper(t, true, func() {
			defer close(unrelDone)
			unrelGID.Store(currentTestGID())
			close(unrelReady)
			<-unrelGo
			_, _ = cacheB.Delete("b1")
			_ = mcB.EvaluateMemoryPressure()
		})
	}()
	waitDeepTestDone(t, unrelReady, "unrelated goroutine U to be ready after parent exit")

	close(releasePanic)
	waitDeepTestDone(t, holderDone, "holder H to recover inner pressureB panic")

	mcB.panickedMu.Lock()
	_, poisoned := mcB.panickedDescMap[unrelGID.Load()]
	mcB.panickedMu.Unlock()
	assert.False(t, poisoned, "cacheB abnormal exit must not poison unrelated goroutine matching cacheA outer frame")

	close(unrelGo)
	waitDeepTestDone(t, unrelDone, "unrelated goroutine U to finish cacheB EvaluateMemoryPressure")
	assert.Positive(t, shedCalls.Load())
	assert.Zero(t, cacheB.Stats().Len)
}

func runP16C2PositiveCrossCacheOuterDelete(t *testing.T, slowMode bool) {
	t.Helper()
	var cacheA, cacheB Cache[int]
	var mu sync.Mutex
	var evictedA, evictedB []string
	var observedFastA atomic.Bool

	cbA := func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		mu.Lock()
		evictedA = append(evictedA, k)
		mu.Unlock()
		if k == "a1" {
			_, okA := cacheA.(*mapCache[int]).activeFastEvictTag()
			observedFastA.Store(okA)
			_, ok := cacheB.Delete("b1")
			assert.True(t, ok)
		}
	}
	cbB := func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		mu.Lock()
		evictedB = append(evictedB, k)
		mu.Unlock()
		if k != "b1" {
			return
		}
		grandDone := make(chan struct{})
		go func() {
			midGID := currentTestGID()
			go func() {
				defer close(grandDone)
				pprof.Do(context.Background(), pprof.Labels("p16c2", "ctrl-outer"), func(context.Context) {
					waitUntilGIDAbsent(t, midGID)
					_, ok := cacheA.Delete("a2")
					assert.True(t, ok)
				})
			}()
		}()
		<-grandDone
	}

	cacheA = NewMapCache[int](8, WithOnEvictEntry(cbA))
	cacheB = NewMapCache[int](8, WithOnEvictEntry(cbB))
	_, err := cacheA.Put("a1", 1)
	require.NoError(t, err)
	_, err = cacheA.Put("a2", 2)
	require.NoError(t, err)
	_, err = cacheB.Put("b1", 1)
	require.NoError(t, err)

	done := make(chan struct{})
	go func() {
		defer close(done)
		runDelete := func() {
			_, ok := cacheA.Delete("a1")
			assert.True(t, ok)
		}
		if slowMode {
			pprof.Do(context.Background(), pprof.Labels("p16c2", "outer-slow"), func(context.Context) {
				runDelete()
			})
			return
		}
		runDelete()
	}()
	waitDeepTestDone(t, done, "nested cbB awaited exited-intermediate grandchild calling cacheA.Delete")

	assert.Equal(t, !slowMode, observedFastA.Load(), "cacheA activeFastEvictTag must match slowMode")
	mu.Lock()
	assert.Equal(t, []string{"a1", "a2"}, evictedA)
	assert.Equal(t, []string{"b1"}, evictedB)
	mu.Unlock()
}

func runP16C2PositiveSharedCallbackInnerDelete(t *testing.T, slowMode bool) {
	t.Helper()
	var cacheA, cacheB Cache[int]
	var mcA, mcB *mapCache[int]
	var mu sync.Mutex
	var evicted []string
	var verifiedFast atomic.Bool

	sharedCb := func(k string, _ int, r EvictionReason) {
		if r != EvictionReasonDeleted {
			return
		}
		mu.Lock()
		evicted = append(evicted, k)
		mu.Unlock()
		switch k {
		case "a1":
			if !slowMode {
				pprof.SetGoroutineLabels(context.Background())
			}
			_, ok := cacheB.Delete("b1")
			assert.True(t, ok)
		case "b1":
			tagA, okA := mcA.activeFastEvictTag()
			tagB, okB := mcB.activeFastEvictTag()
			if !slowMode {
				verifiedFast.Store(okA && okB && tagA != tagB)
			} else {
				verifiedFast.Store(!okA && !okB)
			}
			grandDone := make(chan struct{})
			go func() {
				midGID := currentTestGID()
				go func() {
					defer close(grandDone)
					pprof.SetGoroutineLabels(context.Background())
					waitUntilGIDAbsent(t, midGID)
					_, ok := cacheB.Delete("b2")
					assert.True(t, ok)
				}()
			}()
			<-grandDone
		}
	}

	cacheA = NewMapCache[int](8, WithOnEvictEntry(sharedCb))
	cacheB = NewMapCache[int](8, WithOnEvictEntry(sharedCb))
	mcA = cacheA.(*mapCache[int])
	mcB = cacheB.(*mapCache[int])
	_, err := cacheA.Put("a1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b2", 2)
	require.NoError(t, err)

	done := make(chan struct{})
	go func() {
		defer close(done)
		runDelete := func() {
			_, ok := cacheA.Delete("a1")
			assert.True(t, ok)
		}
		if slowMode {
			pprof.Do(context.Background(), pprof.Labels("p16c2", "shared-slow"), func(context.Context) {
				runDelete()
			})
			return
		}
		runDelete()
	}()
	waitDeepTestDone(t, done, "sharedCb nested awaited exited-intermediate grandchild with cleared label calling cacheB.Delete")

	assert.True(t, verifiedFast.Load(), "activeFastEvictTag state must match slowMode for both caches")
	mu.Lock()
	assert.Equal(t, []string{"a1", "b1", "b2"}, evicted)
	mu.Unlock()
}

func testP16C2ResolveHookSplitIdxUnits(t *testing.T) {
	t.Helper()
	nestedEvict := []byte(
		"goroutine 17 [chan receive]:\n" +
			"example.com/pkg.cbB()\n" +
			"\t/src/app.go:40 +0x10\n" +
			"github.com/google/go-lru.(*evictCallbackQueue[int]).deliverCallbacks(0xc0002)\n" +
			"\t/src/pressure.go:7087 +0x20\n" +
			"github.com/google/go-lru.(*evictCallbackQueue[int]).invokeFastEvictCallbacks1(0xc0002)\n" +
			"\t/src/pressure.go:7121 +0x30\n" +
			"example.com/pkg.cbA()\n" +
			"\t/src/app.go:20 +0x10\n" +
			"github.com/google/go-lru.(*evictCallbackQueue[int]).deliverCallbacks(0xc0001)\n" +
			"\t/src/pressure.go:7087 +0x20\n" +
			"github.com/google/go-lru.(*evictCallbackQueue[int]).invokeFastEvictCallbacks0(0xc0001)\n" +
			"\t/src/pressure.go:7116 +0x30\n" +
			"created by testing.tRunner in goroutine 1\n" +
			"\t/usr/local/go/src/testing/testing.go:1689 +0x100",
	)
	idxB := bytes.Index(nestedEvict, []byte("deliverCallbacks"))
	idxA := bytes.LastIndex(nestedEvict, []byte("deliverCallbacks"))
	require.Greater(t, idxA, idxB)

	assert.Equal(t, idxB, resolveHookSplitIdx(nestedEvict, []byte("deliverCallbacks"), ancestorElidedOpts{
		fastHookMarker: fastEvictCallbackMarkers[1],
	}))
	assert.Equal(t, idxA, resolveHookSplitIdx(nestedEvict, []byte("deliverCallbacks"), ancestorElidedOpts{
		fastHookMarker: fastEvictCallbackMarkers[0],
	}))
	assert.Equal(t, idxB, resolveHookSplitIdx(nestedEvict, []byte("deliverCallbacks"), ancestorElidedOpts{
		matchCallbackSym: func(sym []byte) bool { return bytes.Equal(sym, []byte("example.com/pkg.cbB")) },
	}))
	assert.Equal(t, idxA, resolveHookSplitIdx(nestedEvict, []byte("deliverCallbacks"), ancestorElidedOpts{
		matchCallbackSym: func(sym []byte) bool { return bytes.Equal(sym, []byte("example.com/pkg.cbA")) },
	}))
	assert.Equal(t, idxA, resolveHookSplitIdx(nestedEvict, []byte("deliverCallbacks"), ancestorElidedOpts{
		matchCallbackSym: func([]byte) bool { return true },
	}))
	assert.Equal(t, -1, resolveHookSplitIdx(nestedEvict, []byte("deliverCallbacks"), ancestorElidedOpts{
		allowElidedHook:  false,
		matchCallbackSym: func([]byte) bool { return false },
	}))
	assert.Equal(t, idxA, resolveHookSplitIdx(nestedEvict, []byte("deliverCallbacks"), ancestorElidedOpts{
		allowElidedHook:  true,
		matchCallbackSym: func([]byte) bool { return false },
	}))

	elidedSampler := []byte(
		"goroutine 19 [chan receive]:\n" +
			"example.com/pkg.pressureB()\n" +
			"\t/src/app.go:50 +0x10\n" +
			"github.com/google/go-lru.(*pressureState).invokeFastPrimaryPressure2(0xc0002)\n" +
			"\t/src/pressure.go:5473 +0x20\n" +
			"...12 frames elided...\n" +
			"example.com/pkg.pressureA()\n" +
			"\t/src/app.go:10 +0x10\n" +
			"github.com/google/go-lru.(*pressureState).invokeFastPrimaryPressure0(0xc0001)\n" +
			"\t/src/pressure.go:5463 +0x20\n" +
			"github.com/google/go-lru.(*pressureState).invokeAndStorePressure(0xc0001)\n" +
			"\t/src/pressure.go:5431 +0x30\n",
	)
	mIdxB := bytes.Index(elidedSampler, fastPrimarySamplerMarkers[2])
	assert.Equal(t, mIdxB, resolveHookSplitIdx(elidedSampler, []byte("invokeAndStorePressure("), ancestorElidedOpts{
		fastHookMarker:      fastPrimarySamplerMarkers[2],
		fastMarkerAboveHook: true,
	}), "must split at fast primary marker when inner invokeAndStorePressure is elided before outer cache hook")

	preOuterShared := []byte(
		"goroutine 21 [chan receive]:\n" +
			"example.com/pkg.sharedCb()\n" +
			"\t/src/app.go:40 +0x10\n" +
			"github.com/google/go-lru.(*evictCallbackQueue[int]).deliverCallbacks(0xc0002)\n" +
			"\t/src/pressure.go:7087 +0x20\n" +
			"example.com/pkg.sharedCb()\n" +
			"\t/src/app.go:25 +0x10\n" +
			"github.com/google/go-lru.(*evictCallbackQueue[int]).deliverCallbacks(0xc0001)\n" +
			"\t/src/pressure.go:7087 +0x20\n" +
			"example.com/pkg.sharedCb()\n" +
			"\t/src/app.go:5 +0x10\n",
	)
	before, _, _ := bytes.Cut(preOuterShared, []byte("deliverCallbacks"))
	sIdxA := bytes.LastIndex(preOuterShared, []byte("deliverCallbacks"))
	assert.False(t, aboveHookOwnsSymbol(preOuterShared, before, preOuterShared[sIdxA:], []byte("example.com/pkg.sharedCb"), []byte("example.com/pkg.sharedCb.func1")),
		"pre-outer-hook sharedCb must still be rejected even with belowOuterHook guard")
}

func TestPressure_P16C2NestedTwoCacheHookResolution(t *testing.T) {
	t.Run("Unit_ResolveHookSplitIdxAndBelowOuterGuard", testP16C2ResolveHookSplitIdxUnits)
	t.Run("Trigger2a_FastMode_Normal", func(t *testing.T) {
		runP16C2NestedOnEvictCase(t, false, false, false)
	})
	t.Run("Trigger2a_FastMode_HolderPanic", func(t *testing.T) {
		runP16C2NestedOnEvictCase(t, false, true, false)
	})
	t.Run("Trigger2a_SlowMode_Normal", func(t *testing.T) {
		runP16C2NestedOnEvictCase(t, true, false, false)
	})
	t.Run("Trigger2a_SlowMode_HolderPanic", func(t *testing.T) {
		runP16C2NestedOnEvictCase(t, true, true, false)
	})
	t.Run("Trigger2b_FastPrimary", func(t *testing.T) {
		runP16C2NestedPressureCase(t, true)
	})
	t.Run("Trigger2b_SlowPrimary", func(t *testing.T) {
		runP16C2NestedPressureCase(t, false)
	})
	t.Run("Trigger2b_AbnormalSamplerExitInnerHook", testP16C2AbnormalSamplerExitUsesInnerHook)
	t.Run("Trigger2c_SharedMiddleware_FastMode", func(t *testing.T) {
		runP16C2NestedOnEvictCase(t, false, false, true)
	})
	t.Run("Trigger2c_SharedMiddleware_SlowMode", func(t *testing.T) {
		runP16C2NestedOnEvictCase(t, true, false, true)
	})
	t.Run("PositiveControl_InnerCbGrandchildCallsOuterCache_FastMode", func(t *testing.T) {
		runP16C2PositiveCrossCacheOuterDelete(t, false)
	})
	t.Run("PositiveControl_InnerCbGrandchildCallsOuterCache_SlowMode", func(t *testing.T) {
		runP16C2PositiveCrossCacheOuterDelete(t, true)
	})
	t.Run("PositiveControl_SharedCallback_ExitedGrandchildClearedLabel_FastMode", func(t *testing.T) {
		runP16C2PositiveSharedCallbackInnerDelete(t, false)
	})
	t.Run("PositiveControl_SharedCallback_ExitedGrandchildClearedLabel_SlowMode", func(t *testing.T) {
		runP16C2PositiveSharedCallbackInnerDelete(t, true)
	})
}

type p17C1AbnormalState struct {
	t               *testing.T
	mcA             *mapCache[int]
	mcB             *mapCache[int]
	fastPrimary     bool
	useGoexit       bool
	orphanAGID      atomic.Uint64
	orphanBGID      atomic.Uint64
	orphanADone     chan struct{}
	orphanBDone     chan struct{}
	releaseOrphans  chan struct{}
	observedFastA   atomic.Bool
	observedFastB   atomic.Bool
	observedTagDiff atomic.Bool
}

//go:noinline
func (st *p17C1AbnormalState) sampleA() float64 {
	orphanAReady := make(chan struct{})
	go func() {
		midGID := currentTestGID()
		go func() {
			defer close(st.orphanADone)
			st.orphanAGID.Store(currentTestGID())
			waitUntilGIDAbsent(st.t, midGID)
			close(orphanAReady)
			<-st.releaseOrphans
		}()
	}()
	<-orphanAReady

	_, okA := st.mcA.activeFastPrimaryTag()
	st.observedFastA.Store(okA)
	if st.fastPrimary {
		pprof.SetGoroutineLabels(context.Background())
	}
	_ = st.mcB.EvaluateMemoryPressure()
	return 0.10
}

//go:noinline
func (st *p17C1AbnormalState) sampleB() float64 {
	orphanBReady := make(chan struct{})
	go func() {
		midGID := currentTestGID()
		go func() {
			defer close(st.orphanBDone)
			st.orphanBGID.Store(currentTestGID())
			waitUntilGIDAbsent(st.t, midGID)
			close(orphanBReady)
			<-st.releaseOrphans
		}()
	}()
	<-orphanBReady

	tagA, okA := st.mcA.activeFastPrimaryTag()
	tagB, okB := st.mcB.activeFastPrimaryTag()
	st.observedFastB.Store(okB)
	st.observedTagDiff.Store(okA && okB && tagA != tagB)
	if st.useGoexit {
		runtime.Goexit()
	}
	panic("p17c1 unrecovered inner pressureB panic")
}

func runP17C1NestedAbnormalExit(t *testing.T, fastPrimary, useGoexit bool) {
	t.Helper()
	st := &p17C1AbnormalState{
		t:              t,
		fastPrimary:    fastPrimary,
		useGoexit:      useGoexit,
		orphanADone:    make(chan struct{}),
		orphanBDone:    make(chan struct{}),
		releaseOrphans: make(chan struct{}),
	}
	cacheA := NewMapCache[int](16, WithPressureFunc(st.sampleA))
	cacheB := NewMapCache[int](16, WithPressureFunc(st.sampleB))
	st.mcA = cacheA.(*mapCache[int])
	st.mcB = cacheB.(*mapCache[int])
	defer func() {
		close(st.releaseOrphans)
		waitDeepTestDone(t, st.orphanADone, "orphan O_A to exit")
		waitDeepTestDone(t, st.orphanBDone, "orphan O_B to exit")
	}()

	holderDone := make(chan struct{})
	var recovered atomic.Bool
	go func() {
		defer close(holderDone)
		defer func() {
			if r := recover(); r != nil {
				recovered.Store(true)
			}
		}()
		runEval := func() {
			_ = st.mcA.EvaluateMemoryPressure()
		}
		if !fastPrimary {
			pprof.Do(context.Background(), pprof.Labels("p17c1", "slow"), func(context.Context) {
				runEval()
			})
			return
		}
		runEval()
	}()
	waitDeepTestDone(t, holderDone, "nested abnormal sampler exit to complete")

	assert.Equal(t, !useGoexit, recovered.Load())
	assert.Equal(t, fastPrimary, st.observedFastA.Load())
	assert.Equal(t, fastPrimary, st.observedFastB.Load())
	if fastPrimary {
		assert.True(t, st.observedTagDiff.Load(), "fast-primary caches must hold distinct active tags")
	}

	orphanAGID := st.orphanAGID.Load()
	orphanBGID := st.orphanBGID.Load()
	require.NotZero(t, orphanAGID)
	require.NotZero(t, orphanBGID)

	assert.True(t, st.mcA.isPanickedDescendantForEpoch(orphanAGID, st.mcA.panickedSamplerEpoch.Load()),
		"cacheA must record sampleA dead-parent orphan O_A in panickedDescMap")
	assert.True(t, st.mcB.isPanickedDescendantForEpoch(orphanBGID, st.mcB.panickedSamplerEpoch.Load()),
		"cacheB must record sampleB dead-parent orphan O_B in panickedDescMap")
	assert.False(t, st.mcB.isPanickedDescendantForEpoch(orphanAGID, st.mcB.panickedSamplerEpoch.Load()),
		"cacheB must not record sampleA orphan O_A")
}

func TestPressure_P17C1NestedAbnormalSamplerExitRecordsOuterOrphan(t *testing.T) {
	t.Run("UnrecoveredPanic_FastPrimary", func(t *testing.T) {
		runP17C1NestedAbnormalExit(t, true, false)
	})
	t.Run("UnrecoveredPanic_SlowPrimary", func(t *testing.T) {
		runP17C1NestedAbnormalExit(t, false, false)
	})
	t.Run("RuntimeGoexit_FastPrimary", func(t *testing.T) {
		runP17C1NestedAbnormalExit(t, true, true)
	})
	t.Run("RuntimeGoexit_SlowPrimary", func(t *testing.T) {
		runP17C1NestedAbnormalExit(t, false, true)
	})
}

func p17C2OwnEvictCb(string, int, EvictionReason)   {}
func p17C2OtherEvictCb(string, int, EvictionReason) {}
func p17C2OwnPressureFunc() float64                 { return 0.1 }
func p17C2OtherPressureFunc() float64               { return 0.1 }

type p17C2PressureTeardownState struct {
	t            *testing.T
	cacheB       Cache[int]
	mcB          *mapCache[int]
	armed        atomic.Bool
	mode         atomic.Int32
	hGID         atomic.Uint64
	hInB         chan struct{}
	releaseH     chan struct{}
	dReady       chan struct{}
	releaseD     chan struct{}
	dDone        chan struct{}
	dEnteredPfB  chan struct{}
	dEnteredOnce sync.Once
	dSawSampling atomic.Bool
	shedCalls    atomic.Int32
}

//go:noinline
func (st *p17C2PressureTeardownState) pfA() float64 {
	if !st.armed.Load() {
		return 0.10
	}
	_ = st.mcB.EvaluateMemoryPressure()
	return 0.10
}

//go:noinline
func (st *p17C2PressureTeardownState) pfB() float64 {
	if !st.armed.Load() {
		return 0.10
	}
	if st.mode.CompareAndSwap(0, 1) {
		st.hGID.Store(currentTestGID())
		go func() {
			defer close(st.dDone)
			pprof.Do(context.Background(), pprof.Labels("p17c2", "pressure-detached"), func(context.Context) {
				close(st.dReady)
				<-st.releaseD
				sampling, _, _, _ := st.mcB.checkSamplingGoroutineWithSlot()
				st.dSawSampling.Store(sampling)
				_ = st.mcB.EvaluateMemoryPressure()
			})
		}()
		<-st.dReady
		close(st.hInB)
		<-st.releaseH
		return 0.10
	}
	st.shedCalls.Add(1)
	st.dEnteredOnce.Do(func() {
		close(st.dEnteredPfB)
	})
	return 0.95
}

func waitForP17C2ReleasePrimaryPark(hGID uint64, hDone <-chan struct{}) bool {
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		select {
		case <-hDone:
			return false
		default:
		}
		allStacks, bufPtr := captureAllGoroutineStacks()
		blk, _, _, found := findGoroutineBlockByID(allStacks, hGID)
		parked := found &&
			bytes.Contains(blk, []byte("releasePrimarySamplerSlot")) &&
			bytes.Contains(blk, []byte("sync.(*Mutex).Lock")) &&
			bytes.Count(blk, []byte("invokeAndStorePressure(")) == 1
		releaseAllGoroutineStacks(bufPtr)
		if parked {
			return true
		}
		runtime.Gosched()
		time.Sleep(time.Millisecond)
	}
	return false
}

func tryRunP17C2NestedPressurePostHookOnce(t *testing.T) bool {
	t.Helper()
	st := &p17C2PressureTeardownState{
		t:           t,
		hInB:        make(chan struct{}),
		releaseH:    make(chan struct{}),
		dReady:      make(chan struct{}),
		releaseD:    make(chan struct{}),
		dDone:       make(chan struct{}),
		dEnteredPfB: make(chan struct{}),
	}
	cacheA := NewMapCache[int](16, WithPressureFunc(st.pfA))
	cacheB := NewMapCache[int](16,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(st.pfB),
	)
	mcA := cacheA.(*mapCache[int])
	mcB := cacheB.(*mapCache[int])
	st.cacheB = cacheB
	st.mcB = mcB

	_, err := cacheB.Put("b1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b2", 2)
	require.NoError(t, err)
	st.armed.Store(true)

	hDone := make(chan struct{})
	go func() {
		defer close(hDone)
		_ = mcA.EvaluateMemoryPressure()
	}()
	waitDeepTestDone(t, st.hInB, "H to enter nested cacheB pfB")

	releaseW, wDone := queueStarvingPressureWriteLocker(t, mcB, st.hGID.Load(), st.releaseH)
	if !waitForP17C2ReleasePrimaryPark(st.hGID.Load(), hDone) {
		close(releaseW)
		close(st.releaseD)
		<-wDone
		<-hDone
		<-st.dDone
		return false
	}

	assert.Zero(t, mcB.primaryInHookSeq.Load()&1, "cacheB primaryInHookSeq must be even in releasePrimarySamplerSlot")
	assert.True(t, mcB.samplingActive.Load(), "cacheB primary slot must remain active while parked in releasePrimarySamplerSlot")
	extBefore := mcB.externalReclaimEpoch.Load()

	close(st.releaseD)
	select {
	case <-st.dEnteredPfB:
	case <-st.dDone:
	case <-time.After(5 * time.Second):
		close(releaseW)
		<-wDone
		<-hDone
		<-st.dDone
		require.FailNow(t, "timed out waiting for detached child D to invoke pfB or exit")
	}

	close(releaseW)
	waitDeepTestDone(t, wDone, "W to release cacheB pressureWriteMu")
	waitDeepTestDone(t, hDone, "H to finish nested EvaluateMemoryPressure")
	waitDeepTestDone(t, st.dDone, "detached child D to finish EvaluateMemoryPressure")

	assert.False(t, st.dSawSampling.Load(), "detached child D must not match post-hook H via outer cacheA hook (which gates externalReclaimEpoch on Delete)")
	assert.Positive(t, st.shedCalls.Load(), "detached child D must invoke pfB instead of matching outer cacheA hook")
	assert.Greater(t, mcB.externalReclaimEpoch.Load(), extBefore, "detached child D reclaim must advance cacheB externalReclaimEpoch")
	assert.Zero(t, cacheB.Stats().Len, "detached child D must shed cacheB entries under 0.95 pressure")
	return true
}

func testP17C2NestedPressurePostHookTeardown(t *testing.T) {
	t.Helper()
	for range 20 {
		if tryRunP17C2NestedPressurePostHookOnce(t) {
			return
		}
	}
	require.FailNow(t, "failed to park H in cacheB releasePrimarySamplerSlot after 20 attempts")
}

type p17C2EvictTeardownState struct {
	t                       *testing.T
	cacheB                  Cache[int]
	hGID                    atomic.Uint64
	dGID                    atomic.Uint64
	hInB                    chan struct{}
	releaseH                chan struct{}
	dReady                  chan struct{}
	releaseD                chan struct{}
	dDone                   chan struct{}
	hTeardownReleased       atomic.Bool
	b2Executed              atomic.Bool
	b2ObservedAfterTeardown atomic.Bool
	dObservedB2BeforeReturn atomic.Bool
	b2ExecGID               atomic.Uint64
}

//go:noinline
func (st *p17C2EvictTeardownState) cbA(k string, _ int, r EvictionReason) {
	if r == EvictionReasonDeleted && k == "a1" {
		_, ok := st.cacheB.Delete("b1")
		assert.True(st.t, ok)
	}
}

//go:noinline
func (st *p17C2EvictTeardownState) cbB(k string, _ int, r EvictionReason) {
	if r != EvictionReasonDeleted {
		return
	}
	switch k {
	case "b1":
		st.hGID.Store(currentTestGID())
		go func() {
			defer close(st.dDone)
			st.dGID.Store(currentTestGID())
			pprof.Do(context.Background(), pprof.Labels("p17c2", "evict-detached"), func(context.Context) {
				close(st.dReady)
				<-st.releaseD
				_, ok := st.cacheB.Delete("b2")
				assert.True(st.t, ok)
				st.dObservedB2BeforeReturn.Store(st.b2Executed.Load())
			})
		}()
		<-st.dReady
		close(st.hInB)
		<-st.releaseH
	case "b2":
		st.b2ExecGID.Store(currentTestGID())
		st.b2ObservedAfterTeardown.Store(st.hTeardownReleased.Load())
		st.b2Executed.Store(true)
	}
}

func waitForP17C2DetachedEvictChildParked(t *testing.T, mcB *mapCache[int], dGID uint64, dDone <-chan struct{}) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if mcB.evictSlowWaiters.Load() >= 1 {
			return
		}
		select {
		case <-dDone:
			return
		default:
		}
		allStacks, bufPtr := captureAllGoroutineStacks()
		blk, _, _, found := findGoroutineBlockByID(allStacks, dGID)
		parkedEnqueue := found && bytes.Contains(blk, []byte("tryEnqueuePendingCallback")) && bytes.Contains(blk, []byte("sync.(*Mutex).Lock"))
		releaseAllGoroutineStacks(bufPtr)
		if parkedEnqueue {
			return
		}
		runtime.Gosched()
		time.Sleep(time.Millisecond)
	}
}

func testP17C2NestedOnEvictPostHookTeardown(t *testing.T) {
	t.Helper()
	st := &p17C2EvictTeardownState{
		t:        t,
		hInB:     make(chan struct{}),
		releaseH: make(chan struct{}),
		dReady:   make(chan struct{}),
		releaseD: make(chan struct{}),
		dDone:    make(chan struct{}),
	}
	cacheA := NewMapCache[int](8, WithOnEvictEntry(st.cbA))
	cacheB := NewMapCache[int](8, WithOnEvictEntry(st.cbB))
	mcB := cacheB.(*mapCache[int])
	st.cacheB = cacheB

	_, err := cacheA.Put("a1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b1", 1)
	require.NoError(t, err)
	_, err = cacheB.Put("b2", 2)
	require.NoError(t, err)

	hDone := make(chan struct{})
	go func() {
		defer close(hDone)
		_, ok := cacheA.Delete("a1")
		assert.True(t, ok)
	}()
	waitDeepTestDone(t, st.hInB, "H to enter nested cacheB cbB")

	mcB.evictCallbackResolveMu.Lock()
	close(st.releaseH)
	waitForGoroutineBlockCondition(t, st.hGID.Load(), "H parked in drainAndFinalizeEvictCallbackSlow with sole outer deliverCallbacks", func(blk []byte) bool {
		return bytes.Contains(blk, []byte("drainAndFinalizeEvictCallbackSlow")) &&
			bytes.Contains(blk, []byte("sync.(*Mutex).Lock")) &&
			bytes.Count(blk, []byte("deliverCallbacks")) == 1
	})
	assert.Zero(t, mcB.evictCallbackPhaseSeq.Load()&1, "cacheB evictCallbackPhaseSeq must be even in post-hook teardown")
	_, _, inHook := mcB.currentEvictHookPhase()
	assert.False(t, inHook, "cacheB must report outside-hook phase during drainAndFinalizeEvictCallbackSlow")

	close(st.releaseD)
	waitForP17C2DetachedEvictChildParked(t, mcB, st.dGID.Load(), st.dDone)

	waitersWhileParked := mcB.evictSlowWaiters.Load()
	pendingWhileParked := mcB.evictPendingEnqueues.Load()
	b2WhileParked := st.b2Executed.Load()

	st.hTeardownReleased.Store(true)
	mcB.evictCallbackResolveMu.Unlock()
	waitDeepTestDone(t, hDone, "H to finish nested OnEvict teardown")
	waitDeepTestDone(t, st.dDone, "detached child D to finish cacheB.Delete(b2)")

	assert.Equal(t, int32(1), waitersWhileParked, "detached child D must block on cacheB evictCallbackMu while H is in post-hook teardown")
	assert.Zero(t, pendingWhileParked, "detached child D must not enqueue pending callback while H is outside hook")
	assert.False(t, b2WhileParked, "cbB(b2) must not run before H finishes teardown")
	assert.True(t, st.b2Executed.Load(), "cbB(b2) must execute")
	assert.True(t, st.dObservedB2BeforeReturn.Load(), "cbB(b2) must execute synchronously before Delete(b2) returns")
	assert.True(t, st.b2ObservedAfterTeardown.Load(), "cbB(b2) must observe H teardown release")
	assert.Equal(t, st.dGID.Load(), st.b2ExecGID.Load(), "cbB(b2) must execute synchronously on D's goroutine")
}

func testP17C2UnitSoleOuterHookPostTeardown(t *testing.T) {
	t.Helper()
	var ps pressureState
	ps.options.OnEvictEntry = p17C2OwnEvictCb
	ps.options.PressureFunc = p17C2OwnPressureFunc

	soleOtherEvict := []byte(fmt.Sprintf(
		"goroutine 31 [sync.Mutex.Lock]:\n"+
			"sync.(*Mutex).Lock(0xc0002)\n\t/src/sync/mutex.go:10 +0x10\n"+
			"github.com/google/go-lru.(*pressureState).drainAndFinalizeEvictCallbackSlow(0xc0002)\n\t/src/pressure.go:7021 +0x20\n"+
			"%s()\n\t/src/app.go:20 +0x10\n"+
			"github.com/google/go-lru.(*evictCallbackQueue[int]).deliverCallbacks(0xc0001)\n\t/src/pressure.go:7180 +0x20\n"+
			"created by testing.tRunner in goroutine 1\n\t/src/testing/testing.go:1 +0x10",
		string(funcSymbolBytes(p17C2OtherEvictCb)),
	))
	soleOwnEvict := []byte(fmt.Sprintf(
		"goroutine 32 [chan receive]:\n"+
			"%s()\n\t/src/app.go:30 +0x10\n"+
			"github.com/google/go-lru.(*evictCallbackQueue[int]).deliverCallbacks(0xc0002)\n\t/src/pressure.go:7180 +0x20\n"+
			"created by testing.tRunner in goroutine 1\n\t/src/testing/testing.go:1 +0x10",
		string(funcSymbolBytes(p17C2OwnEvictCb)),
	))
	soleOtherPressure := []byte(fmt.Sprintf(
		"goroutine 33 [sync.Mutex.Lock]:\n"+
			"sync.(*Mutex).Lock(0xc0002)\n\t/src/sync/mutex.go:10 +0x10\n"+
			"github.com/google/go-lru.(*pressureState).releasePrimarySamplerSlot(0xc0002)\n\t/src/pressure.go:5646 +0x20\n"+
			"%s()\n\t/src/app.go:40 +0x10\n"+
			"github.com/google/go-lru.(*pressureState).invokeAndStorePressure(0xc0001)\n\t/src/pressure.go:5537 +0x20\n"+
			"created by testing.tRunner in goroutine 1\n\t/src/testing/testing.go:1 +0x10",
		string(funcSymbolBytes(p17C2OtherPressureFunc)),
	))
	soleOwnPressure := []byte(fmt.Sprintf(
		"goroutine 34 [chan receive]:\n"+
			"%s()\n\t/src/app.go:50 +0x10\n"+
			"github.com/google/go-lru.(*pressureState).invokeAndStorePressure(0xc0002)\n\t/src/pressure.go:5537 +0x20\n"+
			"created by testing.tRunner in goroutine 1\n\t/src/testing/testing.go:1 +0x10",
		string(funcSymbolBytes(p17C2OwnPressureFunc)),
	))

	otherEvictIdx := bytes.Index(soleOtherEvict, []byte("deliverCallbacks"))
	ownEvictIdx := bytes.Index(soleOwnEvict, []byte("deliverCallbacks"))
	otherPressureIdx := bytes.Index(soleOtherPressure, []byte("invokeAndStorePressure("))
	ownPressureIdx := bytes.Index(soleOwnPressure, []byte("invokeAndStorePressure("))

	assert.Equal(t, -1, resolveHookSplitIdx(soleOtherEvict, []byte("deliverCallbacks"), ps.evictAncestorElidedOpts(false)))
	assert.Equal(t, otherEvictIdx, resolveHookSplitIdx(soleOtherEvict, []byte("deliverCallbacks"), ps.evictAncestorElidedOpts(true)))
	assert.Equal(t, otherEvictIdx, resolveHookSplitIdx(soleOtherEvict, []byte("deliverCallbacks"), ancestorElidedOpts{allowElidedHook: false}))
	assert.Equal(t, ownEvictIdx, resolveHookSplitIdx(soleOwnEvict, []byte("deliverCallbacks"), ps.evictAncestorElidedOpts(false)))
	assert.Equal(t, -1, ps.resolveHolderEvictHookIdx(soleOtherEvict, false))
	assert.Equal(t, otherEvictIdx, ps.resolveHolderEvictHookIdx(soleOtherEvict, true))
	assert.Equal(t, ownEvictIdx, ps.resolveHolderEvictHookIdx(soleOwnEvict, false))

	assert.Equal(t, -1, resolveHookSplitIdx(soleOtherPressure, []byte("invokeAndStorePressure("), ps.samplerAncestorElidedOpts(samplerSlotPrimary, false)))
	assert.Equal(t, otherPressureIdx, resolveHookSplitIdx(soleOtherPressure, []byte("invokeAndStorePressure("), ps.samplerAncestorElidedOpts(samplerSlotPrimary, true)))
	assert.Equal(t, ownPressureIdx, resolveHookSplitIdx(soleOwnPressure, []byte("invokeAndStorePressure("), ps.samplerAncestorElidedOpts(samplerSlotPrimary, false)))
}

func TestPressure_P17C2PostHookSoleOuterHookNoFalseMatch(t *testing.T) {
	t.Run("Unit_SoleOuterHookRejectedWhenNotAllowElided", testP17C2UnitSoleOuterHookPostTeardown)
	t.Run("NestedPressureFunc_PostHookTeardown", testP17C2NestedPressurePostHookTeardown)
	t.Run("NestedOnEvict_PostHookTeardown", testP17C2NestedOnEvictPostHookTeardown)
}

func assertSlotInHookOdd(t *testing.T, mc *mapCache[int], slotKind int, g1GID uint64) bool {
	t.Helper()
	switch slotKind {
	case samplerSlotPrimary:
		return (mc.primaryInHookSeq.Load() & 1) != 0
	case samplerSlotFallback:
		return (mc.fallbackInHookSeq.Load() & 1) != 0
	default:
		v, ok := mc.overflowSamplingGIDs.Load(g1GID)
		if !ok {
			return false
		}
		info := extractOverflowSamplerInfo(v)
		return info.inHookSeq != nil && (info.inHookSeq.Load()&1) != 0
	}
}

func startPressureSlotBlockers(t *testing.T, mc *mapCache[int], count int, blockerEntered <-chan struct{}, wg *sync.WaitGroup) {
	t.Helper()
	for range count {
		wg.Go(func() {
			_ = mc.EvaluateMemoryPressure()
		})
		waitDeepTestDone(t, blockerEntered, "blocker sampler to enter PressureFunc")
	}
}

func runP19C1PostHookReclaim(t *testing.T, slotKind int) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var armed, g1Entered, dLabelHasTag atomic.Bool
	var g1GID atomic.Uint64
	var blockersRemaining, extraBlockersRemaining atomic.Int32
	blockersRemaining.Store(int32(slotKind))
	if slotKind == samplerSlotPrimary {
		extraBlockersRemaining.Store(1)
	}

	blockerEntered := make(chan struct{}, 2)
	extraBlockerEntered := make(chan struct{}, 1)
	releaseBlockers := make(chan struct{})
	g1InHook := make(chan struct{})
	releaseG1 := make(chan struct{})
	dReady := make(chan struct{})
	releaseD := make(chan struct{})
	dDone := make(chan struct{})

	c = NewMapCache[int](32,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			if blockersRemaining.Add(-1) >= 0 {
				blockerEntered <- struct{}{}
				<-releaseBlockers
				return 0.10
			}
			if g1Entered.CompareAndSwap(false, true) {
				g1GID.Store(currentTestGID())
				go func() {
					defer close(dDone)
					lbl := runtimeGetProfLabel()
					dLabelHasTag.Store(lbl != nil && mc.isSamplerRingTag(lbl))
					close(dReady)
					<-releaseD
					mc.Compact()
				}()
				<-dReady
				close(g1InHook)
				<-releaseG1
				return 0.95
			}
			if extraBlockersRemaining.Add(-1) >= 0 {
				extraBlockerEntered <- struct{}{}
				<-releaseBlockers
				return 0.10
			}
			return 0.10
		}),
	)
	mc = c.(*mapCache[int])
	for i := range 16 {
		_, err := c.Put(fmt.Sprintf("k%d", i), i+1)
		require.NoError(t, err)
	}
	for i := 2; i < 16; i++ {
		_, ok := c.Delete(fmt.Sprintf("k%d", i))
		require.True(t, ok)
	}
	require.Equal(t, 2, c.Stats().Len)
	armed.Store(true)

	var blockerWG sync.WaitGroup
	startPressureSlotBlockers(t, mc, slotKind, blockerEntered, &blockerWG)

	g1Done := make(chan struct{})
	go func() {
		defer close(g1Done)
		_ = mc.EvaluateMemoryPressure()
	}()
	waitDeepTestDone(t, g1InHook, "G1 to enter PressureFunc")

	if slotKind == samplerSlotPrimary {
		startPressureSlotBlockers(t, mc, 1, extraBlockerEntered, &blockerWG)
	}

	mc.panickedMu.Lock()
	close(releaseG1)
	waitForGoroutineBlockCondition(t, g1GID.Load(), "G1 parked post-hook on panickedMu before storeSampledPressureWithSeq", func(blk []byte) bool {
		return bytes.Contains(blk, []byte("recordConcurrentSamplerDirectChildrenOnExit")) &&
			bytes.Contains(blk, []byte("sync.(*Mutex).Lock"))
	})

	_ = assertSlotInHookEvenAndLoadSnap(t, mc, slotKind, g1GID.Load())
	extBefore := mc.externalReclaimEpoch.Load()

	close(releaseD)
	waitDeepTestDone(t, dDone, "detached child G_det Compact")
	extAfterReclaim := mc.externalReclaimEpoch.Load()

	mc.panickedMu.Unlock()
	waitDeepTestDone(t, g1Done, "G1 EvaluateMemoryPressure to finish")
	lenAfterG1 := c.Stats().Len

	close(releaseBlockers)
	blockerWG.Wait()

	assert.True(t, dLabelHasTag.Load(), "detached child without pprof.Do must inherit active sampler ring tag")
	assert.Greater(t, extAfterReclaim, extBefore, "post-hook detached child Compact must advance externalReclaimEpoch")
	assert.Equal(t, 2, lenAfterG1, "G1 must not fast-forward stale 0.95 pressure past post-hook Compact into Tier 2 shedding")
}

func runP19C1PostHookEvalPressure(t *testing.T, slotKind int) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var armed, g1Entered, dLabelHasTag atomic.Bool
	var g1GID, dGID atomic.Uint64
	var dPFCalls atomic.Int32
	var blockersRemaining atomic.Int32
	blockersRemaining.Store(int32(slotKind))

	blockerEntered := make(chan struct{}, 2)
	releaseBlockers := make(chan struct{})
	g1InHook := make(chan struct{})
	releaseG1 := make(chan struct{})
	dReady := make(chan struct{})
	releaseD := make(chan struct{})
	dEnteredPF := make(chan struct{})
	dDone := make(chan struct{})

	c = NewMapCache[int](16,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			if blockersRemaining.Add(-1) >= 0 {
				blockerEntered <- struct{}{}
				<-releaseBlockers
				return 0.10
			}
			if g1Entered.CompareAndSwap(false, true) {
				g1GID.Store(currentTestGID())
				go func() {
					defer close(dDone)
					dGID.Store(currentTestGID())
					lbl := runtimeGetProfLabel()
					dLabelHasTag.Store(lbl != nil && mc.isSamplerRingTag(lbl))
					close(dReady)
					<-releaseD
					_ = mc.EvaluateMemoryPressure()
				}()
				<-dReady
				close(g1InHook)
				<-releaseG1
				return 0.10
			}
			if currentTestGID() == dGID.Load() {
				if dPFCalls.Add(1) == 1 {
					close(dEnteredPF)
				}
				return 0.95
			}
			return 0.10
		}),
	)
	mc = c.(*mapCache[int])
	for i, k := range []string{"k1", "k2"} {
		_, err := c.Put(k, i+1)
		require.NoError(t, err)
	}
	armed.Store(true)

	var blockerWG sync.WaitGroup
	startPressureSlotBlockers(t, mc, slotKind, blockerEntered, &blockerWG)

	g1Done := make(chan struct{})
	go func() {
		defer close(g1Done)
		_ = mc.EvaluateMemoryPressure()
	}()
	waitDeepTestDone(t, g1InHook, "G1 to enter PressureFunc")

	mc.pressureWriteMu.Lock()
	close(releaseG1)
	waitForGoroutineBlockCondition(t, g1GID.Load(), "G1 parked in storeSampledPressureWithSeq", func(blk []byte) bool {
		return bytes.Contains(blk, []byte("storeSampledPressureWithSeq")) &&
			bytes.Contains(blk, []byte("sync.(*Mutex).Lock"))
	})

	_ = assertSlotInHookEvenAndLoadSnap(t, mc, slotKind, g1GID.Load())
	close(releaseD)

	timedOut := false
	select {
	case <-dEnteredPF:
	case <-dDone:
	case <-time.After(5 * time.Second):
		timedOut = true
	}
	dPFCallsWhileG1Parked := dPFCalls.Load()

	mc.pressureWriteMu.Unlock()
	waitDeepTestDone(t, g1Done, "G1 EvaluateMemoryPressure to finish")
	waitDeepTestDone(t, dDone, "detached child G_det EvaluateMemoryPressure to finish")
	lenAfter := c.Stats().Len

	close(releaseBlockers)
	blockerWG.Wait()

	assert.False(t, timedOut, "timed out waiting for detached child G_det EvaluateMemoryPressure")
	assert.True(t, dLabelHasTag.Load(), "detached child without pprof.Do must inherit active sampler ring tag")
	assert.Positive(t, dPFCallsWhileG1Parked, "post-hook detached child EvaluateMemoryPressure must invoke PressureFunc while G1 is parked")
	assert.Zero(t, lenAfter, "post-hook detached child EvaluateMemoryPressure must shed entries under 0.95 pressure")
}

func runP19C1PositiveControlInHook(t *testing.T, slotKind int) {
	t.Helper()
	var c Cache[int]
	var mc *mapCache[int]
	var armed, g1Entered, inHookOdd, cHasTag, cSawSampling, cDeleted atomic.Bool
	var extraPFCalls atomic.Int32
	var extBefore, extAfter atomic.Uint64
	var blockersRemaining atomic.Int32
	blockersRemaining.Store(int32(slotKind))

	blockerEntered := make(chan struct{}, 2)
	releaseBlockers := make(chan struct{})

	c = NewMapCache[int](16,
		WithCompactionThreshold(0.5),
		WithEvictionThreshold(0.8),
		WithEvictionRetentionRatio(0.0),
		WithPressureFunc(func() float64 {
			if !armed.Load() {
				return 0.10
			}
			if blockersRemaining.Add(-1) >= 0 {
				blockerEntered <- struct{}{}
				<-releaseBlockers
				return 0.10
			}
			if g1Entered.CompareAndSwap(false, true) {
				inHookOdd.Store(assertSlotInHookOdd(t, mc, slotKind, currentTestGID()))
				extBefore.Store(mc.externalReclaimEpoch.Load())
				cDone := make(chan struct{})
				go func() {
					defer close(cDone)
					lbl := runtimeGetProfLabel()
					cHasTag.Store(lbl != nil && mc.isSamplerRingTag(lbl))
					sampling, _, _ := mc.checkSamplingGoroutineOrChildSlow()
					cSawSampling.Store(sampling)
					_ = mc.EvaluateMemoryPressure()
					_, ok := c.Delete("k1")
					cDeleted.Store(ok)
				}()
				<-cDone
				extAfter.Store(mc.externalReclaimEpoch.Load())
				return 0.10
			}
			extraPFCalls.Add(1)
			return 0.95
		}),
	)
	mc = c.(*mapCache[int])
	for i, k := range []string{"k1", "k2"} {
		_, err := c.Put(k, i+1)
		require.NoError(t, err)
	}
	armed.Store(true)

	var blockerWG sync.WaitGroup
	startPressureSlotBlockers(t, mc, slotKind, blockerEntered, &blockerWG)

	g1Done := make(chan struct{})
	go func() {
		defer close(g1Done)
		_ = mc.EvaluateMemoryPressure()
	}()
	waitDeepTestDone(t, g1Done, "G1 in-hook positive control EvaluateMemoryPressure")

	close(releaseBlockers)
	blockerWG.Wait()

	assert.True(t, inHookOdd.Load(), "inHookSeq must be odd while G1 is inside PressureFunc")
	assert.True(t, cHasTag.Load(), "awaited child without pprof.Do must inherit active sampler ring tag")
	assert.True(t, cSawSampling.Load(), "awaited child without pprof.Do must still be recognized as re-entrant while in-hook")
	assert.True(t, cDeleted.Load(), "awaited child Delete(k1) must succeed")
	assert.Zero(t, extraPFCalls.Load(), "in-hook awaited child EvaluateMemoryPressure must be suppressed as re-entrant")
	assert.Equal(t, extBefore.Load(), extAfter.Load(), "in-hook awaited child Delete must not advance externalReclaimEpoch")
}

func testP19C1UnitMatchesSlotByTag(t *testing.T) {
	t.Helper()
	var ps pressureState
	tag := uintptr(0x1234)
	ps.primarySampleSeq.Store(1)
	ps.fallbackSampleSeq.Store(1)

	primSlot := samplerSlotSnap{
		sGID:        10,
		sParentGID:  1,
		sampleSeq:   1,
		slotTagAddr: tag,
		slot:        samplerSlotPrimary,
	}
	assert.False(t, ps.matchesSlotByTag(20, 10, tag, primSlot), "primary slot with even inHookSeq must not match")
	ps.primaryInHookSeq.Store(1)
	assert.True(t, ps.matchesSlotByTag(20, 10, tag, primSlot), "primary slot with odd inHookSeq must match")
	ps.primaryInHookSeq.Store(2)
	assert.False(t, ps.matchesSlotByTag(20, 10, tag, primSlot), "primary slot after endSamplerInHook must not match")

	fbSlot := samplerSlotSnap{
		sGID:        11,
		sParentGID:  1,
		sampleSeq:   1,
		slotTagAddr: tag,
		slot:        samplerSlotFallback,
	}
	assert.False(t, ps.matchesSlotByTag(21, 11, tag, fbSlot), "fallback slot with even inHookSeq must not match")
	ps.fallbackInHookSeq.Store(1)
	assert.True(t, ps.matchesSlotByTag(21, 11, tag, fbSlot), "fallback slot with odd inHookSeq must match")

	var overflowSeq atomic.Uint64
	ps.overflowSamplingGIDs.Store(uint64(12), overflowSamplerInfo{
		parentGID:   1,
		sampleSeq:   1,
		slotTagAddr: tag,
		inHookSeq:   &overflowSeq,
	})
	ovfNilSlot := samplerSlotSnap{
		sGID:        12,
		sParentGID:  1,
		sampleSeq:   1,
		slotTagAddr: tag,
		inHookSeq:   nil,
		slot:        samplerSlotOverflow,
	}
	assert.False(t, ps.matchesSlotByTag(22, 12, tag, ovfNilSlot), "overflow slot with nil inHookSeq must not match")
	ovfSlot := ovfNilSlot
	ovfSlot.inHookSeq = &overflowSeq
	assert.False(t, ps.matchesSlotByTag(22, 12, tag, ovfSlot), "overflow slot with even inHookSeq must not match")
	overflowSeq.Store(1)
	assert.True(t, ps.matchesSlotByTag(22, 12, tag, ovfSlot), "overflow slot with odd inHookSeq must match")
}

func TestPressure_P19C1MatchesSlotByTagRespectsInHookPhase(t *testing.T) {
	t.Run("Unit_MatchesSlotByTagInHookSeqlock", testP19C1UnitMatchesSlotByTag)
	slots := []struct {
		name string
		kind int
	}{
		{name: "Primary", kind: samplerSlotPrimary},
		{name: "Fallback", kind: samplerSlotFallback},
		{name: "Overflow", kind: samplerSlotOverflow},
	}
	for _, s := range slots {
		t.Run("PostHook_CompactReclaim_"+s.name, func(t *testing.T) {
			runP19C1PostHookReclaim(t, s.kind)
		})
		t.Run("PostHook_EvalPressure_"+s.name, func(t *testing.T) {
			runP19C1PostHookEvalPressure(t, s.kind)
		})
		t.Run("PositiveControl_InHook_"+s.name, func(t *testing.T) {
			runP19C1PositiveControlInHook(t, s.kind)
		})
	}
}

func waitForP19C2EvictChildrenSettled(t *testing.T, mc *mapCache[int], wantWaiters int32, childGIDs []uint64, doneChans ...<-chan struct{}) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if mc.evictSlowWaiters.Load() >= wantWaiters {
			return
		}
		for _, ch := range doneChans {
			select {
			case <-ch:
				return
			default:
			}
		}
		allStacks, bufPtr := captureAllGoroutineStacks()
		allParked := true
		for _, gid := range childGIDs {
			blk, _, _, found := findGoroutineBlockByID(allStacks, gid)
			if !found || !bytes.Contains(blk, []byte("sync.(*Mutex).Lock")) {
				allParked = false
				break
			}
		}
		releaseAllGoroutineStacks(bufPtr)
		if allParked {
			return
		}
		runtime.Gosched()
		time.Sleep(time.Millisecond)
	}
}

func warmupFastEvictMode(t *testing.T, c Cache[int]) {
	t.Helper()
	_, err := c.Put("warm", 0)
	require.NoError(t, err)
	for i := 1; i <= 5; i++ {
		require.NoError(t, c.Replace("warm", i))
	}
}

func testP19C2UnitTryEnqueueAndCurrentEvictHookPhase(t *testing.T) {
	t.Helper()
	var ps pressureState
	_, _, inHook := ps.currentEvictHookPhase()
	assert.False(t, inHook, "idle evictHoldSeq must report inHook==false")

	fastSeq := makeFastActiveEvictHoldSeq(1, 0)
	ps.evictHoldSeq.Store(fastSeq)
	phase, isFast, inHook := ps.currentEvictHookPhase()
	assert.Equal(t, fastSeq, phase)
	assert.True(t, isFast)
	assert.True(t, inHook)

	ps.evictFastOutsideHook.Store(true)
	_, isFast, inHook = ps.currentEvictHookPhase()
	assert.False(t, isFast)
	assert.False(t, inHook, "fast hold with evictFastOutsideHook==true and even phaseSeq must report inHook==false")

	var qFast evictCallbackQueue[int]
	qFast.enqueue("k3", 3, EvictionReasonDeleted)
	assert.False(t, qFast.tryEnqueuePendingCallback(&ps, fastSeq, nil, func(string, int, EvictionReason) {}),
		"tryEnqueuePendingCallback must return false when matchedHoldSeq!=0 and fast hold is outside hook")
	assert.Equal(t, 1, qFast.n)
	assert.Zero(t, ps.evictPendingEnqueues.Load())
	assert.Empty(t, ps.pendingEvictCallbacks)

	ps.beginEvictCallbackPhase()
	phase, isFast, inHook = ps.currentEvictHookPhase()
	assert.NotZero(t, phase&1)
	assert.False(t, isFast)
	assert.True(t, inHook, "fast hold draining pending batch with odd phaseSeq must report inHook==true")
	ps.endEvictCallbackPhase()

	slowSeq := makeSlowActiveEvictHoldSeq(2)
	ps.evictFastOutsideHook.Store(false)
	ps.evictHoldSeq.Store(slowSeq)
	_, isFast, inHook = ps.currentEvictHookPhase()
	assert.False(t, isFast)
	assert.False(t, inHook, "slow hold with even phaseSeq must report inHook==false")

	var qSlow evictCallbackQueue[int]
	qSlow.enqueue("k3", 3, EvictionReasonDeleted)
	assert.False(t, qSlow.tryEnqueuePendingCallback(&ps, slowSeq, nil, func(string, int, EvictionReason) {}),
		"tryEnqueuePendingCallback must return false when matchedHoldSeq!=0 and slow hold is outside hook")
	assert.Equal(t, 1, qSlow.n)
	assert.Zero(t, ps.evictPendingEnqueues.Load())
	assert.Empty(t, ps.pendingEvictCallbacks)

	ps.beginEvictCallbackPhase()
	assert.True(t, qSlow.tryEnqueuePendingCallback(&ps, slowSeq, nil, func(string, int, EvictionReason) {}),
		"tryEnqueuePendingCallback must succeed when matchedHoldSeq matches and slow hold is in-hook")
	assert.Equal(t, int32(1), ps.evictPendingEnqueues.Load())
	assert.Len(t, ps.pendingEvictCallbacks, 1)
	ps.endEvictCallbackPhase()

	ps.evictHoldSeq.Store(makeIdleEvictHoldSeq(2))
	ps.evictCallbackMu.Lock()
	var qZero evictCallbackQueue[int]
	qZero.enqueue("k4", 4, EvictionReasonDeleted)
	assert.True(t, qZero.tryEnqueuePendingCallback(&ps, 0, nil, func(string, int, EvictionReason) {}),
		"tryEnqueuePendingCallback with matchedHoldSeq==0 must remain allowed outside hook")
	ps.evictCallbackMu.Unlock()

	ps.evictHoldSeq.Store(slowSeq)
	matchedZero, seqZero := ps.isContendedCallerEvictChild(nil, 0, 0, nil, 0)
	assert.False(t, matchedZero, "holder==0 and gid==0 must not false-match self-reentry")
	assert.Zero(t, seqZero)

	matchedSelf, seqSelf := ps.isContendedCallerEvictChild(nil, 42, 1, nil, 42)
	assert.True(t, matchedSelf, "non-zero holder==gid self-reentry must remain intact")
	assert.Equal(t, slowSeq, seqSelf)
}

type p19C2FastEvictState struct {
	t               *testing.T
	c               Cache[int]
	mc              *mapCache[int]
	useAbnormal     bool
	useGoexit       bool
	h1GID           atomic.Uint64
	dGID            atomic.Uint64
	cGID            atomic.Uint64
	dHasActiveTag   atomic.Bool
	k3Executed      atomic.Bool
	k4Executed      atomic.Bool
	k3ExecGID       atomic.Uint64
	k4ExecGID       atomic.Uint64
	dSawK3BeforeRet atomic.Bool
	cSawK4BeforeRet atomic.Bool
	h1InHook        chan struct{}
	releaseH1       chan struct{}
	k2InHook        chan struct{}
	releaseK2       chan struct{}
	dReady          chan struct{}
	releaseD        chan struct{}
	dDone           chan struct{}
	cPrimed         chan struct{}
	releaseC        chan struct{}
	cDone           chan struct{}
}

func newP19C2FastEvictState(t *testing.T, useAbnormal, useGoexit bool) *p19C2FastEvictState {
	t.Helper()
	st := &p19C2FastEvictState{
		t:           t,
		useAbnormal: useAbnormal,
		useGoexit:   useGoexit,
		h1InHook:    make(chan struct{}),
		releaseH1:   make(chan struct{}),
		k2InHook:    make(chan struct{}),
		releaseK2:   make(chan struct{}),
		dReady:      make(chan struct{}),
		releaseD:    make(chan struct{}),
		dDone:       make(chan struct{}),
		cPrimed:     make(chan struct{}),
		releaseC:    make(chan struct{}),
		cDone:       make(chan struct{}),
	}
	st.c = NewMapCache[int](16, WithOnEvictEntry(st.onEvict))
	st.mc = st.c.(*mapCache[int])
	return st
}

func (st *p19C2FastEvictState) spawnChildren() {
	go func() {
		defer close(st.dDone)
		st.dGID.Store(currentTestGID())
		lbl := runtimeGetProfLabel()
		st.dHasActiveTag.Store(lbl != nil && st.mc.isEvictRingTag(lbl))
		close(st.dReady)
		<-st.releaseD
		_, ok := st.c.Delete("k3")
		assert.True(st.t, ok)
		st.dSawK3BeforeRet.Store(st.k3Executed.Load())
	}()
	go func() {
		defer close(st.cDone)
		st.cGID.Store(currentTestGID())
		pprof.Do(context.Background(), pprof.Labels("p19c2", "confirmed-child"), func(context.Context) {
			_, ok := st.c.Delete("k2")
			assert.True(st.t, ok)
			close(st.cPrimed)
			<-st.releaseC
			_, ok = st.c.Delete("k4")
			assert.True(st.t, ok)
			st.cSawK4BeforeRet.Store(st.k4Executed.Load())
		})
	}()
}

func (st *p19C2FastEvictState) onEvict(k string, _ int, r EvictionReason) {
	if r != EvictionReasonDeleted && r != EvictionReasonReplaced {
		return
	}
	switch k {
	case "k1":
		if r != EvictionReasonReplaced {
			return
		}
		st.h1GID.Store(currentTestGID())
		st.spawnChildren()
		<-st.dReady
		<-st.cPrimed
		close(st.h1InHook)
		<-st.releaseH1
		if st.useAbnormal {
			if st.useGoexit {
				runtime.Goexit()
			}
			panic("p19c2-fast-panic")
		}
	case "k2":
		close(st.k2InHook)
		<-st.releaseK2
	case "k3":
		st.k3ExecGID.Store(currentTestGID())
		st.k3Executed.Store(true)
	case "k4":
		st.k4ExecGID.Store(currentTestGID())
		st.k4Executed.Store(true)
	}
}

func (st *p19C2FastEvictState) seedKeys() {
	st.t.Helper()
	warmupFastEvictMode(st.t, st.c)
	for i, k := range []string{"k1", "k2", "k3", "k4"} {
		_, err := st.c.Put(k, i+1)
		require.NoError(st.t, err)
	}
}

func (st *p19C2FastEvictState) startH1() chan struct{} {
	h1Done := make(chan struct{})
	go func() {
		defer close(h1Done)
		if st.useAbnormal && !st.useGoexit {
			defer func() {
				_ = recover()
			}()
		}
		assert.NoError(st.t, st.c.Replace("k1", 100))
	}()
	return h1Done
}

func testP19C2NormalFastPostHookTeardown(t *testing.T) {
	t.Helper()
	st := newP19C2FastEvictState(t, false, false)
	st.seedKeys()

	h1Done := st.startH1()
	waitDeepTestDone(t, st.h1InHook, "H1 to enter fast OnEvict(k1)")
	assert.Equal(t, st.cGID.Load(), st.mc.evictConfirmedChildGID.Load(), "C must be cached as confirmed evict child")

	close(st.releaseH1)
	waitDeepTestDone(t, st.k2InHook, "H1 to enter pending OnEvict(k2)")

	st.mc.evictCallbackResolveMu.Lock()
	close(st.releaseK2)
	waitForGoroutineBlockCondition(t, st.h1GID.Load(), "H1 parked in drainAndFinalizeEvictCallbackSlow", func(blk []byte) bool {
		return bytes.Contains(blk, []byte("drainAndFinalizeEvictCallbackSlow")) &&
			bytes.Contains(blk, []byte("sync.(*Mutex).Lock"))
	})

	assert.True(t, st.mc.evictFastOutsideHook.Load(), "evictFastOutsideHook must be true in post-hook teardown")
	assert.Zero(t, st.mc.evictCallbackPhaseSeq.Load()&1, "evictCallbackPhaseSeq must be even in post-hook teardown")
	_, _, inHook := st.mc.currentEvictHookPhase()
	assert.False(t, inHook, "currentEvictHookPhase must report inHook==false in drainAndFinalizeEvictCallbackSlow")

	close(st.releaseD)
	close(st.releaseC)
	waitForP19C2EvictChildrenSettled(t, st.mc, 2, []uint64{st.dGID.Load(), st.cGID.Load()}, st.dDone, st.cDone)

	waitersWhileParked := st.mc.evictSlowWaiters.Load()
	pendingWhileParked := st.mc.evictPendingEnqueues.Load()
	k3BeforeUnlock := st.k3Executed.Load()
	k4BeforeUnlock := st.k4Executed.Load()

	st.mc.evictCallbackResolveMu.Unlock()
	waitDeepTestDone(t, h1Done, "H1 fast normal teardown to finish")
	waitDeepTestDone(t, st.dDone, "detached child D Delete(k3) to finish")
	waitDeepTestDone(t, st.cDone, "confirmed child C Delete(k4) to finish")

	assert.True(t, st.dHasActiveTag.Load(), "detached child without pprof.Do must inherit active evict ring tag")
	assert.Equal(t, int32(2), waitersWhileParked, "both detached tag child and confirmed child must block on evictCallbackMu")
	assert.Zero(t, pendingWhileParked, "neither child may enqueue pending callback during post-hook teardown")
	assert.False(t, k3BeforeUnlock)
	assert.False(t, k4BeforeUnlock)
	assert.True(t, st.k3Executed.Load())
	assert.True(t, st.k4Executed.Load())
	assert.True(t, st.dSawK3BeforeRet.Load(), "OnEvict(k3) must execute synchronously before Delete(k3) returns")
	assert.True(t, st.cSawK4BeforeRet.Load(), "OnEvict(k4) must execute synchronously before Delete(k4) returns")
	assert.Equal(t, st.dGID.Load(), st.k3ExecGID.Load())
	assert.Equal(t, st.cGID.Load(), st.k4ExecGID.Load())
}

func runP19C2AbnormalFastPostHookTeardown(t *testing.T, useGoexit bool) {
	t.Helper()
	st := newP19C2FastEvictState(t, true, useGoexit)
	st.seedKeys()

	h1Done := st.startH1()
	waitDeepTestDone(t, st.h1InHook, "H1 to enter fast OnEvict(k1)")
	assert.Equal(t, st.cGID.Load(), st.mc.evictConfirmedChildGID.Load(), "C must be cached as confirmed evict child")

	st.mc.evictCallbackResolveMu.Lock()
	close(st.releaseH1)
	waitForGoroutineBlockCondition(t, st.h1GID.Load(), "H1 parked in finishEvictCallbackUnlock", func(blk []byte) bool {
		return bytes.Contains(blk, []byte("finishEvictCallbackUnlock")) &&
			bytes.Contains(blk, []byte("sync.(*Mutex).Lock"))
	})

	assert.True(t, st.mc.evictFastOutsideHook.Load(), "evictFastOutsideHook must be true during abnormal fast teardown")
	_, _, inHook := st.mc.currentEvictHookPhase()
	assert.False(t, inHook, "currentEvictHookPhase must report inHook==false before finishEvictCallbackUnlock wipes pending queue")

	close(st.releaseD)
	close(st.releaseC)
	waitForP19C2EvictChildrenSettled(t, st.mc, 2, []uint64{st.dGID.Load(), st.cGID.Load()}, st.dDone, st.cDone)

	waitersWhileParked := st.mc.evictSlowWaiters.Load()
	st.mc.evictCallbackResolveMu.Unlock()

	waitDeepTestDone(t, h1Done, "H1 abnormal fast teardown to finish")
	waitDeepTestDone(t, st.dDone, "detached child D Delete(k3) to finish")
	waitDeepTestDone(t, st.cDone, "confirmed child C Delete(k4) to finish")

	assert.True(t, st.dHasActiveTag.Load(), "detached child without pprof.Do must inherit active evict ring tag")
	assert.Equal(t, int32(2), waitersWhileParked, "both detached tag child and confirmed child must block on evictCallbackMu during abnormal fast teardown")
	assert.True(t, st.k3Executed.Load(), "OnEvict(k3) must not be dropped by finishEvictCallbackUnlock")
	assert.True(t, st.k4Executed.Load(), "OnEvict(k4) must not be dropped by finishEvictCallbackUnlock")
	assert.True(t, st.dSawK3BeforeRet.Load(), "OnEvict(k3) must execute synchronously before Delete(k3) returns")
	assert.True(t, st.cSawK4BeforeRet.Load(), "OnEvict(k4) must execute synchronously before Delete(k4) returns")
	assert.Equal(t, st.dGID.Load(), st.k3ExecGID.Load())
	assert.Equal(t, st.cGID.Load(), st.k4ExecGID.Load())
}

type p19C2SlowEvictState struct {
	t               *testing.T
	c               Cache[int]
	mc              *mapCache[int]
	useAbnormal     bool
	useGoexit       bool
	includePprof    bool
	h1GID           atomic.Uint64
	dGID            atomic.Uint64
	pGID            atomic.Uint64
	dHasActiveTag   atomic.Bool
	k3Executed      atomic.Bool
	k4Executed      atomic.Bool
	k3ExecGID       atomic.Uint64
	k4ExecGID       atomic.Uint64
	dSawK3BeforeRet atomic.Bool
	pSawK4BeforeRet atomic.Bool
	bInHook         chan struct{}
	releaseB        chan struct{}
	h1InHook        chan struct{}
	releaseH1       chan struct{}
	dReady          chan struct{}
	releaseD        chan struct{}
	dDone           chan struct{}
	pReady          chan struct{}
	releaseP        chan struct{}
	pDone           chan struct{}
}

func newP19C2SlowEvictState(t *testing.T, useAbnormal, useGoexit, includePprof bool) *p19C2SlowEvictState {
	t.Helper()
	st := &p19C2SlowEvictState{
		t:            t,
		useAbnormal:  useAbnormal,
		useGoexit:    useGoexit,
		includePprof: includePprof,
		bInHook:      make(chan struct{}),
		releaseB:     make(chan struct{}),
		h1InHook:     make(chan struct{}),
		releaseH1:    make(chan struct{}),
		dReady:       make(chan struct{}),
		releaseD:     make(chan struct{}),
		dDone:        make(chan struct{}),
		pReady:       make(chan struct{}),
		releaseP:     make(chan struct{}),
		pDone:        make(chan struct{}),
	}
	st.c = NewMapCache[int](16, WithOnEvictEntry(st.onEvict))
	st.mc = st.c.(*mapCache[int])
	return st
}

func (st *p19C2SlowEvictState) spawnSlowChildren() {
	go func() {
		defer close(st.dDone)
		st.dGID.Store(currentTestGID())
		lbl := runtimeGetProfLabel()
		st.dHasActiveTag.Store(lbl != nil && st.mc.isEvictRingTag(lbl))
		close(st.dReady)
		<-st.releaseD
		_, ok := st.c.Delete("k3")
		assert.True(st.t, ok)
		st.dSawK3BeforeRet.Store(st.k3Executed.Load())
	}()
	if !st.includePprof {
		close(st.pReady)
		close(st.pDone)
		return
	}
	go func() {
		defer close(st.pDone)
		st.pGID.Store(currentTestGID())
		pprof.Do(context.Background(), pprof.Labels("p19c2", "slow-pprof-child"), func(context.Context) {
			close(st.pReady)
			<-st.releaseP
			_, ok := st.c.Delete("k4")
			assert.True(st.t, ok)
			st.pSawK4BeforeRet.Store(st.k4Executed.Load())
		})
	}()
}

func (st *p19C2SlowEvictState) onEvict(k string, _ int, r EvictionReason) {
	if r != EvictionReasonDeleted {
		return
	}
	switch k {
	case "b":
		close(st.bInHook)
		<-st.releaseB
	case "k1":
		st.h1GID.Store(currentTestGID())
		st.spawnSlowChildren()
		<-st.dReady
		<-st.pReady
		close(st.h1InHook)
		<-st.releaseH1
		if st.useAbnormal {
			if st.useGoexit {
				runtime.Goexit()
			}
			panic("p19c2-slow-panic")
		}
	case "k3":
		st.k3ExecGID.Store(currentTestGID())
		st.k3Executed.Store(true)
	case "k4":
		st.k4ExecGID.Store(currentTestGID())
		st.k4Executed.Store(true)
	}
}

func (st *p19C2SlowEvictState) enterSlowH1() chan struct{} {
	st.t.Helper()
	for i, k := range []string{"b", "k1", "k3", "k4"} {
		_, err := st.c.Put(k, i+1)
		require.NoError(st.t, err)
	}
	bDone := make(chan struct{})
	go func() {
		defer close(bDone)
		_, ok := st.c.Delete("b")
		assert.True(st.t, ok)
	}()
	waitDeepTestDone(st.t, st.bInHook, "blocker B to enter OnEvict(b)")

	h1Done := make(chan struct{})
	go func() {
		defer close(h1Done)
		if st.useAbnormal && !st.useGoexit {
			defer func() {
				_ = recover()
			}()
		}
		_, ok := st.c.Delete("k1")
		assert.True(st.t, ok)
	}()
	waitForEvictSlowWaitersCount(st.t, st.mc, 1, h1Done)

	close(st.releaseB)
	waitDeepTestDone(st.t, bDone, "blocker B Delete(b) to finish")
	waitDeepTestDone(st.t, st.h1InHook, "H1 to enter slow OnEvict(k1)")
	return h1Done
}

func runP19C2SlowPostHookTeardown(t *testing.T, useAbnormal, useGoexit, includePprof bool) {
	t.Helper()
	st := newP19C2SlowEvictState(t, useAbnormal, useGoexit, includePprof)
	h1Done := st.enterSlowH1()

	st.mc.evictCallbackResolveMu.Lock()
	close(st.releaseH1)

	parkFrame := []byte("drainAndFinalizeEvictCallbackSlow")
	if useAbnormal {
		parkFrame = []byte("finishEvictCallbackUnlock")
	}
	waitForGoroutineBlockCondition(t, st.h1GID.Load(), "H1 parked on evictCallbackResolveMu post-hook", func(blk []byte) bool {
		return bytes.Contains(blk, parkFrame) && bytes.Contains(blk, []byte("sync.(*Mutex).Lock"))
	})

	assert.Zero(t, st.mc.evictHoldSeq.Load()&evictHoldFastTagBit, "H1 must be on slow evict hold")
	assert.Zero(t, st.mc.evictCallbackPhaseSeq.Load()&1, "evictCallbackPhaseSeq must be even in slow post-hook teardown")
	_, _, inHook := st.mc.currentEvictHookPhase()
	assert.False(t, inHook, "currentEvictHookPhase must report inHook==false in slow post-hook teardown")

	wantWaiters := int32(1)
	childGIDs := []uint64{st.dGID.Load()}
	doneChans := []<-chan struct{}{st.dDone}
	close(st.releaseD)
	if includePprof {
		wantWaiters = 2
		childGIDs = append(childGIDs, st.pGID.Load())
		doneChans = append(doneChans, st.pDone)
		close(st.releaseP)
	}
	waitForP19C2EvictChildrenSettled(t, st.mc, wantWaiters, childGIDs, doneChans...)

	waitersWhileParked := st.mc.evictSlowWaiters.Load()
	pendingWhileParked := st.mc.evictPendingEnqueues.Load()
	st.mc.evictCallbackResolveMu.Unlock()

	waitDeepTestDone(t, h1Done, "H1 slow teardown to finish")
	waitDeepTestDone(t, st.dDone, "detached child D Delete(k3) to finish")
	waitDeepTestDone(t, st.pDone, "pprof child P Delete(k4) to finish")

	assert.True(t, st.dHasActiveTag.Load(), "detached child without pprof.Do must inherit active evict ring tag")
	assert.Equal(t, wantWaiters, waitersWhileParked, "all post-hook children must block on evictCallbackMu")
	assert.Zero(t, pendingWhileParked, "no post-hook child may enqueue pending callback")
	assert.True(t, st.k3Executed.Load(), "OnEvict(k3) must execute and not be dropped")
	assert.True(t, st.dSawK3BeforeRet.Load(), "OnEvict(k3) must execute synchronously before Delete(k3) returns")
	assert.Equal(t, st.dGID.Load(), st.k3ExecGID.Load())
	if includePprof {
		assert.True(t, st.k4Executed.Load(), "OnEvict(k4) from pprof.Do child must execute and not be dropped")
		assert.True(t, st.pSawK4BeforeRet.Load(), "OnEvict(k4) must execute synchronously before Delete(k4) returns")
		assert.Equal(t, st.pGID.Load(), st.k4ExecGID.Load())
	}
}

func TestPressure_P19C2EvictChildPathsRespectInHookPhase(t *testing.T) {
	t.Run("Unit_TryEnqueueAndCurrentEvictHookPhase", testP19C2UnitTryEnqueueAndCurrentEvictHookPhase)
	t.Run("NormalPostHook_FastMode_TagAndConfirmedChild", testP19C2NormalFastPostHookTeardown)
	t.Run("NormalPostHook_SlowMode_TagChild", func(t *testing.T) {
		runP19C2SlowPostHookTeardown(t, false, false, false)
	})
	t.Run("AbnormalPostHook_FastPanic_TagAndConfirmedChild", func(t *testing.T) {
		runP19C2AbnormalFastPostHookTeardown(t, false)
	})
	t.Run("AbnormalPostHook_FastGoexit_TagAndConfirmedChild", func(t *testing.T) {
		runP19C2AbnormalFastPostHookTeardown(t, true)
	})
	t.Run("AbnormalPostHook_SlowPanic_TagAndPprofChild", func(t *testing.T) {
		runP19C2SlowPostHookTeardown(t, true, false, true)
	})
	t.Run("AbnormalPostHook_SlowGoexit_TagAndPprofChild", func(t *testing.T) {
		runP19C2SlowPostHookTeardown(t, true, true, true)
	})
}

func testP20C1UnitNeedsSlotInHookRecapture(t *testing.T) {
	t.Helper()
	const targetGID = uint64(42)

	elidedWithInvoke := []byte(
		"goroutine 42 [chan receive]:\n" +
			"example.com/pkg.inner()\n" +
			"\t/src/a.go:10 +0x10\n" +
			"...12 frames elided...\n" +
			"github.com/google/go-lru.(*pressureState).invokeAndStorePressure(0x0)\n" +
			"\t/src/pressure.go:5000 +0x10\n",
	)
	elidedWithoutInvoke := []byte(
		"goroutine 42 [chan receive]:\n" +
			"example.com/pkg.inner()\n" +
			"\t/src/a.go:10 +0x10\n" +
			"...12 frames elided...\n" +
			"example.com/pkg.outer()\n" +
			"\t/src/a.go:20 +0x10\n",
	)
	nonElidedWithInvoke := []byte(
		"goroutine 42 [chan receive]:\n" +
			"example.com/pkg.inner()\n" +
			"\t/src/a.go:10 +0x10\n" +
			"github.com/google/go-lru.(*pressureState).invokeAndStorePressure(0x0)\n" +
			"\t/src/pressure.go:5000 +0x10\n",
	)
	ancestorOnlyElided := []byte(
		"goroutine 42 [chan receive]:\n" +
			"example.com/pkg.inner()\n" +
			"\t/src/a.go:10 +0x10\n" +
			"[originating from goroutine 7]:\n" +
			"...12 frames elided...\n",
	)

	var ps pressureState
	var ovfSeq atomic.Uint64
	ovfSlot := samplerSlotSnap{sGID: targetGID, inHookSeq: &ovfSeq, slot: samplerSlotOverflow}
	primSlot := samplerSlotSnap{sGID: targetGID, slot: samplerSlotPrimary}
	fbSlot := samplerSlotSnap{sGID: targetGID, slot: samplerSlotFallback}

	// Overflow slot: odd inHookSeq with both invokeAndStorePressure( and framesElidedMarker must recapture.
	ovfSeq.Store(1)
	cache := samplerStacksCache{allStacks: elidedWithInvoke}
	assert.True(t, cache.needsSlotInHookRecapture(&ps, ovfSlot),
		"overflow slot with odd inHookSeq and elided stack containing outer invokeAndStorePressure( must trigger recapture")

	cache.allStacks = elidedWithoutInvoke
	assert.True(t, cache.needsSlotInHookRecapture(&ps, ovfSlot),
		"overflow slot with odd inHookSeq and elided stack without invokeAndStorePressure( must trigger recapture")

	cache.allStacks = nonElidedWithInvoke
	assert.False(t, cache.needsSlotInHookRecapture(&ps, ovfSlot),
		"non-elided stack must not trigger recapture")

	cache.allStacks = ancestorOnlyElided
	assert.False(t, cache.needsSlotInHookRecapture(&ps, ovfSlot),
		"frames elided only in ancestor section must not trigger recapture")

	// Already captured as in-hook for this overflow slot must not recapture.
	cache = samplerStacksCache{
		allStacks:         elidedWithInvoke,
		overflowInHookSeq: &ovfSeq,
		overflowInHook:    true,
	}
	assert.False(t, cache.needsSlotInHookRecapture(&ps, ovfSlot),
		"slot already marked overflowInHook must not trigger recapture")

	// Even inHookSeq (pre-hook or post-hook) must never recapture even with elided stack.
	ovfSeq.Store(2)
	cache = samplerStacksCache{allStacks: elidedWithInvoke}
	assert.False(t, cache.needsSlotInHookRecapture(&ps, ovfSlot),
		"overflow slot with even inHookSeq must not trigger recapture")

	// Primary slot checks.
	ps.primaryInHookSeq.Store(1)
	assert.True(t, cache.needsSlotInHookRecapture(&ps, primSlot),
		"primary slot with odd inHookSeq and elided stack containing invokeAndStorePressure( must trigger recapture")
	cache.allStacks = nonElidedWithInvoke
	assert.False(t, cache.needsSlotInHookRecapture(&ps, primSlot),
		"primary slot without framesElidedMarker must not trigger recapture")
	ps.primaryInHookSeq.Store(2)
	cache.allStacks = elidedWithInvoke
	assert.False(t, cache.needsSlotInHookRecapture(&ps, primSlot),
		"primary slot with even inHookSeq must not trigger recapture")

	// Fallback slot checks.
	ps.fallbackInHookSeq.Store(1)
	assert.True(t, cache.needsSlotInHookRecapture(&ps, fbSlot),
		"fallback slot with odd inHookSeq and elided stack containing invokeAndStorePressure( must trigger recapture")
	cache.allStacks = nonElidedWithInvoke
	assert.False(t, cache.needsSlotInHookRecapture(&ps, fbSlot),
		"fallback slot without framesElidedMarker must not trigger recapture")
	ps.fallbackInHookSeq.Store(2)
	cache.allStacks = elidedWithInvoke
	assert.False(t, cache.needsSlotInHookRecapture(&ps, fbSlot),
		"fallback slot with even inHookSeq must not trigger recapture")
}

type p20C1CrossCacheState struct {
	c1                Cache[int]
	mc1               *mapCache[int]
	c2                Cache[int]
	mc2               *mapCache[int]
	armed             atomic.Bool
	blockersRemaining atomic.Int32
	gEnteredC2        atomic.Bool
	gGID              atomic.Uint64
	pf2Mu             sync.Mutex
	extraPF2Calls     atomic.Int32
	c2OverflowActive  atomic.Bool
	stackHasElided    atomic.Bool
	stackInvokeCount  atomic.Int32
	childHasC1Tag     atomic.Bool
	childHasC2Tag     atomic.Bool
	childSawSampling  atomic.Bool
	childRootGID      atomic.Uint64
	childFinished     atomic.Bool
	childTimedOut     atomic.Bool
	blockerEntered    chan struct{}
	releaseBlockers   chan struct{}
	childDone         chan struct{}
}

func newP20C1CrossCacheState() *p20C1CrossCacheState {
	st := &p20C1CrossCacheState{
		blockerEntered:  make(chan struct{}, 2),
		releaseBlockers: make(chan struct{}),
		childDone:       make(chan struct{}),
	}
	st.blockersRemaining.Store(2)
	st.c1 = NewMapCache[int](16, WithPressureFunc(st.pf1))
	st.mc1 = st.c1.(*mapCache[int])
	st.c2 = NewMapCache[int](16, WithPressureFunc(st.pf2))
	st.mc2 = st.c2.(*mapCache[int])
	return st
}

func (st *p20C1CrossCacheState) pf1() float64 {
	if !st.armed.Load() {
		return 0.10
	}
	_ = recurseOuterDeep(55, func() {
		_ = st.mc2.EvaluateMemoryPressure()
	})
	return 0.10
}

func (st *p20C1CrossCacheState) pf2() float64 {
	if !st.armed.Load() {
		return 0.10
	}
	if st.blockersRemaining.Add(-1) >= 0 {
		st.blockerEntered <- struct{}{}
		<-st.releaseBlockers
		return 0.10
	}
	st.pf2Mu.Lock()
	defer st.pf2Mu.Unlock()
	if !st.gEnteredC2.CompareAndSwap(false, true) {
		st.extraPF2Calls.Add(1)
		return 0.95
	}
	st.gGID.Store(currentTestGID())
	st.c2OverflowActive.Store(st.mc2.overflowSamplingCount.Load() == 1)
	_ = recurseInnerDeep(55, st.runAwaitedChildInC2)
	return 0.25
}

func (st *p20C1CrossCacheState) runAwaitedChildInC2() {
	stack, bufPtr := captureCurrentGoroutineStack()
	st.stackHasElided.Store(bytes.Contains(stack, framesElidedMarker))
	st.stackInvokeCount.Store(int32(bytes.Count(stack, []byte("invokeAndStorePressure("))))
	releaseCurrentGoroutineStack(bufPtr)

	go func() {
		defer close(st.childDone)
		lbl := runtimeGetProfLabel()
		st.childHasC1Tag.Store(lbl != nil && st.mc1.isSamplerRingTag(lbl))
		st.childHasC2Tag.Store(lbl != nil && st.mc2.isSamplerRingTag(lbl))
		_ = st.mc2.EvaluateMemoryPressure()
		sampling, rootGID, _ := st.mc2.checkSamplingGoroutineOrChildSlow()
		st.childSawSampling.Store(sampling)
		st.childRootGID.Store(rootGID)
		st.childFinished.Store(true)
	}()

	select {
	case <-st.childDone:
	case <-time.After(3 * time.Second):
		st.childTimedOut.Store(true)
	}
}

func testP20C1CrossCacheNestedOverflowElidedRecapture(t *testing.T) {
	t.Helper()
	st := newP20C1CrossCacheState()
	st.armed.Store(true)

	var blockerWG sync.WaitGroup
	startPressureSlotBlockers(t, st.mc2, 2, st.blockerEntered, &blockerWG)

	gDone := make(chan struct{})
	go func() {
		defer close(gDone)
		_ = st.mc1.EvaluateMemoryPressure()
	}()
	waitDeepTestDone(t, gDone, "cross-cache nested c1.pf1 -> c2.pf2 overflow sampler")
	waitDeepTestDone(t, st.childDone, "direct awaited child calling c2")

	close(st.releaseBlockers)
	blockerWG.Wait()

	assert.True(t, st.c2OverflowActive.Load(), "G must run c2.pf2 on c2 overflow slot while primary and fallback are occupied")
	assert.True(t, st.stackHasElided.Load(), "G stack inside c2.pf2 must contain elided frames")
	assert.Equal(t, int32(1), st.stackInvokeCount.Load(), "outer c1 invokeAndStorePressure( must remain visible while inner c2 invokeAndStorePressure( is elided")
	assert.True(t, st.childHasC1Tag.Load(), "direct awaited child must preserve c1 sampler ring tag (no label wiping)")
	assert.False(t, st.childHasC2Tag.Load(), "direct awaited child must not hold c2 sampler ring tag")
	assert.False(t, st.childTimedOut.Load(), "direct awaited child must not deadlock re-entering c2.pf2")
	assert.True(t, st.childFinished.Load(), "direct awaited child must complete EvaluateMemoryPressure")
	assert.Zero(t, st.extraPF2Calls.Load(), "direct awaited child must use re-entrant fallback instead of re-entering c2.pf2")
	assert.True(t, st.childSawSampling.Load(), "direct awaited child must be recognized as re-entrant descendant of c2 overflow sampler")
	assert.Equal(t, st.gGID.Load(), st.childRootGID.Load(), "matched root GID must be G")
}

func TestPressure_P20C1NeedsSlotInHookRecaptureAndCrossCacheElided(t *testing.T) {
	t.Run("Unit_NeedsSlotInHookRecapture", testP20C1UnitNeedsSlotInHookRecapture)
	t.Run("CrossCacheNested_OverflowElided_DirectAwaitedChild", testP20C1CrossCacheNestedOverflowElidedRecapture)
}

func testP20C2IsCompleteAllStacksDump(t *testing.T, visibleBlock, truncatedStacks []byte) {
	t.Helper()
	assert.False(t, isCompleteAllStacksDump(nil))
	assert.False(t, isCompleteAllStacksDump([]byte{}))
	assert.True(t, isCompleteAllStacksDump(visibleBlock))
	assert.True(t, isCompleteAllStacksDump(truncatedStacks[:maxAllStacksSize-1]))
	assert.False(t, isCompleteAllStacksDump(truncatedStacks))
}

func testP20C2PrunePanickedMapsLocked(t *testing.T, visibleBlock, truncatedStacks []byte) {
	t.Helper()
	var p pressureState
	p.panickedRootMap = make(map[uint64]panickedMapEntry, 48)
	p.panickedDescMap = make(map[uint64]panickedMapEntry, 48)
	p.exitedSamplers = make(map[uint64]uint64, 80)
	p.exitedSamplerPruneThreshold = 64
	p.hasPanickedEntries.Store(true)
	p.hasExitedSamplers.Store(true)

	const (
		deadRootBase   = uint64(9_000_000)
		deadDescBase   = uint64(9_100_000)
		deadExitedBase = uint64(9_200_000)
		visibleGID     = uint64(7_000_001)
	)
	for i := range uint64(40) {
		require.True(t, recordPanickedMapEntryLocked(p.panickedRootMap, &p.panickedRootSeq, deadRootBase+i, 0))
		require.True(t, recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, deadDescBase+i, 1))
	}
	for i := range uint64(70) {
		p.exitedSamplers[deadExitedBase+i] = p.exitedSamplerSeq.Add(1)
	}
	p.exitedSamplers[visibleGID] = p.exitedSamplerSeq.Add(1)

	rootSeq := p.panickedRootSeq.Load()
	descSeq := p.panickedDescendantSeq.Load()
	exitedSeq := p.exitedSamplerSeq.Load()

	p.panickedMu.Lock()
	p.prunePanickedMapsLocked(truncatedStacks, rootSeq, descSeq, exitedSeq)
	assert.Len(t, p.panickedRootMap, 40, "truncated 16 MiB dump must not prune panickedRootMap")
	assert.Len(t, p.panickedDescMap, 40, "truncated 16 MiB dump must not prune panickedDescMap")
	assert.Len(t, p.exitedSamplers, 71, "truncated 16 MiB dump must not prune exitedSamplers")
	assert.True(t, p.hasExitedSamplers.Load())
	assert.Equal(t, 64, p.exitedSamplerPruneThreshold)

	p.prunePanickedMapsLocked(nil, rootSeq, descSeq, exitedSeq)
	assert.Len(t, p.panickedRootMap, 40, "empty dump must not prune panickedRootMap")
	assert.Len(t, p.panickedDescMap, 40, "empty dump must not prune panickedDescMap")
	assert.Len(t, p.exitedSamplers, 71, "empty dump must not prune exitedSamplers")

	p.prunePanickedMapsLocked(visibleBlock, rootSeq, descSeq, exitedSeq)
	assert.Empty(t, p.panickedRootMap, "complete dump must prune unseen panickedRootMap entries")
	assert.Empty(t, p.panickedDescMap, "complete dump must prune unseen panickedDescMap entries")
	assert.Len(t, p.exitedSamplers, 1, "complete dump must keep only visible exitedSamplers entry")
	assert.Contains(t, p.exitedSamplers, visibleGID)
	assert.True(t, p.hasExitedSamplers.Load())
	p.panickedMu.Unlock()
}

func testP20C2PruneExitedSamplersFromStacks(t *testing.T, visibleBlock, truncatedStacks []byte) {
	t.Helper()
	var p pressureState
	p.exitedSamplers = make(map[uint64]uint64, 80)
	p.exitedSamplerPruneThreshold = 64
	p.hasExitedSamplers.Store(true)

	const deadExitedBase = uint64(9_300_000)
	for i := range uint64(70) {
		p.exitedSamplers[deadExitedBase+i] = p.exitedSamplerSeq.Add(1)
	}
	exitedSeq := p.exitedSamplerSeq.Load()

	// Empty dump must return early without deleting or modifying threshold.
	p.pruneExitedSamplersFromStacks(nil, exitedSeq)
	p.panickedMu.Lock()
	assert.Len(t, p.exitedSamplers, 70)
	assert.Equal(t, 64, p.exitedSamplerPruneThreshold)
	assert.True(t, p.hasExitedSamplers.Load())
	p.panickedMu.Unlock()

	// Truncated 16 MiB dump must preserve all entries AND raise exitedSamplerPruneThreshold to 2*len.
	p.pruneExitedSamplersFromStacks(truncatedStacks, exitedSeq)
	p.panickedMu.Lock()
	assert.Len(t, p.exitedSamplers, 70, "truncated 16 MiB dump must not delete exitedSamplers")
	assert.Equal(t, 140, p.exitedSamplerPruneThreshold, "truncated 16 MiB dump must raise threshold to prevent STW storm")
	assert.True(t, p.hasExitedSamplers.Load())
	p.panickedMu.Unlock()

	// Complete dump must prune dead entries and reset threshold to 64.
	p.pruneExitedSamplersFromStacks(visibleBlock, exitedSeq)
	p.panickedMu.Lock()
	assert.Empty(t, p.exitedSamplers, "complete dump must prune unseen exitedSamplers")
	assert.False(t, p.hasExitedSamplers.Load())
	assert.Equal(t, 64, p.exitedSamplerPruneThreshold)
	p.panickedMu.Unlock()

	// Small map (< 32 entries) on truncated dump keeps minimum backoff floor of 64.
	var pSmall pressureState
	pSmall.exitedSamplers = make(map[uint64]uint64, 16)
	pSmall.hasExitedSamplers.Store(true)
	for i := range uint64(10) {
		pSmall.exitedSamplers[deadExitedBase+i] = pSmall.exitedSamplerSeq.Add(1)
	}
	pSmall.pruneExitedSamplersFromStacks(truncatedStacks, pSmall.exitedSamplerSeq.Load())
	pSmall.panickedMu.Lock()
	assert.Len(t, pSmall.exitedSamplers, 10)
	assert.Equal(t, 64, pSmall.exitedSamplerPruneThreshold)
	pSmall.panickedMu.Unlock()
}

func testP20C2PreHookLiveGIDsFromStacks(t *testing.T, visibleBlock, truncatedStacks []byte) {
	t.Helper()
	const (
		existingUnseen1 = uint64(6_000_001)
		existingUnseen2 = uint64(6_000_002)
		visibleParent   = uint64(7_000_000)
		visibleChild    = uint64(7_000_001)
	)
	var p pressureState
	p.preHookLiveGIDs = map[uint64]uint64{
		existingUnseen1: 1,
		existingUnseen2: 1,
	}

	p.preHookMu.Lock()
	defer p.preHookMu.Unlock()

	// Truncated 16 MiB dump with wasIdle==true must record visible GIDs without pruning unseen entries.
	p.applyPreHookLiveGIDsFromStacksLocked(truncatedStacks, 2, false, true, 0)
	assert.Equal(t, uint64(1), p.preHookLiveGIDs[existingUnseen1], "truncated 16 MiB dump must preserve unseen preHookLiveGIDs")
	assert.Equal(t, uint64(1), p.preHookLiveGIDs[existingUnseen2], "truncated 16 MiB dump must preserve unseen preHookLiveGIDs")
	assert.Equal(t, uint64(2), p.preHookLiveGIDs[visibleChild], "visible goroutine GID must still be recorded from truncated dump")
	assert.Equal(t, uint64(2), p.preHookLiveGIDs[visibleParent], "visible parent GID must still be recorded from truncated dump")

	// Empty dump with wasIdle==true must also preserve existing entries.
	p.applyPreHookLiveGIDsFromStacksLocked(nil, 3, false, true, 0)
	assert.Contains(t, p.preHookLiveGIDs, existingUnseen1)
	assert.Contains(t, p.preHookLiveGIDs, existingUnseen2)

	// Complete dump (< maxAllStacksSize) with wasIdle==true prunes unseen entries while keeping visible ones.
	p.applyPreHookLiveGIDsFromStacksLocked(visibleBlock, 4, false, true, 0)
	assert.NotContains(t, p.preHookLiveGIDs, existingUnseen1, "complete dump must prune unseen preHookLiveGIDs")
	assert.NotContains(t, p.preHookLiveGIDs, existingUnseen2, "complete dump must prune unseen preHookLiveGIDs")
	assert.Equal(t, uint64(2), p.preHookLiveGIDs[visibleChild], "visible child must remain recorded at original snap")
	assert.Equal(t, uint64(2), p.preHookLiveGIDs[visibleParent], "visible parent must remain recorded at original snap")
}

func TestPressure_P20C2TruncatedAllStacksPruningFailsClosed(t *testing.T) {
	visibleBlock := []byte(
		"goroutine 7000001 [running]:\n" +
			"example.com/pkg.visible()\n" +
			"\t/src/v.go:10 +0x10\n" +
			"created by example.com/pkg.parent in goroutine 7000000\n" +
			"\t/src/p.go:5 +0x10\n\n",
	)
	truncatedStacks := make([]byte, maxAllStacksSize)
	copy(truncatedStacks, visibleBlock)

	t.Run("IsCompleteAllStacksDump", func(t *testing.T) {
		testP20C2IsCompleteAllStacksDump(t, visibleBlock, truncatedStacks)
	})
	t.Run("PrunePanickedMapsLocked", func(t *testing.T) {
		testP20C2PrunePanickedMapsLocked(t, visibleBlock, truncatedStacks)
	})
	t.Run("PruneExitedSamplersFromStacks", func(t *testing.T) {
		testP20C2PruneExitedSamplersFromStacks(t, visibleBlock, truncatedStacks)
	})
	t.Run("PreHookLiveGIDsFromStacks", func(t *testing.T) {
		testP20C2PreHookLiveGIDsFromStacks(t, visibleBlock, truncatedStacks)
	})
}

func setTruncatedAllStacksTail(dump []byte, tail string) {
	const visibleTail = "\nexample.com/pkg.visible()\n\t/src/v.go:10 +0x10\ncreated by example.com/pkg.parent in goroutine 7000000\n\t/src/p.go:5 +0x10\n\n"
	clear(dump[len(dump)-512:])
	pos := len(dump) - len(visibleTail) - len(tail)
	copy(dump[pos:], visibleTail)
	copy(dump[pos+len(visibleTail):], tail)
}

func testP21C2TruncatedDumpIntegration(t *testing.T) {
	t.Helper()
	const (
		existingUnseen = uint64(6_000_001)
		visibleParent  = uint64(7_000_000)
		visibleChild   = uint64(7_000_001)
		truncatedGID   = uint64(105)
	)
	dump := make([]byte, maxAllStacksSize)
	copy(dump, "goroutine 7000001 [running]:\n")

	t.Run("TruncatedHeaderGID", func(t *testing.T) {
		setTruncatedAllStacksTail(dump, "goroutine 105")
		assert.False(t, isCompleteAllStacksDump(dump))

		var p pressureState
		p.preHookLiveGIDs = map[uint64]uint64{existingUnseen: 1}
		p.preHookMu.Lock()
		p.applyPreHookLiveGIDsFromStacksLocked(dump, 2, false, true, 0)
		p.preHookMu.Unlock()

		assert.Equal(t, uint64(1), p.preHookLiveGIDs[existingUnseen])
		assert.Equal(t, uint64(2), p.preHookLiveGIDs[visibleChild])
		assert.Equal(t, uint64(2), p.preHookLiveGIDs[visibleParent])
		assert.NotContains(t, p.preHookLiveGIDs, truncatedGID, "truncated header GID must not enter preHookLiveGIDs")

		_, _, _, foundTruncated := findGoroutineBlockByID(dump, truncatedGID)
		assert.False(t, foundTruncated, "truncated header GID must not match in findGoroutineBlockByID")

		_, pGID, _, foundVisible := findGoroutineBlockByID(dump, visibleChild)
		assert.True(t, foundVisible)
		assert.Equal(t, visibleParent, pGID)
	})

	t.Run("TruncatedParentGID", func(t *testing.T) {
		setTruncatedAllStacksTail(
			dump,
			"goroutine 200 [running]:\nexample.com/pkg.work()\n\t/f.go:1 +0x1\ncreated by pkg.fn in goroutine 105",
		)
		assert.False(t, isCompleteAllStacksDump(dump))

		var p pressureState
		p.preHookLiveGIDs = map[uint64]uint64{existingUnseen: 1}
		p.preHookMu.Lock()
		p.applyPreHookLiveGIDsFromStacksLocked(dump, 2, false, true, 0)
		p.preHookMu.Unlock()

		assert.Equal(t, uint64(1), p.preHookLiveGIDs[existingUnseen])
		assert.Equal(t, uint64(2), p.preHookLiveGIDs[visibleChild])
		assert.Equal(t, uint64(2), p.preHookLiveGIDs[visibleParent])
		assert.Equal(t, uint64(2), p.preHookLiveGIDs[200])
		assert.NotContains(t, p.preHookLiveGIDs, truncatedGID, "truncated parent GID must not enter preHookLiveGIDs")

		_, _, _, foundTruncated := findGoroutineBlockByID(dump, truncatedGID)
		assert.False(t, foundTruncated, "truncated parent GID must not match in findGoroutineBlockByID")

		blk, parentGID, creator, found200 := findGoroutineBlockByID(dump, 200)
		assert.True(t, found200)
		assert.NotEmpty(t, blk)
		assert.Zero(t, parentGID)
		assert.Nil(t, creator)
	})
}

func TestPressure_P21C2TruncatedStackGIDParsing(t *testing.T) {
	t.Run("TruncatedHeaderAndNonPrefixFragment", func(t *testing.T) {
		gid, parentGID, creator := parseStackGoroutineParentAndCreator([]byte("goroutine 105"))
		assert.Zero(t, gid)
		assert.Zero(t, parentGID)
		assert.Nil(t, creator)

		gid, parentGID, creator = parseStackGoroutineParentAndCreator([]byte("foo goroutine 105 [running]:\n"))
		assert.Zero(t, gid)
		assert.Zero(t, parentGID)
		assert.Nil(t, creator)

		gid, parentGID, creator = parseStackGoroutineParentAndCreator([]byte("foo bar   105 [running]:\n"))
		assert.Zero(t, gid)
		assert.Zero(t, parentGID)
		assert.Nil(t, creator)

		gid, parentGID, creator = parseStackGoroutineParentAndCreator([]byte("goroutine  [running]:\n"))
		assert.Zero(t, gid)
		assert.Zero(t, parentGID)
		assert.Nil(t, creator)

		gid, parentGID, creator = parseStackGoroutineParentAndCreator([]byte("goroutine 105\n"))
		assert.Zero(t, gid)
		assert.Zero(t, parentGID)
		assert.Nil(t, creator)
	})

	t.Run("ProperlyDelimitedHeaderGID", func(t *testing.T) {
		gid, parentGID, creator := parseStackGoroutineParentAndCreator([]byte("goroutine 10542 "))
		assert.Equal(t, uint64(10542), gid)
		assert.Zero(t, parentGID)
		assert.Nil(t, creator)
	})

	t.Run("TruncatedParentGID", func(t *testing.T) {
		stack := []byte("goroutine 200 [running]:\nexample.com/pkg.work()\n\t/f.go:1 +0x1\ncreated by pkg.fn in goroutine 105")
		gid, parentGID, creator := parseStackGoroutineParentAndCreator(stack)
		assert.Equal(t, uint64(200), gid)
		assert.Zero(t, parentGID)
		assert.Nil(t, creator)
	})

	t.Run("ProperlyDelimitedParentGIDWithAndWithoutAncestors", func(t *testing.T) {
		base := "goroutine 200 [running]:\nexample.com/pkg.work()\n\t/f.go:1 +0x1\ncreated by pkg.fn in goroutine 10542\n\t/f.go:1 +0x1\n"
		gid, parentGID, creator := parseStackGoroutineParentAndCreator([]byte(base))
		assert.Equal(t, uint64(200), gid)
		assert.Equal(t, uint64(10542), parentGID)
		assert.Equal(t, "pkg.fn", string(creator))

		withAncestors := base + "[originating from goroutine 99]:\nexample.com/pkg.anc()\n\t/anc.go:2 +0x2\ncreated by pkg.root in goroutine 1\n\t/root.go:3 +0x3\n"
		gid, parentGID, creator = parseStackGoroutineParentAndCreator([]byte(withAncestors))
		assert.Equal(t, uint64(200), gid)
		assert.Equal(t, uint64(10542), parentGID)
		assert.Equal(t, "pkg.fn", string(creator))
	})

	t.Run("TruncatedAllStacksIntegration", testP21C2TruncatedDumpIntegration)
}

func captureQuiescentSnapForTest(t *testing.T, reuse *goidFastSnap, requireWatched bool) goidFastSnap {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for i := 0; time.Now().Before(deadline); i++ {
		s, ok := captureQuiescentGoidFastSnap(reuse)
		if ok && s.quiescent && s.watchedValid && (!requireWatched || s.watchedCount > 0) && matchesGoidFastSnap(&s) {
			return s
		}
		if !ok && i%16 == 15 {
			spawnWarmGoidBatch()
		} else if requireWatched && ok && s.watchedValid && s.watchedCount == 0 {
			w := make(chan struct{})
			go func() { close(w) }()
			<-w
		}
		if i < 64 {
			runtime.Gosched()
		} else {
			time.Sleep(time.Millisecond)
		}
	}
	require.Fail(t, "expected to capture a quiescent goidFastSnap")
	return goidFastSnap{}
}

func makeMatchingRuntimeGoidSnap(t *testing.T, watched []goidWatchEntry, unaligned *[]goidUnalignedWatchEntry, count uint16) goidFastSnap {
	t.Helper()
	for range 200 {
		s := goidFastSnap{
			goidgen:      loadWord64(&runtimeSched, 0),
			resizeTime:   loadSchedResizeTime(&runtimeSched),
			activeCount:  activePCount.Load(),
			watched:      watched,
			unaligned:    unaligned,
			watchedCount: count,
			watchedValid: true,
			quiescent:    true,
		}
		if matchesGoidFastSnap(&s) {
			return s
		}
		runtime.Gosched()
	}
	require.Fail(t, "expected synthetic goidFastSnap to match current runtime header")
	return goidFastSnap{}
}

func testP24C1Beyond32WatchedPs(t *testing.T) {
	t.Helper()
	if !isLittleEndianHost() {
		t.Skip("runtime goid fast-snap offsets are little-endian only")
	}
	if unsafe.Sizeof(uintptr(0)) == 8 {
		assert.Equal(t, uintptr(64), unsafe.Sizeof(goidFastSnap{}),
			"goidFastSnap must stay compact (64 bytes on 64-bit)")
	}
	require.GreaterOrEqual(t, pGoidcacheIdx, 0)
	require.GreaterOrEqual(t, schedProcresizeWordIdx, 0)

	const numPs = 48
	ps := make([][256]uint32, numPs)
	var recSnap goidFastSnap
	for i := range numPs {
		ps[i][0] = uint32(i)
		cache := uint64(1000 + i)
		ps[i][pGoidcacheIdx] = uint32(cache)
		ps[i][pGoidcacheIdx+1] = uint32(cache >> 32)
		require.True(t, recordWatchedGoidP(&recSnap, &ps[i], i, numPs, cache),
			"recordWatchedGoidP must support watching >32 Ps (failed at idx %d)", i)
	}
	assert.Equal(t, uint16(numPs), recSnap.watchedCount)
	assert.Equal(t, numPs, len(recSnap.watched)+unalignedWatchedLen(recSnap.unaligned))
	assert.False(t, recordWatchedGoidP(&recSnap, &ps[0], -1, numPs, 1000))
	assert.False(t, recordWatchedGoidP(&recSnap, &ps[0], len(activePPtrs), numPs, 1000))

	fullSnap := recSnap
	fullSnap.watchedCount = uint16(len(activePPtrs))
	assert.False(t, recordWatchedGoidP(&fullSnap, &ps[0], 0, numPs, 1000))

	prevWatchedCap := cap(recSnap.watched)
	recSnap.clear()
	assert.Zero(t, recSnap.watchedCount)
	assert.False(t, recSnap.watchedValid)
	assert.False(t, recSnap.quiescent)
	assert.Empty(t, recSnap.watched)
	assert.Equal(t, prevWatchedCap, cap(recSnap.watched), "clear must retain watched slice capacity")

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	vals := make([]uint64, numPs)
	entries := make([]goidWatchEntry, numPs)
	for i := range numPs {
		vals[i] = uint64(2000 + i)
		entries[i] = goidWatchEntry{ptr: &vals[i], goid: vals[i]}
	}
	snap := makeMatchingRuntimeGoidSnap(t, entries, nil, numPs)
	assert.True(t, matchesGoidFastSnapSlow(&snap))

	// Entry #47 (beyond the old 32-P ceiling) must be observed by matchesGoidFastSnap.
	vals[numPs-1]++
	assert.False(t, matchesGoidFastSnap(&snap), "matchesGoidFastSnap must detect advance on watched entry #47")
	vals[numPs-1]--

	mismatchCount := snap
	mismatchCount.watchedCount = numPs - 1
	assert.False(t, matchesGoidFastSnap(&mismatchCount), "matchesGoidFastSnap must reject mismatched watchedCount")

	nilPtrEntries := slices.Clone(entries)
	nilPtrEntries[numPs-1].ptr = nil
	nilPtrSnap := snap
	nilPtrSnap.watched = nilPtrEntries
	assert.False(t, matchesGoidFastSnap(&nilPtrSnap), "matchesGoidFastSnap must reject nil watched pointer")

	zeroWatch := makeMatchingRuntimeGoidSnap(t, nil, nil, 0)
	assert.True(t, matchesGoidFastSnap(&zeroWatch), "zero watchedCount must match via single header check")
}

func testP24C1NonIdlePreservesBaselineAndShrinkRecovers(t *testing.T) {
	t.Helper()
	if !isLittleEndianHost() {
		t.Skip("runtime goid fast-snap offsets are little-endian only")
	}
	orig := runtime.GOMAXPROCS(2)
	defer runtime.GOMAXPROCS(orig)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	var baseline goidFastSnap
	baseline = captureQuiescentSnapForTest(t, &baseline, true)
	wantGoidgen := baseline.goidgen
	wantResizeTime := baseline.resizeTime
	wantGoidSum := baseline.goidSum
	wantActiveCount := baseline.activeCount
	wantWatchedCap := cap(baseline.watched)

	started := make(chan struct{})
	var stop atomic.Bool
	var wg sync.WaitGroup
	wg.Go(func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		close(started)
		for !stop.Load() {
			// Spin actively so the second P stays non-idle.
			for range 1024 {
				if stop.Load() {
					return
				}
			}
		}
	})
	<-started

	var gotSnap goidFastSnap
	var gotOK bool
	nonIdleObserved := false
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if !allOtherPsIdle(&runtimeSched, 2) {
			gotSnap, gotOK = captureQuiescentGoidFastSnap(&baseline)
			nonIdleObserved = true
			break
		}
		runtime.Gosched()
	}
	stop.Store(true)
	wg.Wait()

	require.True(t, nonIdleObserved, "spinning worker goroutine must keep another P non-idle")
	assert.False(t, gotOK, "captureQuiescentGoidFastSnap must return false when another P is busy")
	assert.Zero(t, gotSnap.goidgen)
	assert.False(t, gotSnap.quiescent)
	assert.False(t, gotSnap.watchedValid)

	assert.Equal(t, wantGoidgen, baseline.goidgen, "non-idle capture must not clobber baseline goidgen")
	assert.Equal(t, wantResizeTime, baseline.resizeTime, "non-idle capture must not clobber baseline resizeTime")
	assert.Equal(t, wantGoidSum, baseline.goidSum, "non-idle capture must not clobber baseline goidSum")
	assert.Equal(t, wantActiveCount, baseline.activeCount, "non-idle capture must not clobber baseline activeCount")
	assert.True(t, baseline.quiescent, "non-idle capture must not clobber baseline quiescent flag")
	assert.GreaterOrEqual(t, cap(baseline.watched), wantWatchedCap)

	// Shrinking GOMAXPROCS after caching procs=2 must not deadlock captureQuiescentGoidFastSnap.
	runtime.GOMAXPROCS(1)
	shrunk := captureQuiescentSnapForTest(t, &baseline, false)
	assert.True(t, shrunk.quiescent)
	assert.True(t, shrunk.watchedValid)
}

func testP24C1ZeroAllocSteadyStateReuse(t *testing.T) {
	t.Helper()
	if !isLittleEndianHost() {
		t.Skip("runtime goid fast-snap offsets are little-endian only")
	}
	orig := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(orig)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	var snap goidFastSnap
	snap = captureQuiescentSnapForTest(t, &snap, true)
	require.Positive(t, snap.watchedCount)

	// testing.AllocsPerRun runs runtime.ReadMemStats (STW -> procresize) between its
	// warmup run and measured run 0, advancing sched.procresizetime without creating
	// goroutines. Re-sync resizeTime once at measured run 0 (0 allocs) so every measured
	// call exercises the full matching fast path.
	matchCall := 0
	matchAllocs := testing.AllocsPerRun(100, func() {
		matchCall++
		if matchCall == 1 {
			snap = captureQuiescentSnapForTest(t, &snap, true)
			return
		}
		if matchCall == 2 {
			snap.resizeTime = loadRuntimeSchedResizeTime()
		}
		if !matchesGoidFastSnap(&snap) {
			panic("unexpected matchesGoidFastSnap mismatch")
		}
	})
	assert.Zero(t, matchAllocs, "matchesGoidFastSnap must allocate 0 objects")

	// Steady-state captureQuiescentGoidFastSnap must reuse snap.watched in place with 0 allocs.
	var prevBacking *goidWatchEntry
	captureCall := 0
	captureAllocs := testing.AllocsPerRun(100, func() {
		captureCall++
		if captureCall == 1 {
			snap = captureQuiescentSnapForTest(t, &snap, true)
			if cap(snap.watched) > 0 {
				prevBacking = &snap.watched[:1][0]
			}
			return
		}
		s, ok := captureQuiescentGoidFastSnap(&snap)
		if !ok || !s.quiescent || !s.watchedValid {
			panic("expected steady-state captureQuiescentGoidFastSnap to succeed")
		}
		snap = s
	})
	assert.Zero(t, captureAllocs, "steady-state captureQuiescentGoidFastSnap reuse must allocate 0 objects")
	if prevBacking != nil && cap(snap.watched) > 0 {
		assert.Equal(t, prevBacking, &snap.watched[:1][0], "watched backing array must be reused in place")
	}
}

func testP24C1Unaligned32BitFallback(t *testing.T) {
	t.Helper()
	if !isLittleEndianHost() {
		t.Skip("runtime goid fast-snap offsets are little-endian only")
	}
	require.GreaterOrEqual(t, pGoidcacheIdx, 0)
	require.GreaterOrEqual(t, schedProcresizeWordIdx, 0)

	// Exercise recordWatchedGoidP's unaligned fallback explicitly even on 64-bit hosts.
	var raw [257]uint32
	pWords := (*[256]uint32)(unsafe.Pointer(&raw[0]))
	if uintptr(unsafe.Pointer(&pWords[pGoidcacheIdx]))&7 == 0 {
		pWords = (*[256]uint32)(unsafe.Pointer(&raw[1]))
	}
	require.NotZero(t, uintptr(unsafe.Pointer(&pWords[pGoidcacheIdx]))&7,
		"synthetic P buffer must have 4-byte-only aligned goidcache address")
	pWords[0] = 0

	var recSnap goidFastSnap
	require.True(t, recordWatchedGoidP(&recSnap, pWords, 0, 4, 777))
	assert.Equal(t, uint16(1), recSnap.watchedCount)
	assert.Empty(t, recSnap.watched)
	require.NotNil(t, recSnap.unaligned)
	assert.Equal(t, []goidUnalignedWatchEntry{{goid: 777, idx: 0}}, *recSnap.unaligned)

	unalignedCap := cap(*recSnap.unaligned)
	recSnap.clear()
	assert.Zero(t, recSnap.watchedCount)
	require.NotNil(t, recSnap.unaligned)
	assert.Empty(t, *recSnap.unaligned)
	assert.Equal(t, unalignedCap, cap(*recSnap.unaligned), "clear must retain unaligned slice capacity")

	// Exercise matchesGoidFastSnap's unaligned loop against a real activePPtrs slot.
	orig := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(orig)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	_ = captureWatchedGoidFastSnap(t)

	n := int(activePCount.Load())
	activeIdx := -1
	var activeP *[256]uint32
	for i := range n {
		if pw := activePPtrs[i].Load(); pw != nil {
			activeIdx = i
			activeP = pw
			break
		}
	}
	require.GreaterOrEqual(t, activeIdx, 0)

	var uSnap goidFastSnap
	matched := false
	for range 200 {
		u := []goidUnalignedWatchEntry{{goid: loadWord64(activeP, pGoidcacheIdx), idx: uint8(activeIdx)}}
		cand := goidFastSnap{
			goidgen:      loadWord64(&runtimeSched, 0),
			resizeTime:   loadSchedResizeTime(&runtimeSched),
			activeCount:  activePCount.Load(),
			unaligned:    &u,
			watchedCount: 1,
			watchedValid: true,
			quiescent:    true,
		}
		if matchesGoidFastSnap(&cand) {
			uSnap = cand
			matched = true
			break
		}
		runtime.Gosched()
	}
	require.True(t, matched, "matchesGoidFastSnap must accept matching unaligned watched entry")

	(*uSnap.unaligned)[0].goid--
	assert.False(t, matchesGoidFastSnap(&uSnap), "matchesGoidFastSnap must reject tampered unaligned watched entry")

	for nilIdx := len(activePPtrs) - 1; nilIdx >= 0; nilIdx-- {
		if activePPtrs[nilIdx].Load() == nil {
			(*uSnap.unaligned)[0] = goidUnalignedWatchEntry{goid: 1, idx: uint8(nilIdx)}
			assert.False(t, matchesGoidFastSnap(&uSnap), "matchesGoidFastSnap must reject nil activePPtrs unaligned entry")
			break
		}
	}
}

func TestPressure_P24C1GoidFastSnapBeyond32PsAndQuiescentReuse(t *testing.T) {
	t.Run("StructSizeAndBeyond32WatchedPs", testP24C1Beyond32WatchedPs)
	t.Run("NonIdlePreservesBaselineAndShrinkRecovers", testP24C1NonIdlePreservesBaselineAndShrinkRecovers)
	t.Run("ZeroAllocSteadyStateReuse", testP24C1ZeroAllocSteadyStateReuse)
	t.Run("Unaligned32BitFallback", testP24C1Unaligned32BitFallback)
}

func assertSteadyUnsupportedGomaxprocsFastFail(t *testing.T, baseline *goidFastSnap) {
	t.Helper()
	const runs = 1000
	prBefore := cachedProcsResize.Load()
	require.NotNil(t, prBefore)
	for range runs {
		if _, ok := captureQuiescentGoidFastSnap(baseline); ok {
			t.Fatal("captureQuiescentGoidFastSnap must fail at GOMAXPROCS=260")
		}
		if _, ok := captureGoidFastSnap(); ok {
			t.Fatal("captureGoidFastSnap must fail at GOMAXPROCS=260")
		}
	}
	if loadRuntimeSchedResizeTime() == prBefore.resizeTime {
		assert.Same(t, prBefore, cachedProcsResize.Load(),
			"steady-state fast-fail must reuse cachedProcsResize without re-syncing")
	}

	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	for range runs {
		if _, ok := captureQuiescentGoidFastSnap(baseline); ok {
			t.Fatal("captureQuiescentGoidFastSnap must fail at GOMAXPROCS=260")
		}
		if _, ok := captureGoidFastSnap(); ok {
			t.Fatal("captureGoidFastSnap must fail at GOMAXPROCS=260")
		}
	}
	elapsed := time.Since(start)
	runtime.ReadMemStats(&after)
	assert.Equal(t, 260, runtime.GOMAXPROCS(0), "steady-state measurement must stay at GOMAXPROCS=260")
	assert.Zero(t, (after.Mallocs-before.Mallocs)/runs,
		"steady-state unsupported GOMAXPROCS fast-fail must allocate 0 objects/op")
	assert.Less(t, elapsed, time.Second, "1000 unsupported GOMAXPROCS fast-fail pairs must stay fast")
}

func testP25C1GrowTo260CachesAndShrinkRecovers(t *testing.T) {
	t.Helper()
	if !isLittleEndianHost() || mPWordIdx < 0 || pGoidcacheIdx < 0 || schedProcresizeWordIdx < 0 {
		t.Skip("runtime goid fast-snap offsets unavailable")
	}

	orig := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(orig)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	var baseline goidFastSnap
	baseline = captureQuiescentSnapForTest(t, &baseline, true)
	require.True(t, baseline.quiescent)
	require.True(t, baseline.watchedValid)
	pr4 := cachedProcsResize.Load()
	require.NotNil(t, pr4)
	assert.Equal(t, int32(4), pr4.procs)

	// Grow beyond len(knownPPtrs) (256) and verify unsupported procs is cached.
	runtime.GOMAXPROCS(260)
	var pr260 *procsResizeSnap
	var resizeTime260 uint64
	for range 8 {
		_, ok := captureQuiescentGoidFastSnap(&baseline)
		assert.False(t, ok, "captureQuiescentGoidFastSnap must return false at GOMAXPROCS=260")
		_, ok = captureGoidFastSnap()
		assert.False(t, ok, "captureGoidFastSnap must return false at GOMAXPROCS=260")
		pr260 = cachedProcsResize.Load()
		resizeTime260 = loadRuntimeSchedResizeTime()
		if pr260 != nil && pr260.resizeTime == resizeTime260 {
			break
		}
	}
	require.NotNil(t, pr260)
	assert.Equal(t, int32(260), pr260.procs)
	assert.Equal(t, resizeTime260, pr260.resizeTime)
	assert.True(t, isCachedProcsUnsupported(resizeTime260))
	assert.False(t, canCaptureQuiescentGoidFastSnap())
	syncedProcs, synced := isSyncedActiveGoidState(loadWord64(&runtimeSched, 0), resizeTime260)
	assert.False(t, synced)
	assert.Zero(t, syncedProcs)

	assertSteadyUnsupportedGomaxprocsFastFail(t, &baseline)

	// Shrink back within len(knownPPtrs) and verify immediate recovery.
	runtime.GOMAXPROCS(4)
	recovered := captureQuiescentSnapForTest(t, &baseline, true)
	assert.True(t, recovered.quiescent)
	assert.True(t, recovered.watchedValid)
	prRecovered := cachedProcsResize.Load()
	require.NotNil(t, prRecovered)
	assert.Equal(t, int32(4), prRecovered.procs)
	assert.False(t, isCachedProcsUnsupported(prRecovered.resizeTime))
}

func assertSchedProcresizeUnavailableFailsClosedAt(t *testing.T, procs int, lastGoidgen, goidgen uint64) {
	t.Helper()
	lastActiveGoidgen.Store(lastGoidgen)

	syncedProcs, synced := isSyncedActiveGoidState(0, 0)
	assert.False(t, synced, "isSyncedActiveGoidState(0, 0) must fail closed at GOMAXPROCS=%d (lastGoidgen=%d)", procs, lastGoidgen)
	assert.Zero(t, syncedProcs)

	syncedProcs, synced = isSyncedActiveGoidState(goidgen, 0)
	assert.False(t, synced, "isSyncedActiveGoidState(goidgen, 0) must fail closed at GOMAXPROCS=%d (lastGoidgen=%d)", procs, lastGoidgen)
	assert.Zero(t, syncedProcs)

	gotGoidgen, gotResize, gotProcs, synced := ensureSyncedActiveGoidState(&runtimeSched)
	assert.False(t, synced, "ensureSyncedActiveGoidState must fail closed at GOMAXPROCS=%d (lastGoidgen=%d)", procs, lastGoidgen)
	assert.Zero(t, gotGoidgen)
	assert.Zero(t, gotResize)
	assert.Zero(t, gotProcs)

	assert.False(t, isActivePCountConsistent(int(activePCount.Load()), 0, true),
		"isActivePCountConsistent(..., 0, true) must fail closed at GOMAXPROCS=%d (lastGoidgen=%d)", procs, lastGoidgen)
	assert.False(t, isActivePCountConsistent(int(activePCount.Load()), int32(procs), true),
		"isActivePCountConsistent(..., %d, true) must fail closed at GOMAXPROCS=%d (lastGoidgen=%d)", procs, procs, lastGoidgen)

	var reuse goidFastSnap
	_, ok := captureQuiescentGoidFastSnap(&reuse)
	assert.False(t, ok, "captureQuiescentGoidFastSnap must fail closed at GOMAXPROCS=%d (lastGoidgen=%d)", procs, lastGoidgen)

	_, ok = captureGoidFastSnap()
	assert.False(t, ok, "captureGoidFastSnap must fail closed at GOMAXPROCS=%d (lastGoidgen=%d)", procs, lastGoidgen)

	_, ok = currentGoroutinesCreatedFast()
	assert.False(t, ok, "currentGoroutinesCreatedFast must fail closed at GOMAXPROCS=%d (lastGoidgen=%d)", procs, lastGoidgen)
}

func testP25C1SchedProcresizeUnavailableFailsClosed(t *testing.T) {
	t.Helper()
	origProcs := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(origProcs)

	if isLittleEndianHost() && activePCount.Load() == 0 {
		registerCurrentPAndScanIdle()
	}

	origIdx := schedProcresizeWordIdx
	origPtr := schedProcresizePtr
	origCached := cachedProcsResize.Load()
	origLastGoidgen := lastActiveGoidgen.Load()
	defer func() {
		schedProcresizeWordIdx = origIdx
		schedProcresizePtr = origPtr
		cachedProcsResize.Store(origCached)
		lastActiveGoidgen.Store(origLastGoidgen)
	}()

	schedProcresizeWordIdx = -1
	schedProcresizePtr = nil
	cachedProcsResize.Store(nil)
	lastActiveGoidgen.Store(0)

	assert.Zero(t, loadRuntimeSchedResizeTime())
	assert.False(t, isCachedProcsUnsupported(0))
	assert.False(t, canCaptureQuiescentGoidFastSnap())

	for _, procs := range []int{4, 260} {
		runtime.GOMAXPROCS(procs)
		cachedProcsResize.Store(nil)

		goidgen := loadWord64(&runtimeSched, 0)
		syncActivePPtrs(goidgen)
		assert.Nil(t, cachedProcsResize.Load(),
			"syncActivePPtrs must not cache procsResizeSnap when schedProcresizeWordIdx < 0 (GOMAXPROCS=%d)", procs)

		cacheUnsupportedProcsResize(&runtimeSched, 260, 0)
		assert.Nil(t, cachedProcsResize.Load(),
			"cacheUnsupportedProcsResize must be a no-op when schedProcresizeWordIdx < 0 (GOMAXPROCS=%d)", procs)

		curGoidgen := loadWord64(&runtimeSched, 0)
		// Verify both masked (lastActiveGoidgen == 0) and unmasked (lastActiveGoidgen == goidgen) states fail closed.
		assertSchedProcresizeUnavailableFailsClosedAt(t, procs, 0, curGoidgen)
		curGoidgen = loadWord64(&runtimeSched, 0)
		assertSchedProcresizeUnavailableFailsClosedAt(t, procs, curGoidgen, curGoidgen)
	}
}

func TestPressure_P25C1UnsupportedGomaxprocsFastFailAndRecovery(t *testing.T) {
	t.Run("GrowTo260CachesAndShrinkRecovers", testP25C1GrowTo260CachesAndShrinkRecovers)
	t.Run("SchedProcresizeUnavailableFailsClosed", testP25C1SchedProcresizeUnavailableFailsClosed)
}
