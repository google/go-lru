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

package lru_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/google/go-lru"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type diffValue struct {
	id   string
	size uint64
}

func (v *diffValue) weight() uint64 {
	if v == nil {
		return 0
	}
	return v.size
}

func (v *diffValue) String() string {
	if v == nil {
		return "<nil>"
	}
	return fmt.Sprintf("val{id:%s, sz:%d}", v.id, v.size)
}

var diffWeigher = lru.WithWeigher(func(_ string, v *diffValue) uint64 {
	if v == nil {
		return 0
	}
	return v.size
})

type diffInstance struct {
	name       string
	invariants bool
	cache      lru.Cache[*diffValue]
}

type differentialHarness struct {
	t          *testing.T
	maxSize    uint64
	unitWeight bool
	instances  []diffInstance
}

func newDifferentialHarness(t *testing.T, maxSize uint64, opts ...lru.Option) *differentialHarness {
	t.Helper()
	return newDifferentialHarnessWithOpts(t, maxSize, false, slices.Concat([]lru.Option{diffWeigher}, opts)...)
}

func newDifferentialHarnessDefaultWeigher(t *testing.T, maxSize uint64, opts ...lru.Option) *differentialHarness {
	t.Helper()
	return newDifferentialHarnessWithOpts(t, maxSize, true, opts...)
}

func newDifferentialHarnessWithOpts(t *testing.T, maxSize uint64, unitWeight bool, opts ...lru.Option) *differentialHarness {
	t.Helper()
	h := &differentialHarness{
		t:          t,
		maxSize:    maxSize,
		unitWeight: unitWeight,
	}

	configs := []struct {
		name        string
		constructor func(uint64, ...lru.Option) lru.Cache[*diffValue]
	}{
		{"MapCache", lru.NewMapCache[*diffValue]},
		{"RadixCache", lru.NewRadixCache[*diffValue]},
		{"ArenaRadixCache", lru.NewArenaRadixCache[*diffValue]},
	}

	baseOpts := slices.Concat([]lru.Option{
		lru.WithPressureFunc(func() float64 { return 0.0 }),
	}, opts)

	for _, cfg := range configs {
		for _, inv := range []bool{false, true} {
			c := cfg.constructor(maxSize, slices.Concat([]lru.Option{lru.WithInvariantChecking(inv)}, baseOpts)...)
			h.instances = append(h.instances, diffInstance{
				name:       cfg.name,
				invariants: inv,
				cache:      c,
			})
		}
	}

	return h
}

func (h *differentialHarness) compareErrors(op string, baseErr, targetErr error, instName string, invariants bool) {
	h.t.Helper()
	if baseErr == nil {
		require.NoErrorf(h.t, targetErr, "[%s] error parity mismatch with %s (inv=%v)", op, instName, invariants)
		return
	}
	require.Errorf(h.t, targetErr, "[%s] error parity mismatch with %s (inv=%v): base err = %v", op, instName, invariants, baseErr)
	require.EqualErrorf(h.t, targetErr, baseErr.Error(), "[%s] error message mismatch with %s (inv=%v)", op, instName, invariants)
}

func (h *differentialHarness) compareValues(op string, baseVal *diffValue, baseOK bool, targetVal *diffValue, targetOK bool, instName string, invariants bool) {
	h.t.Helper()
	require.Equalf(h.t, baseOK, targetOK, "[%s] ok parity mismatch with %s (inv=%v)", op, instName, invariants)
	if !baseOK {
		require.Nilf(h.t, targetVal, "[%s] absent value must be zero/nil on %s (inv=%v)", op, instName, invariants)
		return
	}
	if baseVal == nil {
		require.Nilf(h.t, targetVal, "[%s] nil value parity mismatch with %s (inv=%v)", op, instName, invariants)
		return
	}
	require.NotNilf(h.t, targetVal, "[%s] value nil parity mismatch with %s (inv=%v): base = %v", op, instName, invariants, baseVal)
	require.Equalf(h.t, baseVal.id, targetVal.id, "[%s] value id mismatch with %s (inv=%v)", op, instName, invariants)
	require.Equalf(h.t, baseVal.size, targetVal.size, "[%s] value size mismatch with %s (inv=%v)", op, instName, invariants)
}

func (h *differentialHarness) compareEvicted(op string, baseEvicted, targetEvicted []*diffValue, instName string, invariants bool) {
	h.t.Helper()
	require.Lenf(h.t, targetEvicted, len(baseEvicted), "[%s] evicted slice length mismatch with %s (inv=%v)", op, instName, invariants)
	for i := range baseEvicted {
		h.compareValues(fmt.Sprintf("%s.evicted[%d]", op, i), baseEvicted[i], true, targetEvicted[i], true, instName, invariants)
	}
}

func (h *differentialHarness) Put(key string, val *diffValue) []*diffValue {
	h.t.Helper()
	var baseEvicted []*diffValue
	var baseErr error

	for i, inst := range h.instances {
		evicted, err := inst.cache.Put(key, val)
		if i == 0 {
			baseEvicted = evicted
			baseErr = err
		} else {
			h.compareErrors(fmt.Sprintf("Put(%q)", key), baseErr, err, inst.name, inst.invariants)
			h.compareEvicted(fmt.Sprintf("Put(%q)", key), baseEvicted, evicted, inst.name, inst.invariants)
		}
	}
	return baseEvicted
}

func (h *differentialHarness) Delete(key string) *diffValue {
	h.t.Helper()
	var baseVal *diffValue
	var baseOK bool

	for i, inst := range h.instances {
		val, ok := inst.cache.Delete(key)
		if i == 0 {
			baseVal = val
			baseOK = ok
		} else {
			h.compareValues(fmt.Sprintf("Delete(%q)", key), baseVal, baseOK, val, ok, inst.name, inst.invariants)
		}
	}
	return baseVal
}

func (h *differentialHarness) Get(key string) *diffValue {
	h.t.Helper()
	var baseVal *diffValue
	var baseOK bool

	for i, inst := range h.instances {
		val, ok := inst.cache.Get(key)
		if i == 0 {
			baseVal = val
			baseOK = ok
		} else {
			h.compareValues(fmt.Sprintf("Get(%q)", key), baseVal, baseOK, val, ok, inst.name, inst.invariants)
		}
	}
	return baseVal
}

func (h *differentialHarness) Peek(key string) *diffValue {
	h.t.Helper()
	var baseVal *diffValue
	var baseOK bool

	for i, inst := range h.instances {
		val, ok := inst.cache.Peek(key)
		if i == 0 {
			baseVal = val
			baseOK = ok
		} else {
			h.compareValues(fmt.Sprintf("Peek(%q)", key), baseVal, baseOK, val, ok, inst.name, inst.invariants)
		}
	}
	return baseVal
}

func (h *differentialHarness) Replace(key string, val *diffValue) {
	h.t.Helper()
	var baseErr error

	for i, inst := range h.instances {
		err := inst.cache.Replace(key, val)
		if i == 0 {
			baseErr = err
		} else {
			h.compareErrors(fmt.Sprintf("Replace(%q)", key), baseErr, err, inst.name, inst.invariants)
		}
	}
}

func (h *differentialHarness) DeletePrefix(prefix string) {
	h.t.Helper()
	for _, inst := range h.instances {
		inst.cache.DeletePrefix(prefix)
	}
}

func (h *differentialHarness) VerifyIterators() {
	h.t.Helper()
	var baseKeys []string
	var baseVals []*diffValue

	for i, inst := range h.instances {
		var allKeys []string
		var allVals []*diffValue
		for k, v := range inst.cache.All() {
			allKeys = append(allKeys, k)
			allVals = append(allVals, v)
		}

		keysSeq := slices.Collect(inst.cache.Keys())
		valsSeq := slices.Collect(inst.cache.Values())

		require.Equalf(h.t, allKeys, keysSeq, "[VerifyIterators] All() keys vs Keys() mismatch on %s (inv=%v)", inst.name, inst.invariants)
		require.Lenf(h.t, valsSeq, len(allVals), "[VerifyIterators] All() values vs Values() len mismatch on %s (inv=%v)", inst.name, inst.invariants)
		for j := range allVals {
			h.compareValues(fmt.Sprintf("VerifyIterators.Values[%d]", j), allVals[j], true, valsSeq[j], true, inst.name, inst.invariants)
		}

		if i == 0 {
			baseKeys = allKeys
			baseVals = allVals
		} else {
			require.Equalf(h.t, baseKeys, allKeys, "[VerifyIterators] MRU-to-LRU key order mismatch on %s (inv=%v)", inst.name, inst.invariants)
			require.Lenf(h.t, allVals, len(baseVals), "[VerifyIterators] MRU-to-LRU value count mismatch on %s (inv=%v)", inst.name, inst.invariants)
			for j := range baseVals {
				h.compareValues(fmt.Sprintf("VerifyIterators.All[%d]", j), baseVals[j], true, allVals[j], true, inst.name, inst.invariants)
			}
		}

		h.verifyIteratorEarlyBreaks(inst, baseKeys, baseVals)
	}
	h.VerifyStatsParity("VerifyIterators")
}

func (h *differentialHarness) verifyIteratorEarlyBreaks(inst diffInstance, baseKeys []string, baseVals []*diffValue) {
	h.t.Helper()
	for _, limit := range []int{1, len(baseKeys) / 2} {
		if limit <= 0 || limit > len(baseKeys) {
			continue
		}
		var prefixAllKeys []string
		var prefixAllVals []*diffValue
		for k, v := range inst.cache.All() {
			prefixAllKeys = append(prefixAllKeys, k)
			prefixAllVals = append(prefixAllVals, v)
			if len(prefixAllKeys) == limit {
				break
			}
		}
		require.Equalf(h.t, baseKeys[:limit], prefixAllKeys, "[VerifyIterators] early break All() keys mismatch on %s (inv=%v)", inst.name, inst.invariants)
		for j := range limit {
			h.compareValues(fmt.Sprintf("VerifyIterators.EarlyBreakAll[%d]", j), baseVals[j], true, prefixAllVals[j], true, inst.name, inst.invariants)
		}

		var prefixKeys []string
		for k := range inst.cache.Keys() {
			prefixKeys = append(prefixKeys, k)
			if len(prefixKeys) == limit {
				break
			}
		}
		require.Equalf(h.t, baseKeys[:limit], prefixKeys, "[VerifyIterators] early break Keys() mismatch on %s (inv=%v)", inst.name, inst.invariants)

		var prefixVals []*diffValue
		for v := range inst.cache.Values() {
			prefixVals = append(prefixVals, v)
			if len(prefixVals) == limit {
				break
			}
		}
		for j := range limit {
			h.compareValues(fmt.Sprintf("VerifyIterators.EarlyBreakValues[%d]", j), baseVals[j], true, prefixVals[j], true, inst.name, inst.invariants)
		}
	}
}

func (h *differentialHarness) CompactAll() {
	h.t.Helper()
	for _, inst := range h.instances {
		inst.cache.(lru.PressureAwareCache[*diffValue]).Compact()
	}
}

func (h *differentialHarness) EvaluateMemoryPressureAll() {
	h.t.Helper()
	var baseEvicted []*diffValue
	for i, inst := range h.instances {
		ev := inst.cache.(lru.PressureAwareCache[*diffValue]).EvaluateMemoryPressure()
		if i == 0 {
			baseEvicted = ev
		} else {
			h.compareEvicted("EvaluateMemoryPressure()", baseEvicted, ev, inst.name, inst.invariants)
		}
	}
}

func (h *differentialHarness) VerifyStatsParity(op string) {
	h.t.Helper()
	var base lru.Stats
	var prevSameBackend lru.Stats

	for i, inst := range h.instances {
		st := inst.cache.Stats()
		var provider lru.StatsProvider = inst.cache
		require.Equalf(h.t, st, provider.Stats(), "[%s] StatsProvider.Stats() mismatch on %s (inv=%v)", op, inst.name, inst.invariants)

		// Verify Evictions(reason) and EvictedWeight(reason) helper methods match flat fields.
		require.Equalf(h.t, st.EvictionsCapacity, st.Evictions(lru.EvictionReasonCapacity), "[%s] Evictions(Capacity) mismatch on %s", op, inst.name)
		require.Equalf(h.t, st.EvictionsPressure, st.Evictions(lru.EvictionReasonPressure), "[%s] Evictions(Pressure) mismatch on %s", op, inst.name)
		require.Equalf(h.t, st.EvictionsDeleted, st.Evictions(lru.EvictionReasonDeleted), "[%s] Evictions(Deleted) mismatch on %s", op, inst.name)
		require.Equalf(h.t, st.EvictionsReplaced, st.Evictions(lru.EvictionReasonReplaced), "[%s] Evictions(Replaced) mismatch on %s", op, inst.name)
		require.Zero(h.t, st.Evictions(lru.EvictionReason(99)))

		require.Equalf(h.t, st.EvictedWeightCapacity, st.EvictedWeight(lru.EvictionReasonCapacity), "[%s] EvictedWeight(Capacity) mismatch on %s", op, inst.name)
		require.Equalf(h.t, st.EvictedWeightPressure, st.EvictedWeight(lru.EvictionReasonPressure), "[%s] EvictedWeight(Pressure) mismatch on %s", op, inst.name)
		require.Equalf(h.t, st.EvictedWeightDeleted, st.EvictedWeight(lru.EvictionReasonDeleted), "[%s] EvictedWeight(Deleted) mismatch on %s", op, inst.name)
		require.Equalf(h.t, st.EvictedWeightReplaced, st.EvictedWeight(lru.EvictionReasonReplaced), "[%s] EvictedWeight(Replaced) mismatch on %s", op, inst.name)
		require.Zero(h.t, st.EvictedWeight(lru.EvictionReason(99)))

		// Verify backend identity and backend-specific arena fields.
		switch inst.name {
		case "MapCache":
			require.Equalf(h.t, lru.BackendMap, st.Backend, "[%s] Backend mismatch on %s", op, inst.name)
			require.Zerof(h.t, st.ArenaLiveNodes, "[%s] ArenaLiveNodes must be 0 on %s", op, inst.name)
			require.Zerof(h.t, st.ArenaFreeNodes, "[%s] ArenaFreeNodes must be 0 on %s", op, inst.name)
			require.Zerof(h.t, st.ArenaUnallocatedCap, "[%s] ArenaUnallocatedCap must be 0 on %s", op, inst.name)
			require.Zerof(h.t, st.ArenaHashFallbacks, "[%s] ArenaHashFallbacks must be 0 on %s", op, inst.name)
		case "RadixCache":
			require.Equalf(h.t, lru.BackendRadix, st.Backend, "[%s] Backend mismatch on %s", op, inst.name)
			require.Zerof(h.t, st.ArenaLiveNodes, "[%s] ArenaLiveNodes must be 0 on %s", op, inst.name)
			require.Zerof(h.t, st.ArenaFreeNodes, "[%s] ArenaFreeNodes must be 0 on %s", op, inst.name)
			require.Zerof(h.t, st.ArenaUnallocatedCap, "[%s] ArenaUnallocatedCap must be 0 on %s", op, inst.name)
			require.Zerof(h.t, st.ArenaHashFallbacks, "[%s] ArenaHashFallbacks must be 0 on %s", op, inst.name)
		case "ArenaRadixCache":
			require.Equalf(h.t, lru.BackendArenaRadix, st.Backend, "[%s] Backend mismatch on %s", op, inst.name)
			if st.Len == 0 {
				require.Zerof(h.t, st.ArenaLiveNodes, "[%s] ArenaLiveNodes must be 0 when Len==0 on %s", op, inst.name)
			} else {
				// Non-empty keys allocate at least 1 node in c.nodes[1:], whereas the empty key "" is stored
				// directly on the root node (index 0, excluded from ArenaLiveNodes).
				require.GreaterOrEqualf(h.t, st.ArenaLiveNodes, max(st.Len-1, 0), "[%s] ArenaLiveNodes (%d) must be >= Len-1 (%d) on %s", op, st.ArenaLiveNodes, st.Len-1, inst.name)
			}
			require.GreaterOrEqualf(h.t, st.ArenaFreeNodes, 0, "[%s] ArenaFreeNodes must be >= 0 on %s", op, inst.name)
			require.GreaterOrEqualf(h.t, st.ArenaUnallocatedCap, 0, "[%s] ArenaUnallocatedCap must be >= 0 on %s", op, inst.name)
		}

		// Instances come in (inv=false, inv=true) pairs per backend; both must produce identical Stats structs.
		if i%2 == 0 {
			prevSameBackend = st
		} else {
			require.Equalf(h.t, prevSameBackend, st, "[%s] full Stats mismatch between inv=false and inv=true on %s", op, inst.name)
		}

		if i == 0 {
			base = st
			continue
		}

		// Cross-backend parity on all backend-independent fields:
		require.Equalf(h.t, base.GetHits, st.GetHits, "[%s] GetHits mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.GetMisses, st.GetMisses, "[%s] GetMisses mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.PeekHits, st.PeekHits, "[%s] PeekHits mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.PeekMisses, st.PeekMisses, "[%s] PeekMisses mismatch with %s (inv=%v)", op, inst.name, inst.invariants)

		require.Equalf(h.t, base.EvictionsCapacity, st.EvictionsCapacity, "[%s] EvictionsCapacity mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.EvictionsPressure, st.EvictionsPressure, "[%s] EvictionsPressure mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.EvictionsDeleted, st.EvictionsDeleted, "[%s] EvictionsDeleted mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.EvictionsReplaced, st.EvictionsReplaced, "[%s] EvictionsReplaced mismatch with %s (inv=%v)", op, inst.name, inst.invariants)

		require.Equalf(h.t, base.EvictedWeightCapacity, st.EvictedWeightCapacity, "[%s] EvictedWeightCapacity mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.EvictedWeightPressure, st.EvictedWeightPressure, "[%s] EvictedWeightPressure mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.EvictedWeightDeleted, st.EvictedWeightDeleted, "[%s] EvictedWeightDeleted mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.EvictedWeightReplaced, st.EvictedWeightReplaced, "[%s] EvictedWeightReplaced mismatch with %s (inv=%v)", op, inst.name, inst.invariants)

		require.Equalf(h.t, base.CurrentSize, st.CurrentSize, "[%s] CurrentSize mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.MaxSize, st.MaxSize, "[%s] MaxSize mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.Len, st.Len, "[%s] Len mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.ZeroSizeCount, st.ZeroSizeCount, "[%s] ZeroSizeCount mismatch with %s (inv=%v)", op, inst.name, inst.invariants)

		require.Equalf(h.t, base.PutInserted, st.PutInserted, "[%s] PutInserted mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.PutUpdated, st.PutUpdated, "[%s] PutUpdated mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.PutRejectedOversized, st.PutRejectedOversized, "[%s] PutRejectedOversized mismatch with %s (inv=%v)", op, inst.name, inst.invariants)

		require.Equalf(h.t, base.ReplaceUpdated, st.ReplaceUpdated, "[%s] ReplaceUpdated mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.ReplaceNotFound, st.ReplaceNotFound, "[%s] ReplaceNotFound mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.ReplaceSelfEvicted, st.ReplaceSelfEvicted, "[%s] ReplaceSelfEvicted mismatch with %s (inv=%v)", op, inst.name, inst.invariants)

		require.Equalf(h.t, base.DeleteDeleted, st.DeleteDeleted, "[%s] DeleteDeleted mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.DeleteNotFound, st.DeleteNotFound, "[%s] DeleteNotFound mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.DeletePrefixExecuted, st.DeletePrefixExecuted, "[%s] DeletePrefixExecuted mismatch with %s (inv=%v)", op, inst.name, inst.invariants)

		require.Equalf(h.t, base.PressureShedsInline, st.PressureShedsInline, "[%s] PressureShedsInline mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.PressureShedsExplicit, st.PressureShedsExplicit, "[%s] PressureShedsExplicit mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.InDeltaf(h.t, base.MemoryPressure, st.MemoryPressure, 0.0, "[%s] MemoryPressure mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
	}
}

func (h *differentialHarness) VerifyFullCompactionStatsParity(op string) {
	h.t.Helper()
	h.VerifyStatsParity(op)
	base := h.instances[0].cache.Stats()
	for _, inst := range h.instances[1:] {
		st := inst.cache.Stats()
		if inst.name == "RadixCache" {
			require.Zerof(h.t, st.CompactionsExplicit, "[%s] RadixCache CompactionsExplicit must be 0 (inv=%v)", op, inst.invariants)
			require.Zerof(h.t, st.CompactionsPressureTier1, "[%s] RadixCache CompactionsPressureTier1 must be 0 (inv=%v)", op, inst.invariants)
		} else {
			require.Equalf(h.t, base.CompactionsExplicit, st.CompactionsExplicit, "[%s] CompactionsExplicit mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
			require.Equalf(h.t, base.CompactionsPressureTier1, st.CompactionsPressureTier1, "[%s] CompactionsPressureTier1 mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
			require.Equalf(h.t, base.CompactionsPressureTier2, st.CompactionsPressureTier2, "[%s] CompactionsPressureTier2 mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
			require.Equalf(h.t, base.CompactionsAutoSlack, st.CompactionsAutoSlack, "[%s] CompactionsAutoSlack mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
			require.Equalf(h.t, base.ReclaimEpoch, st.ReclaimEpoch, "[%s] ReclaimEpoch mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		}
		require.Equalf(h.t, base.DeletedSinceCompact, st.DeletedSinceCompact, "[%s] DeletedSinceCompact mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
		require.Equalf(h.t, base.PeakEntryLen, st.PeakEntryLen, "[%s] PeakEntryLen mismatch with %s (inv=%v)", op, inst.name, inst.invariants)
	}
}

func (h *differentialHarness) DrainAndVerifyEvictionOrder(allKnownKeys []string) {
	h.t.Helper()
	h.VerifyIterators()
	preDrainVals := slices.Collect(h.instances[0].cache.Values())
	var expectedLRUOrder []*diffValue
	for _, v := range slices.Backward(preDrainVals) {
		expectedLRUOrder = append(expectedLRUOrder, v)
	}

	for _, k := range allKnownKeys {
		h.Peek(k)
	}
	if h.unitWeight {
		var allEvicted []*diffValue
		for i := range h.maxSize {
			drainKey := fmt.Sprintf("__DRAIN_KEY_%d__", i)
			evicted := h.Put(drainKey, &diffValue{id: fmt.Sprintf("__DRAIN_ITEM_%d__", i), size: 1})
			allEvicted = append(allEvicted, evicted...)
		}
		h.compareEvicted("DrainAndVerifyEvictionOrder.unitWeight", expectedLRUOrder, allEvicted, h.instances[0].name, h.instances[0].invariants)
		h.VerifyIterators()
		return
	}
	drainVal := &diffValue{id: "__DRAIN_ITEM__", size: h.maxSize}
	evicted := h.Put("__DRAIN_KEY__", drainVal)
	require.LessOrEqual(h.t, len(evicted), len(expectedLRUOrder))
	h.compareEvicted("DrainAndVerifyEvictionOrder", expectedLRUOrder[:len(evicted)], evicted, h.instances[0].name, h.instances[0].invariants)
	h.VerifyIterators()
}

func TestDifferential_FlatWorkload(t *testing.T) {
	// Arrange
	r := rand.New(rand.NewPCG(1337, 0))
	const (
		numOps        = 5000
		keyPoolSize   = 200
		cacheCapacity = 2000
	)

	keys := make([]string, keyPoolSize)
	for i := range keyPoolSize {
		keys[i] = fmt.Sprintf("flat_key_%04d", i)
	}

	h := newDifferentialHarness(t, cacheCapacity)

	// Act
	for op := range numOps {
		k := keys[r.IntN(keyPoolSize)]
		dice := r.IntN(100)

		switch {
		case dice < 35:
			sz := uint64(r.IntN(50) + 1)
			h.Put(k, &diffValue{id: fmt.Sprintf("%s_v%d", k, op), size: sz})
		case dice < 60:
			h.Get(k)
		case dice < 75:
			h.Peek(k)
		case dice < 85:
			existing := h.Peek(k)
			if existing != nil {
				h.Replace(k, &diffValue{id: fmt.Sprintf("%s_upd_%d", k, op), size: existing.weight()})
			} else {
				h.Replace(k, &diffValue{id: fmt.Sprintf("%s_upd_%d", k, op), size: 10})
			}
		case dice < 90:
			newSz := uint64(r.IntN(80))
			h.Replace(k, &diffValue{id: fmt.Sprintf("%s_szupd_%d", k, op), size: newSz})
		case dice < 95:
			h.Delete(k)
		default:
			prefix := fmt.Sprintf("flat_key_%02d", r.IntN(20))
			h.DeletePrefix(prefix)
		}
		if (op+1)%250 == 0 {
			h.VerifyIterators()
		}
	}

	// Assert
	h.DrainAndVerifyEvictionOrder(keys)
}

func buildHierarchicalTestPaths() (paths, topDirs, subDirs []string) {
	topDirs = []string{"/var", "/usr", "/home", "/opt"}
	subDirs = []string{"log", "local", "bin", "lib", "data"}

	for _, top := range topDirs {
		for _, sub1 := range subDirs {
			for _, sub2 := range subDirs {
				for f := range 3 {
					paths = append(paths, fmt.Sprintf("%s/%s/%s/file_%02d.dat", top, sub1, sub2, f))
				}
			}
		}
	}
	return paths, topDirs, subDirs
}

func TestDifferential_HierarchicalDirectoryWorkload(t *testing.T) {
	// Arrange
	r := rand.New(rand.NewPCG(4242, 0))
	const (
		numOps        = 5000
		cacheCapacity = 3000
	)

	paths, topDirs, subDirs := buildHierarchicalTestPaths()
	h := newDifferentialHarness(t, cacheCapacity)

	// Act
	for op := range numOps {
		path := paths[r.IntN(len(paths))]
		dice := r.IntN(100)

		switch {
		case dice < 30:
			sz := uint64(r.IntN(80) + 1)
			h.Put(path, &diffValue{id: fmt.Sprintf("file_%d", op), size: sz})
		case dice < 55:
			h.Get(path)
		case dice < 70:
			h.Peek(path)
		case dice < 80:
			existing := h.Peek(path)
			if existing != nil {
				h.Replace(path, &diffValue{id: fmt.Sprintf("upd_%d", op), size: existing.weight()})
			}
		case dice < 85:
			newSz := uint64(r.IntN(120))
			h.Replace(path, &diffValue{id: fmt.Sprintf("szupd_%d", op), size: newSz})
		case dice < 90:
			h.Delete(path)
		default:
			prefix := fmt.Sprintf("%s/%s/", topDirs[r.IntN(len(topDirs))], subDirs[r.IntN(len(subDirs))])
			h.DeletePrefix(prefix)
		}
		if (op+1)%250 == 0 {
			h.VerifyIterators()
		}
	}

	// Assert
	h.DrainAndVerifyEvictionOrder(paths)
}

func TestDifferential_CapacityThrashingAndSizeUpdates(t *testing.T) {
	// Arrange
	r := rand.New(rand.NewPCG(7777, 0))
	const (
		numOps        = 5000
		cacheCapacity = 200
	)

	keys := make([]string, 50)
	for i := range len(keys) {
		keys[i] = fmt.Sprintf("thrash_%d", i)
	}

	h := newDifferentialHarness(t, cacheCapacity)

	// Act: Explicitly verify self-eviction when updating entry weight beyond maxSize across all engines.
	h.Put("overflow_key", &diffValue{id: "ovf", size: 20})
	h.Replace("overflow_key", &diffValue{id: "ovf_max", size: math.MaxUint64})
	h.Replace("overflow_key", &diffValue{id: "ovf_miss", size: math.MaxUint64 - 10})

	for op := range numOps {
		k := keys[r.IntN(len(keys))]
		dice := r.IntN(100)

		switch {
		case dice < 40:
			sz := uint64(r.IntN(170) + 10)
			h.Put(k, &diffValue{id: fmt.Sprintf("thrash_v%d", op), size: sz})
		case dice < 60:
			h.Get(k)
		case dice < 75:
			h.Peek(k)
		case dice < 85:
			newSz := uint64(r.IntN(230))
			h.Replace(k, &diffValue{id: fmt.Sprintf("thrash_upd_%d", op), size: newSz})
		case dice < 95:
			h.Delete(k)
		default:
			h.DeletePrefix("thrash_")
		}
		if (op+1)%250 == 0 {
			h.VerifyIterators()
		}
	}

	// Assert
	h.DrainAndVerifyEvictionOrder(keys)
}

func replaceBoundaryExistingEntry(h *differentialHarness, r *rand.Rand, k string, existing *diffValue, op int) {
	h.t.Helper()
	if existing == nil {
		h.Replace(k, &diffValue{id: fmt.Sprintf("noent_%d", op), size: 10})
		return
	}
	switch r.IntN(3) {
	case 0:
		h.Replace(k, &diffValue{id: fmt.Sprintf("upd_%d", op), size: existing.weight()})
	case 1:
		h.Replace(k, &diffValue{id: fmt.Sprintf("grow_%d", op), size: existing.weight() + 5})
	default:
		var shrunk uint64
		if existing.weight() > 5 {
			shrunk = existing.weight() - 5
		}
		h.Replace(k, &diffValue{id: fmt.Sprintf("shrink_%d", op), size: shrunk})
	}
}

func execBoundaryWorkloadStep(h *differentialHarness, r *rand.Rand, adversarialKeys []string, op int, cacheCapacity uint64) {
	h.t.Helper()
	k := adversarialKeys[r.IntN(len(adversarialKeys))]
	dice := r.IntN(100)

	switch {
	case dice < 30:
		var sz uint64
		switch r.IntN(10) {
		case 0:
			sz = 0
		case 1:
			sz = cacheCapacity + 100
		default:
			sz = uint64(r.IntN(100) + 1)
		}
		h.Put(k, &diffValue{id: fmt.Sprintf("adv_%d", op), size: sz})
	case dice < 35:
		h.Put(k, nil)
	case dice < 55:
		h.Get(k)
	case dice < 70:
		h.Peek(k)
	case dice < 80:
		replaceBoundaryExistingEntry(h, r, k, h.Peek(k), op)
	case dice < 88:
		h.Replace(k, &diffValue{id: fmt.Sprintf("rand_sz_%d", op), size: uint64(r.IntN(150))})
	case dice < 94:
		h.Delete(k)
	default:
		prefix := adversarialKeys[r.IntN(len(adversarialKeys))]
		h.DeletePrefix(prefix)
	}
}

func TestDifferential_BoundaryAndEdgeCases(t *testing.T) {
	// Arrange
	r := rand.New(rand.NewPCG(12345, 0))
	const (
		numOps        = 3000
		cacheCapacity = 1000
	)

	adversarialKeys := []string{
		"",
		"a", "b", "c", "/", ".", "~",
		"key\x00with\x00nulls",
		"\x00\x01\x02\x03\x04",
		"📁/documents/報告書_2026.pdf",
		"🚀/starship/alpha",
		"مرحبا/عالم/ملف",
		"latin/café/naïve/résumé.txt",
		strings.Repeat("long_key_segment/", 20),
		"\xff\xfe\xfd\xfc",
	}

	h := newDifferentialHarness(t, cacheCapacity)

	// Act
	for op := range numOps {
		execBoundaryWorkloadStep(h, r, adversarialKeys, op, cacheCapacity)
		if (op+1)%250 == 0 {
			h.VerifyIterators()
		}
	}

	// Assert
	h.DrainAndVerifyEvictionOrder(adversarialKeys)
}

func TestDifferential_ReplaceSelfEvictionPreservesPreviousValue(t *testing.T) {
	// Arrange
	h := newDifferentialHarness(t, 100)
	dv := &diffValue{id: "self_evict", size: 50}
	h.Put("k1", dv)

	// Act: Update k1 to a new value of size 110 (> maxSize 100), triggering self-eviction across all backends.
	h.Replace("k1", &diffValue{id: "self_evict_2", size: 110})

	// Assert: k1 is evicted and original dv.size remains 50.
	require.Nil(t, h.Peek("k1"))
	require.Equal(t, uint64(50), dv.weight())
}

func TestDifferential_PressureAwareAndCompactionParity(t *testing.T) {
	// Arrange
	r := rand.New(rand.NewPCG(20260925, 0))
	const (
		numOps        = 2000
		cacheCapacity = 1000
	)
	pressure := 0.10

	h := newDifferentialHarness(
		t,
		cacheCapacity,
		lru.WithPressureFunc(func() float64 { return pressure }),
		lru.WithCompactionThreshold(0.75),
		lru.WithEvictionThreshold(0.90),
		lru.WithEvictionRetentionRatio(0.50),
	)

	keys := make([]string, 80)
	for i := range keys {
		keys[i] = fmt.Sprintf("bucket_%d/dir_%d/item_%03d", i%4, (i/4)%4, i)
	}

	// Act
	for op := range numOps {
		switch op % 25 {
		case 0:
			pressure = 0.80 // Tier 1 moderate pressure
		case 10:
			pressure = 0.95 // Tier 2 critical pressure
		case 15:
			pressure = 0.10 // Normal pressure
		}

		k := keys[r.IntN(len(keys))]
		dice := r.IntN(100)
		switch {
		case dice < 35:
			sz := uint64(r.IntN(45) + 5)
			h.Put(k, &diffValue{id: fmt.Sprintf("pv_%d", op), size: sz})
		case dice < 55:
			h.Get(k)
		case dice < 68:
			h.Peek(k)
		case dice < 78:
			h.Delete(k)
		case dice < 86:
			newSz := uint64(r.IntN(60))
			h.Replace(k, &diffValue{id: fmt.Sprintf("pu_%d", op), size: newSz})
		case dice < 93:
			h.CompactAll()
		default:
			h.EvaluateMemoryPressureAll()
		}
		if (op+1)%250 == 0 {
			h.VerifyIterators()
		}
	}

	// Assert
	pressure = 0.10
	h.DrainAndVerifyEvictionOrder(keys)
}

func TestDifferential_ReplaceSingleEntryExceedsMaxSizePreservesOtherEntries(t *testing.T) {
	// Arrange
	h := newDifferentialHarness(t, 100)
	h.Put("k1", &diffValue{id: "v1", size: 20})
	h.Put("k2", &diffValue{id: "v2", size: 20})
	h.Put("k3", &diffValue{id: "v3", size: 30})

	// Act: grow k3 from 30 to 110 (> maxSize 100). Only k3 should be evicted.
	h.Replace("k3", &diffValue{id: "v3_big", size: 110})

	// Assert
	assert.Nil(t, h.Peek("k3"), "k3 exceeds maxSize and must be evicted")
	assert.NotNil(t, h.Peek("k1"), "k1 must not be collateral-evicted")
	assert.NotNil(t, h.Peek("k2"), "k2 must not be collateral-evicted")
}

func TestDifferential_PutNearMaxUint64EvictsWithoutOverflow(t *testing.T) {
	// Arrange
	const maxCap = uint64(math.MaxUint64)
	const halfPlus = uint64(math.MaxUint64/2) + 100
	h := newDifferentialHarness(t, maxCap)

	h.Put("k1", &diffValue{id: "v1", size: halfPlus})

	// Act: inserting k2 of size halfPlus would overflow uint64 if added before evicting k1.
	evicted := h.Put("k2", &diffValue{id: "v2", size: halfPlus})

	// Assert
	require.Len(t, evicted, 1)
	assert.Nil(t, h.Peek("k1"))
	assert.NotNil(t, h.Peek("k2"))

	// Subsequent Delete must not underflow currentSize or panic.
	erased := h.Delete("k2")
	require.NotNil(t, erased)
}

func TestDifferential_ReplaceMiddleEntrySelfEvictionAndMaxUint64(t *testing.T) {
	// Arrange 1: k1 (10B, LRU), k2 (20B, mid), k3 (20B, MRU) in maxSize = 50.
	h := newDifferentialHarness(t, 50)
	h.Put("k1", &diffValue{id: "v1", size: 10})
	h.Put("k2", &diffValue{id: "v2", size: 20})
	h.Put("k3", &diffValue{id: "v3", size: 20})

	// Act 1: Grow k2 from 20 to 40. Since k2 (40) + k3 (20) = 60 > 50, k2 cannot fit alongside newer k3.
	h.Replace("k2", &diffValue{id: "v2_grow", size: 40})

	// Assert 1: k2 is self-evicted while older entry k1 (10B) and newer entry k3 (20B) both survive.
	assert.Nil(t, h.Peek("k2"))
	assert.NotNil(t, h.Peek("k1"))
	assert.NotNil(t, h.Peek("k3"))

	// Arrange 2: Near math.MaxUint64, k1 (MaxUint64 - 50) + k2 (50) == MaxUint64.
	maxH := newDifferentialHarness(t, math.MaxUint64)
	maxH.Put("k1", &diffValue{id: "v1", size: math.MaxUint64 - 50})
	maxH.Put("k2", &diffValue{id: "v2", size: 50})

	// Act 2: Grow k2 from 50 to 150. Evicting k1 first prevents uint64 overflow.
	maxH.Replace("k2", &diffValue{id: "v2_grow", size: 150})

	// Assert 2
	assert.Nil(t, maxH.Peek("k1"))
	assert.NotNil(t, maxH.Peek("k2"))
}

func TestDifferential_ReplaceLockstepParity(t *testing.T) {
	// Updating the MRU head when it requires evicting multiple older entries
	h := newDifferentialHarness(t, 100)
	h.Put("k1", &diffValue{id: "v1", size: 10})
	h.Put("k2", &diffValue{id: "v2", size: 20})
	h.Put("k3", &diffValue{id: "v3", size: 30})
	h.Put("k4", &diffValue{id: "v4", size: 30})

	// cache: k1 (10), k2 (20), k3 (30), k4 (30) -> grow k4 to 70
	h.Replace("k4", &diffValue{id: "v4_grow", size: 70})
	assert.Nil(t, h.Peek("k1"))
	assert.Nil(t, h.Peek("k2"))
	assert.NotNil(t, h.Peek("k3"))
	assert.NotNil(t, h.Peek("k4"))

	// Updating the second-most-recent entry (head.next) when head.size + newSize > maxSize (self-evicts)
	h2 := newDifferentialHarness(t, 100)
	h2.Put("k1", &diffValue{id: "v1", size: 10})
	h2.Put("k2", &diffValue{id: "v2", size: 20})
	h2.Put("k3", &diffValue{id: "v3", size: 30}) // head.next
	h2.Put("k4", &diffValue{id: "v4", size: 40}) // head
	h2.Replace("k3", &diffValue{id: "v3_grow", size: 65})
	assert.Nil(t, h2.Peek("k3")) // self-evicted
	assert.NotNil(t, h2.Peek("k1"))
	assert.NotNil(t, h2.Peek("k2"))
	assert.NotNil(t, h2.Peek("k4"))

	// Updating the second-most-recent entry (head.next) when head.size + newSize <= maxSize (evicts older)
	h3 := newDifferentialHarness(t, 100)
	h3.Put("k1", &diffValue{id: "v1", size: 10})
	h3.Put("k2", &diffValue{id: "v2", size: 20})
	h3.Put("k3", &diffValue{id: "v3", size: 30}) // head.next
	h3.Put("k4", &diffValue{id: "v4", size: 30}) // head
	h3.Replace("k3", &diffValue{id: "v3_grow", size: 60})
	assert.Nil(t, h3.Peek("k1"))
	assert.Nil(t, h3.Peek("k2"))
	assert.NotNil(t, h3.Peek("k3"))
	assert.NotNil(t, h3.Peek("k4"))

	// Updating the LRU tail entry when it fits (sizeDelta <= maxSize - currentSize)
	h4 := newDifferentialHarness(t, 100)
	h4.Put("k1", &diffValue{id: "v1", size: 10}) // tail
	h4.Put("k2", &diffValue{id: "v2", size: 50}) // head
	h4.Replace("k1", &diffValue{id: "v1_grow", size: 40})
	assert.NotNil(t, h4.Peek("k1"))
	assert.NotNil(t, h4.Peek("k2"))

	// Updating the LRU tail entry when it self-evicts (sizeDelta > maxSize - currentSize)
	h5 := newDifferentialHarness(t, 100)
	h5.Put("k1", &diffValue{id: "v1", size: 10}) // tail
	h5.Put("k2", &diffValue{id: "v2", size: 80}) // head
	h5.Replace("k1", &diffValue{id: "v1_grow", size: 30})
	assert.Nil(t, h5.Peek("k1"))
	assert.NotNil(t, h5.Peek("k2"))

	// Shrinking an entry's weight in-place frees capacity for subsequent inserts without changing LRU order
	h6 := newDifferentialHarness(t, 100)
	h6.Put("k1", &diffValue{id: "v1", size: 50}) // tail
	h6.Put("k2", &diffValue{id: "v2", size: 50}) // head
	h6.Replace("k1", &diffValue{id: "v1_shrunk", size: 10})
	ev := h6.Put("k3", &diffValue{id: "v3", size: 40})
	assert.Empty(t, ev)
	assert.NotNil(t, h6.Peek("k1"))
	assert.NotNil(t, h6.Peek("k2"))
	assert.NotNil(t, h6.Peek("k3"))
}

func execDefaultWeigherStep(h *differentialHarness, r *rand.Rand, keys []string, op int) {
	h.t.Helper()
	k := keys[r.IntN(len(keys))]
	dice := r.IntN(100)
	switch {
	case dice < 35:
		if r.IntN(10) == 0 {
			h.Put(k, nil) // nil pointer value still weighs 1 under default weigher
		} else {
			h.Put(k, &diffValue{id: fmt.Sprintf("def_%d", op), size: uint64(r.IntN(10000))})
		}
	case dice < 55:
		h.Get(k)
	case dice < 70:
		h.Peek(k)
	case dice < 82:
		h.Replace(k, &diffValue{id: fmt.Sprintf("def_upd_%d", op), size: uint64(r.IntN(10000))})
	case dice < 90:
		h.Delete(k)
	case dice < 95:
		prefix := fmt.Sprintf("ns_%d/dir_%d/", r.IntN(4), r.IntN(5))
		h.DeletePrefix(prefix)
	case dice < 98:
		h.CompactAll()
	default:
		h.EvaluateMemoryPressureAll()
	}
}

func TestDifferential_DefaultWeigherWorkload(t *testing.T) {
	// Arrange: 6 instances (MapCache, RadixCache, ArenaRadixCache x invariants={false,true})
	// configured WITHOUT WithWeigher so every entry has default weight 1.
	r := rand.New(rand.NewPCG(20260930, 0))
	const (
		numOps        = 5000
		cacheCapacity = 50
	)
	pressure := 0.10
	h := newDifferentialHarnessDefaultWeigher(
		t,
		cacheCapacity,
		lru.WithPressureFunc(func() float64 { return pressure }),
		lru.WithCompactionThreshold(0.75),
		lru.WithEvictionThreshold(0.90),
		lru.WithEvictionRetentionRatio(0.50),
	)

	keys := make([]string, 100)
	for i := range keys {
		keys[i] = fmt.Sprintf("ns_%d/dir_%d/key_%03d", i%4, (i/4)%5, i)
	}

	// Act
	for op := range numOps {
		switch op % 40 {
		case 0:
			pressure = 0.80
		case 15:
			pressure = 0.95
		case 20:
			pressure = 0.10
		}

		execDefaultWeigherStep(h, r, keys, op)
		if (op+1)%250 == 0 {
			h.VerifyIterators()
		}
	}

	// Assert
	pressure = 0.10
	h.DrainAndVerifyEvictionOrder(keys)
}

func pickCustomWeigherReplaceSize(h *differentialHarness, r *rand.Rand, k string, cacheCapacity uint64) uint64 {
	h.t.Helper()
	// Exercise all 4 Replace weight transitions:
	// 0: shrink to 0; 1: shrink to smaller positive; 2: same size; 3: grow within capacity; 4: grow > maxSize.
	switch r.IntN(5) {
	case 0:
		return 0
	case 1:
		return uint64(r.IntN(15) + 1)
	case 2:
		if cur := h.Peek(k); cur != nil {
			return cur.size
		}
		return 20
	case 3:
		return uint64(r.IntN(180) + 30)
	default:
		return cacheCapacity + uint64(r.IntN(100)+1)
	}
}

func execCustomWeigherStep(h *differentialHarness, r *rand.Rand, keys []string, op int, cacheCapacity uint64) {
	h.t.Helper()
	k := keys[r.IntN(len(keys))]
	dice := r.IntN(100)
	switch {
	case dice < 35:
		var sz uint64
		switch r.IntN(8) {
		case 0:
			sz = 0
		case 1:
			sz = cacheCapacity + 50
		default:
			sz = uint64(r.IntN(80) + 1)
		}
		h.Put(k, &diffValue{id: fmt.Sprintf("ins_%d", op), size: sz})
	case dice < 50:
		h.Get(k)
	case dice < 60:
		h.Peek(k)
	case dice < 88:
		targetSz := pickCustomWeigherReplaceSize(h, r, k, cacheCapacity)
		h.Replace(k, &diffValue{id: fmt.Sprintf("upd_%d", op), size: targetSz})
	case dice < 95:
		h.Delete(k)
	default:
		prefix := fmt.Sprintf("tree/%02d/", r.IntN(3))
		h.DeletePrefix(prefix)
	}
}

func TestDifferential_CustomWeigherGrowAndShrinkReplace(t *testing.T) {
	// Arrange: Custom key+value weigher exercising shrinking (including to 0), equal, growing, and self-evicting updates.
	r := rand.New(rand.NewPCG(987654321, 0))
	const (
		numOps        = 5000
		cacheCapacity = 300
	)
	h := newDifferentialHarnessWithOpts(
		t,
		cacheCapacity,
		false,
		lru.WithWeigher(func(key string, v *diffValue) uint64 {
			if v == nil || v.size == 0 {
				return 0
			}
			return uint64(len(key)) + v.size
		}),
	)

	keys := make([]string, 60)
	for i := range keys {
		keys[i] = fmt.Sprintf("tree/%02d/branch/%02d/leaf_%02d", i%3, (i/3)%4, i)
	}

	// Act
	for op := range numOps {
		execCustomWeigherStep(h, r, keys, op, cacheCapacity)
		if (op+1)%250 == 0 {
			h.VerifyIterators()
		}
	}

	// Assert
	h.DrainAndVerifyEvictionOrder(keys)
}

type diffEvictEvent struct {
	key    string
	valID  string
	valSz  uint64
	isNil  bool
	reason lru.EvictionReason
}

type callbackInstance struct {
	diffInstance
	valEvents   []diffEvictEvent
	entryEvents []diffEvictEvent
	orderCheck  []string
}

func newDiffEvictEvent(key string, v *diffValue, reason lru.EvictionReason) diffEvictEvent {
	ev := diffEvictEvent{key: key, reason: reason, isNil: v == nil}
	if v != nil {
		ev.valID = v.id
		ev.valSz = v.size
	}
	return ev
}

func setupCallbackParityHarness(t *testing.T, cacheCapacity uint64, pressure *float64) (*differentialHarness, []*callbackInstance) {
	t.Helper()
	configs := []struct {
		name        string
		constructor func(uint64, ...lru.Option) lru.Cache[*diffValue]
	}{
		{"MapCache", lru.NewMapCache[*diffValue]},
		{"RadixCache", lru.NewRadixCache[*diffValue]},
		{"ArenaRadixCache", lru.NewArenaRadixCache[*diffValue]},
	}

	var instances []*callbackInstance
	h := &differentialHarness{
		t:       t,
		maxSize: cacheCapacity,
	}

	for _, cfg := range configs {
		for _, inv := range []bool{false, true} {
			ci := &callbackInstance{}
			c := cfg.constructor(
				cacheCapacity,
				lru.WithInvariantChecking(inv),
				diffWeigher,
				lru.WithPressureFunc(func() float64 { return *pressure }),
				lru.WithCompactionThreshold(0.75),
				lru.WithEvictionThreshold(0.90),
				lru.WithEvictionRetentionRatio(0.50),
				lru.WithOnEvictValue(func(v *diffValue, reason lru.EvictionReason) {
					ci.valEvents = append(ci.valEvents, newDiffEvictEvent("", v, reason))
					ci.orderCheck = append(ci.orderCheck, "V")
				}),
				lru.WithOnEvictEntry(func(k string, v *diffValue, reason lru.EvictionReason) {
					ci.entryEvents = append(ci.entryEvents, newDiffEvictEvent(k, v, reason))
					ci.orderCheck = append(ci.orderCheck, "E")
				}),
			)
			ci.diffInstance = diffInstance{
				name:       cfg.name,
				invariants: inv,
				cache:      c,
			}
			instances = append(instances, ci)
			h.instances = append(h.instances, ci.diffInstance)
		}
	}
	return h, instances
}

func verifyDeletePrefixCallbackParity(t *testing.T, base, ci *callbackInstance, opDesc string) {
	t.Helper()
	var baseDeleted, basePressure []diffEvictEvent
	for _, e := range base.entryEvents {
		if e.reason == lru.EvictionReasonDeleted {
			baseDeleted = append(baseDeleted, e)
		} else {
			basePressure = append(basePressure, e)
		}
	}
	var ciDeleted, ciPressure []diffEvictEvent
	for _, e := range ci.entryEvents {
		if e.reason == lru.EvictionReasonDeleted {
			ciDeleted = append(ciDeleted, e)
		} else {
			ciPressure = append(ciPressure, e)
		}
	}
	require.ElementsMatchf(t, baseDeleted, ciDeleted, "[%s] DeletePrefix Deleted multiset mismatch on %s (inv=%v)", opDesc, ci.name, ci.invariants)
	require.Equalf(t, basePressure, ciPressure, "[%s] DeletePrefix Pressure sequence mismatch on %s (inv=%v)", opDesc, ci.name, ci.invariants)
}

func verifyStepCallbacks(t *testing.T, instances []*callbackInstance, opDesc string, isDeletePrefix bool) {
	t.Helper()
	base := instances[0]
	for idx, ci := range instances {
		require.Lenf(t, ci.valEvents, len(ci.entryEvents), "[%s] valEvents/entryEvents len mismatch on %s (inv=%v)", opDesc, ci.name, ci.invariants)
		require.Lenf(t, ci.orderCheck, 2*len(ci.entryEvents), "[%s] orderCheck len mismatch on %s (inv=%v)", opDesc, ci.name, ci.invariants)
		for j := range ci.entryEvents {
			require.Equalf(t, "V", ci.orderCheck[2*j], "[%s] OnEvictValue must precede OnEvictEntry on %s", opDesc, ci.name)
			require.Equalf(t, "E", ci.orderCheck[2*j+1], "[%s] OnEvictEntry must follow OnEvictValue on %s", opDesc, ci.name)
			expectedValEv := ci.entryEvents[j]
			expectedValEv.key = ""
			require.Equalf(t, expectedValEv, ci.valEvents[j], "[%s] valEvent != entryEvent on %s", opDesc, ci.name)
		}

		if idx > 0 {
			if !isDeletePrefix {
				require.Equalf(t, base.entryEvents, ci.entryEvents, "[%s] entryEvents sequence mismatch on %s (inv=%v)", opDesc, ci.name, ci.invariants)
			} else {
				verifyDeletePrefixCallbackParity(t, base, ci, opDesc)
			}
		}
	}
	for _, ci := range instances {
		ci.valEvents = ci.valEvents[:0]
		ci.entryEvents = ci.entryEvents[:0]
		ci.orderCheck = ci.orderCheck[:0]
	}
}

func pickCallbackPutSize(r *rand.Rand, cacheCapacity uint64) uint64 {
	switch r.IntN(8) {
	case 0:
		return 0
	case 1:
		return cacheCapacity + 20
	default:
		return uint64(r.IntN(80) + 1)
	}
}

func pickCallbackReplaceSize(r *rand.Rand, cacheCapacity uint64) uint64 {
	switch r.IntN(5) {
	case 0:
		return 0
	case 1:
		return uint64(r.IntN(20) + 1)
	case 2:
		return uint64(r.IntN(120) + 20)
	default:
		return cacheCapacity + 20
	}
}

func execCallbackParityStep(h *differentialHarness, r *rand.Rand, keys []string, op int, cacheCapacity uint64) bool {
	h.t.Helper()
	k := keys[r.IntN(len(keys))]
	dice := r.IntN(100)
	switch {
	case dice < 35:
		h.Put(k, &diffValue{id: fmt.Sprintf("p_%d", op), size: pickCallbackPutSize(r, cacheCapacity)})
	case dice < 50:
		h.Get(k)
	case dice < 60:
		h.Peek(k)
	case dice < 80:
		h.Replace(k, &diffValue{id: fmt.Sprintf("r_%d", op), size: pickCallbackReplaceSize(r, cacheCapacity)})
	case dice < 90:
		h.Delete(k)
	case dice < 95:
		if r.IntN(12) == 0 {
			h.DeletePrefix("")
		} else {
			prefix := fmt.Sprintf("svc/%02d/mod/%02d/", r.IntN(4), r.IntN(4))
			h.DeletePrefix(prefix)
		}
		return true
	case dice < 97:
		h.CompactAll()
	default:
		h.EvaluateMemoryPressureAll()
	}
	return false
}

func TestDifferential_EvictionCallbacksParity(t *testing.T) {
	// Arrange: 6 instances (MapCache, RadixCache, ArenaRadixCache x invariants={false,true})
	// configured with both WithOnEvictValue and WithOnEvictEntry under oscillating memory pressure.
	r := rand.New(rand.NewPCG(20261002, 0))
	const (
		numOps        = 6000
		cacheCapacity = 300
	)
	pressure := 0.10
	h, instances := setupCallbackParityHarness(t, cacheCapacity, &pressure)

	keys := make([]string, 64)
	for i := range keys {
		keys[i] = fmt.Sprintf("svc/%02d/mod/%02d/item_%02d", i%4, (i/4)%4, i)
	}
	keys = append(keys, "")

	var reasonTotals [4]int

	// Act
	for op := range numOps {
		switch op % 45 {
		case 0:
			pressure = 0.80
		case 15:
			pressure = 0.95
		case 22:
			pressure = 0.10
		}

		isDeletePrefix := execCallbackParityStep(h, r, keys, op, cacheCapacity)

		if (op+1)%250 == 0 {
			h.VerifyIterators()
		}
		for _, e := range instances[0].entryEvents {
			if int(e.reason) < len(reasonTotals) {
				reasonTotals[e.reason]++
			}
		}
		verifyStepCallbacks(t, instances, fmt.Sprintf("op=%d", op), isDeletePrefix)
	}

	// Assert: every single EvictionReason (Capacity, Pressure, Deleted, Replaced) was exercised and verified
	assert.Positive(t, reasonTotals[lru.EvictionReasonCapacity], "EvictionReasonCapacity should be exercised")
	assert.Positive(t, reasonTotals[lru.EvictionReasonPressure], "EvictionReasonPressure should be exercised")
	assert.Positive(t, reasonTotals[lru.EvictionReasonDeleted], "EvictionReasonDeleted should be exercised")
	assert.Positive(t, reasonTotals[lru.EvictionReasonReplaced], "EvictionReasonReplaced should be exercised")

	pressure = 0.10
	h.DrainAndVerifyEvictionOrder(keys)
}

func TestDifferential_IteratorsParity(t *testing.T) {
	// Arrange
	pressure := 0.10
	h := newDifferentialHarness(
		t,
		100,
		lru.WithPressureFunc(func() float64 { return pressure }),
		lru.WithCompactionThreshold(0.75),
		lru.WithEvictionThreshold(0.90),
		lru.WithEvictionRetentionRatio(0.50),
	)

	// 1. Empty cache state: All, Keys, Values yield nothing; early break is a no-op.
	h.VerifyIterators()
	for _, inst := range h.instances {
		require.Nil(t, slices.Collect(inst.cache.Keys()))
		require.Nil(t, slices.Collect(inst.cache.Values()))
	}

	// 2. Single-entry states: empty root key "" and nil *diffValue.
	h.Put("", &diffValue{id: "root_val", size: 10})
	h.VerifyIterators()
	require.Equal(t, []string{""}, slices.Collect(h.instances[0].cache.Keys()))

	h.Replace("", nil)
	h.VerifyIterators()
	require.Equal(t, []*diffValue{nil}, slices.Collect(h.instances[0].cache.Values()))

	h.Delete("")
	h.VerifyIterators()
	require.Empty(t, slices.Collect(h.instances[0].cache.Keys()))

	// 3. Multi-entry hierarchical keys with Get, Peek, Replace, Delete, DeletePrefix, Compact, and EvaluateMemoryPressure.
	allKeys := []string{
		"",
		"dir/a/file1",
		"dir/a/file2",
		"dir/b/sub/file3",
		"dir/b/sub/deep/leaf/file4",
		"other/item",
	}
	for i, k := range allKeys {
		h.Put(k, &diffValue{id: fmt.Sprintf("v_%d", i), size: 10})
		h.VerifyIterators()
	}

	// Expected MRU-to-LRU order after sequential Put: reverse of allKeys.
	expectedAfterPut := slices.Clone(allKeys)
	slices.Reverse(expectedAfterPut)
	require.Equal(t, expectedAfterPut, slices.Collect(h.instances[0].cache.Keys()))

	// Peek does not alter recency order.
	h.Peek("dir/a/file1")
	h.Peek("")
	h.VerifyIterators()
	require.Equal(t, expectedAfterPut, slices.Collect(h.instances[0].cache.Keys()))

	// Get promotes accessed entries to MRU head.
	h.Get("dir/a/file1")
	h.Get("")
	h.VerifyIterators()
	require.Equal(t, []string{
		"",
		"dir/a/file1",
		"other/item",
		"dir/b/sub/deep/leaf/file4",
		"dir/b/sub/file3",
		"dir/a/file2",
	}, slices.Collect(h.instances[0].cache.Keys()))

	// Replace in-place updates value/size without altering recency order.
	h.Replace("other/item", &diffValue{id: "v_other_updated", size: 15})
	h.VerifyIterators()
	require.Equal(t, []string{
		"",
		"dir/a/file1",
		"other/item",
		"dir/b/sub/deep/leaf/file4",
		"dir/b/sub/file3",
		"dir/a/file2",
	}, slices.Collect(h.instances[0].cache.Keys()))

	// Replace with size > maxSize self-evicts only the target entry.
	h.Replace("dir/b/sub/file3", &diffValue{id: "too_big", size: 200})
	h.VerifyIterators()
	require.Equal(t, []string{
		"",
		"dir/a/file1",
		"other/item",
		"dir/b/sub/deep/leaf/file4",
		"dir/a/file2",
	}, slices.Collect(h.instances[0].cache.Keys()))

	// Delete removes specific key.
	h.Delete("")
	h.VerifyIterators()
	require.Equal(t, []string{
		"dir/a/file1",
		"other/item",
		"dir/b/sub/deep/leaf/file4",
		"dir/a/file2",
	}, slices.Collect(h.instances[0].cache.Keys()))

	// DeletePrefix removes "dir/a/" subtree while preserving relative MRU-to-LRU order of survivors.
	h.DeletePrefix("dir/a/")
	h.VerifyIterators()
	require.Equal(t, []string{
		"other/item",
		"dir/b/sub/deep/leaf/file4",
	}, slices.Collect(h.instances[0].cache.Keys()))

	// Repopulate and exercise Compact() and EvaluateMemoryPressure().
	h.Put("dir/c/item1", &diffValue{id: "c1", size: 20})
	h.Put("dir/c/item2", &diffValue{id: "c2", size: 20})
	for _, inst := range h.instances {
		inst.cache.(lru.PressureAwareCache[*diffValue]).Compact()
	}
	h.VerifyIterators()

	// Tier 2 critical pressure sheds from LRU tail until <= 50 bytes.
	pressure = 0.95
	for _, inst := range h.instances {
		_ = inst.cache.(lru.PressureAwareCache[*diffValue]).EvaluateMemoryPressure()
	}
	pressure = 0.10
	h.VerifyIterators()

	// 4. Verify DrainAndVerifyEvictionOrder (including reverse Values() == eviction order).
	h.DrainAndVerifyEvictionOrder(append(allKeys, "dir/c/item1", "dir/c/item2"))
}

func TestDifferential_StatsFullLifecycleParity(t *testing.T) {
	// Arrange
	pressure := 0.10
	h := newDifferentialHarness(
		t,
		100,
		lru.WithPressureFunc(func() float64 { return pressure }),
		lru.WithCompactionThreshold(0.75),
		lru.WithEvictionThreshold(0.90),
		lru.WithEvictionRetentionRatio(0.50),
	)

	// 1. Initial empty state
	h.VerifyStatsParity("initial")
	st := h.instances[0].cache.Stats()
	assert.Equal(t, uint64(100), st.MaxSize)
	assert.Zero(t, st.CurrentSize)
	assert.Zero(t, st.Len)
	assert.Zero(t, st.ZeroSizeCount)

	// 2. Put new entries (including a zero-weight entry)
	h.Put("dir/a", &diffValue{id: "a", size: 20})
	h.Put("dir/b", &diffValue{id: "b0", size: 0})
	h.Put("dir/c", &diffValue{id: "c", size: 30})
	h.VerifyStatsParity("after_initial_puts")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(3), st.PutInserted)
	assert.Equal(t, 3, st.Len)
	assert.Equal(t, 1, st.ZeroSizeCount)
	assert.Equal(t, uint64(50), st.CurrentSize)

	// 3. Put updates (zero -> non-zero -> zero weight transitions)
	h.Put("dir/b", &diffValue{id: "b10", size: 10})
	h.VerifyStatsParity("after_put_update_nonzero")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(1), st.PutUpdated)
	assert.Zero(t, st.ZeroSizeCount)
	assert.Equal(t, uint64(60), st.CurrentSize)
	assert.Equal(t, uint64(1), st.EvictionsReplaced)
	assert.Zero(t, st.EvictedWeightReplaced)

	h.Put("dir/b", &diffValue{id: "b0_again", size: 0})
	h.VerifyStatsParity("after_put_update_zero")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(2), st.PutUpdated)
	assert.Equal(t, 1, st.ZeroSizeCount)
	assert.Equal(t, uint64(50), st.CurrentSize)
	assert.Equal(t, uint64(2), st.EvictionsReplaced)
	assert.Equal(t, uint64(10), st.EvictedWeightReplaced)

	// 4. Put rejected oversized (> maxSize)
	h.Put("oversized", &diffValue{id: "big", size: 101})
	h.VerifyStatsParity("after_put_rejected_oversized")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(1), st.PutRejectedOversized)
	assert.Equal(t, 3, st.Len)

	// 5. Put triggering capacity eviction (evicts LRU "dir/a" of size 20)
	h.Put("dir/d", &diffValue{id: "d", size: 60})
	h.VerifyStatsParity("after_put_capacity_eviction")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(4), st.PutInserted)
	assert.Equal(t, uint64(1), st.EvictionsCapacity)
	assert.Equal(t, uint64(20), st.EvictedWeightCapacity)
	assert.Equal(t, uint64(90), st.CurrentSize)
	assert.Equal(t, 3, st.Len)

	// 6. Get and Peek hits and misses
	h.Get("dir/c")
	h.Get("missing")
	h.Peek("dir/d")
	h.Peek("missing")
	h.VerifyStatsParity("after_get_peek")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(1), st.GetHits)
	assert.Equal(t, uint64(1), st.GetMisses)
	assert.Equal(t, uint64(1), st.PeekHits)
	assert.Equal(t, uint64(1), st.PeekMisses)

	// 7. Replace: not found, shrink, grow with older eviction, self-eviction (> maxSize and !canFit)
	h.Replace("missing", &diffValue{id: "m", size: 10})
	h.Replace("dir/d", &diffValue{id: "d50", size: 50})
	h.Replace("dir/c", &diffValue{id: "c60", size: 60}) // evicts older "dir/b" (0) and "dir/d" (50)
	h.Replace("dir/c", &diffValue{id: "c150", size: 150})
	h.VerifyStatsParity("after_replace_self_evict_max")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(1), st.ReplaceNotFound)
	assert.Equal(t, uint64(2), st.ReplaceUpdated)
	assert.Equal(t, uint64(1), st.ReplaceSelfEvicted)
	assert.Zero(t, st.Len)
	assert.Zero(t, st.CurrentSize)

	// Replace !canFit self-eviction (LRU entry grows and cannot fit alongside newer entry)
	h.Put("k1", &diffValue{id: "k1", size: 40})
	h.Put("k2", &diffValue{id: "k2", size: 40})
	h.Replace("k1", &diffValue{id: "k1_grow", size: 70})
	h.VerifyStatsParity("after_replace_self_evict_canfit")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(2), st.ReplaceSelfEvicted)
	assert.Equal(t, 1, st.Len)
	assert.Equal(t, uint64(40), st.CurrentSize)

	// 8. Delete hit and miss, then DeletePrefix
	h.Delete("missing")
	h.Delete("k2")
	h.Put("p/1", &diffValue{id: "p1", size: 10})
	h.Put("p/2", &diffValue{id: "p2", size: 15})
	h.Put("q/1", &diffValue{id: "q1", size: 20})
	h.DeletePrefix("p/")
	h.DeletePrefix("nonexistent/")
	h.VerifyStatsParity("after_delete_and_prefix")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(1), st.DeleteNotFound)
	assert.Equal(t, uint64(1), st.DeleteDeleted)
	assert.Equal(t, uint64(2), st.DeletePrefixExecuted)
	assert.Equal(t, uint64(3), st.EvictionsDeleted)
	assert.Equal(t, uint64(65), st.EvictedWeightDeleted)

	// 9. Explicit Compact() on dirty state followed by clean no-op Compact()
	for _, inst := range h.instances {
		inst.cache.(lru.PressureAwareCache[*diffValue]).Compact()
	}
	h.VerifyFullCompactionStatsParity("after_explicit_compact_dirty")
	assert.Equal(t, uint64(1), h.instances[0].cache.Stats().CompactionsExplicit)
	assert.Zero(t, h.instances[0].cache.Stats().DeletedSinceCompact)

	for _, inst := range h.instances {
		inst.cache.(lru.PressureAwareCache[*diffValue]).Compact()
	}
	h.VerifyFullCompactionStatsParity("after_explicit_compact_clean_noop")
	assert.Equal(t, uint64(1), h.instances[0].cache.Stats().CompactionsExplicit)

	// 10. EvaluateMemoryPressure: Tier 1 compaction and Tier 2 explicit shed + compaction
	h.Put("m/1", &diffValue{id: "m1", size: 30})
	h.Put("m/2", &diffValue{id: "m2", size: 20})
	h.Put("m/3", &diffValue{id: "m3", size: 20})
	h.Delete("m/3") // all backends now have deletion slack and CurrentSize == 70 ("q/1"=20, "m/1"=30, "m/2"=20)
	assert.Equal(t, 1, h.instances[0].cache.Stats().DeletedSinceCompact)
	assert.Equal(t, 4, h.instances[0].cache.Stats().PeakEntryLen)

	pressure = 0.80
	for _, inst := range h.instances {
		ev := inst.cache.(lru.PressureAwareCache[*diffValue]).EvaluateMemoryPressure()
		require.Empty(t, ev)
	}
	h.VerifyFullCompactionStatsParity("after_tier1_pressure_eval")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(1), st.CompactionsPressureTier1)
	assert.InDelta(t, 0.80, st.MemoryPressure, 1e-9)

	pressure = 0.95
	for _, inst := range h.instances {
		ev := inst.cache.(lru.PressureAwareCache[*diffValue]).EvaluateMemoryPressure()
		require.Len(t, ev, 1)
	}
	h.VerifyFullCompactionStatsParity("after_tier2_pressure_eval")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(1), st.PressureShedsExplicit)
	assert.Equal(t, uint64(1), st.CompactionsPressureTier2)
	assert.Equal(t, uint64(1), st.EvictionsPressure)
	assert.Equal(t, uint64(20), st.EvictedWeightPressure)
	assert.InDelta(t, 0.95, st.MemoryPressure, 1e-9)

	// 11. Inline Tier 2 pressure shedding during Put (inserting 15 brings CurrentSize from 50 to 65 > 50,
	// shedding "m/1" of size 30 so post-shed CurrentSize == 35 < sizeBefore 50, triggering inline Tier 2 compaction!)
	h.Put("m/4", &diffValue{id: "m4", size: 15})
	h.VerifyFullCompactionStatsParity("after_inline_tier2_shed")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, uint64(1), st.PressureShedsInline)
	assert.Equal(t, uint64(2), st.CompactionsPressureTier2)
	assert.Equal(t, uint64(2), st.EvictionsPressure)
	assert.Equal(t, uint64(50), st.EvictedWeightPressure)

	// 12. Auto-slack compaction on callback-free DeletePrefix("") fast path when > 64 entries are removed
	pressure = 0.10
	for _, inst := range h.instances {
		_ = inst.cache.(lru.PressureAwareCache[*diffValue]).EvaluateMemoryPressure()
	}
	h.DeletePrefix("")
	for _, inst := range h.instances {
		inst.cache.(lru.PressureAwareCache[*diffValue]).Compact()
	}
	baseAutoSlack := h.instances[0].cache.Stats().CompactionsAutoSlack
	for i := range 70 {
		h.Put(fmt.Sprintf("slack/item_%03d", i), &diffValue{id: "s", size: 1})
	}
	h.DeletePrefix("")
	h.VerifyFullCompactionStatsParity("after_delete_prefix_all_auto_slack")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, baseAutoSlack+1, st.CompactionsAutoSlack)
	assert.Zero(t, st.Len)
	assert.Zero(t, st.CurrentSize)

	// 13. Auto-slack compaction on DeletePrefix("") when peakEntryLen <= 8 and len(nodes) < 64,
	// crossing deletedSinceCompact >= 64 via the deleted live entries.
	h.Put("anchor/1", &diffValue{id: "a1", size: 1})
	h.Put("anchor/2", &diffValue{id: "a2", size: 1})
	h.Put("anchor/3", &diffValue{id: "a3", size: 1})
	h.Put("anchor/4", &diffValue{id: "a4", size: 1})
	for range 60 {
		h.Put("churn/k", &diffValue{id: "ck", size: 1})
		h.Delete("churn/k")
	}
	h.Put("tail/1", &diffValue{id: "t1", size: 1})
	h.Put("tail/2", &diffValue{id: "t2", size: 1})
	h.Put("tail/3", &diffValue{id: "t3", size: 1})
	h.VerifyFullCompactionStatsParity("before_delete_prefix_all_small_peak")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, 7, st.PeakEntryLen)
	assert.Equal(t, 60, st.DeletedSinceCompact)
	baseAutoSlack = st.CompactionsAutoSlack

	h.DeletePrefix("")
	h.VerifyFullCompactionStatsParity("after_delete_prefix_all_small_peak")
	st = h.instances[0].cache.Stats()
	assert.Equal(t, baseAutoSlack+1, st.CompactionsAutoSlack)
	assert.Zero(t, st.Len)
	assert.Zero(t, st.DeletedSinceCompact)
	assert.Zero(t, st.PeakEntryLen)
}

func newEvictRecordingHarness(t *testing.T, maxSize uint64, valEvents, entryEvents *[]diffEvictEvent) *differentialHarness {
	t.Helper()
	return newDifferentialHarness(
		t,
		maxSize,
		lru.WithOnEvictValue(func(v *diffValue, reason lru.EvictionReason) {
			*valEvents = append(*valEvents, newDiffEvictEvent("", v, reason))
		}),
		lru.WithOnEvictEntry(func(k string, v *diffValue, reason lru.EvictionReason) {
			*entryEvents = append(*entryEvents, newDiffEvictEvent(k, v, reason))
		}),
	)
}

func testAll256SingleByteKeys(t *testing.T) {
	// Arrange
	var valEvents []diffEvictEvent
	var entryEvents []diffEvictEvent
	h := newEvictRecordingHarness(t, 3000, &valEvents, &entryEvents)

	var raw [256]byte
	for i := range 256 {
		raw[i] = byte(i)
	}
	backing := string(raw[:])
	keys := make([]string, 256)
	for i := range 256 {
		keys[i] = backing[i : i+1]
	}
	highByteKeys := []string{"\x80", "\xaf", "\xff"}

	// Act
	for i, k := range keys {
		evicted := h.Put(k, &diffValue{id: fmt.Sprintf("init_%02x", i), size: 10})
		require.Empty(t, evicted)
	}
	for _, k := range highByteKeys {
		evicted := h.Put(k, &diffValue{id: fmt.Sprintf("put_%02x", k[0]), size: 10})
		require.Empty(t, evicted)
	}
	for _, k := range highByteKeys {
		h.Replace(k, &diffValue{id: fmt.Sprintf("rep_%02x", k[0]), size: 10})
	}

	var gotGet [256]*diffValue
	var gotPeek [256]*diffValue
	for i, k := range keys {
		gotGet[i] = h.Get(k)
		gotPeek[i] = h.Peek(k)
	}
	h.VerifyIterators()

	del80 := h.Delete("\x80")
	delAF := h.Delete("\xaf")
	h.DeletePrefix("\xff")
	miss80 := h.Get("\x80")
	missAF := h.Peek("\xaf")
	missFF := h.Get("\xff")

	// Assert
	for i := range 256 {
		require.NotNil(t, gotGet[i], "Get must hit for byte 0x%02x", i)
		require.NotNil(t, gotPeek[i], "Peek must hit for byte 0x%02x", i)
		expectedID := fmt.Sprintf("init_%02x", i)
		if i == 0x80 || i == 0xaf || i == 0xff {
			expectedID = fmt.Sprintf("rep_%02x", i)
		}
		assert.Equal(t, expectedID, gotGet[i].id)
		assert.Equal(t, expectedID, gotPeek[i].id)
	}
	require.NotNil(t, del80)
	assert.Equal(t, "rep_80", del80.id)
	require.NotNil(t, delAF)
	assert.Equal(t, "rep_af", delAF.id)
	assert.Nil(t, miss80)
	assert.Nil(t, missAF)
	assert.Nil(t, missFF)

	h.VerifyIterators()
	h.VerifyStatsParity("All256SingleByteKeys")
	st := h.instances[0].cache.Stats()
	assert.Equal(t, 253, st.Len)
	assert.Equal(t, uint64(2530), st.CurrentSize)
	assert.Equal(t, uint64(256), st.PutInserted)
	assert.Equal(t, uint64(3), st.PutUpdated)
	assert.Equal(t, uint64(3), st.ReplaceUpdated)
	assert.Equal(t, uint64(6), st.EvictionsReplaced)
	assert.Equal(t, uint64(2), st.DeleteDeleted)
	assert.Equal(t, uint64(1), st.DeletePrefixExecuted)
	assert.Equal(t, uint64(3), st.EvictionsDeleted)

	numInstances := len(h.instances)
	require.Len(t, valEvents, 9*numInstances)
	require.Len(t, entryEvents, 9*numInstances)
	for idx, ev := range entryEvents {
		expectedVal := ev
		expectedVal.key = ""
		assert.Equal(t, expectedVal, valEvents[idx])
	}
}

func testMultiByteUTF8AndHighByteRadixPrefixSplits(t *testing.T) {
	// Arrange
	var valEvents []diffEvictEvent
	var entryEvents []diffEvictEvent
	h := newEvictRecordingHarness(t, 160, &valEvents, &entryEvents)

	// Keys ordered to exercise all 4 insertNode clonePrefix call sites on 1-byte segments >= 0x80:
	// 1. "dir\xaf" followed by "dir" -> splits existing child with 1-byte suffix oldPrefix[lcp:] == "\xaf"
	// 2. "dir\x80", "dir\xff" -> inserts 1-byte child leaves search == "\x80", "\xff" under "dir"
	// 3. "\x80alpha", "\x80beta" -> splits 1-byte shared prefix oldPrefix[:lcp] == "\x80"
	// 4. Multi-byte UTF-8 continuation-byte splits: "café", "cafè", "cafê", "cafë", "é", "è", "naïve", "naïf", "🚀", "🛸"
	initialKeys := []string{
		"dir\xaf",
		"dir",
		"dir\x80",
		"dir\xff",
		"\x80alpha",
		"\x80beta",
		"café",
		"cafè",
		"cafê",
		"cafë",
		"é",
		"è",
		"naïve",
		"naïf",
		"🚀",
		"🛸",
	}

	// Act
	for i, k := range initialKeys {
		evicted := h.Put(k, &diffValue{id: fmt.Sprintf("v_%d", i), size: 10})
		require.Empty(t, evicted)
	}

	for _, k := range initialKeys {
		require.NotNil(t, h.Peek(k))
		require.NotNil(t, h.Get(k))
	}
	h.Replace("dir\xaf", &diffValue{id: "v_dir_af_rep", size: 10})
	h.Replace("café", &diffValue{id: "v_cafe_rep", size: 10})
	h.VerifyIterators()

	// Trigger capacity eviction of the 2 oldest LRU keys ("dir\xaf" and "dir") by inserting a 20-byte entry.
	valEvents = nil
	entryEvents = nil
	evictedCap := h.Put("overflow_trigger", &diffValue{id: "v_overflow", size: 20})

	capEntryEvents := slices.Clone(entryEvents)
	valEvents = nil
	entryEvents = nil

	// DeletePrefix("caf") removes "café", "cafè", "cafê", "cafë" and reconstructs their UTF-8 keys for WithOnEvictEntry.
	h.DeletePrefix("caf")
	prefixEntryEvents := slices.Clone(entryEvents)
	valEvents = nil
	entryEvents = nil

	// Delete individual keys to exercise upward path compression (compressPathUpwards) on 1-byte high-bit segments.
	delRocket := h.Delete("🚀")
	delAlpha := h.Delete("\x80alpha")
	delDir80 := h.Delete("dir\x80")
	delNaive := h.Delete("naïve")
	singleDeleteEvents := slices.Clone(entryEvents)

	// Compact all instances (rebuilding ArenaRadixCache nodeMap via hashNodeKey on split/compressed high-bit prefixes).
	h.CompactAll()

	// Assert
	require.Len(t, evictedCap, 2)
	assert.Equal(t, "v_dir_af_rep", evictedCap[0].id)
	assert.Equal(t, "v_1", evictedCap[1].id)

	numInstances := len(h.instances)
	require.Len(t, capEntryEvents, 2*numInstances)
	for i := range numInstances {
		instEvents := capEntryEvents[i*2 : (i+1)*2]
		assert.Equal(t, []diffEvictEvent{
			{key: "dir\xaf", valID: "v_dir_af_rep", valSz: 10, reason: lru.EvictionReasonCapacity},
			{key: "dir", valID: "v_1", valSz: 10, reason: lru.EvictionReasonCapacity},
		}, instEvents)
	}

	require.Len(t, prefixEntryEvents, 4*numInstances)
	for i := range numInstances {
		instEvents := prefixEntryEvents[i*4 : (i+1)*4]
		assert.ElementsMatch(t, []diffEvictEvent{
			{key: "café", valID: "v_cafe_rep", valSz: 10, reason: lru.EvictionReasonDeleted},
			{key: "cafè", valID: "v_7", valSz: 10, reason: lru.EvictionReasonDeleted},
			{key: "cafê", valID: "v_8", valSz: 10, reason: lru.EvictionReasonDeleted},
			{key: "cafë", valID: "v_9", valSz: 10, reason: lru.EvictionReasonDeleted},
		}, instEvents)
	}

	require.NotNil(t, delRocket)
	require.NotNil(t, delAlpha)
	require.NotNil(t, delDir80)
	require.NotNil(t, delNaive)
	require.Len(t, singleDeleteEvents, 4*numInstances)

	survivingKeys := []string{"dir\xff", "\x80beta", "é", "è", "naïf", "🛸", "overflow_trigger"}
	for _, k := range survivingKeys {
		assert.NotNil(t, h.Peek(k), "expected surviving key %q to be present on Peek", k)
		assert.NotNil(t, h.Get(k), "expected surviving key %q to be present on Get", k)
	}

	removedKeys := []string{"dir\xaf", "dir", "dir\x80", "\x80alpha", "café", "cafè", "cafê", "cafë", "naïve", "🚀"}
	for _, k := range removedKeys {
		assert.Nil(t, h.Peek(k), "expected removed key %q to miss on Peek", k)
		assert.Nil(t, h.Get(k), "expected removed key %q to miss on Get", k)
	}

	h.VerifyIterators()
	h.VerifyFullCompactionStatsParity("MultiByteUTF8AndHighByteRadixPrefixSplits")
	st := h.instances[0].cache.Stats()
	assert.Equal(t, len(survivingKeys), st.Len)
	assert.Equal(t, uint64(80), st.CurrentSize)
	assert.Equal(t, uint64(1), st.CompactionsExplicit)
	assert.Zero(t, st.DeletedSinceCompact)
}

func TestDifferential_NonASCIISingleByteKeysAndUTF8PrefixSplits(t *testing.T) {
	t.Run("All256SingleByteKeys", testAll256SingleByteKeys)
	t.Run("MultiByteUTF8AndHighByteRadixPrefixSplits", testMultiByteUTF8AndHighByteRadixPrefixSplits)
}

func runBinaryKeysDifferentialTest(t *testing.T) {
	t.Helper()
	type evictEvent struct {
		key    string
		val    int
		reason lru.EvictionReason
	}

	var mapEvents, radixEvents, arenaEvents []evictEvent
	var pressureBits atomic.Uint64
	setPressure := func(p float64) {
		pressureBits.Store(math.Float64bits(p))
	}
	setPressure(0.10)

	weighFn := func(_ string, v int) uint64 {
		if v < 0 {
			return 0
		}
		return uint64(v)
	}

	makeOpts := func(backend lru.Backend, dest *[]evictEvent) []lru.Option {
		return []lru.Option{
			lru.WithBackend(backend),
			lru.WithInvariantChecking(true),
			lru.WithWeigher(weighFn),
			lru.WithPressureFunc(func() float64 {
				return math.Float64frombits(pressureBits.Load())
			}),
			lru.WithCompactionThreshold(0.75),
			lru.WithEvictionThreshold(0.90),
			lru.WithEvictionRetentionRatio(0.50),
			lru.WithOnEvictEntry(func(k string, v int, r lru.EvictionReason) {
				*dest = append(*dest, evictEvent{key: k, val: v, reason: r})
			}),
		}
	}

	const maxCap = uint64(600)
	mapC := lru.New[int](maxCap, makeOpts(lru.BackendMap, &mapEvents)...).(lru.PressureAwareCache[int])
	radixC := lru.New[int](maxCap, makeOpts(lru.BackendRadix, &radixEvents)...).(lru.PressureAwareCache[int])
	arenaC := lru.New[int](maxCap, makeOpts(lru.BackendArenaRadix, &arenaEvents)...).(lru.PressureAwareCache[int])

	assertParity := func(step string) {
		t.Helper()
		var mapKV, radixKV, arenaKV []string
		for k, v := range mapC.All() {
			mapKV = append(mapKV, fmt.Sprintf("%x=%d", k, v))
		}
		for k, v := range radixC.All() {
			radixKV = append(radixKV, fmt.Sprintf("%x=%d", k, v))
		}
		for k, v := range arenaC.All() {
			arenaKV = append(arenaKV, fmt.Sprintf("%x=%d", k, v))
		}
		require.Equal(t, mapKV, radixKV, "Map vs Radix All() mismatch at %s", step)
		require.Equal(t, mapKV, arenaKV, "Map vs Arena All() mismatch at %s", step)

		ms := mapC.Stats()
		rs := radixC.Stats()
		as := arenaC.Stats()
		require.Equal(t, ms.Len, rs.Len, "Len mismatch at %s", step)
		require.Equal(t, ms.Len, as.Len, "Len mismatch at %s", step)
		require.Equal(t, ms.CurrentSize, rs.CurrentSize, "CurrentSize mismatch at %s", step)
		require.Equal(t, ms.CurrentSize, as.CurrentSize, "CurrentSize mismatch at %s", step)
		require.Equal(t, ms.ZeroSizeCount, rs.ZeroSizeCount, "ZeroSizeCount mismatch at %s", step)
		require.Equal(t, ms.ZeroSizeCount, as.ZeroSizeCount, "ZeroSizeCount mismatch at %s", step)
		require.Equal(t, ms.GetHits, rs.GetHits)
		require.Equal(t, ms.GetHits, as.GetHits)
		require.Equal(t, ms.GetMisses, rs.GetMisses)
		require.Equal(t, ms.GetMisses, as.GetMisses)
		require.Equal(t, ms.PeekHits, rs.PeekHits)
		require.Equal(t, ms.PeekHits, as.PeekHits)
		require.Equal(t, ms.PeekMisses, rs.PeekMisses)
		require.Equal(t, ms.PeekMisses, as.PeekMisses)
		require.Equal(t, ms.EvictionsCapacity, rs.EvictionsCapacity)
		require.Equal(t, ms.EvictionsCapacity, as.EvictionsCapacity)
		require.Equal(t, ms.EvictionsPressure, rs.EvictionsPressure)
		require.Equal(t, ms.EvictionsPressure, as.EvictionsPressure)
		require.Equal(t, ms.EvictionsDeleted, rs.EvictionsDeleted)
		require.Equal(t, ms.EvictionsDeleted, as.EvictionsDeleted)
		require.Equal(t, ms.EvictionsReplaced, rs.EvictionsReplaced)
		require.Equal(t, ms.EvictionsReplaced, as.EvictionsReplaced)
		require.ElementsMatch(t, mapEvents, radixEvents, "Map vs Radix eviction multiset mismatch at %s", step)
		require.ElementsMatch(t, mapEvents, arenaEvents, "Map vs Arena eviction multiset mismatch at %s", step)
	}

	putAll := func(k string, v int) {
		evM, errM := mapC.Put(k, v)
		evR, errR := radixC.Put(k, v)
		evA, errA := arenaC.Put(k, v)
		require.Equal(t, errM, errR)
		require.Equal(t, errM, errA)
		require.Equal(t, evM, evR)
		require.Equal(t, evM, evA)
	}

	// 1. Insert empty key, interior null bytes, invalid UTF-8, and all 256 single-byte keys.
	specialKeys := []string{
		"",
		"\x00",
		"\x00\x00",
		"a\x00b\xffc",
		"\xfe\xff\x80\x81",
		"\xff\x00\xff",
	}
	for i, k := range specialKeys {
		putAll(k, (i%5)+1)
	}
	for b := range 256 {
		putAll(string([]byte{byte(b)}), (b%4)+1)
	}
	assertParity("after-256-single-byte-keys")

	// 2. Insert an 80-level deep prefix chain (exceeding the [64] stack buffer in ArenaRadixCache hashNodeKeyLarge).
	for depth := 1; depth <= 80; depth++ {
		k := strings.Repeat("x", depth)
		val := (depth % 7) + 1
		if depth%10 == 0 {
			val = -1 // weight 0
		}
		putAll(k, val)
	}
	assertParity("after-depth-80-chain")

	// 3. Interleaved Get, Peek, Replace (grow, shrink, zero-weight, !canFit self-evict, >maxSize self-evict).
	probeKeys := []string{"", "\x00", "a\x00b\xffc", strings.Repeat("x", 65), strings.Repeat("x", 80), "missing_key"}
	for _, k := range probeKeys {
		vM, okM := mapC.Get(k)
		vR, okR := radixC.Get(k)
		vA, okA := arenaC.Get(k)
		require.Equal(t, okM, okR)
		require.Equal(t, okM, okA)
		require.Equal(t, vM, vR)
		require.Equal(t, vM, vA)

		pM, pokM := mapC.Peek(k)
		pR, pokR := radixC.Peek(k)
		pA, pokA := arenaC.Peek(k)
		require.Equal(t, pokM, pokR)
		require.Equal(t, pokM, pokA)
		require.Equal(t, pM, pR)
		require.Equal(t, pM, pA)
	}
	assertParity("after-get-peek-probes")

	k65 := strings.Repeat("x", 65)
	putAll(k65, 5)
	// Replace grow, shrink, zero-weight, and >maxSize self-eviction.
	for _, newVal := range []int{12, 3, -1, int(maxCap) + 50} {
		errM := mapC.Replace(k65, newVal)
		errR := radixC.Replace(k65, newVal)
		errA := arenaC.Replace(k65, newVal)
		require.Equal(t, errM, errR)
		require.Equal(t, errM, errA)
		assertParity(fmt.Sprintf("after-replace-%d", newVal))
	}

	// 4. DeletePrefix at depth 65, mid-edge split prefix, and non-matching prefix.
	for _, pfx := range []string{strings.Repeat("x", 65), "a\x00", "nonexistent_prefix_"} {
		mapC.DeletePrefix(pfx)
		radixC.DeletePrefix(pfx)
		arenaC.DeletePrefix(pfx)
		assertParity("after-delete-prefix-" + fmt.Sprintf("%x", pfx))
	}

	// 5. Tier 1 Compaction and Tier 2 Pressure Shedding.
	setPressure(0.80)
	require.Empty(t, mapC.EvaluateMemoryPressure())
	require.Empty(t, radixC.EvaluateMemoryPressure())
	require.Empty(t, arenaC.EvaluateMemoryPressure())
	assertParity("after-tier1-pressure")

	setPressure(0.95)
	evM := mapC.EvaluateMemoryPressure()
	evR := radixC.EvaluateMemoryPressure()
	evA := arenaC.EvaluateMemoryPressure()
	require.Equal(t, evM, evR)
	require.Equal(t, evM, evA)
	assertParity("after-tier2-pressure")

	// 6. Explicit Compact and full clear via DeletePrefix("").
	mapC.Compact()
	radixC.Compact()
	arenaC.Compact()
	assertParity("after-explicit-compact")

	mapC.DeletePrefix("")
	radixC.DeletePrefix("")
	arenaC.DeletePrefix("")
	assertParity("after-delete-prefix-empty")
}

func TestDifferential_BinaryUTF8AndZeroWeightStorm(t *testing.T) {
	t.Run("BinaryKeys_HighBit_NullBytes_UTF8_And_SingleByteChain_Depth80", runBinaryKeysDifferentialTest)

	t.Run("ZeroWeightStorm_MixedWithWeightedEntries_And_PressureShedding", func(t *testing.T) {
		// Arrange
		var pressureBits atomic.Uint64
		setPressure := func(p float64) {
			pressureBits.Store(math.Float64bits(p))
		}
		setPressure(0.10)

		weighFn := func(_ string, v int) uint64 {
			if v <= 0 {
				return 0
			}
			return uint64(v)
		}

		makeCache := func(b lru.Backend) lru.PressureAwareCache[int] {
			return lru.New[int](500,
				lru.WithBackend(b),
				lru.WithInvariantChecking(true),
				lru.WithWeigher(weighFn),
				lru.WithPressureFunc(func() float64 {
					return math.Float64frombits(pressureBits.Load())
				}),
				lru.WithCompactionThreshold(0.75),
				lru.WithEvictionThreshold(0.90),
				lru.WithEvictionRetentionRatio(0.50),
			).(lru.PressureAwareCache[int])
		}

		mapC := makeCache(lru.BackendMap)
		radixC := makeCache(lru.BackendRadix)
		arenaC := makeCache(lru.BackendArenaRadix)

		// Act: Insert 200 zero-weight entries interleaved with 50 weighted entries (weight=10, total=500).
		for i := range 250 {
			var k string
			var v int
			if i%5 == 0 {
				k = fmt.Sprintf("weighted/g%02d/k%03d", i%10, i)
				v = 10
			} else {
				k = fmt.Sprintf("zero/g%02d/k%03d", i%10, i)
				v = 0
			}
			_, errM := mapC.Put(k, v)
			_, errR := radixC.Put(k, v)
			_, errA := arenaC.Put(k, v)
			require.NoError(t, errM)
			require.NoError(t, errR)
			require.NoError(t, errA)
		}

		require.Equal(t, 250, mapC.Stats().Len)
		require.Equal(t, 200, mapC.Stats().ZeroSizeCount)
		require.Equal(t, uint64(500), mapC.Stats().CurrentSize)
		require.Equal(t, mapC.Stats().ZeroSizeCount, radixC.Stats().ZeroSizeCount)
		require.Equal(t, mapC.Stats().ZeroSizeCount, arenaC.Stats().ZeroSizeCount)

		// Transition weights via Replace: 0 -> 10, 10 -> 0, and >maxSize self-eviction.
		for _, c := range []lru.PressureAwareCache[int]{mapC, radixC, arenaC} {
			require.NoError(t, c.Replace("weighted/g00/k000", 0))
			require.NoError(t, c.Replace("zero/g01/k001", 10))
			require.NoError(t, c.Replace("weighted/g05/k005", 600)) // self-evicts
		}
		require.Equal(t, mapC.Stats().ZeroSizeCount, radixC.Stats().ZeroSizeCount)
		require.Equal(t, mapC.Stats().ZeroSizeCount, arenaC.Stats().ZeroSizeCount)
		require.Equal(t, mapC.Stats().CurrentSize, radixC.Stats().CurrentSize)
		require.Equal(t, mapC.Stats().CurrentSize, arenaC.Stats().CurrentSize)

		// Trigger Tier 2 pressure shedding (50% retention).
		setPressure(0.95)
		evM := mapC.EvaluateMemoryPressure()
		evR := radixC.EvaluateMemoryPressure()
		evA := arenaC.EvaluateMemoryPressure()

		// Assert
		require.Equal(t, evM, evR)
		require.Equal(t, evM, evA)
		require.LessOrEqual(t, mapC.Stats().CurrentSize, uint64(250))
		require.LessOrEqual(t, mapC.Stats().ZeroSizeCount, 100)
		require.Equal(t, mapC.Stats().ZeroSizeCount, arenaC.Stats().ZeroSizeCount)
	})

	t.Run("DeletePrefixEmpty_vs_NonEmpty_PressureSamplingAndCallbackOrderCharacterization", func(t *testing.T) {
		// Arrange
		recordOrder := func(b lru.Backend, prefix string) ([]string, lru.Stats) {
			var evictedKeys []string
			pressure := 0.10
			c := lru.New[int](100,
				lru.WithBackend(b),
				lru.WithPressureFunc(func() float64 { return pressure }),
				lru.WithOnEvictEntry(func(k string, _ int, r lru.EvictionReason) {
					if r == lru.EvictionReasonDeleted {
						evictedKeys = append(evictedKeys, k)
					}
				}),
			)
			// Insert in order p/c, p/a, p/b so MRU-to-LRU is [p/b, p/a, p/c]
			// while lexicographical DFS order is [p/a, p/b, p/c].
			_, _ = c.Put("p/c", 1)
			_, _ = c.Put("p/a", 2)
			_, _ = c.Put("p/b", 3)

			pressure = 0.85
			c.DeletePrefix(prefix)
			return evictedKeys, c.Stats()
		}

		// Act: When prefix == "", all 3 backends iterate head -> tail (MRU-to-LRU: p/b, p/a, p/c).
		mapEmptyKeys, mapEmptyStats := recordOrder(lru.BackendMap, "")
		radixEmptyKeys, radixEmptyStats := recordOrder(lru.BackendRadix, "")
		arenaEmptyKeys, arenaEmptyStats := recordOrder(lru.BackendArenaRadix, "")

		// Assert
		assert.Equal(t, []string{"p/b", "p/a", "p/c"}, mapEmptyKeys)
		assert.Equal(t, []string{"p/b", "p/a", "p/c"}, arenaEmptyKeys)
		assert.Equal(t, []string{"p/b", "p/a", "p/c"}, radixEmptyKeys)

		// DeletePrefix("") samples PressureFunc via lockWithPressure, updating MemoryPressure to 0.85.
		assert.InDelta(t, 0.85, mapEmptyStats.MemoryPressure, 1e-9)
		assert.InDelta(t, 0.85, radixEmptyStats.MemoryPressure, 1e-9)
		assert.InDelta(t, 0.85, arenaEmptyStats.MemoryPressure, 1e-9)

		// When prefix == "p/":
		// RadixCache and ArenaRadixCache both traverse in lexicographical DFS order (p/a, p/b, p/c),
		// and all 3 backends sample PressureFunc (updating MemoryPressure to 0.85).
		_, mapPfxStats := recordOrder(lru.BackendMap, "p/")
		radixPfxKeys, radixPfxStats := recordOrder(lru.BackendRadix, "p/")
		arenaPfxKeys, arenaPfxStats := recordOrder(lru.BackendArenaRadix, "p/")

		assert.Equal(t, []string{"p/a", "p/b", "p/c"}, radixPfxKeys)
		assert.Equal(t, []string{"p/a", "p/b", "p/c"}, arenaPfxKeys)
		assert.InDelta(t, 0.85, mapPfxStats.MemoryPressure, 1e-9)
		assert.InDelta(t, 0.85, radixPfxStats.MemoryPressure, 1e-9)
		assert.InDelta(t, 0.85, arenaPfxStats.MemoryPressure, 1e-9)
	})

	t.Run("ArenaNodeSlack_vs_EntrySlack_CompactionDivergenceCharacterization", func(t *testing.T) {
		// Arrange: Construct a workload where intermediate routing nodes are split and freed.
		// Under Tier 1 pressure (0.80), ArenaRadixCache.shouldAutoCompactLocked checks
		// node-level free-list slack (freeCount*4 >= len(nodes)), whereas MapCache and
		// RadixCache check entry-level shrinkage ((peakEntryLen-len)*4 >= peakEntryLen).
		pressure := 0.10
		makeOpts := func(b lru.Backend) []lru.Option {
			return []lru.Option{
				lru.WithBackend(b),
				lru.WithPressureFunc(func() float64 { return pressure }),
				lru.WithCompactionThreshold(0.75),
				lru.WithEvictionThreshold(0.90),
			}
		}
		mapC := lru.New[int](1000, makeOpts(lru.BackendMap)...)
		radixC := lru.New[int](1000, makeOpts(lru.BackendRadix)...)
		arenaC := lru.New[int](1000, makeOpts(lru.BackendArenaRadix)...)

		// Populate 32 entries: 16 pairs of sibling keys under distinct prefixes
		// (32 leaf nodes + 16 routing nodes + 1 root = 49 arena nodes).
		for i := range 16 {
			k1 := fmt.Sprintf("branch_%03d/leaf_a", i)
			k2 := fmt.Sprintf("branch_%03d/leaf_b", i)
			for _, c := range []lru.Cache[int]{mapC, radixC, arenaC} {
				_, _ = c.Put(k1, i)
				_, _ = c.Put(k2, i)
			}
		}

		// Act: Raise pressure to Tier 1 (0.80) and delete 1 leaf from 7 branches.
		// Entry shrinkage is only 7/32 = 21.875% (< 25%), so MapCache and RadixCache do NOT compact.
		// However, each deleted leaf in ArenaRadixCache also collapses its single-child routing node
		// via compressPathUpwards, freeing 2 arena nodes per delete (14 freed nodes / 49 total >= 25%)!
		pressure = 0.80
		for i := range 7 {
			k1 := fmt.Sprintf("branch_%03d/leaf_a", i)
			for _, c := range []lru.Cache[int]{mapC, radixC, arenaC} {
				_, _ = c.Delete(k1)
			}
		}

		// Assert
		assert.Equal(t, uint64(0), mapC.Stats().CompactionsPressureTier1)
		assert.Equal(t, uint64(0), radixC.Stats().CompactionsPressureTier1)
		assert.Equal(t, uint64(1), arenaC.Stats().CompactionsPressureTier1)

		// Despite compaction counter divergence, key-value and LRU ordering remain 100% identical.
		require.Equal(t, slices.Collect(mapC.Keys()), slices.Collect(radixC.Keys()))
		require.Equal(t, slices.Collect(mapC.Keys()), slices.Collect(arenaC.Keys()))
	})
}

func makeZeroWatermarkParityCaches(pressure *float64, retention float64) [3]lru.PressureAwareCache[int] {
	backends := [3]lru.Backend{lru.BackendMap, lru.BackendRadix, lru.BackendArenaRadix}
	var caches [3]lru.PressureAwareCache[int]
	for i, b := range backends {
		caches[i] = lru.New[int](1000,
			lru.WithBackend(b),
			lru.WithInvariantChecking(true),
			lru.WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
			lru.WithPressureFunc(func() float64 { return *pressure }),
			lru.WithCompactionThreshold(0.75),
			lru.WithEvictionThreshold(0.90),
			lru.WithEvictionRetentionRatio(retention),
		).(lru.PressureAwareCache[int])
	}
	return caches
}

func assertZeroWatermarkParity(t *testing.T, caches [3]lru.PressureAwareCache[int], evictions [3][]int) {
	t.Helper()
	baseKeys := slices.Collect(caches[0].Keys())
	baseStats := caches[0].Stats()
	for i := 1; i < len(caches); i++ {
		require.Equal(t, evictions[0], evictions[i])
		require.Equal(t, baseKeys, slices.Collect(caches[i].Keys()))
		st := caches[i].Stats()
		assert.Equal(t, baseStats.Len, st.Len)
		assert.Equal(t, baseStats.ZeroSizeCount, st.ZeroSizeCount)
		assert.Equal(t, baseStats.CurrentSize, st.CurrentSize)
		assert.Equal(t, baseStats.EvictionsPressure, st.EvictionsPressure)
	}
}

func testZeroWatermarkTriggerA(t *testing.T) {
	t.Helper()
	pressure := 0.10
	caches := makeZeroWatermarkParityCaches(&pressure, 0.50)

	// 4 weighted entries (40B <= 500B target) + 32 zero-weight sibling pairs (16 distinct branches).
	for i := range 4 {
		k := fmt.Sprintf("%d", i)
		for _, c := range caches {
			_, err := c.Put(k, 10)
			require.NoError(t, err)
		}
	}
	for i := range 16 {
		ka := fmt.Sprintf("%c/a", 'a'+i)
		kb := fmt.Sprintf("%c/b", 'a'+i)
		for _, c := range caches {
			_, err := c.Put(ka, 0)
			require.NoError(t, err)
			_, err = c.Put(kb, 0)
			require.NoError(t, err)
		}
	}

	// Tier 2 shed: 36 -> 20 entries (4 weighted + 16 zero-weight across 8 branches),
	// setting lastReclaimedLen = 18, lastReclaimedZeroCount = 16.
	pressure = 0.95
	var initEv [3][]int
	for i, c := range caches {
		initEv[i] = c.EvaluateMemoryPressure()
	}
	assertZeroWatermarkParity(t, caches, initEv)
	require.Equal(t, 20, caches[0].Stats().Len)
	require.Equal(t, 16, caches[0].Stats().ZeroSizeCount)
	require.Equal(t, uint64(1), caches[0].Stats().CompactionsPressureTier2)
	require.Zero(t, caches[1].Stats().CompactionsPressureTier2)
	require.Equal(t, uint64(1), caches[2].Stats().CompactionsPressureTier2)

	// Delete 4 zero-weight leaves from 4 distinct surviving branches (20% entry shrink < 25%,
	// so MapCache/RadixCache do not auto-compact, while ArenaRadixCache frees 8/29 nodes >= 25%
	// and auto-compacts). All backends must clamp lastReclaimedLen to 16 on zero-weight Delete.
	for i := 8; i < 12; i++ {
		k := fmt.Sprintf("%c/a", 'a'+i)
		for _, c := range caches {
			_, ok := c.Delete(k)
			require.True(t, ok)
		}
	}
	assert.Equal(t, uint64(1), caches[0].Stats().CompactionsPressureTier2)
	assert.Zero(t, caches[1].Stats().CompactionsPressureTier2)
	assert.Equal(t, uint64(2), caches[2].Stats().CompactionsPressureTier2,
		"ArenaRadixCache should auto-compact from freed routing nodes on zero-weight deletes")

	// Subsequent zero-weight Puts + Tier 2 evaluation must shed identically across all 3 backends.
	for _, k := range []string{"new_z1", "new_z2"} {
		var putEv [3][]int
		for i, c := range caches {
			var err error
			putEv[i], err = c.Put(k, 0)
			require.NoError(t, err)
		}
		assertZeroWatermarkParity(t, caches, putEv)
	}
	var postEv [3][]int
	for i, c := range caches {
		postEv[i] = c.EvaluateMemoryPressure()
	}
	assertZeroWatermarkParity(t, caches, postEv)
	assert.Equal(t, 16, caches[0].Stats().Len)
	assert.Equal(t, 12, caches[0].Stats().ZeroSizeCount)
}

func testZeroWatermarkTriggerB(t *testing.T) {
	t.Helper()
	pressure := 0.10
	caches := makeZeroWatermarkParityCaches(&pressure, 0.50)

	// 4 weighted entries + 24 zero-weight entries, with the MRU zero-weight key > 64 KiB.
	for i := range 4 {
		k := fmt.Sprintf("w_%02d", i)
		for _, c := range caches {
			_, err := c.Put(k, 10)
			require.NoError(t, err)
		}
	}
	bigZeroKey := "big/" + strings.Repeat("k", 70*1024)
	for i := range 23 {
		k := fmt.Sprintf("z_%02d", i)
		for _, c := range caches {
			_, err := c.Put(k, 0)
			require.NoError(t, err)
		}
	}
	for _, c := range caches {
		_, err := c.Put(bigZeroKey, 0)
		require.NoError(t, err)
	}

	// Tier 2 shed: 28 -> 16 entries (4 weighted + 12 zero-weight including bigZeroKey),
	// setting lastReclaimedLen = 14, lastReclaimedZeroCount = 12.
	pressure = 0.95
	var initEv [3][]int
	for i, c := range caches {
		initEv[i] = c.EvaluateMemoryPressure()
	}
	assertZeroWatermarkParity(t, caches, initEv)
	require.Equal(t, 16, caches[0].Stats().Len)

	// Delete 3 zero-weight entries including bigZeroKey (18.75% entry shrink < 25%,
	// while ArenaRadixCache triggers hasInlinePrefixArenaSlackLocked() auto-compaction).
	for _, k := range []string{"z_12", "z_13", bigZeroKey} {
		for _, c := range caches {
			_, ok := c.Delete(k)
			require.True(t, ok)
		}
	}
	assert.Equal(t, uint64(1), caches[0].Stats().CompactionsPressureTier2)
	assert.Zero(t, caches[1].Stats().CompactionsPressureTier2)
	assert.Equal(t, uint64(2), caches[2].Stats().CompactionsPressureTier2,
		"ArenaRadixCache should auto-compact from hasInlinePrefixArenaSlackLocked on >64 KiB key delete")

	// Inserting a new zero-weight entry + Tier 2 shed must remain identical across all 3 backends.
	var putEv [3][]int
	for i, c := range caches {
		var err error
		putEv[i], err = c.Put("new_after_big", 0)
		require.NoError(t, err)
	}
	assertZeroWatermarkParity(t, caches, putEv)

	var postEv [3][]int
	for i, c := range caches {
		postEv[i] = c.EvaluateMemoryPressure()
	}
	assertZeroWatermarkParity(t, caches, postEv)
	assert.Equal(t, 13, caches[0].Stats().Len)
	assert.Equal(t, 9, caches[0].Stats().ZeroSizeCount)
}

func makeCompactInvariancePair(b lru.Backend, pressure *float64, retention float64) (lru.PressureAwareCache[int], lru.PressureAwareCache[int]) {
	opts := []lru.Option{
		lru.WithBackend(b),
		lru.WithInvariantChecking(true),
		lru.WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
		lru.WithPressureFunc(func() float64 { return *pressure }),
		lru.WithCompactionThreshold(0.75),
		lru.WithEvictionThreshold(0.90),
		lru.WithEvictionRetentionRatio(retention),
	}
	return lru.New[int](1000, opts...).(lru.PressureAwareCache[int]),
		lru.New[int](1000, opts...).(lru.PressureAwareCache[int])
}

func testZeroWatermarkCompactPartialDeletes(t *testing.T, b lru.Backend) {
	t.Helper()
	pressure := 0.10
	withCompact, withoutCompact := makeCompactInvariancePair(b, &pressure, 0.50)
	for i := range 4 {
		k := fmt.Sprintf("w_%02d", i)
		_, _ = withCompact.Put(k, 10)
		_, _ = withoutCompact.Put(k, 10)
	}
	for i := range 24 {
		k := fmt.Sprintf("z_%02d", i)
		_, _ = withCompact.Put(k, 0)
		_, _ = withoutCompact.Put(k, 0)
	}
	pressure = 0.95
	require.Equal(t, withCompact.EvaluateMemoryPressure(), withoutCompact.EvaluateMemoryPressure())

	for _, k := range []string{"z_12", "z_13", "z_14"} {
		_, ok1 := withCompact.Delete(k)
		_, ok2 := withoutCompact.Delete(k)
		require.True(t, ok1)
		require.True(t, ok2)
	}
	withCompact.Compact()

	for _, k := range []string{"new_z1", "new_z2"} {
		ev1, err1 := withCompact.Put(k, 0)
		ev2, err2 := withoutCompact.Put(k, 0)
		require.NoError(t, err1)
		require.NoError(t, err2)
		assert.Equal(t, ev1, ev2)
	}
	assert.Equal(t, withCompact.EvaluateMemoryPressure(), withoutCompact.EvaluateMemoryPressure())
	assert.Equal(t, slices.Collect(withCompact.Keys()), slices.Collect(withoutCompact.Keys()))
	assert.Equal(t, withCompact.Stats().EvictionsPressure, withoutCompact.Stats().EvictionsPressure)
}

func testZeroWatermarkDrainReset(t *testing.T, b lru.Backend) {
	t.Helper()
	pressure := 0.10
	drainedCompact, drainedNoCompact := makeCompactInvariancePair(b, &pressure, 0.50)
	for i := range 10 {
		k := fmt.Sprintf("w_%02d", i)
		_, _ = drainedCompact.Put(k, 10)
		_, _ = drainedNoCompact.Put(k, 10)
	}
	for i := range 14 {
		k := fmt.Sprintf("z_%02d", i)
		_, _ = drainedCompact.Put(k, 0)
		_, _ = drainedNoCompact.Put(k, 0)
	}
	pressure = 0.95
	require.Equal(t, drainedCompact.EvaluateMemoryPressure(), drainedNoCompact.EvaluateMemoryPressure())
	require.Equal(t, 7, drainedCompact.Stats().ZeroSizeCount)

	// Delete 6 of the 7 surviving zero-weight entries, then Replace the last one 0 -> 10.
	for i := 7; i < 13; i++ {
		k := fmt.Sprintf("z_%02d", i)
		_, ok1 := drainedCompact.Delete(k)
		_, ok2 := drainedNoCompact.Delete(k)
		require.True(t, ok1)
		require.True(t, ok2)
	}
	require.NoError(t, drainedCompact.Replace("z_13", 10))
	require.NoError(t, drainedNoCompact.Replace("z_13", 10))
	require.Zero(t, drainedCompact.Stats().ZeroSizeCount)
	require.Zero(t, drainedNoCompact.Stats().ZeroSizeCount)

	drainedCompact.Compact()

	// Re-populate 2 zero-weight entries under sustained Tier 2 pressure and verify shedding.
	for _, k := range []string{"fresh_z0", "fresh_z1"} {
		ev1, err1 := drainedCompact.Put(k, 0)
		ev2, err2 := drainedNoCompact.Put(k, 0)
		require.NoError(t, err1)
		require.NoError(t, err2)
		assert.Equal(t, ev1, ev2)
	}
	evEval1 := drainedCompact.EvaluateMemoryPressure()
	evEval2 := drainedNoCompact.EvaluateMemoryPressure()
	assert.Equal(t, evEval1, evEval2)
	assert.Equal(t, 1, drainedCompact.Stats().ZeroSizeCount,
		"newly inserted zero-weight entries must shed to retention ratio after zeroSizeCount hit 0")
	assert.Equal(t, 1, drainedNoCompact.Stats().ZeroSizeCount)
	assert.Equal(t, slices.Collect(drainedCompact.Keys()), slices.Collect(drainedNoCompact.Keys()))
}

func TestDifferential_ZeroWeightWatermarkParityAndCompactInvariance(t *testing.T) {
	t.Run("TriggerA_RoutingNodeSlackAutoCompactParity", testZeroWatermarkTriggerA)
	t.Run("TriggerB_LargeKeyPrefixArenaSlackParity", testZeroWatermarkTriggerB)
	t.Run("TriggerC_LosslessCompactInvarianceAndZeroCountDrainReset", func(t *testing.T) {
		for _, b := range []lru.Backend{lru.BackendMap, lru.BackendRadix, lru.BackendArenaRadix} {
			t.Run(b.String(), func(t *testing.T) {
				testZeroWatermarkCompactPartialDeletes(t, b)
				testZeroWatermarkDrainReset(t, b)
			})
		}
	})
}

func makePressureParityCache(b lru.Backend, maxSize uint64, pressure *float64, retention float64) lru.PressureAwareCache[int] {
	return lru.New[int](maxSize,
		lru.WithBackend(b),
		lru.WithInvariantChecking(true),
		lru.WithWeigher(func(_ string, v int) uint64 { return uint64(v) }),
		lru.WithPressureFunc(func() float64 { return *pressure }),
		lru.WithCompactionThreshold(0.75),
		lru.WithEvictionThreshold(0.90),
		lru.WithEvictionRetentionRatio(retention),
	).(lru.PressureAwareCache[int])
}

func seedPureZeroAtMaxSizeUnderTier2(t *testing.T, c lru.PressureAwareCache[int], maxSize uint64, pressure *float64, retention float64) {
	t.Helper()
	*pressure = 0.10
	// Seed maxSize zero-weight entries first, then extraWeighted weighted entries (no evictions),
	// promote the zero-weight entries so the weighted entries sit at the LRU tail, then insert
	// extraWeighted more zero-weight entries (each evicting one weighted tail) so zeroSizeCount
	// reaches preZeroCount > maxSize with CurrentSize == 0. Tier 2 EvaluateMemoryPressure() then
	// sheds down to exactly zeroSizeCount == maxSize with lastReclaimedZeroCount == maxSize.
	preZeroCount := int(math.Ceil(float64(maxSize) / retention))
	for int(float64(preZeroCount)*retention) < int(maxSize) {
		preZeroCount++
	}
	extraWeighted := preZeroCount - int(maxSize)
	for i := range int(maxSize) {
		_, err := c.Put(fmt.Sprintf("z_%d", i), 0)
		require.NoError(t, err)
	}
	for i := range extraWeighted {
		_, err := c.Put(fmt.Sprintf("w_%d", i), 1)
		require.NoError(t, err)
	}
	for i := range int(maxSize) {
		_, ok := c.Get(fmt.Sprintf("z_%d", i))
		require.True(t, ok)
	}
	for i := int(maxSize); i < preZeroCount; i++ {
		_, err := c.Put(fmt.Sprintf("z_%d", i), 0)
		require.NoError(t, err)
	}
	require.Equal(t, preZeroCount, c.Stats().ZeroSizeCount)
	require.Zero(t, c.Stats().CurrentSize)

	*pressure = 0.95
	ev := c.EvaluateMemoryPressure()
	require.Len(t, ev, preZeroCount-int(maxSize))
	require.Equal(t, int(maxSize), c.Stats().Len)
	require.Equal(t, int(maxSize), c.Stats().ZeroSizeCount)
}

func testReplaceVsPutZeroWeightShrinkParity(t *testing.T, b lru.Backend, maxSize uint64) {
	t.Helper()
	pressure := 0.10
	putCache := makePressureParityCache(b, maxSize, &pressure, 0.50)
	replaceCache := makePressureParityCache(b, maxSize, &pressure, 0.50)

	seedPureZeroAtMaxSizeUnderTier2(t, putCache, maxSize, &pressure, 0.50)
	seedPureZeroAtMaxSizeUnderTier2(t, replaceCache, maxSize, &pressure, 0.50)

	_, err := putCache.Put("mru", 1)
	require.NoError(t, err)
	_, err = replaceCache.Put("mru", 1)
	require.NoError(t, err)

	putPressBefore := putCache.Stats().EvictionsPressure
	repPressBefore := replaceCache.Stats().EvictionsPressure
	require.Equal(t, putPressBefore, repPressBefore)

	_, err = putCache.Put("mru", 0)
	require.NoError(t, err)
	require.NoError(t, replaceCache.Replace("mru", 0))

	assert.Equal(t, putPressBefore, putCache.Stats().EvictionsPressure, "Put(mru, 0) must not trigger spurious pressure eviction")
	assert.Equal(t, repPressBefore, replaceCache.Stats().EvictionsPressure, "Replace(mru, 0) must not trigger spurious pressure eviction")
	assert.Equal(t, int(maxSize), putCache.Stats().Len)
	assert.Equal(t, int(maxSize), replaceCache.Stats().Len)
	assert.Equal(t, int(maxSize), putCache.Stats().ZeroSizeCount)
	assert.Equal(t, int(maxSize), replaceCache.Stats().ZeroSizeCount)
	assert.Equal(t, slices.Collect(putCache.Keys()), slices.Collect(replaceCache.Keys()))

	// Follow-up EvaluateMemoryPressure must remain idempotent (especially at maxSize=1 where mru was protected during Replace).
	assert.Empty(t, putCache.EvaluateMemoryPressure())
	assert.Empty(t, replaceCache.EvaluateMemoryPressure())
	assert.Equal(t, putPressBefore, putCache.Stats().EvictionsPressure)
	assert.Equal(t, repPressBefore, replaceCache.Stats().EvictionsPressure)
	assert.Equal(t, int(maxSize), replaceCache.Stats().Len)
	assert.Equal(t, slices.Collect(putCache.Keys()), slices.Collect(replaceCache.Keys()))
}

func TestDifferential_ReplaceVsPutZeroWeightShrinkParityUnderPressure(t *testing.T) {
	for _, b := range []lru.Backend{lru.BackendMap, lru.BackendRadix, lru.BackendArenaRadix} {
		t.Run(b.String(), func(t *testing.T) {
			t.Run("MaxSize10", func(t *testing.T) {
				testReplaceVsPutZeroWeightShrinkParity(t, b, 10)
			})
			t.Run("MaxSize1", func(t *testing.T) {
				testReplaceVsPutZeroWeightShrinkParity(t, b, 1)
			})
		})
	}
}

func testZeroWeightNewKeySteadyState(t *testing.T, b lru.Backend, maxSize uint64, retention float64) {
	t.Helper()
	pressure := 0.10
	c := makePressureParityCache(b, maxSize, &pressure, retention)
	seedPureZeroAtMaxSizeUnderTier2(t, c, maxSize, &pressure, retention)

	stBefore := c.Stats()
	const churnPuts = 25
	for i := range churnPuts {
		ev, err := c.Put(fmt.Sprintf("steady_%d", i), 0)
		require.NoError(t, err)
		assert.Len(t, ev, 1, "steady-state Put(newKey, 0) must evict 1-in/1-out")
	}

	stAfter := c.Stats()
	assert.Equal(t, stBefore.EvictionsCapacity+churnPuts, stAfter.EvictionsCapacity)
	assert.Equal(t, stBefore.EvictionsPressure, stAfter.EvictionsPressure,
		"steady-state Put(newKey, 0) must not trigger spurious pressure evictions")
	assert.Equal(t, int(maxSize), stAfter.Len)
	assert.Equal(t, int(maxSize), stAfter.ZeroSizeCount)
	assert.Empty(t, c.EvaluateMemoryPressure())
}

func testZeroWeightNewKeyMixedCacheWatermarks(t *testing.T, b lru.Backend) {
	t.Helper()
	pressure := 0.10
	c := makePressureParityCache(b, 10, &pressure, 0.90)

	// Build L=14, Z=12, currentSize=2: seed 4 weighted + 12 zero-weight (evicts w0, w1),
	// then promote w2, w3 to MRU so z0..z11 are at the LRU tail.
	for i := range 4 {
		_, err := c.Put(fmt.Sprintf("w%d", i), 1)
		require.NoError(t, err)
	}
	for i := range 12 {
		_, err := c.Put(fmt.Sprintf("z%d", i), 0)
		require.NoError(t, err)
	}
	for _, k := range []string{"w2", "w3"} {
		_, ok := c.Get(k)
		require.True(t, ok)
	}
	require.Equal(t, 14, c.Stats().Len)
	require.Equal(t, 12, c.Stats().ZeroSizeCount)
	require.Equal(t, uint64(2), c.Stats().CurrentSize)

	// Tier 2 shed at ret=0.90: targetLen=12, targetZeroCount=10 -> sheds z0, z1;
	// leaves L=12, Z=10, currentSize=2, lastReclaimedZeroCount=10, lastReclaimedLen=12.
	pressure = 0.95
	ev := c.EvaluateMemoryPressure()
	require.Len(t, ev, 2)
	require.Equal(t, 12, c.Stats().Len)
	require.Equal(t, 10, c.Stats().ZeroSizeCount)

	// Case 1: LRU tail is zero-weight (z2). Put(newKey, 0) must preserve both watermarks (0 spurious pressure evictions).
	pressBefore := c.Stats().EvictionsPressure
	evZero, err := c.Put("z_new_zero_tail", 0)
	require.NoError(t, err)
	assert.Len(t, evZero, 1)
	assert.Equal(t, pressBefore, c.Stats().EvictionsPressure,
		"evicting only zero-weight entry on Put(newKey, 0) must preserve lastReclaimedLen and lastReclaimedZeroCount")
	assert.Equal(t, 12, c.Stats().Len)
	assert.Equal(t, 10, c.Stats().ZeroSizeCount)
	assert.Equal(t, uint64(2), c.Stats().CurrentSize)
	assert.Empty(t, c.EvaluateMemoryPressure())

	// Case 2: Move w2 (weighted) to the LRU tail by touching every other entry.
	for _, k := range []string{"w3", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z_new_zero_tail"} {
		_, ok := c.Get(k)
		require.True(t, ok)
	}
	evWeighted, err := c.Put("z_evict_weighted_tail", 0)
	require.NoError(t, err)
	// Capacity eviction removes w2 (size 1 -> evictedWeighted=true -> lastReclaimedLen resets to 0),
	// Z rises to 11 (> lastReclaimedZeroCount 10) and L=12 (> targetLen 10), so Tier 2 sheds 1 zero-weight entry.
	assert.Len(t, evWeighted, 2)
	assert.Equal(t, pressBefore+1, c.Stats().EvictionsPressure,
		"evicting a weighted entry on Put(newKey, 0) must reset lastReclaimedLen so Tier 2 sheds excess zero-weight entry")
	assert.Equal(t, 11, c.Stats().Len)
	assert.Equal(t, 10, c.Stats().ZeroSizeCount)
	assert.Equal(t, uint64(1), c.Stats().CurrentSize)
}

func testZeroWeightNewKeyMaxSizeOneWithChurnCompact(t *testing.T, b lru.Backend) {
	t.Helper()
	pressure := 0.10
	c := makePressureParityCache(b, 1, &pressure, 0.50)
	seedPureZeroAtMaxSizeUnderTier2(t, c, 1, &pressure, 0.50)

	pressBefore := c.Stats().EvictionsPressure
	// Exceed minChurnCompactDeletes (64) to trigger clearEmpty*StateLocked -> resetWatermarks().
	const churnPuts = 100
	for i := range churnPuts {
		ev, err := c.Put(fmt.Sprintf("k_%d", i), 0)
		require.NoError(t, err)
		require.Len(t, ev, 1, "maxSize=1 Put(newKey, 0) #%d must evict 1-in/1-out", i)
	}

	st := c.Stats()
	assert.Equal(t, pressBefore, st.EvictionsPressure,
		"maxSize=1 Put(newKey, 0) with churn compaction must not trigger spurious pressure evictions")
	assert.GreaterOrEqual(t, st.CompactionsPressureTier2, uint64(1),
		"churn deletes should trigger empty pre-put Tier 2 compaction")
	assert.Equal(t, 1, st.Len)
	assert.Equal(t, 1, st.ZeroSizeCount)
	assert.Empty(t, c.EvaluateMemoryPressure())
	assert.Equal(t, 1, c.Stats().Len)
}

func TestDifferential_ZeroWeightNewKeyPutWatermarksUnderPressure(t *testing.T) {
	for _, b := range []lru.Backend{lru.BackendMap, lru.BackendRadix, lru.BackendArenaRadix} {
		t.Run(b.String(), func(t *testing.T) {
			t.Run("PureZeroSteadyState_MaxSize10_Ret050", func(t *testing.T) {
				testZeroWeightNewKeySteadyState(t, b, 10, 0.50)
			})
			t.Run("PureZeroSteadyState_MaxSize100_Ret090", func(t *testing.T) {
				testZeroWeightNewKeySteadyState(t, b, 100, 0.90)
			})
			t.Run("MixedCacheLastReclaimedLenPreservedAndReset", func(t *testing.T) {
				testZeroWeightNewKeyMixedCacheWatermarks(t, b)
			})
			t.Run("MaxSize1WithChurnEmptyPrePutCompaction", func(t *testing.T) {
				testZeroWeightNewKeyMaxSizeOneWithChurnCompact(t, b)
			})
		})
	}
}
