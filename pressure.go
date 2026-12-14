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
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"reflect"
	"runtime"
	"runtime/metrics"
	"runtime/pprof"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"
	"weak"
)

//go:linkname runtimeGetProfLabel runtime/pprof.runtime_getProfLabel
func runtimeGetProfLabel() unsafe.Pointer

//go:linkname runtimeSetProfLabel runtime/pprof.runtime_setProfLabel
func runtimeSetProfLabel(labels unsafe.Pointer)

//go:linkname runtimeGetm runtime.getm
func runtimeGetm() *[256]uint32

//go:linkname runtimeProcPin runtime.procPin
func runtimeProcPin() int

//go:linkname runtimeProcUnpin runtime.procUnpin
func runtimeProcUnpin()

//go:linkname runtimeSched runtime.sched
var runtimeSched [256]uint32

var (
	mPWordIdx              = -1
	mCurgWordIdx           = -1
	gGoidByteOff           = -1
	gParentGoidByteOff     = -1
	pGoidcacheIdx          = -1
	schedPidleWordIdx      = -1
	schedProcresizeWordIdx = -1
	schedGoidgenPtr        *uint64
	schedProcresizePtr     *uint64
	knownPPtrs             [256]atomic.Pointer[[256]uint32]
	knownPCount            atomic.Int32
	maxKnownPID            atomic.Int32
	activePPtrs            [256]atomic.Pointer[[256]uint32]
	activePCount           atomic.Int32
	activePMask            [4]atomic.Uint64
	activePReadyMask       [4]atomic.Uint64
	lastActiveGoidgen      atomic.Uint64
	cachedProcsResize      atomic.Pointer[procsResizeSnap]
)

type procsResizeSnap struct {
	procs      int32
	resizeTime uint64
}

type goidWatchEntry struct {
	ptr  *uint64
	goid uint64
}

type goidUnalignedWatchEntry struct {
	goid uint64
	idx  uint8
}

type goidFastSnap struct {
	goidgen      uint64
	resizeTime   uint64
	goidSum      uint64
	watched      []goidWatchEntry
	unaligned    *[]goidUnalignedWatchEntry // nil on 64-bit; 32-bit fallback when p.goidcache is only 4-byte aligned
	activeCount  int32
	watchedCount uint16
	watchedValid bool
	quiescent    bool
}

func (s *goidFastSnap) clear() {
	s.goidgen = 0
	s.resizeTime = 0
	s.goidSum = 0
	s.watched = s.watched[:0]
	if s.unaligned != nil {
		*s.unaligned = (*s.unaligned)[:0]
	}
	s.activeCount = 0
	s.watchedCount = 0
	s.watchedValid = false
	s.quiescent = false
}

func (s *goidFastSnap) matchesQuiescent(prev *goidFastSnap) bool {
	return s.quiescent && prev.quiescent &&
		s.resizeTime == prev.resizeTime &&
		s.activeCount == prev.activeCount &&
		s.goidgen == prev.goidgen &&
		s.goidSum == prev.goidSum
}

func isLittleEndianHost() bool {
	var x uint16 = 1
	return *(*byte)(unsafe.Pointer(&x)) == 1
}

func loadWord64(words *[256]uint32, idx int) uint64 {
	if uintptr(unsafe.Pointer(&words[idx]))&7 == 0 {
		return atomic.LoadUint64((*uint64)(unsafe.Pointer(&words[idx])))
	}
	for {
		hi1 := atomic.LoadUint32(&words[idx+1])
		lo := atomic.LoadUint32(&words[idx])
		hi2 := atomic.LoadUint32(&words[idx+1])
		if hi1 == hi2 {
			return uint64(lo) | (uint64(hi1) << 32)
		}
	}
}

func loadPtrUintptr(words *[256]uint32, idx int) uintptr {
	if unsafe.Sizeof(uintptr(0)) == 8 {
		return uintptr(loadWord64(words, idx))
	}
	return uintptr(atomic.LoadUint32(&words[idx]))
}

func loadPtrWord(words *[256]uint32, idx, ptrWords int) uint64 {
	if ptrWords == 2 {
		return loadWord64(words, idx)
	}
	return uint64(atomic.LoadUint32(&words[idx]))
}

func loadWordPtr(words *[256]uint32, idx int) *[256]uint32 {
	ptr := atomic.LoadPointer((*unsafe.Pointer)(unsafe.Pointer(&words[idx])))
	return (*[256]uint32)(ptr)
}

func loadUint64AtOffset(base unsafe.Pointer, off int) uint64 {
	p := unsafe.Add(base, off)
	if uintptr(p)&7 == 0 {
		return atomic.LoadUint64((*uint64)(p))
	}
	loPtr := (*uint32)(p)
	hiPtr := (*uint32)(unsafe.Add(p, 4))
	for {
		hi1 := atomic.LoadUint32(hiPtr)
		lo := atomic.LoadUint32(loPtr)
		hi2 := atomic.LoadUint32(hiPtr)
		if hi1 == hi2 {
			return uint64(lo) | (uint64(hi1) << 32)
		}
	}
}

func isCurgGapZero(mp *[256]uint32, start, end int) bool {
	for w := start; w < end; w++ {
		if atomic.LoadUint32(&mp[w]) != 0 {
			return false
		}
	}
	return true
}

func isValidCurgPointer(gp unsafe.Pointer, mpAddr uintptr, ptrSize int) bool {
	lo := atomic.LoadUintptr((*uintptr)(gp))
	hi := atomic.LoadUintptr((*uintptr)(unsafe.Add(gp, ptrSize)))
	if lo == 0 || hi <= lo || hi-lo < 2048 || hi-lo > (1<<30) {
		return false
	}
	if atomic.LoadUintptr((*uintptr)(unsafe.Add(gp, 3*ptrSize))) != ^uintptr(0) {
		return false
	}
	return atomic.LoadUintptr((*uintptr)(unsafe.Add(gp, 6*ptrSize))) == mpAddr
}

func loadCurgPointer(mp *[256]uint32, curgIdx int) unsafe.Pointer {
	if mp == nil || curgIdx < 0 || curgIdx >= len(mp) {
		return nil
	}
	return atomic.LoadPointer((*unsafe.Pointer)(unsafe.Pointer(&mp[curgIdx])))
}

func discoverCurgWordIdx(mPIdx int) int {
	if mPIdx < 0 {
		return -1
	}
	runtimeProcPin()
	defer runtimeProcUnpin()
	mp := runtimeGetm()
	if mp == nil {
		return -1
	}
	ptrSize := int(unsafe.Sizeof(uintptr(0)))
	ptrWords := ptrSize / 4
	mpAddr := uintptr(unsafe.Pointer(mp))
	matched := -1
	matches := 0
	for k := 2; k <= 5; k++ {
		cand := mPIdx - k*ptrWords
		if cand < 0 || cand+ptrWords > mPIdx || !isCurgGapZero(mp, cand+ptrWords, mPIdx) {
			continue
		}
		gAddr := loadPtrUintptr(mp, cand)
		if gAddr <= 4096 || gAddr%unsafe.Alignof(uintptr(0)) != 0 {
			continue
		}
		gp := loadCurgPointer(mp, cand)
		if gp != nil && isValidCurgPointer(gp, mpAddr, ptrSize) {
			matched = cand
			matches++
		}
	}
	if matches != 1 {
		return -1
	}
	return matched
}

type goidOffsetPair struct {
	goidOff   int
	parentOff int
}

func currentStackGoidAndParent() (uint64, uint64) {
	stack, bufPtr := captureCurrentGoroutineStack()
	gid, parentGID := parseStackGoroutineAndParentID(stack)
	releaseCurrentGoroutineStack(bufPtr)
	return gid, parentGID
}

func scanCurgGoidCandidates(curgIdx int, wantGID, wantParent uint64) []goidOffsetPair {
	if curgIdx < 0 || wantGID <= 1 || wantParent <= 1 || wantGID == wantParent {
		return nil
	}
	ptrSize := int(unsafe.Sizeof(uintptr(0)))
	step := int(unsafe.Alignof(uint64(0)))
	goidMin := 12 * ptrSize
	goidMax := 22*ptrSize + 16
	parentMaxDelta := 160
	if ptrSize == 4 {
		parentMaxDelta = 120
	}
	runtimeProcPin()
	defer runtimeProcUnpin()
	gp := loadCurgPointer(runtimeGetm(), curgIdx)
	if gp == nil {
		return nil
	}
	var cands []goidOffsetPair
	for gOff := goidMin; gOff <= goidMax; gOff += step {
		if loadUint64AtOffset(gp, gOff) != wantGID {
			continue
		}
		for pOff := gOff + 8; pOff <= gOff+parentMaxDelta; pOff += step {
			if loadUint64AtOffset(gp, pOff) == wantParent {
				cands = append(cands, goidOffsetPair{goidOff: gOff, parentOff: pOff})
			}
		}
	}
	return cands
}

func filterCurgGoidCandidates(curgIdx int, cands []goidOffsetPair, wantGID, wantParent uint64) []goidOffsetPair {
	if len(cands) == 0 || curgIdx < 0 || wantGID <= 1 || wantParent <= 1 || wantGID == wantParent {
		return nil
	}
	runtimeProcPin()
	defer runtimeProcUnpin()
	gp := loadCurgPointer(runtimeGetm(), curgIdx)
	if gp == nil {
		return nil
	}
	kept := cands[:0]
	for _, c := range cands {
		if loadUint64AtOffset(gp, c.goidOff) == wantGID && loadUint64AtOffset(gp, c.parentOff) == wantParent {
			kept = append(kept, c)
		}
	}
	return kept
}

func discoverGoidOffsets(curgIdx int) (int, int) {
	if curgIdx < 0 {
		return -1, -1
	}
	resG, resP := -1, -1
	doneA := make(chan struct{})
	go func() {
		defer close(doneA)
		doneB := make(chan struct{})
		go func() {
			defer close(doneB)
			gidB, parB := currentStackGoidAndParent()
			cands := scanCurgGoidCandidates(curgIdx, gidB, parB)
			if len(cands) == 0 {
				return
			}
			doneC := make(chan struct{})
			go func() {
				defer close(doneC)
				gidC, parC := currentStackGoidAndParent()
				cands = filterCurgGoidCandidates(curgIdx, cands, gidC, parC)
				if len(cands) == 0 {
					return
				}
				doneD := make(chan struct{})
				go func() {
					defer close(doneD)
					gidD, parD := currentStackGoidAndParent()
					cands = filterCurgGoidCandidates(curgIdx, cands, gidD, parD)
				}()
				<-doneD
			}()
			<-doneC
			if len(cands) == 1 {
				resG, resP = cands[0].goidOff, cands[0].parentOff
			}
		}()
		<-doneB
	}()
	<-doneA
	return resG, resP
}

func currentGoidAndParentFast() (gid, parentGID uint64, ok bool) {
	curgIdx := mCurgWordIdx
	gOff := gGoidByteOff
	pOff := gParentGoidByteOff
	if curgIdx < 0 || gOff < 0 || pOff < 0 {
		return 0, 0, false
	}
	runtimeProcPin()
	gp := loadCurgPointer(runtimeGetm(), curgIdx)
	if gp == nil {
		runtimeProcUnpin()
		return 0, 0, false
	}
	gid = loadUint64AtOffset(gp, gOff)
	parentGID = loadUint64AtOffset(gp, pOff)
	runtimeProcUnpin()
	return gid, parentGID, gid != 0
}

//go:noinline
func hasDeepLogicalOuterStack() bool {
	// runtime.Callers (tracebackPCs -> newInlineUnwinder) expands inlined
	// logical frames and skips elided wrappers matching runtime.Stack, while
	// keeping pcs stack-allocated (0 allocs/op) across all architectures.
	var pcs [36]uintptr
	return runtime.Callers(2, pcs[:]) >= len(pcs)
}

func discoverMLocksWordIdx(mp *[256]uint32) int {
	var snap0, snap1, snap2 [256]uint32
	for i := range snap0 {
		snap0[i] = atomic.LoadUint32(&mp[i])
	}
	runtimeProcPin()
	for i := range snap1 {
		snap1[i] = atomic.LoadUint32(&mp[i])
	}
	runtimeProcPin()
	for i := range snap2 {
		snap2[i] = atomic.LoadUint32(&mp[i])
	}
	runtimeProcUnpin()
	runtimeProcUnpin()
	for i := range snap0 {
		v3 := atomic.LoadUint32(&mp[i])
		if snap0[i] >= 1 && snap1[i] == snap0[i]+1 && snap2[i] == snap0[i]+2 && v3 == snap0[i] {
			return i
		}
	}
	return -1
}

func isValidMPWordCandidate(mp *[256]uint32, pid, candIdx, ptrWords int) bool {
	if candIdx < 0 || candIdx+ptrWords >= len(mp) {
		return false
	}
	if loadPtrUintptr(mp, candIdx+ptrWords) != 0 {
		return false
	}
	pAddr := loadPtrUintptr(mp, candIdx)
	if pAddr <= 4096 || pAddr%unsafe.Alignof(uintptr(0)) != 0 {
		return false
	}
	pWords := loadWordPtr(mp, candIdx)
	return pWords != nil &&
		int(int32(atomic.LoadUint32(&pWords[0]))) == pid &&
		atomic.LoadUint32(&pWords[1]) == 1
}

func discoverMPWordIdx() int {
	pid := runtimeProcPin()
	defer runtimeProcUnpin()
	mp := runtimeGetm()
	if mp == nil {
		return -1
	}
	locksIdx := discoverMLocksWordIdx(mp)
	if locksIdx < 0 {
		return -1
	}
	ptrWords := int(unsafe.Sizeof(uintptr(0)) / 4)
	for _, delta := range [2]int{5*ptrWords + 4, 5*ptrWords + 5} {
		cand := locksIdx - delta
		if isValidMPWordCandidate(mp, pid, cand, ptrWords) {
			return cand
		}
	}
	return -1
}

func isValidPGoidcacheCandidate(snaps *[4][128]uint32, idx int, maxEnd uint64) bool {
	read64 := func(s int, w int) uint64 {
		return uint64(snaps[s][w]) | (uint64(snaps[s][w+1]) << 32)
	}
	v0 := read64(0, idx)
	v3, end3 := read64(3, idx), read64(3, idx+2)
	if v0 == 0 || v3 > end3 || end3 > v3+16 || end3 > maxEnd {
		return false
	}
	for k := range 3 {
		vk, endk := read64(k, idx), read64(k, idx+2)
		vk1, endk1 := read64(k+1, idx), read64(k+1, idx+2)
		stepOK := (vk1 == vk+1 && endk1 == endk) || (vk1 > vk && endk1 == vk1+15)
		if !stepOK {
			return false
		}
	}
	return true
}

func discoverPGoidcacheWordIdx(mPIdx int) int {
	if mPIdx < 0 {
		return -1
	}
	ch := make(chan struct{})
	runtimeProcPin()
	mp := runtimeGetm()
	if mp == nil {
		runtimeProcUnpin()
		close(ch)
		return -1
	}
	pWords := loadWordPtr(mp, mPIdx)
	if pWords == nil {
		runtimeProcUnpin()
		close(ch)
		return -1
	}
	var snaps [4][128]uint32
	for s := range 4 {
		go func() { <-ch }()
		for i := range snaps[s] {
			snaps[s][i] = atomic.LoadUint32(&pWords[i])
		}
	}
	runtimeProcUnpin()
	close(ch)

	schedWords := &runtimeSched
	maxEnd := loadWord64(schedWords, 0) + 1
	for i := range 124 {
		if isValidPGoidcacheCandidate(&snaps, i, maxEnd) {
			return i
		}
	}
	return -1
}

func validateSchedMaxMCount(schedWords *[256]uint32, i int) bool {
	const defaultMaxMCount = 10000
	if atomic.LoadUint32(&schedWords[i]) != defaultMaxMCount {
		return false
	}
	nmidle := int32(atomic.LoadUint32(&schedWords[i-4]))
	nmidlelocked := int32(atomic.LoadUint32(&schedWords[i-3]))
	nmsys := int32(atomic.LoadUint32(&schedWords[i+1]))
	nmfreed := int64(loadWord64(schedWords, i+2))
	ngsys := int32(atomic.LoadUint32(&schedWords[i+4]))
	// Read mnext after nmidle/nmidlelocked/nmsys/nmfreed since mnext is monotonically non-decreasing.
	mnext := int64(loadWord64(schedWords, i-2))
	if mnext <= 0 || mnext > defaultMaxMCount {
		return false
	}
	return nmidle >= 0 && int64(nmidle) <= mnext &&
		int64(nmidlelocked) >= -mnext && int64(nmidlelocked) <= mnext &&
		nmsys >= 0 && int64(nmsys) <= mnext &&
		nmfreed >= 0 && nmfreed <= mnext &&
		ngsys >= 0
}

func validateSchedPidle(schedWords *[256]uint32, pidleIdx, ptrWords, procs int) bool {
	if pidleIdx < 0 || pidleIdx%ptrWords != 0 || pidleIdx+ptrWords+2 >= len(schedWords) {
		return false
	}
	npidle := int32(atomic.LoadUint32(&schedWords[pidleIdx+ptrWords]))
	nmspinning := int32(atomic.LoadUint32(&schedWords[pidleIdx+ptrWords+1]))
	needspinning := atomic.LoadUint32(&schedWords[pidleIdx+ptrWords+2])
	if npidle < 0 || nmspinning < 0 || needspinning > 1 {
		return false
	}
	if procs > 0 && (int(npidle) > procs || int(nmspinning) > procs) {
		return false
	}
	pAddr := loadPtrWord(schedWords, pidleIdx, ptrWords)
	if npidle == 0 {
		return pAddr == 0
	}
	return pAddr > 4096 && pAddr%uint64(ptrWords*4) == 0
}

func isValidSchedLockExtra(lockExtra int) bool {
	return lockExtra == 0 || lockExtra == 2
}

func isValidListHeadManual(schedWords *[256]uint32, idx, ptrWords int) bool {
	initWord := atomic.LoadUint32(&schedWords[idx+ptrWords])
	initHiZero := ptrWords == 1 || atomic.LoadUint32(&schedWords[idx+ptrWords+1]) == 0
	nodeOff := loadPtrWord(schedWords, idx+2*ptrWords, ptrWords)
	return initWord == 1 && initHiZero &&
		nodeOff > 0 && nodeOff < 4096 && nodeOff%uint64(ptrWords*4) == 0
}

func isValidMuintptrWord(schedWords *[256]uint32, idx, ptrWords int) bool {
	addr := loadPtrWord(schedWords, idx, ptrWords)
	return addr == 0 || (addr > 4096 && addr%uint64(ptrWords*4) == 0)
}

func detectSchedMidleLayout(schedWords *[256]uint32, maxMIdx, ptrWords int) (isListHeadManual bool, lockExtraWords int, ok bool) {
	baseMidle := 10
	if ptrWords == 1 {
		baseMidle = 8
	}
	candListHead := maxMIdx - 4 - 3*ptrWords
	if lockExtra := candListHead - baseMidle; isValidSchedLockExtra(lockExtra) && candListHead%ptrWords == 0 &&
		isValidListHeadManual(schedWords, candListHead, ptrWords) {
		return true, lockExtra, true
	}
	candPtr := maxMIdx - 4 - ptrWords
	if lockExtra := candPtr - baseMidle; isValidSchedLockExtra(lockExtra) && candPtr%ptrWords == 0 &&
		isValidMuintptrWord(schedWords, candPtr, ptrWords) {
		return false, lockExtra, true
	}
	return false, 0, false
}

func detectSchedProcresizeIdx(schedWords *[256]uint32, pidleIdx, ptrWords int, isListHeadManual bool, lockExtraWords int) int {
	delta := 54
	if ptrWords == 2 && isListHeadManual {
		delta = 56
	} else if ptrWords == 1 {
		delta = 29
		if isListHeadManual {
			delta = 30
		}
	}
	delta += 3 * lockExtraWords
	cand := pidleIdx + delta
	if cand < ptrWords || cand+4 > len(schedWords) || (ptrWords == 2 && cand%2 != 0) {
		return -1
	}
	rt := loadWord64(schedWords, cand)
	totalTime := loadWord64(schedWords, cand+2)
	profileHz := int32(atomic.LoadUint32(&schedWords[cand-ptrWords]))
	if rt == 0 || rt >= math.MaxInt64 || totalTime >= math.MaxInt64 || profileHz < 0 {
		return -1
	}
	return cand
}

func discoverSchedWordOffsetsFrom(schedWords *[256]uint32, ptrWords, procs int) (int, int) {
	for i := 12; i+10 < len(schedWords); i++ {
		if !validateSchedMaxMCount(schedWords, i) {
			continue
		}
		isListHeadManual, lockExtraWords, ok := detectSchedMidleLayout(schedWords, i, ptrWords)
		if !ok {
			continue
		}
		pidleIdx := i + 6
		if ptrWords == 1 && !isListHeadManual {
			pidleIdx = i + 5
		}
		if !validateSchedPidle(schedWords, pidleIdx, ptrWords, procs) {
			continue
		}
		procresizeIdx := detectSchedProcresizeIdx(schedWords, pidleIdx, ptrWords, isListHeadManual, lockExtraWords)
		return pidleIdx, procresizeIdx
	}
	return -1, -1
}

func discoverSchedWordOffsets() (int, int) {
	ptrWords := int(unsafe.Sizeof(uintptr(0)) / 4)
	bestPidle, bestProcresize := -1, -1
	for attempt := range 8 {
		if attempt > 0 {
			runtime.Gosched()
		}
		pidleIdx, procresizeIdx := discoverSchedWordOffsetsFrom(&runtimeSched, ptrWords, runtime.GOMAXPROCS(0))
		if pidleIdx >= 0 && procresizeIdx >= 0 {
			return pidleIdx, procresizeIdx
		}
		if pidleIdx >= 0 {
			bestPidle, bestProcresize = pidleIdx, procresizeIdx
		}
	}
	return bestPidle, bestProcresize
}

func isActiveP(pid int) bool {
	if pid < 0 || pid >= len(activePPtrs) {
		return false
	}
	word, bit := pid/64, uint64(1)<<(uint(pid)%64)
	return activePMask[word].Load()&bit != 0
}

func markActiveP(pid int, pWords *[256]uint32) bool {
	if pid < 0 || pid >= len(activePPtrs) || pWords == nil {
		return false
	}
	word, bit := pid/64, uint64(1)<<(uint(pid)%64)
	for {
		old := activePMask[word].Load()
		if old&bit != 0 {
			return activePReadyMask[word].Load()&bit != 0
		}
		if activePMask[word].CompareAndSwap(old, old|bit) {
			idx := int(activePCount.Add(1) - 1)
			activePPtrs[idx].Store(pWords)
			activePReadyMask[word].Or(bit)
			return true
		}
	}
}

func activePMaskPopcount() int {
	var total int
	for i := range len(activePMask) {
		total += bits.OnesCount64(activePMask[i].Load())
	}
	return total
}

func registerKnownP(pid int, pWords *[256]uint32) {
	if pid < 0 || pid >= len(knownPPtrs) || pWords == nil {
		return
	}
	if knownPPtrs[pid].Load() == nil && knownPPtrs[pid].CompareAndSwap(nil, pWords) {
		knownPCount.Add(1)
	}
	for {
		curMax := maxKnownPID.Load()
		if int32(pid) <= curMax || maxKnownPID.CompareAndSwap(curMax, int32(pid)) {
			break
		}
	}
	if pGoidcacheIdx >= 0 && !isActiveP(pid) {
		_ = markActiveP(pid, pWords)
	}
}

func scanIdlePsFromSched() {
	if schedPidleWordIdx < 0 {
		return
	}
	schedWords := &runtimeSched
	pAddr := loadPtrUintptr(schedWords, schedPidleWordIdx)
	if pAddr <= 4096 || pAddr%unsafe.Alignof(uintptr(0)) != 0 {
		return
	}
	pWords := loadWordPtr(schedWords, schedPidleWordIdx)
	for range len(knownPPtrs) {
		if pWords == nil {
			break
		}
		id := int(int32(atomic.LoadUint32(&pWords[0])))
		status := atomic.LoadUint32(&pWords[1])
		if id < 0 || id >= len(knownPPtrs) || status > 4 {
			break
		}
		registerKnownP(id, pWords)
		nextAddr := loadPtrUintptr(pWords, 2)
		if nextAddr <= 4096 || nextAddr%unsafe.Alignof(uintptr(0)) != 0 {
			break
		}
		pWords = loadWordPtr(pWords, 2)
	}
}

func registerCurrentPAndScanIdle() {
	if mPWordIdx < 0 {
		return
	}
	pid := runtimeProcPin()
	if mp := runtimeGetm(); mp != nil && pid >= 0 && pid < len(knownPPtrs) {
		if pWords := loadWordPtr(mp, mPWordIdx); pWords != nil {
			registerKnownP(pid, pWords)
		}
	}
	scanIdlePsFromSched()
	runtimeProcUnpin()
}

func loadSchedResizeTime(schedWords *[256]uint32) uint64 {
	if schedProcresizeWordIdx < 0 {
		return 0
	}
	return loadWord64(schedWords, schedProcresizeWordIdx)
}

func updateCachedProcsResize(procs int32, resizeTime uint64) {
	for {
		cur := cachedProcsResize.Load()
		if cur != nil && cur.resizeTime >= resizeTime {
			return
		}
		if cachedProcsResize.CompareAndSwap(cur, &procsResizeSnap{procs: procs, resizeTime: resizeTime}) {
			return
		}
	}
}

func cacheUnsupportedProcsResize(schedWords *[256]uint32, procs int, resizeTimeBefore uint64) {
	if procs > len(knownPPtrs) && schedProcresizeWordIdx >= 0 &&
		loadWord64(schedWords, schedProcresizeWordIdx) == resizeTimeBefore {
		updateCachedProcsResize(int32(procs), resizeTimeBefore)
	}
}

func updateLastActiveGoidgen(goidgen uint64) {
	for {
		cur := lastActiveGoidgen.Load()
		if cur >= goidgen || lastActiveGoidgen.CompareAndSwap(cur, goidgen) {
			return
		}
	}
}

func scanKnownPsForSync(limit, procs int, goidgen uint64) (uint64, bool, bool) {
	allKnown := procs > 0 && procs <= len(knownPPtrs)
	var maxEnd uint64
	for i := range limit {
		pWords := knownPPtrs[i].Load()
		if pWords == nil {
			if i < procs {
				allKnown = false
			}
			continue
		}
		if !markActiveP(i, pWords) {
			return 0, false, false
		}
		end := loadWord64(pWords, pGoidcacheIdx+2)
		cache := loadWord64(pWords, pGoidcacheIdx)
		if end != loadWord64(pWords, pGoidcacheIdx+2) || end < cache || end-cache > 15 || end > goidgen+1 {
			return 0, false, false
		}
		if end > maxEnd {
			maxEnd = end
		}
	}
	return maxEnd, allKnown, true
}

func syncActivePPtrs(goidgen uint64) {
	schedWords := &runtimeSched
	resizeTimeBefore := loadSchedResizeTime(schedWords)
	procs := runtime.GOMAXPROCS(0)
	if procs <= 0 || procs > len(knownPPtrs) {
		cacheUnsupportedProcsResize(schedWords, procs, resizeTimeBefore)
		return
	}
	scanIdlePsFromSched()
	limit := min(max(int(maxKnownPID.Load())+1, procs), len(knownPPtrs))
	maxEnd, allKnown, valid := scanKnownPsForSync(limit, procs, goidgen)
	if !allKnown || !valid || loadWord64(schedWords, 0) != goidgen {
		return
	}
	if schedProcresizeWordIdx >= 0 {
		if loadWord64(schedWords, schedProcresizeWordIdx) != resizeTimeBefore {
			return
		}
		updateCachedProcsResize(int32(procs), resizeTimeBefore)
	}
	// Accept either an exact latest per-P batch (end == goidgen+1) or up to 15
	// single-goid newextram increments after the latest batch, while still
	// rejecting an in-flight newproc1 batch refill (+16) before goidcacheend is stored.
	if goidgen != 0 && maxEnd > 0 && (goidgen+1)-maxEnd < 16 {
		updateLastActiveGoidgen(goidgen)
	}
}

func initSchedFastPtrs() {
	if !isLittleEndianHost() || schedProcresizeWordIdx < 0 || schedProcresizeWordIdx+1 >= len(runtimeSched) {
		return
	}
	if p := unsafe.Pointer(&runtimeSched[0]); uintptr(p)&7 == 0 {
		schedGoidgenPtr = (*uint64)(p)
	}
	if p := unsafe.Pointer(&runtimeSched[schedProcresizeWordIdx]); uintptr(p)&7 == 0 {
		schedProcresizePtr = (*uint64)(p)
	}
}

func discoverRuntimeGoidOffsets() {
	if !isLittleEndianHost() {
		return
	}
	mPWordIdx = discoverMPWordIdx()
	mCurgWordIdx = discoverCurgWordIdx(mPWordIdx)
	gGoidByteOff, gParentGoidByteOff = discoverGoidOffsets(mCurgWordIdx)
	schedPidleWordIdx, schedProcresizeWordIdx = discoverSchedWordOffsets()
	initSchedFastPtrs()
	if mPWordIdx >= 0 {
		registerCurrentPAndScanIdle()
	}
	pGoidcacheIdx = discoverPGoidcacheWordIdx(mPWordIdx)
	if mPWordIdx < 0 || pGoidcacheIdx < 0 {
		return
	}
	registerCurrentPAndScanIdle()
	procs := runtime.GOMAXPROCS(0)
	if procs > 0 && procs <= len(knownPPtrs) && int(knownPCount.Load()) < procs {
		var ready sync.WaitGroup
		var wg sync.WaitGroup
		release := make(chan struct{})
		ready.Add(procs)
		for range procs {
			wg.Go(func() {
				registerCurrentPAndScanIdle()
				ready.Done()
				<-release
			})
		}
		ready.Wait()
		close(release)
		wg.Wait()
		registerCurrentPAndScanIdle()
	}
	schedWords := &runtimeSched
	syncActivePPtrs(loadWord64(schedWords, 0))
}

func loadOrRegisterCurrentP(pid int) *[256]uint32 {
	if curP := knownPPtrs[pid].Load(); curP != nil {
		return curP
	}
	mp := runtimeGetm()
	if mp == nil {
		return nil
	}
	curP := loadWordPtr(mp, mPWordIdx)
	if curP != nil {
		registerKnownP(pid, curP)
	}
	return curP
}

func matchesGoidSnapHeaderPtrs(goidgenPtr, resizePtr *uint64, s *goidFastSnap) bool {
	if atomic.LoadUint64(goidgenPtr) != s.goidgen {
		return false
	}
	if atomic.LoadUint64(resizePtr) != s.resizeTime {
		return false
	}
	return activePCount.Load() == s.activeCount
}

func matchesGoidSnapHeader(s *goidFastSnap) bool {
	if schedGoidgenPtr != nil && schedProcresizePtr != nil {
		return matchesGoidSnapHeaderPtrs(schedGoidgenPtr, schedProcresizePtr, s)
	}
	return loadWord64(&runtimeSched, 0) == s.goidgen &&
		loadWord64(&runtimeSched, schedProcresizeWordIdx) == s.resizeTime &&
		activePCount.Load() == s.activeCount
}

func unalignedWatchedLen(u *[]goidUnalignedWatchEntry) int {
	if u == nil {
		return 0
	}
	return len(*u)
}

func matchesAlignedWatchedPs(watched []goidWatchEntry) bool {
	for _, e := range watched {
		if e.ptr == nil {
			return false
		}
		if atomic.LoadUint64(e.ptr) != e.goid {
			return false
		}
	}
	return true
}

func matchesUnalignedWatchedPs(u *[]goidUnalignedWatchEntry) bool {
	if u == nil {
		return true
	}
	for _, e := range *u {
		pWords := activePPtrs[e.idx].Load()
		if pWords == nil || loadWord64(pWords, pGoidcacheIdx) != e.goid {
			return false
		}
	}
	return true
}

//go:noinline
func matchesGoidFastSnapSlow(s *goidFastSnap) bool {
	if len(s.watched)+unalignedWatchedLen(s.unaligned) != int(s.watchedCount) {
		return false
	}
	if !matchesGoidSnapHeader(s) {
		return false
	}
	if s.watchedCount == 0 {
		return true
	}
	if !matchesAlignedWatchedPs(s.watched) {
		return false
	}
	if s.unaligned != nil && !matchesUnalignedWatchedPs(s.unaligned) {
		return false
	}
	return matchesGoidSnapHeader(s)
}

func matchesGoidFastSnap(s *goidFastSnap) bool {
	if !s.watchedValid || pGoidcacheIdx < 0 || schedProcresizeWordIdx < 0 || int(s.watchedCount) > len(activePPtrs) {
		return false
	}
	goidgenPtr, resizePtr := schedGoidgenPtr, schedProcresizePtr
	if goidgenPtr == nil || resizePtr == nil || s.unaligned != nil {
		return matchesGoidFastSnapSlow(s)
	}
	if len(s.watched) != int(s.watchedCount) {
		return false
	}
	if !matchesGoidSnapHeaderPtrs(goidgenPtr, resizePtr, s) {
		return false
	}
	if s.watchedCount == 0 {
		return true
	}
	if !matchesAlignedWatchedPs(s.watched) {
		return false
	}
	return matchesGoidSnapHeaderPtrs(goidgenPtr, resizePtr, s)
}

func recordWatchedGoidP(snap *goidFastSnap, pWords *[256]uint32, idx int, procs int32, cache uint64) bool {
	pid := int32(atomic.LoadUint32(&pWords[0]))
	if pid < 0 {
		return false
	}
	if pid >= procs {
		return true
	}
	if int(snap.watchedCount) >= len(activePPtrs) || idx < 0 || idx >= len(activePPtrs) {
		return false
	}
	ptrAddr := unsafe.Pointer(&pWords[pGoidcacheIdx])
	if uintptr(ptrAddr)&7 == 0 {
		if snap.watched == nil {
			initCap := min(len(activePPtrs), max(int(procs), 32))
			snap.watched = make([]goidWatchEntry, 0, initCap)
		}
		snap.watched = append(snap.watched, goidWatchEntry{
			ptr:  (*uint64)(ptrAddr),
			goid: cache,
		})
	} else {
		if snap.unaligned == nil {
			initCap := min(len(activePPtrs), max(int(procs), 32))
			u := make([]goidUnalignedWatchEntry, 0, initCap)
			snap.unaligned = &u
		}
		*snap.unaligned = append(*snap.unaligned, goidUnalignedWatchEntry{
			goid: cache,
			idx:  uint8(idx),
		})
	}
	snap.watchedCount++
	return true
}

func loadActivePGoidCache(pWords *[256]uint32) (cache, diff uint64, ok bool) {
	if pWords == nil {
		return 0, 0, false
	}
	end := loadWord64(pWords, pGoidcacheIdx+2)
	cache = loadWord64(pWords, pGoidcacheIdx)
	if end != loadWord64(pWords, pGoidcacheIdx+2) || end < cache || end-cache > 15 {
		return 0, 0, false
	}
	return cache, end - cache, true
}

func isActivePCountConsistent(n int, procs int32, checkResize bool) bool {
	if activePMaskPopcount() != n {
		return false
	}
	return !checkResize || (schedProcresizeWordIdx >= 0 && procs > 0 && n >= int(procs))
}

func allOtherPsIdle(schedWords *[256]uint32, procs int32) bool {
	if schedPidleWordIdx < 0 || schedProcresizeWordIdx < 0 || procs <= 0 {
		return false
	}
	if procs == 1 {
		return true
	}
	ptrWords := int(unsafe.Sizeof(uintptr(0)) / 4)
	return int32(atomic.LoadUint32(&schedWords[schedPidleWordIdx+ptrWords])) == procs-1
}

func validateGoidFastSnapPost(schedWords *[256]uint32, goidgen, resizeTime, unused uint64, n int, resizeChecked bool) bool {
	if loadWord64(schedWords, 0) != goidgen || int(activePCount.Load()) != n ||
		activePMaskPopcount() != n || goidgen < unused {
		return false
	}
	return !resizeChecked || loadWord64(schedWords, schedProcresizeWordIdx) == resizeTime
}

func attachGoidSnapReuseBuffers(reuse, snap *goidFastSnap, watchIdle bool) {
	if reuse == nil || !watchIdle {
		return
	}
	reuse.watchedValid = false
	reuse.watchedCount = 0
	reuse.watched = reuse.watched[:0]
	snap.watched = reuse.watched
	if reuse.unaligned != nil {
		*reuse.unaligned = (*reuse.unaligned)[:0]
		snap.unaligned = reuse.unaligned
	}
}

func clearWatchedGoidEntries(snap *goidFastSnap) {
	snap.watched = snap.watched[:0]
	if snap.unaligned != nil {
		*snap.unaligned = (*snap.unaligned)[:0]
	}
	snap.watchedCount = 0
}

func preserveGoidSnapReuseBuffers(reuse, snap *goidFastSnap, resetUnaligned bool) {
	if reuse == nil {
		return
	}
	if cap(snap.watched) > cap(reuse.watched) {
		reuse.watched = snap.watched[:0]
	}
	if snap.unaligned != nil {
		if resetUnaligned {
			*snap.unaligned = (*snap.unaligned)[:0]
		}
		reuse.unaligned = snap.unaligned
	}
}

func resetUnalignedWatchEntries(s *goidFastSnap) {
	if s != nil && s.unaligned != nil {
		*s.unaligned = (*s.unaligned)[:0]
	}
}

func sumActivePUnusedGoidsWithWatchReuse(
	schedWords *[256]uint32,
	goidgen, resizeTime uint64,
	procs int32,
	checkResize, watchIdle bool,
	reuse *goidFastSnap,
) (goidFastSnap, bool) {
	n := int(activePCount.Load())
	if !isActivePCountConsistent(n, procs, checkResize) {
		return goidFastSnap{}, false
	}
	var unused uint64
	snap := goidFastSnap{
		goidgen:     goidgen,
		resizeTime:  resizeTime,
		activeCount: int32(n),
	}
	attachGoidSnapReuseBuffers(reuse, &snap, watchIdle)
	watchOK := watchIdle
	for i := range n {
		pWords := activePPtrs[i].Load()
		cache, diff, ok := loadActivePGoidCache(pWords)
		if !ok {
			preserveGoidSnapReuseBuffers(reuse, &snap, true)
			return goidFastSnap{}, false
		}
		unused += diff
		if watchOK && diff > 0 {
			watchOK = recordWatchedGoidP(&snap, pWords, i, procs, cache)
		}
	}
	postIdle := watchIdle && (procs <= 1 || allOtherPsIdle(schedWords, procs))
	resizeChecked := checkResize && schedProcresizeWordIdx >= 0
	if !validateGoidFastSnapPost(schedWords, goidgen, resizeTime, unused, n, resizeChecked) {
		preserveGoidSnapReuseBuffers(reuse, &snap, true)
		return goidFastSnap{}, false
	}
	if !postIdle || !watchOK {
		watchOK = false
		clearWatchedGoidEntries(&snap)
	}
	preserveGoidSnapReuseBuffers(reuse, &snap, false)
	snap.goidSum = goidgen - unused
	snap.watchedValid = watchOK
	snap.quiescent = postIdle && resizeChecked
	return snap, true
}

func sumActivePUnusedGoidsWithWatch(schedWords *[256]uint32, goidgen, resizeTime uint64, procs int32, checkResize, watchIdle bool) (goidFastSnap, bool) {
	return sumActivePUnusedGoidsWithWatchReuse(schedWords, goidgen, resizeTime, procs, checkResize, watchIdle, nil)
}

func sumActivePUnusedGoids(schedWords *[256]uint32, goidgen uint64) (uint64, bool) {
	snap, ok := sumActivePUnusedGoidsWithWatch(schedWords, goidgen, 0, 0, false, false)
	return snap.goidSum, ok
}

func loadSchedGoidAndResize(schedWords *[256]uint32) (uint64, uint64) {
	return loadWord64(schedWords, 0), loadSchedResizeTime(schedWords)
}

func isCachedProcsUnsupported(resizeTime uint64) bool {
	if schedProcresizeWordIdx < 0 {
		return false
	}
	pr := cachedProcsResize.Load()
	return pr != nil && pr.resizeTime == resizeTime && pr.procs > int32(len(knownPPtrs))
}

func isSyncedActiveGoidState(goidgen, resizeTime uint64) (int32, bool) {
	if schedProcresizeWordIdx < 0 {
		return 0, false
	}
	if goidgen != 0 && goidgen != lastActiveGoidgen.Load() {
		return 0, false
	}
	pr := cachedProcsResize.Load()
	if pr == nil || pr.resizeTime != resizeTime || pr.procs <= 0 || pr.procs > int32(len(knownPPtrs)) {
		return 0, false
	}
	return pr.procs, true
}

func ensureSyncedActiveGoidState(schedWords *[256]uint32) (uint64, uint64, int32, bool) {
	if schedProcresizeWordIdx < 0 {
		return 0, 0, 0, false
	}
	goidgen, resizeTime := loadSchedGoidAndResize(schedWords)
	if isCachedProcsUnsupported(resizeTime) {
		return 0, 0, 0, false
	}
	if procs, ok := isSyncedActiveGoidState(goidgen, resizeTime); ok {
		return goidgen, resizeTime, procs, true
	}
	syncActivePPtrs(goidgen)
	goidgen, resizeTime = loadSchedGoidAndResize(schedWords)
	procs, ok := isSyncedActiveGoidState(goidgen, resizeTime)
	return goidgen, resizeTime, procs, ok
}

func loadRuntimeSchedResizeTime() uint64 {
	if schedProcresizeWordIdx < 0 {
		return 0
	}
	if schedProcresizePtr != nil {
		return atomic.LoadUint64(schedProcresizePtr)
	}
	return loadSchedResizeTime(&runtimeSched)
}

func canCaptureQuiescentGoidFastSnap() bool {
	if mPWordIdx < 0 || pGoidcacheIdx < 0 || schedPidleWordIdx < 0 || schedProcresizeWordIdx < 0 {
		return false
	}
	if pr := cachedProcsResize.Load(); pr != nil &&
		pr.resizeTime == loadRuntimeSchedResizeTime() &&
		(pr.procs <= 0 || pr.procs > int32(len(knownPPtrs)) || !allOtherPsIdle(&runtimeSched, pr.procs)) {
		return false
	}
	return true
}

func pinCurrentPForGoidSnap() bool {
	pid := runtimeProcPin()
	if pid >= 0 && pid < len(knownPPtrs) && loadOrRegisterCurrentP(pid) != nil {
		return true
	}
	runtimeProcUnpin()
	if pid >= len(knownPPtrs) {
		schedWords := &runtimeSched
		resizeTimeBefore := loadSchedResizeTime(schedWords)
		cacheUnsupportedProcsResize(schedWords, runtime.GOMAXPROCS(0), resizeTimeBefore)
	}
	return false
}

func captureQuiescentGoidFastSnap(reuse *goidFastSnap) (goidFastSnap, bool) {
	if !canCaptureQuiescentGoidFastSnap() {
		return goidFastSnap{}, false
	}
	if !pinCurrentPForGoidSnap() {
		return goidFastSnap{}, false
	}
	schedWords := &runtimeSched
	goidgen, resizeTime, procs, synced := ensureSyncedActiveGoidState(schedWords)
	if !synced || !allOtherPsIdle(schedWords, procs) {
		runtimeProcUnpin()
		return goidFastSnap{}, false
	}
	snap, ok := sumActivePUnusedGoidsWithWatchReuse(schedWords, goidgen, resizeTime, procs, true, true, reuse)
	runtimeProcUnpin()
	if !ok || !snap.quiescent {
		resetUnalignedWatchEntries(reuse)
		return goidFastSnap{}, false
	}
	return snap, true
}

func captureGoidFastSnap() (goidFastSnap, bool) {
	if mPWordIdx < 0 || pGoidcacheIdx < 0 || schedProcresizeWordIdx < 0 {
		return goidFastSnap{}, false
	}
	if isCachedProcsUnsupported(loadRuntimeSchedResizeTime()) {
		return goidFastSnap{}, false
	}
	if !pinCurrentPForGoidSnap() {
		return goidFastSnap{}, false
	}
	schedWords := &runtimeSched
	goidgen, resizeTime, procs, synced := ensureSyncedActiveGoidState(schedWords)
	if !synced {
		runtimeProcUnpin()
		return goidFastSnap{}, false
	}
	allOtherIdle := allOtherPsIdle(schedWords, procs)
	snap, ok := sumActivePUnusedGoidsWithWatch(schedWords, goidgen, resizeTime, procs, true, allOtherIdle)
	runtimeProcUnpin()
	return snap, ok
}

func currentGoroutinesCreatedFast() (uint64, bool) {
	snap, ok := captureGoidFastSnap()
	return snap.goidSum, ok
}

const (
	goroutinesCreatedMetric = "/sched/goroutines-created:goroutines"
	evictLabelRingSize      = 1024
	evictLabelRingMask      = evictLabelRingSize - 1
)

type evictTagEntry struct {
	wp      weak.Pointer[byte]
	coordID uint64
}

type evictTagCleanupArg struct {
	addr uintptr
	wp   weak.Pointer[byte]
}

type samplerTagEntry struct {
	wp      weak.Pointer[byte]
	coordID uint64
}

type samplerTagCleanupArg struct {
	addr uintptr
	wp   weak.Pointer[byte]
}

var (
	nextCoordID         atomic.Uint64
	globalEvictTagsMu   sync.RWMutex
	globalEvictTags     = make(map[uintptr]evictTagEntry)
	globalSamplerTagsMu sync.RWMutex
	globalSamplerTags   = make(map[uintptr]samplerTagEntry)
)

func registerGlobalEvictTag(tag unsafe.Pointer, coordID uint64) {
	if tag == nil {
		return
	}
	ptr := (*byte)(tag)
	addr := uintptr(tag)
	wp := weak.Make(ptr)
	globalEvictTagsMu.Lock()
	globalEvictTags[addr] = evictTagEntry{wp: wp, coordID: coordID}
	globalEvictTagsMu.Unlock()
	runtime.AddCleanup(ptr, unregisterGlobalEvictTag, evictTagCleanupArg{addr: addr, wp: wp})
}

func unregisterGlobalEvictTag(arg evictTagCleanupArg) {
	globalEvictTagsMu.Lock()
	if cur, ok := globalEvictTags[arg.addr]; ok && (cur.wp == arg.wp || cur.wp.Value() == nil) {
		delete(globalEvictTags, arg.addr)
	}
	globalEvictTagsMu.Unlock()
}

func isAnyEvictRingTag(label unsafe.Pointer) bool {
	if label == nil {
		return false
	}
	globalEvictTagsMu.RLock()
	entry, ok := globalEvictTags[uintptr(label)]
	globalEvictTagsMu.RUnlock()
	return ok && entry.wp.Value() == (*byte)(label)
}

func isCoordEvictRingTag(label unsafe.Pointer, coordID uint64) bool {
	if label == nil || coordID == 0 {
		return false
	}
	globalEvictTagsMu.RLock()
	entry, ok := globalEvictTags[uintptr(label)]
	globalEvictTagsMu.RUnlock()
	return ok && entry.coordID == coordID && entry.wp.Value() == (*byte)(label)
}

func newEvictLabelRing(coordID uint64) *[evictLabelRingSize]unsafe.Pointer {
	tags := new([evictLabelRingSize]unsafe.Pointer)
	prev := runtimeGetProfLabel()
	defer runtimeSetProfLabel(prev)
	emptyLabels := pprof.Labels()
	bg := context.Background()
	for i := range tags {
		pprof.SetGoroutineLabels(pprof.WithLabels(bg, emptyLabels))
		tag := runtimeGetProfLabel()
		tags[i] = tag
		registerGlobalEvictTag(tag, coordID)
	}
	return tags
}

func registerGlobalSamplerTag(tag unsafe.Pointer, coordID uint64) {
	if tag == nil {
		return
	}
	ptr := (*byte)(tag)
	addr := uintptr(tag)
	wp := weak.Make(ptr)
	globalSamplerTagsMu.Lock()
	globalSamplerTags[addr] = samplerTagEntry{wp: wp, coordID: coordID}
	globalSamplerTagsMu.Unlock()
	runtime.AddCleanup(ptr, unregisterGlobalSamplerTag, samplerTagCleanupArg{addr: addr, wp: wp})
}

func unregisterGlobalSamplerTag(arg samplerTagCleanupArg) {
	globalSamplerTagsMu.Lock()
	if cur, ok := globalSamplerTags[arg.addr]; ok && (cur.wp == arg.wp || cur.wp.Value() == nil) {
		delete(globalSamplerTags, arg.addr)
	}
	globalSamplerTagsMu.Unlock()
}

func isCoordSamplerRingTag(label unsafe.Pointer, coordID uint64) bool {
	if label == nil || coordID == 0 {
		return false
	}
	globalSamplerTagsMu.RLock()
	entry, ok := globalSamplerTags[uintptr(label)]
	globalSamplerTagsMu.RUnlock()
	return ok && entry.coordID == coordID && entry.wp.Value() == (*byte)(label)
}

func newSamplerTag(coordID uint64) unsafe.Pointer {
	prev := runtimeGetProfLabel()
	pprof.SetGoroutineLabels(pprof.WithLabels(context.Background(), pprof.Labels()))
	tag := runtimeGetProfLabel()
	runtimeSetProfLabel(prev)
	registerGlobalSamplerTag(tag, coordID)
	return tag
}

type atomicPool[T any] struct {
	slots [64]atomic.Pointer[T]
	pool  sync.Pool
}

func (p *atomicPool[T]) Get() *T {
	for i := range len(p.slots) {
		if p.slots[i].Load() != nil {
			if ptr := p.slots[i].Swap(nil); ptr != nil {
				return ptr
			}
		}
	}
	return p.pool.Get().(*T)
}

func (p *atomicPool[T]) Put(ptr *T) {
	if ptr == nil {
		return
	}
	for i := range len(p.slots) {
		if p.slots[i].Load() == nil && p.slots[i].CompareAndSwap(nil, ptr) {
			return
		}
	}
	p.pool.Put(ptr)
}

var (
	goroutineStackBufPool = atomicPool[[4096]byte]{
		pool: sync.Pool{
			New: func() any {
				return new([4096]byte)
			},
		},
	}
	allGoroutineStacksBufPool = atomicPool[[16384]byte]{
		pool: sync.Pool{
			New: func() any {
				return new([16384]byte)
			},
		},
	}
	goroutinesCreatedSamplePool = atomicPool[[1]metrics.Sample]{
		pool: sync.Pool{
			New: func() any {
				return &[1]metrics.Sample{{Name: goroutinesCreatedMetric}}
			},
		},
	}
)

func readGoroutinesCreatedInto(samplePtr *[1]metrics.Sample) uint64 {
	if samplePtr[0].Name == "" {
		samplePtr[0].Name = goroutinesCreatedMetric
	}
	metrics.Read(samplePtr[:])
	if samplePtr[0].Value.Kind() == metrics.KindUint64 {
		return samplePtr[0].Value.Uint64()
	}
	return 0
}

func readGoroutinesCreated() uint64 {
	samplePtr := goroutinesCreatedSamplePool.Get()
	val := readGoroutinesCreatedInto(samplePtr)
	goroutinesCreatedSamplePool.Put(samplePtr)
	return val
}

func parseDelimitedUint64(b []byte, delim byte) uint64 {
	var id uint64
	var consumed int
	for consumed < len(b) {
		c := b[consumed]
		if c < '0' || c > '9' {
			break
		}
		id = id*10 + uint64(c-'0')
		consumed++
	}
	if consumed == 0 || consumed >= len(b) || b[consumed] != delim {
		return 0
	}
	return id
}

var tracebackAncestorsMarker = []byte("\n[originating from goroutine ")

func trimGoroutineAncestors(blk []byte) []byte {
	if before, _, ok := bytes.Cut(blk, tracebackAncestorsMarker); ok {
		return before
	}
	return blk
}

func captureCurrentGoroutineStack() ([]byte, *[4096]byte) {
	bufPtr := goroutineStackBufPool.Get()
	n := runtime.Stack(bufPtr[:], false)
	if idx := bytes.Index(bufPtr[:n], tracebackAncestorsMarker); idx >= 0 {
		return bufPtr[:idx], bufPtr
	}
	if n < len(bufPtr) {
		return bufPtr[:n], bufPtr
	}
	goroutineStackBufPool.Put(bufPtr)
	const maxSingleStackSize = 1 << 20
	for size := 8192; size <= maxSingleStackSize; size *= 2 {
		buf := make([]byte, size)
		n = runtime.Stack(buf, false)
		if idx := bytes.Index(buf[:n], tracebackAncestorsMarker); idx >= 0 {
			return buf[:idx], nil
		}
		if n < len(buf) || size == maxSingleStackSize {
			return buf[:n], nil
		}
	}
	return nil, nil
}

func releaseCurrentGoroutineStack(bufPtr *[4096]byte) {
	if bufPtr != nil {
		goroutineStackBufPool.Put(bufPtr)
	}
}

//go:noinline
func currentGoroutineHasFrame(match func(string) bool) bool {
	var stackPCs [256]uintptr
	pcs := stackPCs[:]
	n := runtime.Callers(2, pcs)
	for n == len(pcs) && len(pcs) < (1<<20) {
		pcs = make([]uintptr, len(pcs)*2)
		n = runtime.Callers(2, pcs)
	}
	if n == 0 {
		return false
	}
	frames := runtime.CallersFrames(pcs[:n])
	for {
		fr, more := frames.Next()
		if match(fr.Function) {
			return true
		}
		if !more {
			return false
		}
	}
}

//go:noinline
func captureUnelidedCurrentGoroutineStack(actualGID uint64) []byte {
	var stackPCs [256]uintptr
	pcs := stackPCs[:]
	n := runtime.Callers(2, pcs)
	for n == len(pcs) && len(pcs) < (1<<20) {
		pcs = make([]uintptr, len(pcs)*2)
		n = runtime.Callers(2, pcs)
	}
	if n == 0 {
		return nil
	}
	var buf bytes.Buffer
	buf.Grow(n * 96)
	fmt.Fprintf(&buf, "goroutine %d [running]:\n", actualGID)
	frames := runtime.CallersFrames(pcs[:n])
	for {
		fr, more := frames.Next()
		if fr.Function != "" {
			fmt.Fprintf(&buf, "%s()\n\t%s:%d +0x0\n", fr.Function, fr.File, fr.Line)
		}
		if !more {
			break
		}
	}
	return buf.Bytes()
}

func parseStackGoroutineAndParentID(stack []byte) (gid, parentGID uint64) {
	gid, parentGID, _ = parseStackGoroutineParentAndCreator(stack)
	return gid, parentGID
}

func parseStackGoroutineParentAndCreator(stack []byte) (gid, parentGID uint64, creatorFunc []byte) {
	stack = trimGoroutineAncestors(stack)
	const prefix = "goroutine "
	if bytes.HasPrefix(stack, []byte(prefix)) {
		gid = parseDelimitedUint64(stack[len(prefix):], ' ')
	}
	const createdIn = " in goroutine "
	if idx := bytes.LastIndex(stack, []byte(createdIn)); idx >= 0 {
		if pID := parseDelimitedUint64(stack[idx+len(createdIn):], '\n'); pID != 0 {
			parentGID = pID
			const createdBy = "\ncreated by "
			if cIdx := bytes.LastIndex(stack[:idx], []byte(createdBy)); cIdx >= 0 {
				creatorFunc = stack[cIdx+len(createdBy) : idx]
			}
		}
	}
	return gid, parentGID, creatorFunc
}

const maxAllStacksSize = 16 << 20

func isCompleteAllStacksDump(allStacks []byte) bool {
	return len(allStacks) > 0 && len(allStacks) < maxAllStacksSize
}

var (
	framesElidedMarker     = []byte(" frames elided...")
	stackUnavailableMarker = []byte("stack unavailable")
)

func isTaintedFrameAbsentFromBlock(blk, marker []byte) bool {
	live := trimGoroutineAncestors(blk)
	return !bytes.Contains(live, marker) &&
		!bytes.Contains(live, framesElidedMarker) &&
		!bytes.Contains(live, stackUnavailableMarker)
}

func isTaintedTagClearInStacks(allStacks []byte, tainterGID uint64, marker []byte) bool {
	if !isCompleteAllStacksDump(allStacks) {
		return false // fail closed if stack dump was truncated
	}
	if tainterGID != 0 {
		blk, _, _, found := findGoroutineBlockByID(allStacks, tainterGID)
		if !found {
			return true // tainter goroutine has exited (or idle runtime system goroutine)
		}
		return isTaintedFrameAbsentFromBlock(blk, marker)
	}
	for rem := allStacks; len(rem) > 0; {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		if !isTaintedFrameAbsentFromBlock(blk, marker) {
			return false
		}
	}
	return true
}

func captureAllGoroutineStacks() ([]byte, *[16384]byte) {
	bufPtr := allGoroutineStacksBufPool.Get()
	n := runtime.Stack(bufPtr[:], true)
	if n < len(bufPtr) {
		return bufPtr[:n], bufPtr
	}
	allGoroutineStacksBufPool.Put(bufPtr)
	for size := 32768; size <= maxAllStacksSize; size *= 2 {
		buf := make([]byte, size)
		n = runtime.Stack(buf, true)
		if n < len(buf) || size == maxAllStacksSize {
			return buf[:n], nil
		}
	}
	return nil, nil
}

func releaseAllGoroutineStacks(bufPtr *[16384]byte) {
	if bufPtr != nil {
		allGoroutineStacksBufPool.Put(bufPtr)
	}
}

func nextGoroutineBlock(rem []byte) (blk, rest []byte) {
	for len(rem) > 0 {
		if idx := bytes.Index(rem, []byte("\n\n")); idx >= 0 {
			blk = rem[:idx]
			rest = rem[idx+2:]
		} else {
			blk = rem
			rest = nil
		}
		blk = trimGoroutineAncestors(blk)
		if len(blk) > 0 {
			return blk, rest
		}
		rem = rest
	}
	return nil, nil
}

func skipBalancedBrackets(b []byte) (int, bool) {
	if len(b) == 0 || b[0] != '[' {
		return 0, false
	}
	depth := 0
	for i := range b {
		switch b[i] {
		case '\n':
			return 0, false
		case '[':
			depth++
		case ']':
			depth--
			if depth == 0 {
				return i + 1, true
			}
		}
	}
	return 0, false
}

func isCallFrameBoundary(after []byte) bool {
	if len(after) == 0 {
		return false
	}
	if after[0] == '(' {
		return true
	}
	if after[0] == '[' {
		adv, ok := skipBalancedBrackets(after)
		return ok && adv < len(after) && after[adv] == '('
	}
	return false
}

func matchCreatorLine(line, creatorFunc []byte) bool {
	for len(creatorFunc) > 0 {
		brackIdx := bytes.IndexByte(creatorFunc, '[')
		if brackIdx < 0 {
			if !bytes.HasPrefix(line, creatorFunc) {
				return false
			}
			return isCallFrameBoundary(line[len(creatorFunc):])
		}
		if !bytes.HasPrefix(line, creatorFunc[:brackIdx]) {
			return false
		}
		line = line[brackIdx:]
		creatorFunc = creatorFunc[brackIdx:]
		cAdv, cOK := skipBalancedBrackets(creatorFunc)
		lAdv, lOK := skipBalancedBrackets(line)
		if !cOK || !lOK {
			return false
		}
		creatorFunc = creatorFunc[cAdv:]
		line = line[lAdv:]
	}
	return isCallFrameBoundary(line)
}

func containsCreatorCallFrame(stackPrefix, creatorFunc []byte) bool {
	creatorFunc = trimClosureOffset(creatorFunc)
	if len(creatorFunc) == 0 {
		return false
	}
	brackIdx := bytes.IndexByte(creatorFunc, '[')
	if brackIdx < 0 {
		search := stackPrefix
		for len(search) > len(creatorFunc) {
			idx := bytes.Index(search, creatorFunc)
			if idx < 0 {
				return false
			}
			afterIdx := idx + len(creatorFunc)
			if idx > 0 && search[idx-1] == '\n' && isCallFrameBoundary(search[afterIdx:]) {
				return true
			}
			search = search[idx+1:]
		}
		return false
	}
	if brackIdx == 0 {
		return false
	}
	search := stackPrefix
	for len(search) > brackIdx {
		idx := bytes.Index(search, creatorFunc[:brackIdx])
		if idx < 0 {
			return false
		}
		if idx > 0 && search[idx-1] == '\n' && matchCreatorLine(search[idx:], creatorFunc) {
			return true
		}
		search = search[idx+1:]
	}
	return false
}

func hasCallFrameAboveHook(aboveHook []byte) bool {
	firstNL := bytes.IndexByte(aboveHook, '\n')
	lastNL := bytes.LastIndexByte(aboveHook, '\n')
	return firstNL >= 0 && lastNL > firstNL
}

func isClosureSuffix(suffix []byte) bool {
	if bytes.HasPrefix(suffix, []byte("func")) {
		suffix = suffix[len("func"):]
	}
	if len(suffix) == 0 {
		return false
	}
	for _, b := range suffix {
		if b < '0' || b > '9' {
			return false
		}
	}
	return true
}

func trimClosureOffset(fn []byte) []byte {
	if plusIdx := bytes.IndexByte(fn, '+'); plusIdx > 0 {
		for plusIdx > 0 && (fn[plusIdx-1] == ' ' || fn[plusIdx-1] == '\t') {
			plusIdx--
		}
		return fn[:plusIdx]
	}
	return fn
}

func lastDotOutsideBrackets(s []byte) int {
	brackDepth := 0
	parenDepth := 0
	for i, v := range slices.Backward(s) {
		switch v {
		case ']':
			brackDepth++
		case '[':
			if brackDepth > 0 {
				brackDepth--
			}
		case ')':
			parenDepth++
		case '(':
			if parenDepth > 0 {
				parenDepth--
			}
		case '.':
			if brackDepth == 0 && parenDepth == 0 {
				return i
			}
		}
	}
	return -1
}

func hasDotAfterLastSlash(s []byte) bool {
	slashIdx := bytes.LastIndexByte(s, '/')
	if slashIdx >= 0 {
		s = s[slashIdx+1:]
	}
	return lastDotOutsideBrackets(s) > 0
}

func findClosureOwnerInStack(blk, creatorFunc []byte) []byte {
	curr := trimClosureOffset(creatorFunc)
	dot := lastDotOutsideBrackets(curr)
	if dot <= 0 || !isClosureSuffix(curr[dot+1:]) {
		return nil
	}
	for dot > 0 {
		curr = curr[:dot]
		if !hasDotAfterLastSlash(curr) {
			return nil
		}
		if containsCreatorCallFrame(blk, curr) {
			return curr
		}
		dot = lastDotOutsideBrackets(curr)
	}
	return nil
}

func trimFrameFuncName(fnLine []byte) []byte {
	for i := 0; i < len(fnLine); i++ {
		if fnLine[i] == '.' && i+2 < len(fnLine) && fnLine[i+1] == '(' && fnLine[i+2] == '*' {
			i += 3
			for i < len(fnLine) && fnLine[i] != ')' {
				if fnLine[i] == '[' {
					if adv, ok := skipBalancedBrackets(fnLine[i:]); ok {
						i += adv
						continue
					}
				}
				i++
			}
			continue
		}
		if fnLine[i] == '[' {
			if adv, ok := skipBalancedBrackets(fnLine[i:]); ok {
				i += adv - 1
				continue
			}
		}
		if fnLine[i] == '(' {
			return fnLine[:i]
		}
	}
	return fnLine
}

func popBottomCallFrame(frames []byte) (fnName, rest []byte) {
	tabNL := bytes.LastIndex(frames, []byte("\n\t"))
	if tabNL <= 0 {
		return nil, nil
	}
	fnNL := bytes.LastIndexByte(frames[:tabNL], '\n')
	if fnNL < 0 {
		return nil, nil
	}
	return trimFrameFuncName(frames[fnNL+1 : tabNL]), frames[:fnNL]
}

func sameFuncSymbolIgnoringTypeArgs(a, b []byte) bool {
	if bytes.Equal(a, b) {
		return true
	}
	for len(a) > 0 && len(b) > 0 {
		ai := bytes.IndexByte(a, '[')
		bi := bytes.IndexByte(b, '[')
		if ai != bi {
			return false
		}
		if ai < 0 {
			return bytes.Equal(a, b)
		}
		if !bytes.Equal(a[:ai], b[:bi]) {
			return false
		}
		aAdv, aOK := skipBalancedBrackets(a[ai:])
		bAdv, bOK := skipBalancedBrackets(b[bi:])
		if !aOK || !bOK {
			return false
		}
		a = a[ai+aAdv:]
		b = b[bi+bAdv:]
	}
	return len(a) == 0 && len(b) == 0
}

func hasClosureOwnedBy(aboveHook, blk, owner []byte) bool {
	rest := aboveHook
	const maxFrames = 16
	for range maxFrames {
		var fn []byte
		fn, rest = popBottomCallFrame(rest)
		if len(fn) == 0 {
			return false
		}
		if fnOwner := findClosureOwnerInStack(blk, fn); len(fnOwner) > 0 && sameFuncSymbolIgnoringTypeArgs(fnOwner, owner) {
			return true
		}
	}
	return false
}

func isInternalLRUInterfaceFrame(fn []byte) bool {
	rest, ok := bytes.CutPrefix(fn, []byte("github.com/google/go-lru."))
	if !ok {
		return false
	}
	return bytes.HasPrefix(rest, []byte("Cache[")) ||
		bytes.HasPrefix(rest, []byte("PressureAwareCache[")) ||
		bytes.HasPrefix(rest, []byte("StatsProvider.")) ||
		bytes.HasPrefix(rest, []byte("shardEngine["))
}

func isInternalLRUMethodFrame(fn []byte) bool {
	if isInternalLRUInterfaceFrame(fn) {
		return true
	}
	rest, ok := bytes.CutPrefix(fn, []byte("github.com/google/go-lru.(*"))
	if !ok {
		return false
	}
	return bytes.HasPrefix(rest, []byte("mapCache[")) ||
		bytes.HasPrefix(rest, []byte("radixCache[")) ||
		bytes.HasPrefix(rest, []byte("arenaRadix[")) ||
		bytes.HasPrefix(rest, []byte("shardedCache[")) ||
		bytes.HasPrefix(rest, []byte("evictCallbackQueue[")) ||
		bytes.HasPrefix(rest, []byte("pressureState)"))
}

func isStdlibWaitGroupGoCreator(fn []byte) bool {
	return bytes.Equal(trimClosureOffset(fn), []byte("sync.(*WaitGroup).Go"))
}

func isStdlibWaitGroupGoWrapper(fn []byte) bool {
	return bytes.Equal(trimClosureOffset(fn), []byte("sync.(*WaitGroup).Go.func1"))
}

func blockMatchesCreatorOrOwner(blk, sym []byte) bool {
	return containsCreatorCallFrame(blk, sym) || len(findClosureOwnerInStack(blk, sym)) > 0
}

func isInternalCallbackDispatchFrame(fn []byte) bool {
	if !bytes.HasPrefix(fn, []byte("github.com/google/go-lru.")) {
		return false
	}
	return bytes.Contains(fn, []byte("deliverCallbacks")) ||
		bytes.Contains(fn, []byte("deliverMultiCallbacks")) ||
		bytes.Contains(fn, []byte("tryEnqueuePendingCallback")) ||
		bytes.Contains(fn, []byte("enqueuePendingCallback")) ||
		bytes.Contains(fn, []byte("resolveOnEvict")) ||
		bytes.Contains(fn, []byte("dispatchFastPrimaryPressure")) ||
		bytes.Contains(fn, []byte("invokeFastPrimaryPressure"))
}

type ancestorElidedOpts struct {
	allowElidedHook     bool
	matchCallbackSym    func([]byte) bool
	fastHookMarker      []byte
	fastMarkerAboveHook bool
}

func funcRawSymbolName(cb any) string {
	if cb == nil {
		return ""
	}
	v := reflect.ValueOf(cb)
	if v.Kind() != reflect.Func || v.IsNil() {
		return ""
	}
	pc := v.Pointer()
	if pc == 0 {
		return ""
	}
	fn := runtime.FuncForPC(pc)
	if fn == nil {
		return ""
	}
	return fn.Name()
}

func funcSymbolBytes(cb any) []byte {
	name := strings.TrimSuffix(funcRawSymbolName(cb), "-fm")
	if name == "" {
		return nil
	}
	return []byte(name)
}

func stepReverseBracketDepth(b byte, brackDepth, parenDepth int) (int, int) {
	switch b {
	case ']':
		return brackDepth + 1, parenDepth
	case '[':
		return max(0, brackDepth-1), parenDepth
	case ')':
		return brackDepth, parenDepth + 1
	case '(':
		return brackDepth, max(0, parenDepth-1)
	}
	return brackDepth, parenDepth
}

func trimAfterLastSlashOutsideBrackets(s []byte) []byte {
	brackDepth := 0
	parenDepth := 0
	for i, v := range slices.Backward(s) {
		if v == '/' && brackDepth == 0 && parenDepth == 0 {
			return s[i+1:]
		}
		brackDepth, parenDepth = stepReverseBracketDepth(v, brackDepth, parenDepth)
	}
	return s
}

func hasDotAfterLastSlashOutsideBrackets(s []byte) bool {
	return lastDotOutsideBrackets(trimAfterLastSlashOutsideBrackets(s)) > 0
}

func interfaceMethodValueName(base []byte) []byte {
	dot := lastDotOutsideBrackets(base)
	if dot <= 0 || dot+1 >= len(base) {
		return nil
	}
	recv := base[:dot]
	if recv[len(recv)-1] == ')' {
		return nil
	}
	return base[dot+1:]
}

func matchesMethodSymbolName(sym, method []byte) bool {
	if len(method) == 0 {
		return false
	}
	dot := lastDotOutsideBrackets(sym)
	if dot <= 0 || dot+1 >= len(sym) {
		return false
	}
	if !bytes.Equal(sym[dot+1:], method) {
		return false
	}
	return hasDotAfterLastSlashOutsideBrackets(sym[:dot])
}

func matchesRegisteredCallbackFunc(sym []byte, cb any) bool {
	sym = bytes.TrimSuffix(trimClosureOffset(sym), []byte("-fm"))
	if len(sym) == 0 {
		return false
	}
	rawName := funcRawSymbolName(cb)
	if rawName == "" {
		return false
	}
	base, isMethodVal := strings.CutSuffix(rawName, "-fm")
	if sameFuncSymbolIgnoringTypeArgs(sym, []byte(base)) {
		return true
	}
	if !isMethodVal {
		return false
	}
	method := interfaceMethodValueName([]byte(base))
	return len(method) > 0 && matchesMethodSymbolName(sym, method)
}

func (p *pressureState) matchesRegisteredEvictCallbackSym(sym []byte) bool {
	sym = bytes.TrimSuffix(trimClosureOffset(sym), []byte("-fm"))
	if len(sym) == 0 {
		return false
	}
	return matchesRegisteredCallbackFunc(sym, p.options.OnEvictValue) ||
		matchesRegisteredCallbackFunc(sym, p.options.OnEvictEntry)
}

func (p *pressureState) matchesRegisteredPressureFuncSym(sym []byte) bool {
	sym = bytes.TrimSuffix(trimClosureOffset(sym), []byte("-fm"))
	if len(sym) == 0 || p.options.PressureFunc == nil {
		return false
	}
	return matchesRegisteredCallbackFunc(sym, p.options.PressureFunc)
}

func isMethodValueCallbackWrapper(fn []byte, matchCallbackSym func([]byte) bool) bool {
	if matchCallbackSym == nil {
		return false
	}
	base, ok := bytes.CutSuffix(trimClosureOffset(fn), []byte("-fm"))
	return ok && len(base) > 0 && matchCallbackSym(base)
}

func isDirectCallbackEntrySym(sym, directEntry []byte, matchCallbackSym func([]byte) bool) bool {
	if len(directEntry) == 0 {
		return false
	}
	if isMethodValueCallbackWrapper(sym, matchCallbackSym) {
		return true
	}
	trimmed := bytes.TrimSuffix(trimClosureOffset(sym), []byte("-fm"))
	return len(trimmed) > 0 && sameFuncSymbolIgnoringTypeArgs(directEntry, trimmed)
}

func popDirectCallbackEntry(prefix []byte, matchCallbackSym func([]byte) bool) (trimmed, rest []byte, sawDispatch bool) {
	rest = prefix
	for range 8 {
		var entryFn []byte
		entryFn, rest = popBottomCallFrame(rest)
		if len(entryFn) == 0 {
			return nil, nil, false
		}
		if isInternalCallbackDispatchFrame(entryFn) || isMethodValueCallbackWrapper(entryFn, matchCallbackSym) {
			sawDispatch = true
			continue
		}
		trimmed = bytes.TrimSuffix(trimClosureOffset(entryFn), []byte("-fm"))
		if len(trimmed) == 0 {
			return nil, nil, false
		}
		return trimmed, rest, sawDispatch
	}
	return nil, nil, false
}

func directCallbackEntryAboveHook(blk []byte, hookIdx int, matchCallbackSym func([]byte) bool) []byte {
	if hookIdx <= 0 {
		return nil
	}
	trimmed, rest, _ := popDirectCallbackEntry(blk[:hookIdx], matchCallbackSym)
	if len(trimmed) == 0 || containsCreatorCallFrame(rest, trimmed) {
		return nil
	}
	return trimmed
}

func directCallbackEntryAboveElidedSplit(blk []byte, elidedIdx int, matchCallbackSym func([]byte) bool) []byte {
	if elidedIdx <= 0 {
		return nil
	}
	trimmed, rest, sawDispatch := popDirectCallbackEntry(blk[:elidedIdx], matchCallbackSym)
	if len(trimmed) == 0 {
		return nil
	}
	if !sawDispatch && (matchCallbackSym == nil || !matchCallbackSym(trimmed)) {
		return nil
	}
	if containsCreatorCallFrame(rest, trimmed) {
		return nil
	}
	return trimmed
}

func isOnlyDirectCallbackEntryAboveElidedSplit(blk []byte, elidedIdx int, currCreator []byte, matchCallbackSym func([]byte) bool) bool {
	directEntry := directCallbackEntryAboveElidedSplit(blk, elidedIdx, matchCallbackSym)
	return isDirectCallbackEntrySym(currCreator, directEntry, matchCallbackSym)
}

func isClosureFuncName(fn []byte) bool {
	curr := trimClosureOffset(fn)
	dot := lastDotOutsideBrackets(curr)
	return dot > 0 && isClosureSuffix(curr[dot+1:])
}

func isWrapperEntryFrame(fn, currCreator []byte) bool {
	fn = trimClosureOffset(fn)
	if !isClosureFuncName(fn) {
		return true
	}
	creator := trimClosureOffset(currCreator)
	if len(creator) == 0 || isClosureFuncName(creator) {
		return false
	}
	if dot := lastDotOutsideBrackets(fn); dot > 0 {
		return sameFuncSymbolIgnoringTypeArgs(fn[:dot], creator)
	}
	return false
}

func blockOwnsExitedChild(blk, currCreator, currChildStack []byte) bool {
	blk = trimGoroutineAncestors(blk)
	currChildStack = trimGoroutineAncestors(currChildStack)
	if len(currCreator) > 0 && !isInternalLRUMethodFrame(currCreator) && !isStdlibWaitGroupGoCreator(currCreator) {
		if blockMatchesCreatorOrOwner(blk, currCreator) {
			return true
		}
	}
	const createdBy = "\ncreated by "
	end := bytes.LastIndex(currChildStack, []byte(createdBy))
	if end <= 0 {
		return false
	}
	rest := currChildStack[:end]
	for checked := 0; checked < 2; {
		var fn []byte
		fn, rest = popBottomCallFrame(rest)
		if len(fn) == 0 || isInternalLRUMethodFrame(fn) {
			return false
		}
		if isStdlibWaitGroupGoWrapper(fn) {
			continue
		}
		if blockMatchesCreatorOrOwner(blk, fn) {
			return true
		}
		if checked == 0 && isWrapperEntryFrame(fn, currCreator) {
			checked++
			continue
		}
		return false
	}
	return false
}

func findLiveIntermediateAncestorInAllStacks(allStacks, currCreator, currChildStack []byte, callerGID uint64, bridgedGIDs []uint64, matchAncestor, rejectGID func(uint64) bool) (bridgeGID, nextParentGID uint64, nextCreator, bridgeBlk []byte) {
	for rem := allStacks; len(rem) > 0; {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		gid, parentGID, creator := parseStackGoroutineParentAndCreator(blk)
		if gid == 0 || gid == callerGID || parentGID == 0 || matchAncestor(gid) || isRejectedAncestorGID(gid, rejectGID) {
			continue
		}
		if slices.Contains(bridgedGIDs, gid) {
			continue
		}
		if blockOwnsExitedChild(blk, currCreator, currChildStack) {
			return gid, parentGID, creator, blk
		}
	}
	return 0, 0, nil, nil
}

func findGoroutineBlockByID(allStacks []byte, targetGID uint64) (blk []byte, nextParentGID uint64, nextCreator []byte, found bool) {
	for rem := allStacks; len(rem) > 0; {
		blk, rem = nextGoroutineBlock(rem)
		gid, parentGID, creator := parseStackGoroutineParentAndCreator(blk)
		if gid == targetGID {
			return blk, parentGID, creator, true
		}
	}
	return nil, 0, nil, false
}

const maxBridgeHops = 8

type ancestorBridgeState struct {
	callerGID        uint64
	exitedCreator    []byte
	exitedChildStack []byte
	bridgedGIDs      [maxBridgeHops]uint64
	bridgeCount      int
}

func (s *ancestorBridgeState) backtrack(allStacks []byte, matchAncestor, rejectGID func(uint64) bool) (nextParentGID uint64, nextCreator, bridgeBlk []byte, ok bool) {
	if s.bridgeCount == 0 || s.bridgeCount >= maxBridgeHops {
		return 0, nil, nil, false
	}
	bridgeGID, pGID, creator, blk := findLiveIntermediateAncestorInAllStacks(
		allStacks, s.exitedCreator, s.exitedChildStack, s.callerGID, s.bridgedGIDs[:s.bridgeCount], matchAncestor, rejectGID,
	)
	if bridgeGID == 0 {
		return 0, nil, nil, false
	}
	s.bridgedGIDs[s.bridgeCount] = bridgeGID
	s.bridgeCount++
	return pGID, creator, blk, true
}

func (s *ancestorBridgeState) bridgeExited(allStacks, currCreator, currChildStack []byte, matchAncestor, rejectGID func(uint64) bool) (nextParentGID uint64, nextCreator, bridgeBlk []byte, ok bool) {
	if s.bridgeCount >= maxBridgeHops {
		return 0, nil, nil, false
	}
	if bridgeGID, pGID, creator, blk := findLiveIntermediateAncestorInAllStacks(
		allStacks, currCreator, currChildStack, s.callerGID, s.bridgedGIDs[:s.bridgeCount], matchAncestor, rejectGID,
	); bridgeGID != 0 {
		if s.bridgeCount == 0 {
			s.exitedCreator = currCreator
			s.exitedChildStack = currChildStack
		}
		s.bridgedGIDs[s.bridgeCount] = bridgeGID
		s.bridgeCount++
		return pGID, creator, blk, true
	}
	return s.backtrack(allStacks, matchAncestor, rejectGID)
}

func findAncestorCreatorAboveHook(allStacks, callerStack []byte, parentGID uint64, creatorFunc, hookName []byte, matchAncestor func(uint64) bool) (uint64, bool) {
	gid, ok, _ := findAncestorCreatorAboveHookOpts(allStacks, callerStack, parentGID, creatorFunc, hookName, matchAncestor, nil, ancestorElidedOpts{allowElidedHook: true})
	return gid, ok
}

func isRejectedAncestorGID(currGID uint64, rejectGID func(uint64) bool) bool {
	return rejectGID != nil && rejectGID(currGID)
}

func handleRejectedAncestorGID(bridge *ancestorBridgeState, allStacks []byte, matchAncestor, rejectGID func(uint64) bool) (uint64, []byte, []byte, bool) {
	if bridge.bridgeCount == 0 {
		return 0, nil, nil, false
	}
	return bridge.backtrack(allStacks, matchAncestor, rejectGID)
}

func stepBridgeOrRejectedAncestor(bridge *ancestorBridgeState, missingCurr bool, allStacks []byte, matchAncestor, rejectGID func(uint64) bool) (uint64, []byte, []byte, bool) {
	if missingCurr {
		return bridge.backtrack(allStacks, matchAncestor, rejectGID)
	}
	return handleRejectedAncestorGID(bridge, allStacks, matchAncestor, rejectGID)
}

func resolveFastHookMarkerSplitIdx(blk, hookName, fastHookMarker []byte, fastMarkerAboveHook bool) (int, bool) {
	if len(fastHookMarker) == 0 {
		return -1, false
	}
	mIdx := bytes.Index(blk, fastHookMarker)
	if mIdx <= 0 {
		return -1, false
	}
	if !fastMarkerAboveHook {
		searchStart := 0
		if eIdx := bytes.LastIndex(blk[:mIdx], framesElidedMarker); eIdx >= 0 {
			searchStart = eIdx + len(framesElidedMarker)
		}
		if rel := bytes.LastIndex(blk[searchStart:mIdx], hookName); rel >= 0 {
			if idx := searchStart + rel; idx > 0 {
				return idx, true
			}
		}
		return -1, true
	}
	tail := blk[mIdx:]
	if eIdx := bytes.Index(tail, framesElidedMarker); eIdx >= 0 {
		tail = tail[:eIdx]
	}
	if rel := bytes.Index(tail, hookName); rel >= 0 {
		return mIdx + rel, true
	}
	return mIdx, true
}

func scanNestedHookSplitIdx(blk, hookName []byte, elidedOpts ancestorElidedOpts, firstIdx, lastIdx int) int {
	if elidedOpts.matchCallbackSym == nil {
		return lastIdx
	}
	matchedCount := 0
	lastMatchedIdx := -1
	for pos := firstIdx; pos >= 0 && pos <= lastIdx; {
		trimmed, _, _ := popDirectCallbackEntry(blk[:pos], elidedOpts.matchCallbackSym)
		if len(trimmed) > 0 && elidedOpts.matchCallbackSym(trimmed) {
			matchedCount++
			lastMatchedIdx = pos
		}
		nextStart := pos + len(hookName)
		if nextStart > lastIdx {
			break
		}
		rel := bytes.Index(blk[nextStart:], hookName)
		if rel < 0 {
			break
		}
		pos = nextStart + rel
	}
	if matchedCount > 0 {
		return lastMatchedIdx
	}
	if !elidedOpts.allowElidedHook {
		return -1
	}
	return lastIdx
}

func resolveHookSplitIdx(blk, hookName []byte, elidedOpts ancestorElidedOpts) int {
	if len(hookName) == 0 {
		return -1
	}
	if idx, decided := resolveFastHookMarkerSplitIdx(blk, hookName, elidedOpts.fastHookMarker, elidedOpts.fastMarkerAboveHook); decided {
		return idx
	}
	firstIdx := bytes.Index(blk, hookName)
	if firstIdx < 0 {
		return -1
	}
	lastIdx := bytes.LastIndex(blk, hookName)
	if firstIdx == lastIdx && (elidedOpts.allowElidedHook || elidedOpts.matchCallbackSym == nil) {
		return lastIdx
	}
	return scanNestedHookSplitIdx(blk, hookName, elidedOpts, firstIdx, lastIdx)
}

func matchesTargetBlockAboveHookOpts(blk, hookName []byte, elidedOpts ancestorElidedOpts) bool {
	blk = trimGoroutineAncestors(blk)
	if hookIdx := resolveHookSplitIdx(blk, hookName, elidedOpts); hookIdx >= 0 {
		return hasCallFrameAboveHook(blk[:hookIdx])
	}
	return elidedOpts.allowElidedHook && bytes.Contains(blk, framesElidedMarker)
}

func matchesTargetBlockAboveHook(blk, hookName []byte) bool {
	return matchesTargetBlockAboveHookOpts(blk, hookName, ancestorElidedOpts{allowElidedHook: true})
}

func findAncestorCreatorAboveHookOpts(allStacks, callerStack []byte, parentGID uint64, creatorFunc, hookName []byte, matchAncestor, rejectGID func(uint64) bool, elidedOpts ancestorElidedOpts) (uint64, bool, bool) {
	if parentGID == 0 {
		return 0, false, false
	}
	callerStack = trimGoroutineAncestors(callerStack)
	if len(allStacks) == 0 {
		var bufPtr *[16384]byte
		allStacks, bufPtr = captureAllGoroutineStacks()
		defer releaseAllGoroutineStacks(bufPtr)
	}
	callerGID, _ := parseStackGoroutineAndParentID(callerStack)
	currGID, currCreator, currChildStack := parentGID, creatorFunc, callerStack
	bridge := ancestorBridgeState{
		callerGID:        callerGID,
		exitedCreator:    creatorFunc,
		exitedChildStack: callerStack,
	}
	const maxAncestorHops = 4096
	for range maxAncestorHops {
		var ok bool
		if currGID == 0 || isRejectedAncestorGID(currGID, rejectGID) {
			currGID, currCreator, currChildStack, ok = stepBridgeOrRejectedAncestor(&bridge, currGID == 0, allStacks, matchAncestor, rejectGID)
			if !ok {
				return 0, false, false
			}
			continue
		}
		blk, nextParentGID, nextCreator, foundBlock := findGoroutineBlockByID(allStacks, currGID)
		if !foundBlock {
			if gid, _, matched := matchAncestorFallbackForExactPostHook(allStacks, currCreator, currChildStack, creatorFunc, callerStack, hookName, matchAncestor, rejectGID, elidedOpts); matched {
				return gid, true, true
			}
			currGID, currCreator, currChildStack, ok = bridge.bridgeExited(allStacks, currCreator, currChildStack, matchAncestor, rejectGID)
			if !ok {
				return 0, false, false
			}
			continue
		}
		if !matchAncestor(currGID) {
			currGID, currCreator, currChildStack = nextParentGID, nextCreator, blk
			continue
		}
		if matchesTargetBlockAboveHookOpts(blk, hookName, elidedOpts) {
			return currGID, true, bridge.bridgeCount > 0
		}
		currGID, currCreator, currChildStack, ok = bridge.backtrack(allStacks, matchAncestor, rejectGID)
		if !ok {
			return 0, false, false
		}
	}
	gid, _, matched := matchAncestorFallbackForExactPostHook(allStacks, currCreator, currChildStack, creatorFunc, callerStack, hookName, matchAncestor, rejectGID, elidedOpts)
	return gid, matched, matched
}

func belowHookForOwner(belowHook, belowOuterHook, directEntry, owner []byte) []byte {
	if len(belowOuterHook) > 0 && len(directEntry) > 0 && sameFuncSymbolIgnoringTypeArgs(owner, directEntry) {
		return belowOuterHook
	}
	return belowHook
}

func aboveHookOwnsSymbol(blk, aboveHook, belowOuterHook, directEntry, sym []byte) bool {
	if len(sym) == 0 {
		return false
	}
	belowHook := blk[len(aboveHook):]
	if containsCreatorCallFrame(aboveHook, sym) && !containsCreatorCallFrame(belowHook, sym) {
		return true
	}
	if owner := findClosureOwnerInStack(aboveHook, sym); len(owner) > 0 && !containsCreatorCallFrame(belowHookForOwner(belowHook, belowOuterHook, directEntry, owner), owner) {
		return true
	}
	owner := findClosureOwnerInStack(blk, sym)
	return len(owner) > 0 && !containsCreatorCallFrame(belowHookForOwner(belowHook, belowOuterHook, directEntry, owner), owner) && hasClosureOwnedBy(aboveHook, blk, owner)
}

func deepestClosureMatchLen(blk, sym []byte) int {
	sym = trimClosureOffset(sym)
	if len(sym) == 0 {
		return 0
	}
	if containsCreatorCallFrame(blk, sym) {
		return len(sym)
	}
	if owner := findClosureOwnerInStack(blk, sym); len(owner) > 0 {
		return len(owner)
	}
	return 0
}

func maxLiveRejectedClosureMatchLen(allStacks, sym []byte, rejectGID func(uint64) bool) int {
	if len(sym) == 0 || rejectGID == nil {
		return 0
	}
	best := 0
	for rem := allStacks; len(rem) > 0; {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		gid, _ := parseStackGoroutineAndParentID(blk)
		if gid != 0 && rejectGID(gid) {
			if d := deepestClosureMatchLen(trimGoroutineAncestors(blk), sym); d > best {
				best = d
			}
		}
	}
	return best
}

func aboveHookOwnsSymbolWithReject(allStacks, blk, aboveHook, belowOuterHook, directEntry, sym []byte, rejectGID func(uint64) bool) bool {
	if !aboveHookOwnsSymbol(blk, aboveHook, belowOuterHook, directEntry, sym) {
		return false
	}
	if rejectGID == nil {
		return true
	}
	rejectedDepth := maxLiveRejectedClosureMatchLen(allStacks, sym, rejectGID)
	return rejectedDepth == 0 || deepestClosureMatchLen(aboveHook, sym) >= rejectedDepth
}

func isStoppedChildBottomFrame(fn, directEntry []byte, matchCallbackSym func([]byte) bool) bool {
	return len(fn) == 0 || isInternalLRUMethodFrame(fn) || isDirectCallbackEntrySym(fn, directEntry, matchCallbackSym)
}

func aboveHookOwnsExitedChildWithReject(allStacks, blk []byte, hookIdx int, belowOuterHook, currCreator, childStack []byte, rejectGID func(uint64) bool, directEntry []byte, matchCallbackSym func([]byte) bool) bool {
	if isDirectCallbackEntrySym(currCreator, directEntry, matchCallbackSym) {
		return false
	}
	blk = trimGoroutineAncestors(blk)
	if hookIdx <= 0 || hookIdx > len(blk) {
		return false
	}
	childStack = trimGoroutineAncestors(childStack)
	aboveHook := blk[:hookIdx]
	if !isInternalLRUMethodFrame(currCreator) && !isStdlibWaitGroupGoCreator(currCreator) &&
		aboveHookOwnsSymbolWithReject(allStacks, blk, aboveHook, belowOuterHook, directEntry, currCreator, rejectGID) {
		return true
	}
	end := bytes.LastIndex(childStack, []byte("\ncreated by "))
	if end <= 0 {
		return false
	}
	rest := childStack[:end]
	const maxBottomFrames = 8
	for range maxBottomFrames {
		var fn []byte
		fn, rest = popBottomCallFrame(rest)
		if isStoppedChildBottomFrame(fn, directEntry, matchCallbackSym) {
			return false
		}
		if isStdlibWaitGroupGoWrapper(fn) {
			continue
		}
		if aboveHookOwnsSymbolWithReject(allStacks, blk, aboveHook, belowOuterHook, directEntry, fn, rejectGID) {
			return true
		}
	}
	return false
}

func aboveHookOwnsExitedChild(blk []byte, hookIdx int, currCreator, childStack []byte) bool {
	return aboveHookOwnsExitedChildWithReject(nil, blk, hookIdx, nil, currCreator, childStack, nil, nil, nil)
}

func findElidedLineStart(blk []byte) int {
	idx := bytes.Index(blk, framesElidedMarker)
	if idx <= 0 {
		return -1
	}
	nl := bytes.LastIndexByte(blk[:idx], '\n')
	if nl <= 0 {
		return -1
	}
	return nl
}

func resolvePostHookSplitAndDirectEntry(blk, hookName []byte, elidedOpts ancestorElidedOpts) (splitIdx int, directEntry, belowOuterHook []byte, ok bool) {
	if splitIdx = resolveHookSplitIdx(blk, hookName, elidedOpts); splitIdx > 0 {
		if lastHookIdx := bytes.LastIndex(blk, hookName); lastHookIdx > splitIdx {
			belowOuterHook = blk[lastHookIdx:]
		}
		return splitIdx, directCallbackEntryAboveHook(blk, splitIdx, elidedOpts.matchCallbackSym), belowOuterHook, true
	}
	if !elidedOpts.allowElidedHook {
		return 0, nil, nil, false
	}
	splitIdx = findElidedLineStart(blk)
	if splitIdx <= 0 {
		return 0, nil, nil, false
	}
	return splitIdx, directCallbackEntryAboveElidedSplit(blk, splitIdx, elidedOpts.matchCallbackSym), nil, true
}

func matchAncestorFallbackForExactPostHook(allStacks, currCreator, currChildStack, callerCreator, callerStack, hookName []byte, matchAncestor, rejectGID func(uint64) bool, elidedOpts ancestorElidedOpts) (uint64, []byte, bool) {
	currChildStack = trimGoroutineAncestors(currChildStack)
	callerStack = trimGoroutineAncestors(callerStack)
	hasDistinctCaller := len(callerStack) > 0 && (len(currChildStack) == 0 || &callerStack[0] != &currChildStack[0])
	for rem := allStacks; len(rem) > 0; {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		gid, _ := parseStackGoroutineAndParentID(blk)
		if gid == 0 || !matchAncestor(gid) {
			continue
		}
		blk = trimGoroutineAncestors(blk)
		splitIdx, directEntry, belowOuterHook, ok := resolvePostHookSplitAndDirectEntry(blk, hookName, elidedOpts)
		if !ok {
			continue
		}
		if aboveHookOwnsExitedChildWithReject(allStacks, blk, splitIdx, belowOuterHook, currCreator, currChildStack, rejectGID, directEntry, elidedOpts.matchCallbackSym) ||
			(hasDistinctCaller && aboveHookOwnsExitedChildWithReject(allStacks, blk, splitIdx, belowOuterHook, callerCreator, callerStack, rejectGID, directEntry, elidedOpts.matchCallbackSym)) {
			return gid, blk, true
		}
	}
	return 0, nil, false
}

const (
	numPressureHookTags   = 8
	fastPrimaryTagTainted = uint64(1)
	evictHoldActiveBit    = uint64(1)
	evictHoldFastTagBit   = uint64(2)
	evictHoldTagShift     = 2
	evictHoldTagMask      = uint64(numPressureHookTags - 1)
	evictHoldIdxShift     = 5
)

var (
	nextPressureHookID     atomic.Uint64
	fastPrimaryTagOwner    [numPressureHookTags]atomic.Uint64
	fastPrimaryReclaimMu   sync.Mutex // pure leaf mutex; never acquires any other lock
	fastPrimaryTaintedGIDs [numPressureHookTags]uint64
	fastEvictTagLeaseMu    sync.Mutex
	fastEvictTagOwners     [numPressureHookTags]weak.Pointer[pressureState]
	fastEvictTaintedMask   uint8
	fastEvictTaintedGIDs   [numPressureHookTags]uint64

	fastPrimarySamplerMarkers = [numPressureHookTags][]byte{
		[]byte("invokeFastPrimaryPressure0("),
		[]byte("invokeFastPrimaryPressure1("),
		[]byte("invokeFastPrimaryPressure2("),
		[]byte("invokeFastPrimaryPressure3("),
		[]byte("invokeFastPrimaryPressure4("),
		[]byte("invokeFastPrimaryPressure5("),
		[]byte("invokeFastPrimaryPressure6("),
		[]byte("invokeFastPrimaryPressure7("),
	}

	fastEvictCallbackMarkers = [numPressureHookTags][]byte{
		[]byte("invokeFastEvictCallbacks0("),
		[]byte("invokeFastEvictCallbacks1("),
		[]byte("invokeFastEvictCallbacks2("),
		[]byte("invokeFastEvictCallbacks3("),
		[]byte("invokeFastEvictCallbacks4("),
		[]byte("invokeFastEvictCallbacks5("),
		[]byte("invokeFastEvictCallbacks6("),
		[]byte("invokeFastEvictCallbacks7("),
	}

	fastPrimarySamplerFuncSuffixes = [numPressureHookTags]string{
		"(*pressureState).invokeFastPrimaryPressure0",
		"(*pressureState).invokeFastPrimaryPressure1",
		"(*pressureState).invokeFastPrimaryPressure2",
		"(*pressureState).invokeFastPrimaryPressure3",
		"(*pressureState).invokeFastPrimaryPressure4",
		"(*pressureState).invokeFastPrimaryPressure5",
		"(*pressureState).invokeFastPrimaryPressure6",
		"(*pressureState).invokeFastPrimaryPressure7",
	}

	fastEvictCallbackFuncSuffixes = [numPressureHookTags]string{
		").invokeFastEvictCallbacks0",
		").invokeFastEvictCallbacks1",
		").invokeFastEvictCallbacks2",
		").invokeFastEvictCallbacks3",
		").invokeFastEvictCallbacks4",
		").invokeFastEvictCallbacks5",
		").invokeFastEvictCallbacks6",
		").invokeFastEvictCallbacks7",
	}
)

func currentStackHasFastEvictTag(stack []byte, tag uint32) bool {
	if bytes.Contains(stack, fastEvictCallbackMarkers[tag]) {
		return true
	}
	if !bytes.Contains(stack, framesElidedMarker) {
		return false
	}
	suffix := fastEvictCallbackFuncSuffixes[tag]
	return currentGoroutineHasFrame(func(fn string) bool {
		return strings.Contains(fn, "(*evictCallbackQueue[") && strings.HasSuffix(fn, suffix)
	})
}

func currentStackHasFastPrimaryTag(stack []byte, tag uint32) bool {
	if bytes.Contains(stack, fastPrimarySamplerMarkers[tag]) {
		return true
	}
	if !bytes.Contains(stack, framesElidedMarker) {
		return false
	}
	suffix := fastPrimarySamplerFuncSuffixes[tag]
	return currentGoroutineHasFrame(func(fn string) bool {
		return strings.HasSuffix(fn, suffix)
	})
}

var (
	byteStrings       [256]string
	twoDigitStrings   [100]string
	threeDigitStrings [1000]string
	fourDigitsAll     string
)

func init() {
	var raw [256]byte
	for i := range 256 {
		raw[i] = byte(i)
	}
	all := string(raw[:])
	for i := range 256 {
		byteStrings[i] = all[i : i+1]
	}
	var digitsRaw [200]byte
	for i := range 100 {
		digitsRaw[i*2] = byte('0' + i/10)
		digitsRaw[i*2+1] = byte('0' + i%10)
	}
	allDigits := string(digitsRaw[:])
	for i := range 100 {
		twoDigitStrings[i] = allDigits[i*2 : i*2+2]
	}
	var threeDigitsRaw [3000]byte
	for i := range 1000 {
		threeDigitsRaw[i*3] = byte('0' + i/100)
		threeDigitsRaw[i*3+1] = byte('0' + (i/10)%10)
		threeDigitsRaw[i*3+2] = byte('0' + i%10)
	}
	allThreeDigits := string(threeDigitsRaw[:])
	for i := range 1000 {
		threeDigitStrings[i] = allThreeDigits[i*3 : i*3+3]
	}
	fourDigitsRaw := make([]byte, 40000)
	for i := range 10000 {
		fourDigitsRaw[i*4] = byte('0' + i/1000)
		fourDigitsRaw[i*4+1] = byte('0' + (i/100)%10)
		fourDigitsRaw[i*4+2] = byte('0' + (i/10)%10)
		fourDigitsRaw[i*4+3] = byte('0' + i%10)
	}
	fourDigitsAll = string(fourDigitsRaw)
	discoverRuntimeGoidOffsets()
}

func parseTwoASCIIDigits(c0, c1 byte) (int, bool) {
	d0, d1 := c0-'0', c1-'0'
	if d0 < 10 && d1 < 10 {
		return int(d0)*10 + int(d1), true
	}
	return 0, false
}

func parseThreeASCIIDigits(c0, c1, c2 byte) (int, bool) {
	d0, d1, d2 := c0-'0', c1-'0', c2-'0'
	if d0 < 10 && d1 < 10 && d2 < 10 {
		return int(d0)*100 + int(d1)*10 + int(d2), true
	}
	return 0, false
}

func parseFourASCIIDigits(c0, c1, c2, c3 byte) (int, bool) {
	d0, d1, d2, d3 := c0-'0', c1-'0', c2-'0', c3-'0'
	if d0 < 10 && d1 < 10 && d2 < 10 && d3 < 10 {
		return int(d0)*1000 + int(d1)*100 + int(d2)*10 + int(d3), true
	}
	return 0, false
}

func cloneMultiBytePrefix(s string) string {
	switch len(s) {
	case 2:
		if idx, ok := parseTwoASCIIDigits(s[0], s[1]); ok {
			return twoDigitStrings[idx]
		}
	case 3:
		if idx, ok := parseThreeASCIIDigits(s[0], s[1], s[2]); ok {
			return threeDigitStrings[idx]
		}
	case 4:
		if idx, ok := parseFourASCIIDigits(s[0], s[1], s[2], s[3]); ok {
			return fourDigitsAll[idx*4 : idx*4+4]
		}
	}
	return strings.Clone(s)
}

// clonePrefix returns an independent copy of s that never shares s's underlying backing array,
// using preallocated 1-byte and 2..4-digit strings to avoid heap allocations.
func clonePrefix(s string) string {
	switch len(s) {
	case 0:
		return ""
	case 1:
		return byteStrings[s[0]]
	default:
		return cloneMultiBytePrefix(s)
	}
}

func concatFourDigitPrefix(a, b string) (string, bool) {
	var c0, c1, c2, c3 byte
	switch len(a) {
	case 1:
		c0, c1, c2, c3 = a[0], b[0], b[1], b[2]
	case 2:
		c0, c1, c2, c3 = a[0], a[1], b[0], b[1]
	default:
		c0, c1, c2, c3 = a[0], a[1], a[2], b[0]
	}
	if idx, ok := parseFourASCIIDigits(c0, c1, c2, c3); ok {
		return fourDigitsAll[idx*4 : idx*4+4], true
	}
	return "", false
}

// concatPrefix concatenates two non-empty radix prefix edges, using preallocated
// 2..4-digit strings when applicable to avoid heap allocations during path compression.
func concatPrefix(a, b string) string {
	n := len(a) + len(b)
	switch {
	case n == 2 && len(a) == 1:
		if idx, ok := parseTwoASCIIDigits(a[0], b[0]); ok {
			return twoDigitStrings[idx]
		}
	case n == 3 && len(a) > 0 && len(b) > 0:
		c1 := b[0]
		if len(a) == 2 {
			c1 = a[1]
		}
		if idx, ok := parseThreeASCIIDigits(a[0], c1, b[len(b)-1]); ok {
			return threeDigitStrings[idx]
		}
	case n == 4 && len(a) > 0 && len(b) > 0:
		if s, ok := concatFourDigitPrefix(a, b); ok {
			return s
		}
	}
	return a + b
}

// longestCommonPrefix finds the length of the longest common prefix of a and b.
func longestCommonPrefix(a, b string) int {
	n := min(len(a), len(b))
	i := 0
	if n >= 8 {
		ab := unsafe.Slice(unsafe.StringData(a), n)
		bb := unsafe.Slice(unsafe.StringData(b), n)
		for ; i <= n-8; i += 8 {
			// Under little-endian byte order, the lowest-indexed differing byte occupies the
			// least-significant non-zero bits of diff, so TrailingZeros64(diff) >> 3 (dividing
			// bit offset by 8) yields the exact byte offset of the first mismatch within the 8-byte word.
			if diff := binary.LittleEndian.Uint64(ab[i:]) ^ binary.LittleEndian.Uint64(bb[i:]); diff != 0 {
				return i + (bits.TrailingZeros64(diff) >> 3)
			}
		}
	}
	for ; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

// computeTargetSize safely computes uint64(float64(maxSize) * retention) without
// float64-to-uint64 overflow at math.MaxUint64 or zero-truncation when maxSize == 1 and retention > 0.
func computeTargetSize(maxSize uint64, retention float64) uint64 {
	if retention <= 0.0 {
		return 0
	}
	if retention >= 1.0 {
		return maxSize
	}
	f := float64(maxSize) * retention
	if f >= float64(maxSize) || f >= float64(math.MaxUint64) {
		return maxSize
	}
	target := uint64(f)
	if target == 0 && maxSize > 0 {
		return 1
	}
	return target
}

// pressureState encapsulates lock-free memory-pressure sampling, reclamation epoch tracking,
// and shared compaction/zero-size entry watermarks embedded across all three cache backends.
type pressureState struct {
	options Options

	peakEntryLen           int
	deletedSinceCompact    int
	zeroSizeCount          int
	lastReclaimedZeroCount int
	lastReclaimedLen       int
	hasValidSample         bool

	// Telemetry counters protected by the embedding cache's exclusive write lock (mu.Lock).
	getHits                  uint64
	getMisses                uint64
	evictionsCapacity        uint64
	evictionsPressure        uint64
	evictionsDeleted         uint64
	evictionsReplaced        uint64
	evictedWeightCapacity    uint64
	evictedWeightPressure    uint64
	evictedWeightDeleted     uint64
	evictedWeightReplaced    uint64
	putInserted              uint64
	putUpdated               uint64
	replaceUpdated           uint64
	replaceNotFound          uint64
	replaceSelfEvicted       uint64
	deleteDeleted            uint64
	deleteNotFound           uint64
	deletePrefixExecuted     uint64
	compactionsExplicit      uint64
	compactionsPressureTier1 uint64
	compactionsPressureTier2 uint64
	compactionsAutoSlack     uint64
	pressureShedsInline      uint64
	pressureShedsExplicit    uint64

	// Atomic telemetry fields mutated under RLock (Peek) or outside mu.Lock (oversized Put, pressure sampling).
	peekHits                atomic.Uint64
	peekMisses              atomic.Uint64
	putRejectedOversized    atomic.Uint64
	arenaHashFallbacks      atomic.Uint64
	lastSampledPressureBits atomic.Uint64

	pressureWriteMu               sync.Mutex
	hookIDVal                     atomic.Uint64
	primaryTagHint                atomic.Uint32
	evictTagHint                  atomic.Uint32
	samplingPressure              atomic.Bool
	samplingActive                atomic.Bool
	samplingContended             atomic.Bool
	fallbackSampling              atomic.Bool
	pressureInitialized           atomic.Bool
	pressureNeedsRefresh          atomic.Bool
	anyShardReentrantReclaim      atomic.Bool
	reentrantReclaimCount         atomic.Int32
	overflowSamplingCount         atomic.Int32
	activeSnapSamplers            atomic.Int32
	activeSamplerWalkers          atomic.Int64
	samplingGID                   atomic.Uint64
	samplingParentGID             atomic.Uint64
	fallbackGID                   atomic.Uint64
	fallbackParentGID             atomic.Uint64
	primarySampleSeq              atomic.Uint64
	fallbackSampleSeq             atomic.Uint64
	overflowSampleSeq             atomic.Uint64
	nonDescendantParentGID        atomic.Uint64
	nonDescendantSeq              atomic.Uint64
	samplingReentrantReclaimCount atomic.Uint64
	fallbackReentrantReclaimCount atomic.Uint64
	fallbackReentrantReclaim      atomic.Bool
	overflowSamplingGIDs          sync.Map
	reentrantReclaimGIDs          sync.Map
	pressureInvokeSeq             atomic.Uint64
	lastSampledSeq                atomic.Uint64
	reclaimEpoch                  atomic.Uint64
	externalReclaimEpoch          atomic.Uint64
	evictCallbackMu               sync.Mutex
	evictCallbackGID              atomic.Uint64
	evictCallbackParentGID        atomic.Uint64
	evictCallbackActive           atomic.Bool
	evictCallbackContended        atomic.Bool
	evictPendingEnqueues          atomic.Int32
	evictCallbackResolveMu        sync.Mutex
	pendingEvictCallbacks         []func()
	samplingResolveMu             sync.Mutex
	primaryFastSlot               *atomic.Uint64
	primaryFastIdle               uint64
	primaryFastTag                uint32
	primaryGCreatedSample         [1]metrics.Sample
	evictCurHoldIdx               uint64
	evictFastTag                  uint32
	evictFastOwned                bool
	evictCallbackEverContended    atomic.Bool
	evictLabelTampered            atomic.Bool
	evictExactSnap                atomic.Bool
	evictHasActiveRingTag         atomic.Bool
	evictFastMode                 atomic.Bool
	evictHeldTagAddr              uintptr
	evictHoldSeq                  atomic.Uint64
	evictStartSnapSeq             atomic.Uint64
	evictRingEpochGCreated        uint64
	evictLabelRing                atomic.Pointer[[evictLabelRingSize]unsafe.Pointer]
	evictNonDescendantParent      atomic.Uint64
	evictNonDescendantHolder      atomic.Uint64
	evictSlowWaiters              atomic.Int32
	belowTier1Epoch               atomic.Uint64
	belowTier2Epoch               atomic.Uint64

	// Coordinator seqlock-published pressure sample fields (mutated under coord.pressureWriteMu,
	// read lock-free via cachedPublishSeq seqlock).
	cachedPublishSeq      atomic.Uint64
	cachedPressureBits    atomic.Uint64
	cachedPressureEpoch   atomic.Uint64
	cachedBelowTier1Epoch atomic.Uint64
	cachedBelowTier2Epoch atomic.Uint64
	cachedPressureSeq     atomic.Uint64

	// Shard-local watermark and pressure-application state (mutated under the shard's mu.Lock();
	// windowSampleDue is an atomic flag armed under mu.Lock() on every 256th write and
	// consumed before mu.Lock() on the next write).
	zeroWatermarkTier2Epoch uint64
	zeroWatermarkSeq        uint64
	sampledBelowTier1Epoch  uint64
	sampledBelowTier2Epoch  uint64
	sampledCoordEpoch       uint64
	sampledPressureSeq      uint64
	localWriteSeq           uint64
	cachedAppliedPubSeq     uint64
	cachedAppliedSampleSeq  uint64
	cachedAppliedPressure   float64
	windowSampleDue         atomic.Bool

	lastSampledEpoch            uint64
	childShards                 []*pressureState
	exitedSamplerSeq            atomic.Uint64
	hasExitedSamplers           atomic.Bool
	panickedSamplerEpoch        atomic.Uint64
	panickedRootSeq             atomic.Uint64
	panickedDescendantSeq       atomic.Uint64
	primaryStartPanicEpoch      atomic.Uint64
	fallbackStartPanicEpoch     atomic.Uint64
	primaryStartSnapSeq         atomic.Uint64
	fallbackStartSnapSeq        atomic.Uint64
	preHookSnapSeq              atomic.Uint64
	lastObservedGCreated        atomic.Uint64
	preHookMu                   sync.Mutex
	preHookPruning              atomic.Bool
	preHookSnapWaiters          atomic.Int32
	preHookLiveGIDs             map[uint64]uint64
	hasPanickedEntries          atomic.Bool
	panickedMu                  sync.Mutex
	panickedRootMap             map[uint64]panickedMapEntry
	panickedDescMap             map[uint64]panickedMapEntry
	exitedSamplers              map[uint64]uint64
	exitedSamplerPruneThreshold int
	prevEvictLabelRing          atomic.Pointer[[evictLabelRingSize]unsafe.Pointer]
	evictConfirmedChildGID      atomic.Uint64
	evictConfirmedChildHold     atomic.Uint64
	evictGCreatedSample         [1]metrics.Sample
	evictSnapGCreated           uint64
	primaryGoidSnap             goidFastSnap
	evictGoidSnap               goidFastSnap
	evictProbedUnlabeledHolds   uint32
	evictSnapStale              bool
	evictRestoreLabel           unsafe.Pointer
	coordIDVal                  atomic.Uint64
	primarySlotTag              atomic.Uintptr
	fallbackSlotTag             atomic.Uintptr
	primaryStartExitedSeq       atomic.Uint64
	fallbackStartExitedSeq      atomic.Uint64
	primaryReusableTag          unsafe.Pointer
	fallbackReusableTag         unsafe.Pointer
	primarySnapGCreated         uint64
	fallbackSnapGCreated        uint64
	fallbackGCreatedSample      [1]metrics.Sample
	evictFastHolderGID          atomic.Uint64
	evictFastHolderParentGID    atomic.Uint64
	evictFastHolderGIDVal       uint64
	primaryFastSamplerGID       atomic.Uint64
	primaryFastSamplerParentGID atomic.Uint64
	primaryFastSamplerGIDVal    uint64
	evictCallbackPhaseSeq       atomic.Uint64
	primaryInHookSeq            atomic.Uint64
	fallbackInHookSeq           atomic.Uint64
	evictFastOutsideHook        atomic.Bool
}

func (p *pressureState) pressureStatePtr() *pressureState {
	return p
}

type pressureSample struct {
	epoch         uint64
	shardEpoch    uint64
	shardExtEpoch uint64
	extEpoch      uint64
	invokeSeq     uint64
	belowTier1    uint64
	belowTier2    uint64
	val           float64
	valid         bool
}

type shardSample struct {
	hasSample  bool
	valid      bool
	pressure   float64
	coordEpoch uint64
	belowTier1 uint64
	belowTier2 uint64
	seq        uint64
}

func (s *shardSample) advanceSelfReclaim(postShardEpoch, preShardEpoch uint64) {
	if s.hasSample && s.valid && postShardEpoch > preShardEpoch {
		s.coordEpoch += postShardEpoch - preShardEpoch
	}
}

const (
	samplerSlotPrimary = iota
	samplerSlotFallback
	samplerSlotOverflow

	pressureSampleWindowMask   = 255
	minPeakSlackEntries        = 8
	minChurnCompactDeletes     = 64
	minSingleSurvivorFreeNodes = 63
	slackQuarterMultiplier     = 4
)

func (p *pressureState) coord() *pressureState {
	if p.options.sharedPressure != nil {
		return p.options.sharedPressure
	}
	return p
}

func (p *pressureState) tier2TargetSize(maxSize uint64) uint64 {
	if p.options.hasShardTier2Target {
		return p.options.shardTier2Target
	}
	return computeTargetSize(maxSize, p.options.EvictionRetentionRatio)
}

func (p *pressureState) hasOverflowSamplingGID(gid uint64) bool {
	if gid == 0 || p.overflowSamplingCount.Load() <= 0 {
		return false
	}
	_, ok := p.overflowSamplingGIDs.Load(gid)
	return ok
}

func (p *pressureState) isCurrentGoroutineSampling(gid uint64) bool {
	if gid == 0 {
		return false
	}
	return p.samplingGID.Load() == gid ||
		p.fallbackGID.Load() == gid ||
		p.hasOverflowSamplingGID(gid)
}

func (p *pressureState) hookID() uint64 {
	if id := p.hookIDVal.Load(); id != 0 {
		return id
	}
	id := nextPressureHookID.Add(1)
	if p.hookIDVal.CompareAndSwap(0, id) {
		return id
	}
	return p.hookIDVal.Load()
}

func (p *pressureState) coordID() uint64 {
	if id := p.coordIDVal.Load(); id != 0 {
		return id
	}
	id := nextCoordID.Add(1)
	if p.coordIDVal.CompareAndSwap(0, id) {
		return id
	}
	return p.coordIDVal.Load()
}

func (p *pressureState) primaryTag(id uint64) uint32 {
	return (uint32(id-1) + p.primaryTagHint.Load()) & (numPressureHookTags - 1)
}

func (p *pressureState) setPrimaryTag(id uint64, tag uint32) {
	p.primaryTagHint.Store((tag - uint32(id-1)) & (numPressureHookTags - 1))
}

func (p *pressureState) evictTag(id uint64) uint32 {
	return (uint32(id-1) + p.evictTagHint.Load()) & (numPressureHookTags - 1)
}

func (p *pressureState) setEvictTag(id uint64, tag uint32) {
	p.evictTagHint.Store((tag - uint32(id-1)) & (numPressureHookTags - 1))
}

func (p *pressureState) cacheFastPrimarySlot(id uint64, base, tag uint32, idleState uint64) (uint32, bool) {
	if tag != base {
		p.setPrimaryTag(id, tag)
	}
	p.primaryFastSlot = &fastPrimaryTagOwner[tag]
	p.primaryFastIdle = idleState
	p.primaryFastTag = tag
	return tag, true
}

func (p *pressureState) tryClaimFreeFastPrimaryTag(id uint64, base uint32, idleState, activeState uint64) (tag uint32, claimed, sawTainted bool) {
	for offset := range uint32(numPressureHookTags) {
		t := (base + offset) & (numPressureHookTags - 1)
		cur := fastPrimaryTagOwner[t].Load()
		if cur == fastPrimaryTagTainted {
			sawTainted = true
			continue
		}
		if (cur == 0 || cur == idleState) && fastPrimaryTagOwner[t].CompareAndSwap(cur, activeState) {
			t, _ = p.cacheFastPrimarySlot(id, base, t, idleState)
			return t, true, false
		}
	}
	return 0, false, sawTainted
}

func (p *pressureState) tryStealIdleFastPrimaryTag(id uint64, base uint32, idleState, activeState uint64) (uint32, bool) {
	for offset := range uint32(numPressureHookTags) {
		t := (base + offset) & (numPressureHookTags - 1)
		cur := fastPrimaryTagOwner[t].Load()
		if cur&1 == 0 && fastPrimaryTagOwner[t].CompareAndSwap(cur, activeState) {
			return p.cacheFastPrimarySlot(id, base, t, idleState)
		}
	}
	return 0, false
}

func reclaimTaintedFastPrimaryTags() bool {
	fastPrimaryReclaimMu.Lock()
	defer fastPrimaryReclaimMu.Unlock()
	var taintedMask uint8
	for tag := range uint32(numPressureHookTags) {
		if fastPrimaryTagOwner[tag].Load() == fastPrimaryTagTainted {
			taintedMask |= uint8(1) << tag
		}
	}
	if taintedMask == 0 {
		return false
	}
	allStacks, bufPtr := captureAllGoroutineStacks()
	reclaimed := false
	for tag := range uint32(numPressureHookTags) {
		if (taintedMask & (uint8(1) << tag)) == 0 {
			continue
		}
		if isTaintedTagClearInStacks(allStacks, fastPrimaryTaintedGIDs[tag], fastPrimarySamplerMarkers[tag]) {
			fastPrimaryTaintedGIDs[tag] = 0
			if fastPrimaryTagOwner[tag].CompareAndSwap(fastPrimaryTagTainted, 0) {
				reclaimed = true
			}
		}
	}
	releaseAllGoroutineStacks(bufPtr)
	return reclaimed
}

func (p *pressureState) claimFastPrimaryTagSlow() (uint32, bool) {
	id := p.hookIDVal.Load()
	if id == 0 {
		id = p.hookID()
	}
	base := p.primaryTag(id)
	idleState := id << 1
	activeState := idleState | 1
	tag, claimed, sawTainted := p.tryClaimFreeFastPrimaryTag(id, base, idleState, activeState)
	if claimed {
		return tag, true
	}
	if sawTainted && reclaimTaintedFastPrimaryTags() {
		if tag, claimed, _ = p.tryClaimFreeFastPrimaryTag(id, base, idleState, activeState); claimed {
			return tag, true
		}
	}
	return p.tryStealIdleFastPrimaryTag(id, base, idleState, activeState)
}

func (p *pressureState) clearActiveFastPrimaryTag() {
	if slot := p.primaryFastSlot; slot != nil {
		slot.CompareAndSwap(p.primaryFastIdle|1, p.primaryFastIdle)
		return
	}
	if id := p.hookIDVal.Load(); id != 0 {
		activeState := (id << 1) | 1
		idleState := id << 1
		for tag := range uint32(numPressureHookTags) {
			if fastPrimaryTagOwner[tag].CompareAndSwap(activeState, idleState) {
				return
			}
		}
	}
}

func (p *pressureState) taintActiveFastPrimaryTag(tainterGID uint64) {
	if tainterGID == 0 {
		stack, bufPtr := captureCurrentGoroutineStack()
		tainterGID, _ = parseStackGoroutineAndParentID(stack)
		releaseCurrentGoroutineStack(bufPtr)
	}
	fastPrimaryReclaimMu.Lock()
	if slot := p.primaryFastSlot; slot != nil {
		tag := p.primaryFastTag
		if slot.CompareAndSwap(p.primaryFastIdle|1, fastPrimaryTagTainted) {
			fastPrimaryTaintedGIDs[tag] = tainterGID
		}
		p.primaryFastSlot = nil
		p.primaryFastIdle = 0
		p.primaryFastTag = 0
		fastPrimaryReclaimMu.Unlock()
		return
	}
	if id := p.hookIDVal.Load(); id != 0 {
		activeState := (id << 1) | 1
		for tag := range uint32(numPressureHookTags) {
			if fastPrimaryTagOwner[tag].CompareAndSwap(activeState, fastPrimaryTagTainted) {
				fastPrimaryTaintedGIDs[tag] = tainterGID
				break
			}
		}
	}
	fastPrimaryReclaimMu.Unlock()
}

func (p *pressureState) activeFastPrimaryTag() (uint32, bool) {
	id := p.hookIDVal.Load()
	if id == 0 {
		return 0, false
	}
	activeState := (id << 1) | 1
	tag := p.primaryTag(id)
	if fastPrimaryTagOwner[tag].Load() == activeState {
		return tag, true
	}
	for t := range uint32(numPressureHookTags) {
		if fastPrimaryTagOwner[t].Load() == activeState {
			return t, true
		}
	}
	return 0, false
}

func (p *pressureState) matchCandidatePrimarySamplerGID(allStacks []byte, expectedSeq uint64) uint64 {
	tag, ok := p.activeFastPrimaryTag()
	if !ok {
		return 0
	}
	marker := fastPrimarySamplerMarkers[tag]
	for rem := allStacks; len(rem) > 0; {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		if !bytes.Contains(blk, marker) {
			continue
		}
		gid, parentGID := parseStackGoroutineAndParentID(blk)
		if gid == 0 || gid == p.fallbackGID.Load() || p.hasOverflowSamplingGID(gid) {
			continue
		}
		if p.samplingActive.Load() && p.primarySampleSeq.Load() == expectedSeq {
			p.samplingParentGID.Store(parentGID)
			p.samplingGID.Store(gid)
			return gid
		}
	}
	return 0
}

func (p *pressureState) resolvePrimaryFromAllStacksLocked() (uint64, samplerStacksCache) {
	p.samplingResolveMu.Lock()
	defer p.samplingResolveMu.Unlock()
	p.samplingContended.Store(true)
	if !p.samplingActive.Load() {
		if p.samplingGID.Load() == 0 {
			p.samplingContended.Store(false)
		}
		return 0, samplerStacksCache{}
	}
	if sGID := p.samplingGID.Load(); sGID != 0 {
		return sGID, samplerStacksCache{}
	}
	primarySeq := p.primarySampleSeq.Load()
	if primarySeq&1 == 0 {
		return 0, samplerStacksCache{}
	}
	if fastGID := p.primaryFastSamplerGID.Load(); fastGID != 0 {
		fastParent := p.primaryFastSamplerParentGID.Load()
		if p.samplingActive.Load() && p.primarySampleSeq.Load() == primarySeq {
			p.samplingParentGID.Store(fastParent)
			p.samplingGID.Store(fastGID)
			return fastGID, samplerStacksCache{}
		}
		return p.samplingGID.Load(), samplerStacksCache{}
	}
	var stacks samplerStacksCache
	stacks.captureWithInHook(p, samplerSlotSnap{slot: samplerSlotPrimary}, true)
	if stacks.primarySeq&1 == 0 {
		stacks.release()
		return 0, samplerStacksCache{}
	}
	if gid := p.matchCandidatePrimarySamplerGID(stacks.allStacks, stacks.primarySeq); gid != 0 {
		return gid, stacks
	}
	return p.samplingGID.Load(), stacks
}

func (p *pressureState) inspectCurrentAndResolvePrimary() (gid, parentGID uint64, creatorFunc, callerStack []byte, callerBufPtr *[4096]byte, stacks samplerStacksCache) {
	callerStack, callerBufPtr = captureCurrentGoroutineStack()
	gid, parentGID, creatorFunc = parseStackGoroutineParentAndCreator(callerStack)
	fastTag, hasFastTag := p.activeFastPrimaryTag()
	isFastPrimaryCaller := hasFastTag && p.samplingActive.Load() &&
		currentStackHasFastPrimaryTag(callerStack, fastTag) &&
		gid != p.fallbackGID.Load() && !p.hasOverflowSamplingGID(gid)

	if p.samplingActive.Load() && p.samplingGID.Load() == 0 {
		if isFastPrimaryCaller && gid != 0 {
			p.samplingResolveMu.Lock()
			if p.samplingActive.Load() {
				p.samplingContended.Store(true)
				if p.samplingGID.Load() == 0 {
					p.samplingParentGID.Store(parentGID)
					p.samplingGID.Store(gid)
				}
			}
			p.samplingResolveMu.Unlock()
		} else {
			_, stacks = p.resolvePrimaryFromAllStacksLocked()
		}
	}
	return gid, parentGID, creatorFunc, callerStack, callerBufPtr, stacks
}

func (p *pressureState) hasActiveSampler() bool {
	return p.samplingPressure.Load() ||
		p.fallbackSampling.Load() ||
		p.overflowSamplingCount.Load() > 0
}

func (p *pressureState) checkSamplingGoroutineWithSlot() (sampling bool, rootGID uint64, slot int, ambiguous bool) {
	coord := p.coord()
	if coord.options.hasCustomPressureFunc && coord.hasActiveSampler() {
		sampling, rootGID, _, slot, ambiguous = coord.checkSamplingGoroutineOrChildSlowWithSlot()
		if !sampling {
			return false, 0, 0, false
		}
		return true, rootGID, slot, ambiguous
	}
	return false, 0, 0, false
}

func canBeDescendantOf(gid, parentGID, ownerGID, ownerParentGID uint64) bool {
	if parentGID == 0 || ownerGID == 0 {
		return false
	}
	if parentGID == ownerGID {
		return true
	}
	if ownerParentGID != 0 && (gid == ownerParentGID || parentGID == ownerParentGID) {
		return false
	}
	return parentGID > 1
}

type overflowSamplerInfo struct {
	parentGID       uint64
	startPanicEpoch uint64
	startSnapSeq    uint64
	startExitedSeq  uint64
	sampleSeq       uint64
	slotTagAddr     uintptr
	inHookSeq       *atomic.Uint64
}

func extractOverflowSamplerInfo(v any) overflowSamplerInfo {
	switch val := v.(type) {
	case overflowSamplerInfo:
		return val
	case uint64:
		return overflowSamplerInfo{parentGID: val}
	default:
		return overflowSamplerInfo{}
	}
}

func (p *pressureState) canBeDescendantOfActiveSampler(gid, parentGID uint64) bool {
	if parentGID == 0 {
		return false
	}
	if p.isCurrentGoroutineSampling(parentGID) {
		return true
	}
	if canBeDescendantOf(gid, parentGID, p.samplingGID.Load(), p.samplingParentGID.Load()) {
		return true
	}
	if canBeDescendantOf(gid, parentGID, p.fallbackGID.Load(), p.fallbackParentGID.Load()) {
		return true
	}
	if p.overflowSamplingCount.Load() <= 0 {
		return false
	}
	matched := false
	p.overflowSamplingGIDs.Range(func(k, v any) bool {
		oGID, _ := k.(uint64)
		info := extractOverflowSamplerInfo(v)
		if canBeDescendantOf(gid, parentGID, oGID, info.parentGID) {
			matched = true
			return false
		}
		return true
	})
	return matched
}

func (p *pressureState) initCoordinator(hasOnEvict bool) {
	if p.options.sharedPressure != nil {
		return
	}
	if hasOnEvict {
		p.evictLabelRing.Store(newEvictLabelRing(p.coordID()))
	}
	if p.options.hasCustomPressureFunc || hasOnEvict {
		var fastSnap goidFastSnap
		var fastOK bool
		if hasOnEvict {
			fastSnap, fastOK = captureQuiescentGoidFastSnap(&p.evictGoidSnap)
		}
		snap, snapG := p.observePreHookLiveGIDs(false)
		if hasOnEvict {
			p.evictStartSnapSeq.Store(snap)
			p.evictRingEpochGCreated = snapG
			p.evictSnapGCreated = snapG
			if fastOK {
				p.evictGoidSnap = fastSnap
			} else {
				p.evictGoidSnap.clear()
			}
		}
	}
}

func collectLiveAndParentGIDs(allStacks []byte, snap uint64, liveGIDs map[uint64]uint64, keep map[uint64]struct{}) {
	for rem := allStacks; len(rem) > 0; {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		gID, pGID := parseStackGoroutineAndParentID(blk)
		if gID != 0 {
			if _, exists := liveGIDs[gID]; !exists {
				liveGIDs[gID] = snap
			}
			if keep != nil {
				keep[gID] = struct{}{}
			}
		}
		if pGID != 0 {
			if _, exists := liveGIDs[pGID]; !exists {
				liveGIDs[pGID] = snap
			}
			if keep != nil {
				keep[pGID] = struct{}{}
			}
		}
	}
}

func pruneUnreferencedKeys(m map[uint64]uint64, keep map[uint64]struct{}) {
	for k := range m {
		if _, ok := keep[k]; !ok {
			delete(m, k)
		}
	}
}

func (p *pressureState) isEvictIdleForPrune(holdsEvictMu bool) bool {
	if p.isEvictCallbackActive() || p.evictPendingEnqueues.Load() != 0 {
		return false
	}
	return holdsEvictMu || !p.evictCallbackContended.Load()
}

func (p *pressureState) canPrunePreHookNow(holdsEvictMu bool) bool {
	// Read preHookSnapWaiters strictly before activeSnapSamplers while holding preHookMu
	// with preHookPruning==true: every waiter incremented activeSnapSamplers before
	// preHookSnapWaiters, and any waiter that decrements preHookSnapWaiters off-lock
	// (tryFastPreHookSnap / trySkipPrimaryQuiescentSnap) subsequently checks
	// preHookPruning before preHookSnapSeq, so active - waiters never undercounts a
	// sampler that can observe a pre-prune snapshot.
	waiters := p.preHookSnapWaiters.Load()
	return p.activeSnapSamplers.Load() <= waiters && p.isEvictIdleForPrune(holdsEvictMu)
}

func (p *pressureState) capturePreHookPruneGuard(canPrune, holdsEvictMu bool) (bool, uint64) {
	if !canPrune || len(p.preHookLiveGIDs) <= 512 {
		return false, 0
	}
	return p.canPrunePreHookNow(holdsEvictMu), p.evictHoldSeq.Load()
}

func (p *pressureState) confirmPreHookPruneGuard(holdsEvictMu, wasIdle bool, evictSeqBefore uint64) bool {
	if !wasIdle || !p.canPrunePreHookNow(holdsEvictMu) {
		return false
	}
	return holdsEvictMu || p.evictHoldSeq.Load() == evictSeqBefore
}

func (p *pressureState) tryFastPreHookSnap(holdsSamplerSnap bool, sampleBuf *[1]metrics.Sample) (uint64, uint64) {
	lastG := p.lastObservedGCreated.Load()
	snap := p.preHookSnapSeq.Load()
	if snap == 0 || lastG == 0 || p.preHookPruning.Load() {
		return 0, 0
	}
	var curG uint64
	if sampleBuf != nil {
		curG = readGoroutinesCreatedInto(sampleBuf)
	} else {
		curG = readGoroutinesCreated()
	}
	if curG != lastG {
		return 0, 0
	}
	if !holdsSamplerSnap {
		if p.preHookPruning.Load() || p.preHookSnapSeq.Load() != snap {
			return 0, 0
		}
		return snap, curG
	}
	// Transition from waiter to active snapshot holder strictly before the Dekker check:
	// if a concurrent pruner observed our waiter count after setting preHookPruning=true,
	// this check is guaranteed to observe preHookPruning==true or an advanced preHookSnapSeq.
	p.preHookSnapWaiters.Add(-1)
	if !p.preHookPruning.Load() && p.preHookSnapSeq.Load() == snap {
		return snap, curG
	}
	p.preHookSnapWaiters.Add(1)
	return 0, 0
}

func (p *pressureState) applyPreHookLiveGIDsFromStacksLocked(allStacks []byte, newSnap uint64, holdsEvictMu, wasIdle bool, evictSeqBefore uint64) {
	var keep map[uint64]struct{}
	if wasIdle && isCompleteAllStacksDump(allStacks) {
		keep = make(map[uint64]struct{}, 64)
	}
	collectLiveAndParentGIDs(allStacks, newSnap, p.preHookLiveGIDs, keep)
	if keep != nil && p.confirmPreHookPruneGuard(holdsEvictMu, wasIdle, evictSeqBefore) {
		pruneUnreferencedKeys(p.preHookLiveGIDs, keep)
	}
}

func (p *pressureState) observePreHookLiveGIDsWithWaiter(canPrune, holdsEvictMu, holdsSamplerSnap bool, sampleBuf *[1]metrics.Sample) (uint64, uint64) {
	if snap, obsG := p.tryFastPreHookSnap(holdsSamplerSnap, sampleBuf); snap != 0 {
		return snap, obsG
	}
	p.preHookMu.Lock()
	defer p.preHookMu.Unlock()
	if holdsSamplerSnap {
		defer p.preHookSnapWaiters.Add(-1)
	}
	curG := readGoroutinesCreated()
	if snap := p.preHookSnapSeq.Load(); snap != 0 && curG != 0 && curG == p.lastObservedGCreated.Load() {
		return snap, curG
	}
	if p.preHookLiveGIDs == nil {
		p.preHookLiveGIDs = make(map[uint64]uint64, 64)
	}
	p.preHookPruning.Store(true)
	defer p.preHookPruning.Store(false)
	wasIdle, evictSeqBefore := p.capturePreHookPruneGuard(canPrune, holdsEvictMu)
	allStacks, bufPtr := captureAllGoroutineStacks()
	defer releaseAllGoroutineStacks(bufPtr)
	newSnap := p.preHookSnapSeq.Load() + 1
	p.applyPreHookLiveGIDsFromStacksLocked(allStacks, newSnap, holdsEvictMu, wasIdle, evictSeqBefore)
	p.preHookSnapSeq.Store(newSnap)
	p.lastObservedGCreated.Store(curG)
	return newSnap, curG
}

func (p *pressureState) observePreHookLiveGIDsWithSample(canPrune, holdsEvictMu, holdsSamplerSnap bool, sampleBuf *[1]metrics.Sample) (uint64, uint64) {
	if holdsSamplerSnap {
		p.preHookSnapWaiters.Add(1)
	}
	return p.observePreHookLiveGIDsWithWaiter(canPrune, holdsEvictMu, holdsSamplerSnap, sampleBuf)
}

func (p *pressureState) observePreHookLiveGIDs(canPrune bool) (uint64, uint64) {
	return p.observePreHookLiveGIDsWithSample(canPrune, false, false, nil)
}

func (p *pressureState) wasLiveAtOrBeforeSnap(gid, snap uint64) bool {
	if gid == 0 || snap == 0 {
		return false
	}
	p.preHookMu.Lock()
	seenSnap, ok := p.preHookLiveGIDs[gid]
	p.preHookMu.Unlock()
	return ok && seenSnap <= snap
}

func (p *pressureState) activeSamplerSig() uint64 {
	if p.overflowSamplingCount.Load() > 0 || p.fallbackSampling.Load() {
		return 0
	}
	return p.samplingGID.Load()
}

func (p *pressureState) isCachedNonDescendantParent(parentGID, sig uint64) bool {
	return parentGID != 0 && sig != 0 &&
		p.nonDescendantSeq.Load() == sig &&
		p.nonDescendantParentGID.Load() == parentGID
}

func collectKeepGIDsFromStacks(allStacks []byte) map[uint64]struct{} {
	keep := make(map[uint64]struct{}, 64)
	for rem := allStacks; len(rem) > 0; {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		gID, pGID := parseStackGoroutineAndParentID(blk)
		if gID != 0 {
			keep[gID] = struct{}{}
		}
		if pGID != 0 {
			keep[pGID] = struct{}{}
		}
	}
	return keep
}

func (p *pressureState) pruneExitedSamplersWithKeepLocked(keep map[uint64]struct{}, seqBefore uint64) {
	for gid, entrySeq := range p.exitedSamplers {
		if entrySeq <= seqBefore {
			if _, ok := keep[gid]; !ok {
				delete(p.exitedSamplers, gid)
			}
		}
	}
	if len(p.exitedSamplers) == 0 {
		p.hasExitedSamplers.Store(false)
	}
	p.exitedSamplerPruneThreshold = max(64, len(p.exitedSamplers)*2)
}

func (p *pressureState) pruneExitedSamplersFromStacks(allStacks []byte, seqBefore uint64) {
	if len(allStacks) == 0 {
		return
	}
	if len(allStacks) >= maxAllStacksSize {
		p.panickedMu.Lock()
		p.exitedSamplerPruneThreshold = max(64, len(p.exitedSamplers)*2)
		p.panickedMu.Unlock()
		return
	}
	keep := collectKeepGIDsFromStacks(allStacks)
	p.panickedMu.Lock()
	if p.activeSamplerWalkers.Load() == 0 {
		p.pruneExitedSamplersWithKeepLocked(keep, seqBefore)
	}
	p.panickedMu.Unlock()
}

func (p *pressureState) pruneExitedSamplers() {
	if p.activeSamplerWalkers.Load() != 0 {
		return
	}
	seqBefore := p.exitedSamplerSeq.Load()
	allStacks, bufPtr := captureAllGoroutineStacks()
	defer releaseAllGoroutineStacks(bufPtr)
	p.pruneExitedSamplersFromStacks(allStacks, seqBefore)
}

func (p *pressureState) recordExitedSamplerGID(gid uint64) {
	if gid == 0 {
		return
	}
	p.panickedMu.Lock()
	if p.exitedSamplers == nil {
		p.exitedSamplers = make(map[uint64]uint64, 16)
	}
	p.exitedSamplers[gid] = p.exitedSamplerSeq.Add(1)
	if !p.hasExitedSamplers.Load() {
		p.hasExitedSamplers.Store(true)
	}
	threshold := max(64, p.exitedSamplerPruneThreshold)
	needPrune := len(p.exitedSamplers) > threshold
	p.panickedMu.Unlock()
	if needPrune {
		p.pruneExitedSamplers()
	}
}

type panickedMapEntry struct {
	epoch uint64
	seq   uint64
}

func recordPanickedMapEntryLocked(m map[uint64]panickedMapEntry, seqCounter *atomic.Uint64, gid, epoch uint64) bool {
	if gid == 0 {
		return false
	}
	nextSeq := seqCounter.Add(1)
	if prev, exists := m[gid]; exists {
		improved := epoch < prev.epoch
		if improved {
			prev.epoch = epoch
		}
		prev.seq = nextSeq
		m[gid] = prev
		return improved
	}
	m[gid] = panickedMapEntry{epoch: epoch, seq: nextSeq}
	return true
}

func prunePanickedMapWithKeepLocked(m map[uint64]panickedMapEntry, keep map[uint64]struct{}, seqBefore uint64) {
	for gid, entry := range m {
		if entry.seq <= seqBefore {
			if _, ok := keep[gid]; !ok {
				delete(m, gid)
			}
		}
	}
}

func (p *pressureState) prunePanickedMapsLocked(allStacks []byte, rootSeqBefore, descSeqBefore, exitedSeqBefore uint64) {
	if !isCompleteAllStacksDump(allStacks) || p.activeSamplerWalkers.Load() != 0 {
		return
	}
	if len(p.panickedRootMap)+len(p.panickedDescMap) <= 64 && len(p.exitedSamplers) <= 64 {
		return
	}
	keep := collectKeepGIDsFromStacks(allStacks)
	prunePanickedMapWithKeepLocked(p.panickedRootMap, keep, rootSeqBefore)
	prunePanickedMapWithKeepLocked(p.panickedDescMap, keep, descSeqBefore)
	p.pruneExitedSamplersWithKeepLocked(keep, exitedSeqBefore)
}

func (p *pressureState) lookupPanickedEpoch(gid uint64) (rootEpoch uint64, inRoot bool, descEpoch uint64, inDesc bool) {
	if gid == 0 || !p.hasPanickedEntries.Load() {
		return 0, false, 0, false
	}
	p.panickedMu.Lock()
	var rootEntry, descEntry panickedMapEntry
	rootEntry, inRoot = p.panickedRootMap[gid]
	descEntry, inDesc = p.panickedDescMap[gid]
	p.panickedMu.Unlock()
	return rootEntry.epoch, inRoot, descEntry.epoch, inDesc
}

func (p *pressureState) isPanickedDescendantForEpoch(gid, startPanicEpoch uint64) bool {
	if gid == 0 || p.isCurrentGoroutineSampling(gid) {
		return false
	}
	_, _, descEpoch, inDesc := p.lookupPanickedEpoch(gid)
	return inDesc && descEpoch <= startPanicEpoch && !p.isCurrentGoroutineSampling(gid)
}

func (p *pressureState) isPanickedMatchLocked(gid, startPanicEpoch uint64) bool {
	if rootEntry, inRoot := p.panickedRootMap[gid]; inRoot && rootEntry.epoch <= startPanicEpoch {
		return true
	}
	descEntry, inDesc := p.panickedDescMap[gid]
	return inDesc && descEntry.epoch <= startPanicEpoch
}

func (p *pressureState) isExitedOrPanickedForEpoch(gid, startPanicEpoch uint64) bool {
	if gid == 0 || p.isCurrentGoroutineSampling(gid) {
		return false
	}
	hasPanicked := p.hasPanickedEntries.Load()
	hasExited := p.hasExitedSamplers.Load()
	if !hasPanicked && !hasExited {
		return false
	}
	p.panickedMu.Lock()
	matched := hasPanicked && p.isPanickedMatchLocked(gid, startPanicEpoch)
	if !matched && hasExited {
		_, matched = p.exitedSamplers[gid]
	}
	p.panickedMu.Unlock()
	return matched && !p.isCurrentGoroutineSampling(gid)
}

func (p *pressureState) slotStartSnapSeq(gid uint64, slot int) uint64 {
	switch slot {
	case samplerSlotPrimary:
		return p.primaryStartSnapSeq.Load()
	case samplerSlotFallback:
		return p.fallbackStartSnapSeq.Load()
	default:
		if v, ok := p.overflowSamplingGIDs.Load(gid); ok {
			return extractOverflowSamplerInfo(v).startSnapSeq
		}
		return 0
	}
}

func (p *pressureState) seedDirectChildrenAtEpochZeroLocked(allStacks []byte, actualGID, startSnap uint64) bool {
	added := false
	for rem := allStacks; len(rem) > 0; {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		gID, pGID := parseStackGoroutineAndParentID(blk)
		if gID == 0 || gID == actualGID || pGID != actualGID || p.isCurrentGoroutineSampling(gID) {
			continue
		}
		if p.wasLiveAtOrBeforeSnap(gID, startSnap) {
			continue
		}
		if recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, gID, 0) {
			added = true
		}
	}
	return added
}

func (p *pressureState) seedDirectPanickedChildrenLocked(allStacks, callerStack []byte, hookIdx int, actualGID, startSnap uint64) bool {
	if !hasCallFrameAboveHook(callerStack[:hookIdx]) {
		return false
	}
	return p.seedDirectChildrenAtEpochZeroLocked(allStacks, actualGID, startSnap)
}

func (p *pressureState) recordDeadParentOrphanLocked(allStacks, callerStack []byte, hookIdx int, gCreator, blk []byte, pGID, gID, startSnap, mapEpoch uint64) bool {
	if pGID == 0 || p.wasLiveAtOrBeforeSnap(pGID, startSnap) {
		return false
	}
	if _, _, _, found := findGoroutineBlockByID(allStacks, pGID); found || !aboveHookOwnsExitedChild(callerStack, hookIdx, gCreator, blk) {
		return false
	}
	c1 := recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, pGID, mapEpoch)
	c2 := recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, gID, mapEpoch)
	return c1 || c2
}

func (p *pressureState) expandPanickedStepLocked(allStacks, callerStack []byte, hookIdx int, actualGID, startSnap, tagEpoch uint64, includeOrphans bool) bool {
	added := false
	for rem := allStacks; len(rem) > 0; {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		gID, pGID, gCreator := parseStackGoroutineParentAndCreator(blk)
		if gID == 0 || gID == actualGID || p.isCurrentGoroutineSampling(gID) || p.wasLiveAtOrBeforeSnap(gID, startSnap) {
			continue
		}
		if pGID != 0 {
			if parentEntry, ok := p.panickedDescMap[pGID]; ok && (includeOrphans || parentEntry.epoch == 0) {
				if recordPanickedMapEntryLocked(p.panickedDescMap, &p.panickedDescendantSeq, gID, max(parentEntry.epoch, tagEpoch)) {
					added = true
				}
				continue
			}
		}
		if includeOrphans && p.recordDeadParentOrphanLocked(allStacks, callerStack, hookIdx, gCreator, blk, pGID, gID, startSnap, tagEpoch) {
			added = true
		}
	}
	return added
}

func (p *pressureState) populatePanickedLineageLocked(allStacks, callerStack []byte, hookIdx int, actualGID, startSnap, mapEpoch, rootSeqBefore, descSeqBefore, exitedSeqBefore uint64) {
	if p.panickedRootMap == nil {
		p.panickedRootMap = make(map[uint64]panickedMapEntry, 8)
		p.panickedDescMap = make(map[uint64]panickedMapEntry, 16)
	}
	p.prunePanickedMapsLocked(allStacks, rootSeqBefore, descSeqBefore, exitedSeqBefore)
	recordPanickedMapEntryLocked(p.panickedRootMap, &p.panickedRootSeq, actualGID, 0)
	seeded := false
	if hookIdx < 0 {
		seeded = p.seedDirectChildrenAtEpochZeroLocked(allStacks, actualGID, startSnap)
	} else {
		seeded = p.seedDirectPanickedChildrenLocked(allStacks, callerStack, hookIdx, actualGID, startSnap)
	}
	if seeded {
		for range 15 {
			if !p.expandPanickedStepLocked(allStacks, callerStack, hookIdx, actualGID, startSnap, 0, false) {
				break
			}
		}
	}
	if hookIdx < 0 {
		return
	}
	for range 16 {
		if !p.expandPanickedStepLocked(allStacks, callerStack, hookIdx, actualGID, startSnap, mapEpoch, true) {
			break
		}
	}
}

func (p *pressureState) advancePanickedEpochAtLeast(target uint64) {
	for {
		cur := p.panickedSamplerEpoch.Load()
		if cur >= target || p.panickedSamplerEpoch.CompareAndSwap(cur, target) {
			return
		}
	}
}

func (p *pressureState) resolveExitingSamplerActualGID(callerStack []byte, gid uint64, slot int) uint64 {
	actualGID, _ := parseStackGoroutineAndParentID(callerStack)
	if actualGID == 0 {
		actualGID = gid
	}
	if actualGID == 0 && slot == samplerSlotPrimary {
		actualGID = p.samplingGID.Load()
	}
	return actualGID
}

func (p *pressureState) recordAbnormalSamplerExit(gid uint64, slot int) {
	p.panickedSamplerEpoch.Add(1)
	callerStack, callerBufPtr := captureCurrentGoroutineStack()
	defer releaseCurrentGoroutineStack(callerBufPtr)
	actualGID := p.resolveExitingSamplerActualGID(callerStack, gid, slot)
	if actualGID == 0 {
		return
	}
	startSnap := p.slotStartSnapSeq(actualGID, slot)
	if bytes.Contains(callerStack, framesElidedMarker) {
		if unelided := captureUnelidedCurrentGoroutineStack(actualGID); len(unelided) > 0 {
			callerStack = unelided
		}
	}
	callerStack = trimGoroutineAncestors(callerStack)
	hookIdx := resolveHookSplitIdx(callerStack, []byte("invokeAndStorePressure("), p.samplerAncestorElidedOpts(slot, true))
	rootSeqBefore := p.panickedRootSeq.Load()
	descSeqBefore := p.panickedDescendantSeq.Load()
	exitedSeqBefore := p.exitedSamplerSeq.Load()
	allStacks, allBufPtr := captureAllGoroutineStacks()
	defer releaseAllGoroutineStacks(allBufPtr)
	p.panickedMu.Lock()
	mapEpoch := p.panickedSamplerEpoch.Load() + 1
	p.populatePanickedLineageLocked(allStacks, callerStack, hookIdx, actualGID, startSnap, mapEpoch, rootSeqBefore, descSeqBefore, exitedSeqBefore)
	p.hasPanickedEntries.Store(true)
	p.advancePanickedEpochAtLeast(mapEpoch)
	p.panickedMu.Unlock()
}

func (p *pressureState) hasSlotSnapGoroutinesCreated(slot int) bool {
	switch slot {
	case samplerSlotPrimary:
		return p.hasPrimarySnapGoroutinesCreated()
	case samplerSlotFallback:
		return p.hasFallbackSnapGoroutinesCreated()
	default:
		return true
	}
}

func (p *pressureState) recordConcurrentSamplerDirectChildrenOnExit(gid uint64, slot int) {
	actualGID := gid
	if actualGID == 0 {
		callerStack, callerBufPtr := captureCurrentGoroutineStack()
		actualGID = p.resolveExitingSamplerActualGID(callerStack, gid, slot)
		releaseCurrentGoroutineStack(callerBufPtr)
	}
	if actualGID == 0 {
		return
	}
	startSnap := p.slotStartSnapSeq(actualGID, slot)
	// Load pruning watermarks strictly before captureAllGoroutineStacks so
	// prunePanickedMapsLocked preserves concurrently recorded lineage
	// (matching recordAbnormalSamplerExit).
	rootSeqBefore := p.panickedRootSeq.Load()
	descSeqBefore := p.panickedDescendantSeq.Load()
	exitedSeqBefore := p.exitedSamplerSeq.Load()
	allStacks, allBufPtr := captureAllGoroutineStacks()
	defer releaseAllGoroutineStacks(allBufPtr)
	if len(allStacks) == 0 {
		return
	}
	p.panickedMu.Lock()
	if p.panickedRootMap == nil {
		p.panickedRootMap = make(map[uint64]panickedMapEntry, 8)
		p.panickedDescMap = make(map[uint64]panickedMapEntry, 16)
	}
	p.prunePanickedMapsLocked(allStacks, rootSeqBefore, descSeqBefore, exitedSeqBefore)
	if p.seedDirectChildrenAtEpochZeroLocked(allStacks, actualGID, startSnap) {
		for range 15 {
			if !p.expandPanickedStepLocked(allStacks, nil, -1, actualGID, startSnap, 0, false) {
				break
			}
		}
		p.hasPanickedEntries.Store(true)
	}
	p.panickedMu.Unlock()
}

type samplerTagState struct {
	heldTag      unsafe.Pointer
	restoreLabel unsafe.Pointer
	restored     bool
}

func (p *pressureState) isSamplerRingTag(label unsafe.Pointer) bool {
	return isCoordSamplerRingTag(label, p.coordIDVal.Load())
}

func (p *pressureState) acquireSamplerSlotTag(slot int) unsafe.Pointer {
	switch slot {
	case samplerSlotPrimary:
		if p.primaryReusableTag == nil {
			p.primaryReusableTag = newSamplerTag(p.coordID())
		}
		return p.primaryReusableTag
	case samplerSlotFallback:
		if p.fallbackReusableTag == nil {
			p.fallbackReusableTag = newSamplerTag(p.coordID())
		}
		return p.fallbackReusableTag
	default:
		return newSamplerTag(p.coordID())
	}
}

func (p *pressureState) enterSamplerSlotTag(slot int) samplerTagState {
	prev := runtimeGetProfLabel()
	if prev != nil && !p.isSamplerRingTag(prev) {
		return samplerTagState{}
	}
	tag := p.acquireSamplerSlotTag(slot)
	runtimeSetProfLabel(tag)
	return samplerTagState{
		heldTag:      tag,
		restoreLabel: prev,
	}
}

func (p *pressureState) restoreSamplerSlotTag(heldTag, restoreLabel unsafe.Pointer) bool {
	if heldTag == nil {
		return false
	}
	if runtimeGetProfLabel() == heldTag {
		runtimeSetProfLabel(restoreLabel)
		return false
	}
	return true
}

func (p *pressureState) hasPrimarySnapGoroutinesCreated() bool {
	if matchesGoidFastSnap(&p.primaryGoidSnap) {
		return false
	}
	return p.hasPrimarySnapGoroutinesCreatedSlow()
}

//go:noinline
func (p *pressureState) hasPrimarySnapGoroutinesCreatedSlow() bool {
	preSnap, preOK := captureQuiescentGoidFastSnap(&p.primaryGoidSnap)
	if preOK && preSnap.matchesQuiescent(&p.primaryGoidSnap) {
		p.primaryGoidSnap = preSnap
		return false
	}
	if p.primarySnapGCreated == 0 || readGoroutinesCreatedInto(&p.primaryGCreatedSample) != p.primarySnapGCreated {
		return true
	}
	if preOK {
		p.primaryGoidSnap = preSnap
	}
	return false
}

func (p *pressureState) hasFallbackSnapGoroutinesCreated() bool {
	return p.fallbackSnapGCreated == 0 || readGoroutinesCreatedInto(&p.fallbackGCreatedSample) != p.fallbackSnapGCreated
}

func (p *pressureState) retireReusableSamplerTagIfNeeded(slot int, completed, tampered bool) (probed, goroutinesCreated bool) {
	var tagPtr *unsafe.Pointer
	switch slot {
	case samplerSlotPrimary:
		tagPtr = &p.primaryReusableTag
	case samplerSlotFallback:
		tagPtr = &p.fallbackReusableTag
	default:
		return false, false
	}
	if *tagPtr == nil {
		return false, false
	}
	if !completed || tampered {
		*tagPtr = nil
		return false, false
	}
	created := p.hasSlotSnapGoroutinesCreated(slot)
	if created {
		*tagPtr = nil
	}
	return true, created
}

func (p *pressureState) finishSamplerSlotTag(gid uint64, slot int, tagState *samplerTagState, completed bool) {
	if tagState.restored {
		return
	}
	tampered := p.restoreSamplerSlotTag(tagState.heldTag, tagState.restoreLabel)
	tagState.restored = true
	var probed, goroutinesCreated bool
	if tagState.heldTag != nil {
		probed, goroutinesCreated = p.retireReusableSamplerTagIfNeeded(slot, completed, tampered)
	}
	if !completed || p.activeSnapSamplers.Load() <= 1 {
		return
	}
	if !probed {
		goroutinesCreated = p.hasSlotSnapGoroutinesCreated(slot)
	}
	if goroutinesCreated {
		p.recordConcurrentSamplerDirectChildrenOnExit(gid, slot)
	}
}

func (p *pressureState) preRejectSamplerSlot(gid, parentGID, sGID, sParentGID, sig, panicEpoch, snapSeq uint64) bool {
	if sGID == 0 || !canBeDescendantOf(gid, parentGID, sGID, sParentGID) {
		return true
	}
	if p.isPanickedDescendantForEpoch(gid, panicEpoch) || p.wasLiveAtOrBeforeSnap(gid, snapSeq) {
		return true
	}
	if parentGID == sGID {
		return false
	}
	return p.isCachedNonDescendantParent(parentGID, sig) || p.wasLiveAtOrBeforeSnap(parentGID, snapSeq)
}

func beginSampleSeq(seq *atomic.Uint64) uint64 {
	next := seq.Load() + 1
	if next&1 == 0 {
		next++
	}
	seq.Store(next)
	return next
}

func endSampleSeq(seq *atomic.Uint64) {
	if cur := seq.Load(); cur&1 != 0 {
		seq.Store(cur + 1)
	}
}

type samplerSlotSnap struct {
	sGID           uint64
	sParentGID     uint64
	sig            uint64
	panicEpoch     uint64
	snapSeq        uint64
	startExitedSeq uint64
	sampleSeq      uint64
	slotTagAddr    uintptr
	inHookSeq      *atomic.Uint64
	slot           int
}

type samplerStacksCache struct {
	allStacks         []byte
	bufPtr            *[16384]byte
	primarySeq        uint64
	fallbackSeq       uint64
	overflowSeq       uint64
	overflowInHookSeq *atomic.Uint64
	primaryInHook     bool
	fallbackInHook    bool
	overflowInHook    bool
}

type samplerInHookSnap struct {
	primarySeq  uint64
	fallbackSeq uint64
	overflowSeq uint64
}

func loadSamplerInHookSnap(p *pressureState, overflowInHook *atomic.Uint64) samplerInHookSnap {
	var oSeq uint64
	if overflowInHook != nil {
		oSeq = overflowInHook.Load()
	}
	return samplerInHookSnap{
		primarySeq:  p.primaryInHookSeq.Load(),
		fallbackSeq: p.fallbackInHookSeq.Load(),
		overflowSeq: oSeq,
	}
}

func isSeqStableInHook(before, after uint64) bool {
	return (before&1) != 0 && before == after
}

func needsInHookEntryRetry(before, after uint64) bool {
	return (after&1) != 0 && before != after
}

func (c *samplerStacksCache) release() {
	releaseAllGoroutineStacks(c.bufPtr)
	c.allStacks = nil
	c.bufPtr = nil
}

func (c *samplerStacksCache) isFreshFor(slot samplerSlotSnap) bool {
	if len(c.allStacks) == 0 {
		return false
	}
	switch slot.slot {
	case samplerSlotPrimary:
		return c.primarySeq == slot.sampleSeq
	case samplerSlotFallback:
		return c.fallbackSeq == slot.sampleSeq
	default:
		return c.overflowSeq >= slot.sampleSeq
	}
}

func (c *samplerStacksCache) slotNeedsRetry(slot samplerSlotSnap, before, after samplerInHookSnap) bool {
	switch slot.slot {
	case samplerSlotPrimary:
		return needsInHookEntryRetry(before.primarySeq, after.primarySeq)
	case samplerSlotFallback:
		return needsInHookEntryRetry(before.fallbackSeq, after.fallbackSeq)
	default:
		return slot.inHookSeq != nil && needsInHookEntryRetry(before.overflowSeq, after.overflowSeq)
	}
}

func (c *samplerStacksCache) captureWithInHook(p *pressureState, slot samplerSlotSnap, hasTargetSlot bool) {
	for attempt := range 2 {
		c.release()
		c.primarySeq = p.primarySampleSeq.Load()
		c.fallbackSeq = p.fallbackSampleSeq.Load()
		c.overflowSeq = p.overflowSampleSeq.Load()
		before := loadSamplerInHookSnap(p, slot.inHookSeq)
		c.allStacks, c.bufPtr = captureAllGoroutineStacks()
		after := loadSamplerInHookSnap(p, slot.inHookSeq)
		c.primaryInHook = isSeqStableInHook(before.primarySeq, after.primarySeq)
		c.fallbackInHook = isSeqStableInHook(before.fallbackSeq, after.fallbackSeq)
		c.overflowInHookSeq = slot.inHookSeq
		c.overflowInHook = slot.inHookSeq != nil && isSeqStableInHook(before.overflowSeq, after.overflowSeq)
		if attempt == 1 {
			return
		}
		retry := needsInHookEntryRetry(before.primarySeq, after.primarySeq)
		if hasTargetSlot {
			retry = c.slotNeedsRetry(slot, before, after)
		}
		if !retry {
			return
		}
	}
}

func (c *samplerStacksCache) allowElidedHookFor(slot samplerSlotSnap) bool {
	switch slot.slot {
	case samplerSlotPrimary:
		return c.primaryInHook
	case samplerSlotFallback:
		return c.fallbackInHook
	default:
		return slot.inHookSeq != nil && c.overflowInHookSeq == slot.inHookSeq && c.overflowInHook
	}
}

func (c *samplerStacksCache) needsSlotInHookRecapture(p *pressureState, slot samplerSlotSnap) bool {
	var inHookSeq *atomic.Uint64
	switch slot.slot {
	case samplerSlotPrimary:
		if c.primaryInHook {
			return false
		}
		inHookSeq = &p.primaryInHookSeq
	case samplerSlotFallback:
		if c.fallbackInHook {
			return false
		}
		inHookSeq = &p.fallbackInHookSeq
	default:
		if slot.inHookSeq == nil || (c.overflowInHookSeq == slot.inHookSeq && c.overflowInHook) {
			return false
		}
		inHookSeq = slot.inHookSeq
	}
	if inHookSeq.Load()&1 == 0 {
		return false
	}
	blk, _, _, found := findGoroutineBlockByID(c.allStacks, slot.sGID)
	if !found {
		return false
	}
	blk = trimGoroutineAncestors(blk)
	return bytes.Contains(blk, framesElidedMarker)
}

func (c *samplerStacksCache) ensureForWithInHook(p *pressureState, slot samplerSlotSnap) ([]byte, bool) {
	if !c.isFreshFor(slot) || c.needsSlotInHookRecapture(p, slot) {
		c.captureWithInHook(p, slot, true)
	}
	return c.allStacks, c.allowElidedHookFor(slot)
}

func (p *pressureState) isOverflowSamplerActive(oGID, sampleSeq uint64) bool {
	if oGID == 0 || sampleSeq == 0 {
		return false
	}
	v, ok := p.overflowSamplingGIDs.Load(oGID)
	return ok && extractOverflowSamplerInfo(v).sampleSeq == sampleSeq
}

func (p *pressureState) isSamplerSlotStillActive(slot samplerSlotSnap) bool {
	switch slot.slot {
	case samplerSlotPrimary:
		return slot.sampleSeq&1 != 0 && p.primarySampleSeq.Load() == slot.sampleSeq
	case samplerSlotFallback:
		return slot.sampleSeq&1 != 0 && p.fallbackSampleSeq.Load() == slot.sampleSeq
	default:
		return p.isOverflowSamplerActive(slot.sGID, slot.sampleSeq)
	}
}

func (p *pressureState) loadPrimarySlotSnap(sig uint64) (samplerSlotSnap, bool) {
	seq := p.primarySampleSeq.Load()
	if seq&1 == 0 {
		return samplerSlotSnap{}, false
	}
	sGID := p.samplingGID.Load()
	slotTagAddr := p.primarySlotTag.Load()
	if sGID == 0 && slotTagAddr == 0 {
		return samplerSlotSnap{}, false
	}
	snap := samplerSlotSnap{
		sGID:           sGID,
		sParentGID:     p.samplingParentGID.Load(),
		sig:            sig,
		panicEpoch:     p.primaryStartPanicEpoch.Load(),
		snapSeq:        p.primaryStartSnapSeq.Load(),
		startExitedSeq: p.primaryStartExitedSeq.Load(),
		sampleSeq:      seq,
		slotTagAddr:    slotTagAddr,
		slot:           samplerSlotPrimary,
	}
	if p.primarySampleSeq.Load() != seq {
		return samplerSlotSnap{}, false
	}
	return snap, true
}

func (p *pressureState) loadFallbackSlotSnap() (samplerSlotSnap, bool) {
	seq := p.fallbackSampleSeq.Load()
	if seq&1 == 0 {
		return samplerSlotSnap{}, false
	}
	fGID := p.fallbackGID.Load()
	if fGID == 0 {
		return samplerSlotSnap{}, false
	}
	snap := samplerSlotSnap{
		sGID:           fGID,
		sParentGID:     p.fallbackParentGID.Load(),
		panicEpoch:     p.fallbackStartPanicEpoch.Load(),
		snapSeq:        p.fallbackStartSnapSeq.Load(),
		startExitedSeq: p.fallbackStartExitedSeq.Load(),
		sampleSeq:      seq,
		slotTagAddr:    p.fallbackSlotTag.Load(),
		slot:           samplerSlotFallback,
	}
	if p.fallbackSampleSeq.Load() != seq {
		return samplerSlotSnap{}, false
	}
	return snap, true
}

func (p *pressureState) samplerAncestorElidedOpts(slot int, allowElidedHook bool) ancestorElidedOpts {
	opts := ancestorElidedOpts{
		allowElidedHook: allowElidedHook,
	}
	if p.options.PressureFunc != nil {
		opts.matchCallbackSym = p.matchesRegisteredPressureFuncSym
	}
	if slot == samplerSlotPrimary {
		if fastTag, ok := p.activeFastPrimaryTag(); ok {
			opts.fastHookMarker = fastPrimarySamplerMarkers[fastTag]
			opts.fastMarkerAboveHook = true
		}
	}
	return opts
}

func (p *pressureState) matchDescendantOfSamplerSlot(gid, parentGID uint64, creatorFunc, callerStack []byte, stacks *samplerStacksCache, slot samplerSlotSnap) (matched, exitedFallback bool) {
	p.activeSamplerWalkers.Add(1)
	defer p.activeSamplerWalkers.Add(-1)
	if !p.isSamplerSlotStillActive(slot) {
		return false, false
	}
	if p.preRejectSamplerSlot(gid, parentGID, slot.sGID, slot.sParentGID, slot.sig, slot.panicEpoch, slot.snapSeq) {
		return false, false
	}
	allStacks, allowElidedHook := stacks.ensureForWithInHook(p, slot)
	rejectFn := func(ancGID uint64) bool {
		if ancGID == slot.sGID {
			return false
		}
		if p.wasLiveAtOrBeforeSnap(ancGID, slot.snapSeq) {
			return true
		}
		return p.isExitedOrPanickedForEpoch(ancGID, slot.panicEpoch)
	}
	elidedOpts := p.samplerAncestorElidedOpts(slot.slot, allowElidedHook)
	if _, ok, usedFallback := findAncestorCreatorAboveHookOpts(allStacks, callerStack, parentGID, creatorFunc, []byte("invokeAndStorePressure("), func(ancGID uint64) bool {
		return ancGID == slot.sGID
	}, rejectFn, elidedOpts); ok {
		if p.isSamplerSlotStillActive(slot) {
			return true, usedFallback
		}
		return false, false
	}
	if parentGID != slot.sGID && slot.sig != 0 && p.activeSamplerSig() == slot.sig && p.isSamplerSlotStillActive(slot) {
		p.nonDescendantParentGID.Store(parentGID)
		p.nonDescendantSeq.Store(slot.sig)
	}
	return false, false
}

func (p *pressureState) isDescendantOfSamplerSlot(gid, parentGID uint64, creatorFunc, callerStack []byte, stacks *samplerStacksCache, slot samplerSlotSnap) bool {
	matched, _ := p.matchDescendantOfSamplerSlot(gid, parentGID, creatorFunc, callerStack, stacks, slot)
	return matched
}

func (p *pressureState) matchesSlotByTag(gid, parentGID uint64, labelAddr uintptr, slot samplerSlotSnap) bool {
	inHookSeq := p.samplerInHookSeq(slot.slot, slot.inHookSeq)
	if inHookSeq == nil {
		return false
	}
	hookSeq := inHookSeq.Load()
	if hookSeq&1 == 0 {
		return false
	}
	if labelAddr == 0 || slot.slotTagAddr != labelAddr {
		return false
	}
	if slot.sGID != 0 {
		if !canBeDescendantOf(gid, parentGID, slot.sGID, slot.sParentGID) {
			return false
		}
	} else if slot.slot != samplerSlotPrimary || parentGID == 0 {
		return false
	}
	if p.wasLiveAtOrBeforeSnap(gid, slot.snapSeq) {
		return false
	}
	return p.isSamplerSlotStillActive(slot) && inHookSeq.Load() == hookSeq
}

func (p *pressureState) matchActiveSamplerSlotByTag(gid, parentGID uint64, labelAddr uintptr, primSlot samplerSlotSnap, hasPrimary bool, fbSlot samplerSlotSnap, hasFallback bool) (samplerSlotSnap, bool) {
	if hasPrimary && p.matchesSlotByTag(gid, parentGID, labelAddr, primSlot) {
		return primSlot, true
	}
	if hasFallback && p.matchesSlotByTag(gid, parentGID, labelAddr, fbSlot) {
		return fbSlot, true
	}
	if p.overflowSamplingCount.Load() <= 0 {
		return samplerSlotSnap{}, false
	}
	var matched samplerSlotSnap
	found := false
	p.overflowSamplingGIDs.Range(func(k, v any) bool {
		oGID, _ := k.(uint64)
		info := extractOverflowSamplerInfo(v)
		slot := samplerSlotSnap{
			sGID:           oGID,
			sParentGID:     info.parentGID,
			panicEpoch:     info.startPanicEpoch,
			snapSeq:        info.startSnapSeq,
			startExitedSeq: info.startExitedSeq,
			sampleSeq:      info.sampleSeq,
			slotTagAddr:    info.slotTagAddr,
			inHookSeq:      info.inHookSeq,
			slot:           samplerSlotOverflow,
		}
		if p.matchesSlotByTag(gid, parentGID, labelAddr, slot) {
			matched = slot
			found = true
			return false
		}
		return true
	})
	return matched, found
}

func (p *pressureState) matchOverflowSamplerSlots(gid, parentGID uint64, creatorFunc, callerStack []byte, stacks *samplerStacksCache) (matchedSlot samplerSlotSnap, matched, usedFallback bool, count int) {
	if p.overflowSamplingCount.Load() <= 0 {
		return samplerSlotSnap{}, false, false, 0
	}
	p.overflowSamplingGIDs.Range(func(k, v any) bool {
		oGID, _ := k.(uint64)
		info := extractOverflowSamplerInfo(v)
		count++
		slot := samplerSlotSnap{
			sGID:           oGID,
			sParentGID:     info.parentGID,
			panicEpoch:     info.startPanicEpoch,
			snapSeq:        info.startSnapSeq,
			startExitedSeq: info.startExitedSeq,
			sampleSeq:      info.sampleSeq,
			slotTagAddr:    info.slotTagAddr,
			inHookSeq:      info.inHookSeq,
			slot:           samplerSlotOverflow,
		}
		if ok, fb := p.matchDescendantOfSamplerSlot(gid, parentGID, creatorFunc, callerStack, stacks, slot); ok {
			if !fb {
				matchedSlot = slot
				matched = true
				usedFallback = false
				return false
			}
			if !matched {
				matchedSlot = slot
				matched = true
				usedFallback = true
			}
		}
		return true
	})
	return matchedSlot, matched, usedFallback, count
}

func (p *pressureState) checkActiveSamplerSlotsStackWalk(gid, parentGID uint64, creatorFunc, callerStack []byte, stacks *samplerStacksCache, primSlot samplerSlotSnap, hasPrimary bool, fbSlot samplerSlotSnap, hasFallback bool) (sampling bool, rootGID uint64, ambiguous bool) {
	var fallbackSlot samplerSlotSnap
	hasFallbackMatch := false
	activeSlotCount := 0
	if hasPrimary {
		activeSlotCount++
		if ok, fb := p.matchDescendantOfSamplerSlot(gid, parentGID, creatorFunc, callerStack, stacks, primSlot); ok {
			if !fb {
				return true, primSlot.sGID, false
			}
			fallbackSlot = primSlot
			hasFallbackMatch = true
		}
	}
	if hasFallback {
		activeSlotCount++
		if ok, fb := p.matchDescendantOfSamplerSlot(gid, parentGID, creatorFunc, callerStack, stacks, fbSlot); ok {
			if !fb {
				return true, fbSlot.sGID, false
			}
			if !hasFallbackMatch {
				fallbackSlot = fbSlot
				hasFallbackMatch = true
			}
		}
	}
	oSlot, oMatched, oFallback, oCount := p.matchOverflowSamplerSlots(gid, parentGID, creatorFunc, callerStack, stacks)
	activeSlotCount += oCount
	if oMatched {
		if !oFallback {
			return true, oSlot.sGID, false
		}
		if !hasFallbackMatch {
			fallbackSlot = oSlot
			hasFallbackMatch = true
		}
	}
	if !hasFallbackMatch {
		return false, 0, false
	}
	amb := activeSlotCount > 1 ||
		p.activeSnapSamplers.Load() > 1 ||
		p.exitedSamplerSeq.Load() != fallbackSlot.startExitedSeq
	return true, fallbackSlot.sGID, amb
}

func (p *pressureState) checkSamplingGoroutineOrChildSlowWithSlot() (sampling bool, rootGID, parentGID uint64, matchedSlot int, ambiguous bool) {
	if !p.hasActiveSampler() {
		return false, 0, 0, 0, false
	}
	p.activeSamplerWalkers.Add(1)
	defer p.activeSamplerWalkers.Add(-1)
	gid, parentGID, creatorFunc, callerStack, callerBufPtr, stacks := p.inspectCurrentAndResolvePrimary()
	defer releaseCurrentGoroutineStack(callerBufPtr)
	defer stacks.release()
	if slot, ok := p.resolveActiveSamplerSlot(gid); ok {
		return true, gid, parentGID, slot, false
	}
	sig := p.activeSamplerSig()
	primSlot, hasPrimary := p.loadPrimarySlotSnap(sig)
	fbSlot, hasFallback := p.loadFallbackSlotSnap()
	if callerLabel := runtimeGetProfLabel(); callerLabel != nil && p.isSamplerRingTag(callerLabel) {
		if matched, ok := p.matchActiveSamplerSlotByTag(gid, parentGID, uintptr(callerLabel), primSlot, hasPrimary, fbSlot, hasFallback); ok {
			return true, matched.sGID, parentGID, matched.slot, false
		}
		return false, gid, parentGID, 0, false
	}
	if !p.canBeDescendantOfActiveSampler(gid, parentGID) {
		return false, gid, parentGID, 0, false
	}
	if isSampling, rGID, amb := p.checkActiveSamplerSlotsStackWalk(gid, parentGID, creatorFunc, callerStack, &stacks, primSlot, hasPrimary, fbSlot, hasFallback); isSampling {
		slot, _ := p.resolveActiveSamplerSlot(rGID)
		return true, rGID, parentGID, slot, amb
	}
	return false, gid, parentGID, 0, false
}

func (p *pressureState) checkSamplingGoroutineOrChildSlowDetailed() (bool, uint64, uint64, bool) {
	sampling, rootGID, parentGID, _, ambiguous := p.checkSamplingGoroutineOrChildSlowWithSlot()
	return sampling, rootGID, parentGID, ambiguous
}

func (p *pressureState) checkSamplingGoroutineOrChildSlow() (bool, uint64, uint64) {
	sampling, rootGID, parentGID, _ := p.checkSamplingGoroutineOrChildSlowDetailed()
	return sampling, rootGID, parentGID
}

func (p *pressureState) isSamplingGoroutine() bool {
	coord := p.coord()
	return coord.options.hasCustomPressureFunc && coord.hasActiveSampler() && coord.isSamplingGoroutineActiveSlow()
}

func (p *pressureState) isSamplingGoroutineActiveSlow() bool {
	sampling, _, _ := p.checkSamplingGoroutineOrChildSlow()
	return sampling
}

func (p *pressureState) resolveActiveSamplerSlot(gid uint64) (int, bool) {
	if gid == 0 {
		return 0, false
	}
	switch {
	case p.samplingGID.Load() == gid:
		return samplerSlotPrimary, true
	case p.fallbackGID.Load() == gid:
		return samplerSlotFallback, true
	case p.hasOverflowSamplingGID(gid):
		return samplerSlotOverflow, true
	default:
		return 0, false
	}
}

func (p *pressureState) incrementReentrantOverflowGID(gid uint64) {
	if v, ok := p.reentrantReclaimGIDs.Load(gid); ok {
		cnt, _ := v.(uint64)
		p.reentrantReclaimGIDs.Store(gid, cnt+1)
		return
	}
	p.reentrantReclaimGIDs.Store(gid, uint64(1))
	p.reentrantReclaimCount.Add(1)
}

func (p *pressureState) recordReentrantReclaimSlotLocked(gid uint64, slot int) {
	switch slot {
	case samplerSlotPrimary:
		p.samplingReentrantReclaimCount.Add(1)
	case samplerSlotFallback:
		p.fallbackReentrantReclaimCount.Add(1)
		p.fallbackReentrantReclaim.Store(true)
	default:
		p.incrementReentrantOverflowGID(gid)
	}
}

func (p *pressureState) recordReentrantReclaimGIDOn(coord *pressureState, gid uint64) bool {
	slot, ok := coord.resolveActiveSamplerSlot(gid)
	if !ok {
		return false
	}
	p.recordReentrantReclaimSlotLocked(gid, slot)
	return true
}

func (p *pressureState) clearAllReentrantReclaims() {
	if p.samplingReentrantReclaimCount.Load() != 0 {
		p.samplingReentrantReclaimCount.Store(0)
	}
	if p.fallbackReentrantReclaimCount.Load() != 0 {
		p.fallbackReentrantReclaimCount.Store(0)
	}
	if p.fallbackReentrantReclaim.Load() {
		p.fallbackReentrantReclaim.Store(false)
	}
	if p.reentrantReclaimCount.Load() > 0 {
		p.reentrantReclaimGIDs.Range(func(k, _ any) bool {
			if _, loaded := p.reentrantReclaimGIDs.LoadAndDelete(k); loaded {
				p.reentrantReclaimCount.Add(-1)
			}
			return true
		})
	}
}

func (p *pressureState) takeReentrantReclaimCount(gid uint64, slot int) uint64 {
	switch slot {
	case samplerSlotPrimary:
		if p.samplingReentrantReclaimCount.Load() == 0 {
			return 0
		}
		return p.samplingReentrantReclaimCount.Swap(0)
	case samplerSlotFallback:
		if p.fallbackReentrantReclaim.Load() {
			p.fallbackReentrantReclaim.Store(false)
		}
		if p.fallbackReentrantReclaimCount.Load() == 0 {
			return 0
		}
		return p.fallbackReentrantReclaimCount.Swap(0)
	default:
		if gid == 0 || p.reentrantReclaimCount.Load() <= 0 {
			return 0
		}
		v, loaded := p.reentrantReclaimGIDs.LoadAndDelete(gid)
		if !loaded {
			return 0
		}
		p.reentrantReclaimCount.Add(-1)
		cnt, _ := v.(uint64)
		return cnt
	}
}

func (p *pressureState) clearChildShardsReentrantSlot(excludeShard *pressureState, gid uint64, slot int) {
	if len(p.childShards) == 0 || !p.anyShardReentrantReclaim.Load() {
		return
	}
	for _, s := range p.childShards {
		if s != excludeShard {
			_ = s.takeReentrantReclaimCount(gid, slot)
		}
	}
}

func (p *pressureState) hasPendingSlotCount(gid uint64, slot int) bool {
	switch slot {
	case samplerSlotPrimary:
		return p.samplingReentrantReclaimCount.Load() != 0
	case samplerSlotFallback:
		return p.fallbackReentrantReclaimCount.Load() != 0 || p.fallbackReentrantReclaim.Load()
	default:
		return gid != 0 && p.reentrantReclaimCount.Load() > 0
	}
}

func (p *pressureState) hasPendingReentrantSlot(gid uint64, slot int) bool {
	if p.hasPendingSlotCount(gid, slot) {
		return true
	}
	if len(p.childShards) == 0 || !p.anyShardReentrantReclaim.Load() {
		return false
	}
	for _, s := range p.childShards {
		if s.hasPendingSlotCount(gid, slot) {
			return true
		}
	}
	return false
}

func (p *pressureState) clearReentrantSlotOnEntry(gid uint64, slot int) {
	if !p.hasPendingReentrantSlot(gid, slot) {
		return
	}
	p.pressureWriteMu.Lock()
	_ = p.takeReentrantReclaimCount(gid, slot)
	p.clearChildShardsReentrantSlot(nil, gid, slot)
	p.pressureWriteMu.Unlock()
}

// markReclaimedLocked invalidates cached pre-reclamation pressure and increments reclaimEpoch.
// Caller MUST hold the cache's write lock.
func (p *pressureState) markReclaimedLocked() {
	p.coord().markReclaimedFromShard(p)
}

func (p *pressureState) invalidateCachedFieldsOnReclaimLocked() {
	seq := p.cachedPublishSeq.Load()
	if seq&1 == 0 {
		p.cachedPublishSeq.Store(seq + 1)
	}
	if !p.pressureNeedsRefresh.Load() {
		p.pressureNeedsRefresh.Store(true)
	}
	if p.pressureInitialized.Load() {
		p.pressureInitialized.Store(false)
	}
	if p.cachedPressureBits.Load() != 0 {
		p.cachedPressureBits.Store(0)
	}
}

func (p *pressureState) markReclaimedFromShard(shard *pressureState) {
	p.pressureWriteMu.Lock()
	var sampling, ambiguous bool
	var gid uint64
	var slot int
	if p.options.hasCustomPressureFunc && p.hasActiveSampler() {
		sampling, gid, slot, ambiguous = p.checkSamplingGoroutineWithSlot()
	}
	if sampling && !ambiguous {
		if gid != 0 {
			slot, sampling = p.resolveActiveSamplerSlot(gid)
		} else {
			sampling = slot == samplerSlotPrimary && p.samplingActive.Load()
		}
	} else {
		sampling = false
	}
	if sampling {
		p.recordReentrantReclaimSlotLocked(gid, slot)
	} else {
		p.clearAllReentrantReclaims()
	}
	p.invalidateCachedFieldsOnReclaimLocked()
	if shard != p {
		shard.reclaimEpoch.Add(1)
		if sampling {
			p.anyShardReentrantReclaim.Store(true)
			shard.recordReentrantReclaimSlotLocked(gid, slot)
		} else {
			shard.clearAllReentrantReclaims()
			shard.externalReclaimEpoch.Add(1)
		}
	}
	p.reclaimEpoch.Add(1)
	if !sampling {
		p.externalReclaimEpoch.Add(1)
	}
	p.pressureWriteMu.Unlock()
}

func (p *pressureState) hasElevatedPressureToInvalidate(pressure float64) bool {
	coord := p.coord()
	thresh := coord.options.CompactionThreshold
	if pressure >= thresh ||
		math.Float64frombits(coord.cachedPressureBits.Load()) >= thresh ||
		coord.pressureNeedsRefresh.Load() {
		return true
	}
	if !coord.hasActiveSampler() {
		return false
	}
	return !coord.isSamplingGoroutine()
}

func (p *pressureState) shouldInvalidatePressureOnReclaim(pressure float64) bool {
	coord := p.coord()
	thresh := coord.options.CompactionThreshold
	return pressure >= thresh ||
		math.Float64frombits(coord.cachedPressureBits.Load()) >= thresh ||
		coord.pressureNeedsRefresh.Load() ||
		coord.hasActiveSampler()
}

const (
	sampleStoreNormal = iota
	sampleStoreAdoptedCached
	sampleStoreAdoptedLast
)

func (p *pressureState) beginCachedPublishLocked() uint64 {
	seq := p.cachedPublishSeq.Load()
	if seq&1 == 0 {
		seq++
		p.cachedPublishSeq.Store(seq)
	}
	return seq
}

func (p *pressureState) publishCachedPressureLocked(seq, epoch, belowTier1, belowTier2, invokeSeq uint64, val float64, needsRefresh bool) {
	if seq&1 == 0 {
		seq = p.beginCachedPublishLocked()
	}
	p.cachedPressureEpoch.Store(epoch)
	if p.cachedBelowTier1Epoch.Load() != belowTier1 {
		p.cachedBelowTier1Epoch.Store(belowTier1)
	}
	if p.cachedBelowTier2Epoch.Load() != belowTier2 {
		p.cachedBelowTier2Epoch.Store(belowTier2)
	}
	p.cachedPressureSeq.Store(invokeSeq)
	bits := math.Float64bits(val)
	if p.cachedPressureBits.Load() != bits {
		p.cachedPressureBits.Store(bits)
	}
	if !p.pressureInitialized.Load() {
		p.pressureInitialized.Store(true)
	}
	if p.pressureNeedsRefresh.Load() != needsRefresh {
		p.pressureNeedsRefresh.Store(needsRefresh)
	}
	p.cachedPublishSeq.Store(seq + 1)
}

func (p *pressureState) invalidateCachedPressureLocked() {
	seq := p.beginCachedPublishLocked()
	p.pressureNeedsRefresh.Store(true)
	p.cachedPublishSeq.Store(seq + 1)
}

func (p *pressureState) republishCachedRecoveryEpochsLocked(belowTier1, belowTier2 uint64) {
	oldTier1 := p.cachedBelowTier1Epoch.Load()
	oldTier2 := p.cachedBelowTier2Epoch.Load()
	if belowTier1 <= oldTier1 && belowTier2 <= oldTier2 {
		return
	}
	seq := p.beginCachedPublishLocked()
	if belowTier1 > oldTier1 {
		p.cachedBelowTier1Epoch.Store(belowTier1)
	}
	if belowTier2 > oldTier2 {
		p.cachedBelowTier2Epoch.Store(belowTier2)
	}
	p.cachedPublishSeq.Store(seq + 1)
}

func (p *pressureState) syncCachedRecoveryEpochsLocked(belowTier1, belowTier2 uint64) {
	if !p.pressureInitialized.Load() || p.pressureNeedsRefresh.Load() {
		return
	}
	cachedVal := math.Float64frombits(p.cachedPressureBits.Load())
	if (belowTier2 > p.cachedBelowTier2Epoch.Load() && cachedVal >= p.options.EvictionThreshold) ||
		(belowTier1 > p.cachedBelowTier1Epoch.Load() && cachedVal >= p.options.CompactionThreshold) {
		p.invalidateCachedPressureLocked()
		return
	}
	p.republishCachedRecoveryEpochsLocked(belowTier1, belowTier2)
}

// readValidCachedSampleWithPubSeq performs a lock-free seqlock read of the
// coordinator's cached pressure sample for epoch, returning the pressure value,
// recovery epochs, invoke sequence, and even cachedPublishSeq snapshot when valid.
func (p *pressureState) readValidCachedSampleWithPubSeq(epoch uint64) (pressure float64, belowTier1, belowTier2, sampleSeq, pubSeq uint64, ok bool) {
	seq1 := p.cachedPublishSeq.Load()
	if seq1 == 0 || seq1&1 != 0 || !p.pressureInitialized.Load() || p.pressureNeedsRefresh.Load() {
		return 0.0, 0, 0, 0, 0, false
	}
	if p.cachedPressureEpoch.Load() != epoch {
		return 0.0, 0, 0, 0, 0, false
	}
	bits := p.cachedPressureBits.Load()
	belowTier1 = p.cachedBelowTier1Epoch.Load()
	belowTier2 = p.cachedBelowTier2Epoch.Load()
	sampleSeq = p.cachedPressureSeq.Load()
	if p.cachedPublishSeq.Load() != seq1 || !p.isCachedSampleStillValid(epoch) {
		return 0.0, 0, 0, 0, 0, false
	}
	return math.Float64frombits(bits), belowTier1, belowTier2, sampleSeq, seq1, true
}

func (p *pressureState) advanceRecoveryEpochsForValLocked(val float64, preBelowTier1, preBelowTier2 uint64) (uint64, uint64) {
	belowTier1 := preBelowTier1
	if val < p.options.CompactionThreshold {
		belowTier1 = p.belowTier1Epoch.Add(1)
	}
	belowTier2 := preBelowTier2
	if val < p.options.EvictionThreshold {
		belowTier2 = p.belowTier2Epoch.Add(1)
	}
	return belowTier1, belowTier2
}

func (p *pressureState) isPreSampleElevatedCausallyStaleLocked(val float64, preBelowTier1, preBelowTier2 uint64) bool {
	if val >= p.options.EvictionThreshold {
		return preBelowTier2 < p.belowTier2Epoch.Load()
	}
	if val >= p.options.CompactionThreshold {
		return preBelowTier1 < p.belowTier1Epoch.Load()
	}
	return false
}

func (p *pressureState) recordAcceptedFallbackSample(sampleEpoch, invokeSeq, preBelowTier1, preBelowTier2 uint64, val float64) (uint64, uint64) {
	p.pressureWriteMu.Lock()
	defer p.pressureWriteMu.Unlock()
	if p.isPreSampleElevatedCausallyStaleLocked(val, preBelowTier1, preBelowTier2) {
		return preBelowTier1, preBelowTier2
	}
	if invokeSeq != 0 {
		lastSeq := p.lastSampledSeq.Load()
		if invokeSeq > lastSeq {
			p.lastSampledSeq.Store(invokeSeq)
			p.lastSampledEpoch = sampleEpoch
			p.lastSampledPressureBits.Store(math.Float64bits(val))
			belowTier1, belowTier2 := p.advanceRecoveryEpochsForValLocked(val, preBelowTier1, preBelowTier2)
			p.syncCachedRecoveryEpochsLocked(belowTier1, belowTier2)
			return belowTier1, belowTier2
		}
		if invokeSeq == lastSeq {
			p.syncCachedRecoveryEpochsLocked(preBelowTier1, preBelowTier2)
		}
	}
	return preBelowTier1, preBelowTier2
}

func (p *pressureState) isSampleRecoveryStale(val float64, belowTier1, belowTier2 uint64) bool {
	coord := p.coord()
	if val >= p.options.EvictionThreshold {
		return belowTier2 < coord.belowTier2Epoch.Load()
	}
	if val >= p.options.CompactionThreshold {
		return belowTier1 < coord.belowTier1Epoch.Load()
	}
	return false
}

func (p *pressureState) isSampleCausallyStaleLocked(val float64, belowTier1, belowTier2, sampleSeq uint64) bool {
	coord := p.coord()
	if sampleSeq != 0 && (sampleSeq < p.sampledPressureSeq || sampleSeq < coord.lastSampledSeq.Load() || sampleSeq < coord.cachedPressureSeq.Load()) {
		return true
	}
	return p.isSampleRecoveryStale(val, belowTier1, belowTier2)
}

func (p *pressureState) isElevatedSampleStaleLocked(val float64, belowTier1, belowTier2, sampleSeq uint64) bool {
	return p.isSampleCausallyStaleLocked(val, belowTier1, belowTier2, sampleSeq)
}

func (p *pressureState) adoptNewerCachedSampleLocked(minSeq uint64) (float64, uint64, uint64, uint64, bool) {
	coord := p.coord()
	val, belowTier1, belowTier2, seq, _, ok := coord.readValidCachedSampleWithPubSeq(coord.reclaimEpoch.Load())
	if !ok || seq <= minSeq || seq < p.sampledPressureSeq {
		return 0, 0, 0, 0, false
	}
	if p.isSampleRecoveryStale(val, belowTier1, belowTier2) {
		return 0, 0, 0, 0, false
	}
	return val, belowTier1, belowTier2, seq, true
}

func (p *pressureState) canAdoptPostRetryCachedSampleLocked(currentEpoch uint64, shardUnreclaimed bool, minSeq uint64) (float64, uint64, uint64, uint64, bool) {
	val, belowTier1, belowTier2, seq, _, ok := p.coord().readValidCachedSampleWithPubSeq(currentEpoch)
	if !ok || (shardUnreclaimed && seq < minSeq) || seq < p.sampledPressureSeq {
		return 0, 0, 0, 0, false
	}
	if p.isSampleRecoveryStale(val, belowTier1, belowTier2) {
		return 0, 0, 0, 0, false
	}
	return val, belowTier1, belowTier2, seq, true
}

func (p *pressureState) canAcceptUnreclaimedShardFallbackLocked(s pressureSample, currentEpoch uint64, shardUnreclaimed bool) bool {
	return shardUnreclaimed && s.epoch != currentEpoch && s.invokeSeq >= p.sampledPressureSeq && !p.isSampleRecoveryStale(s.val, s.belowTier1, s.belowTier2)
}

func (p *pressureState) resolvePostRetryPressureLocked(s pressureSample) (uint64, float64) {
	if !s.valid && p.isSamplingGoroutine() {
		p.hasValidSample = false
		p.cachedAppliedPubSeq = 0
		return p.reclaimEpoch.Load(), 0.0
	}
	coord := p.coord()
	currentEpoch := coord.reclaimEpoch.Load()
	acceptedCoordEpoch := currentEpoch
	belowTier1 := s.belowTier1
	belowTier2 := s.belowTier2
	sampleSeq := s.invokeSeq
	var resolvedPressure float64
	shardUnreclaimed := s.valid && p.reclaimEpoch.Load() == s.shardEpoch
	if s.valid && s.epoch == currentEpoch && !p.isElevatedSampleStaleLocked(s.val, s.belowTier1, s.belowTier2, s.invokeSeq) {
		p.hasValidSample = true
		resolvedPressure = s.val
	} else if cachedVal, cachedBelowTier1, cachedBelowTier2, cachedSeq, ok := p.canAdoptPostRetryCachedSampleLocked(currentEpoch, shardUnreclaimed, s.invokeSeq); ok {
		p.hasValidSample = true
		belowTier1 = cachedBelowTier1
		belowTier2 = cachedBelowTier2
		sampleSeq = cachedSeq
		resolvedPressure = cachedVal
	} else if p.canAcceptUnreclaimedShardFallbackLocked(s, currentEpoch, shardUnreclaimed) {
		p.hasValidSample = true
		acceptedCoordEpoch = s.epoch
		belowTier1, belowTier2 = coord.recordAcceptedFallbackSample(s.epoch, s.invokeSeq, s.belowTier1, s.belowTier2, s.val)
		resolvedPressure = s.val
	} else {
		p.hasValidSample = false
		p.cachedAppliedPubSeq = 0
		resolvedPressure = 0.0
	}
	p.sampledCoordEpoch = acceptedCoordEpoch
	p.syncZeroWatermarkLocked(belowTier1, belowTier2, sampleSeq, resolvedPressure)
	return p.reclaimEpoch.Load(), resolvedPressure
}

func (p *pressureState) tryFastForwardSampledEpochLocked(targetShard *pressureState, s pressureSample) pressureSample {
	if !s.valid || !p.options.hasCustomPressureFunc {
		return s
	}
	coordCanFF := p.externalReclaimEpoch.Load() == s.extEpoch
	shardNeedsFF := targetShard != p && targetShard.reclaimEpoch.Load() != s.shardEpoch && targetShard.externalReclaimEpoch.Load() == s.shardExtEpoch
	if !coordCanFF && !shardNeedsFF {
		return s
	}
	p.pressureWriteMu.Lock()
	defer p.pressureWriteMu.Unlock()
	if p.canFastForwardLowPressureEpochLocked(s.val) {
		if p.externalReclaimEpoch.Load() == s.extEpoch {
			s.epoch = p.reclaimEpoch.Load()
			s.shardEpoch = targetShard.reclaimEpoch.Load()
		} else if targetShard != p && targetShard.externalReclaimEpoch.Load() == s.shardExtEpoch {
			s.shardEpoch = targetShard.reclaimEpoch.Load()
		}
	}
	return s
}

func (p *pressureState) advanceLockRetryBudgetLocked(sampledShardEpoch uint64, sameShardRetries, crossShardRetries *int) bool {
	if p.reclaimEpoch.Load() != sampledShardEpoch {
		*sameShardRetries++
	} else {
		*crossShardRetries++
	}
	return *sameShardRetries <= 2 && *crossShardRetries <= 4
}

func (p *pressureState) adoptNewerLowPressureLastSampledLocked(s pressureSample) (float64, uint64, uint64, uint64, bool) {
	if s.val >= p.options.CompactionThreshold {
		return 0, 0, 0, 0, false
	}
	coord := p.coord()
	if coord.externalReclaimEpoch.Load() != s.extEpoch {
		return 0, 0, 0, 0, false
	}
	coord.pressureWriteMu.Lock()
	defer coord.pressureWriteMu.Unlock()
	if coord.reclaimEpoch.Load() != s.epoch || coord.externalReclaimEpoch.Load() != s.extEpoch || !coord.canFastForwardLowPressureEpochLocked(s.val) {
		return 0, 0, 0, 0, false
	}
	seq := coord.lastSampledSeq.Load()
	lastVal := math.Float64frombits(coord.lastSampledPressureBits.Load())
	if seq <= s.invokeSeq || seq < p.sampledPressureSeq || seq < coord.cachedPressureSeq.Load() || lastVal >= p.options.CompactionThreshold {
		return 0, 0, 0, 0, false
	}
	return lastVal, coord.belowTier1Epoch.Load(), coord.belowTier2Epoch.Load(), seq, true
}

func (p *pressureState) resolveLockLoopStepLocked(s pressureSample, sameShardRetries, crossShardRetries *int) (pressureSample, bool) {
	coord := p.coord()
	if s.epoch != coord.reclaimEpoch.Load() {
		s = coord.tryFastForwardSampledEpochLocked(p, s)
	}
	if s.epoch == coord.reclaimEpoch.Load() {
		if !s.valid || !p.isElevatedSampleStaleLocked(s.val, s.belowTier1, s.belowTier2, s.invokeSeq) {
			return s, false
		}
		if val, belowTier1, belowTier2, seq, ok := p.adoptNewerCachedSampleLocked(s.invokeSeq); ok {
			s.val = val
			s.belowTier1 = belowTier1
			s.belowTier2 = belowTier2
			s.invokeSeq = seq
			return s, false
		}
		if val, belowTier1, belowTier2, seq, ok := p.adoptNewerLowPressureLastSampledLocked(s); ok {
			s.val = val
			s.belowTier1 = belowTier1
			s.belowTier2 = belowTier2
			s.invokeSeq = seq
			return s, false
		}
	}
	if !p.advanceLockRetryBudgetLocked(s.shardEpoch, sameShardRetries, crossShardRetries) {
		return s, false
	}
	return s, true
}

func (p *pressureState) lockWithPressureSlow(mu *sync.RWMutex) (uint64, float64) {
	coord := p.coord()
	s := coord.samplePressureFreshOnCoord(p)
	mu.Lock()
	if s.valid && s.epoch == coord.reclaimEpoch.Load() && !p.isElevatedSampleStaleLocked(s.val, s.belowTier1, s.belowTier2, s.invokeSeq) {
		p.hasValidSample = true
		p.sampledCoordEpoch = s.epoch
		p.syncZeroWatermarkLocked(s.belowTier1, s.belowTier2, s.invokeSeq, s.val)
		return p.reclaimEpoch.Load(), s.val
	}
	var sameShardRetries, crossShardRetries int
	for {
		var retry bool
		s, retry = p.resolveLockLoopStepLocked(s, &sameShardRetries, &crossShardRetries)
		if !retry {
			break
		}
		mu.Unlock()
		s = coord.samplePressureFreshOnCoord(p)
		mu.Lock()
	}
	return p.resolvePostRetryPressureLocked(s)
}

func (p *pressureState) isCachedSampleStillValid(epoch uint64) bool {
	return p.pressureInitialized.Load() &&
		!p.pressureNeedsRefresh.Load() &&
		p.cachedPressureEpoch.Load() == epoch &&
		p.reclaimEpoch.Load() == epoch
}

// recordAppliedLowPressureSampleLocked caches the coordinator's seqlock publication
// sequence and pressure on the shard when an adopted sample is valid and below
// CompactionThreshold, or clears cachedAppliedPubSeq otherwise. Caller MUST hold mu.Lock().
func (p *pressureState) recordAppliedLowPressureSampleLocked(pubSeq, sampleSeq uint64, pressure float64) {
	if p.hasValidSample && pubSeq != 0 && pubSeq&1 == 0 && pressure < p.options.CompactionThreshold {
		p.cachedAppliedPubSeq = pubSeq
		p.cachedAppliedSampleSeq = sampleSeq
		p.cachedAppliedPressure = pressure
		return
	}
	p.cachedAppliedPubSeq = 0
}

// canReuseAppliedLowPressureLocked reports whether the shard's last applied
// low-pressure sample still matches the coordinator's active seqlock publication
// and reclamation epoch. Caller MUST hold mu.Lock().
func (p *pressureState) canReuseAppliedLowPressureLocked(coord *pressureState) bool {
	pubSeq := p.cachedAppliedPubSeq
	return pubSeq != 0 &&
		p.hasValidSample &&
		p.sampledPressureSeq == p.cachedAppliedSampleSeq &&
		coord.reclaimEpoch.Load() == p.sampledCoordEpoch &&
		p.sampledPressureSeq >= coord.lastSampledSeq.Load() &&
		coord.cachedPublishSeq.Load() == pubSeq
}

// adoptCoordCachedSampleLocked reads the coordinator's seqlock-cached pressure
// sample and applies it to the shard if causally valid for the current reclamation
// epoch. Caller MUST hold mu.Lock().
//
//go:noinline
func (p *pressureState) adoptCoordCachedSampleLocked(coord *pressureState) (uint64, float64, bool) {
	epoch := coord.reclaimEpoch.Load()
	pressure, belowTier1, belowTier2, sampleSeq, pubSeq, ok := coord.readValidCachedSampleWithPubSeq(epoch)
	if !ok || p.isElevatedSampleStaleLocked(pressure, belowTier1, belowTier2, sampleSeq) {
		coord.pressureWriteMu.Lock()
		epoch = coord.reclaimEpoch.Load()
		pressure, belowTier1, belowTier2, sampleSeq, pubSeq, ok = coord.readValidCachedSampleWithPubSeq(epoch)
		coord.pressureWriteMu.Unlock()
		if !ok || p.isElevatedSampleStaleLocked(pressure, belowTier1, belowTier2, sampleSeq) {
			return 0, 0, false
		}
	}
	p.hasValidSample = true
	p.sampledCoordEpoch = epoch
	p.syncZeroWatermarkLocked(belowTier1, belowTier2, sampleSeq, pressure)
	p.recordAppliedLowPressureSampleLocked(pubSeq, sampleSeq, pressure)
	if coord == p {
		return epoch, pressure, true
	}
	return p.reclaimEpoch.Load(), pressure, true
}

// tryCacheFreshSamplePubSeqLocked records the coordinator's current seqlock
// publication sequence for a freshly collected low-pressure sample so subsequent
// writes in the 256-write window can reuse it via canReuseAppliedLowPressureLocked.
// Caller MUST hold mu.Lock().
func (p *pressureState) tryCacheFreshSamplePubSeqLocked(coord *pressureState, invokeSeq, epoch uint64, val float64) {
	if !p.hasValidSample || val >= p.options.CompactionThreshold {
		p.cachedAppliedPubSeq = 0
		return
	}
	pubSeq := coord.cachedPublishSeq.Load()
	if pubSeq != 0 && pubSeq&1 == 0 &&
		coord.cachedPressureSeq.Load() == invokeSeq &&
		coord.cachedPressureEpoch.Load() == epoch &&
		!coord.pressureNeedsRefresh.Load() &&
		coord.cachedPublishSeq.Load() == pubSeq {
		p.cachedAppliedPubSeq = pubSeq
		p.cachedAppliedSampleSeq = invokeSeq
		p.cachedAppliedPressure = val
		return
	}
	p.cachedAppliedPubSeq = 0
}

// advanceLocalWriteSeqLocked increments the shard-local write counter under
// mu.Lock() and arms windowSampleDue on every 256th write so the next write
// refreshes the pressure sample before acquiring mu.Lock().
func (p *pressureState) advanceLocalWriteSeqLocked() {
	p.localWriteSeq++
	if (p.localWriteSeq & pressureSampleWindowMask) == 0 {
		p.windowSampleDue.Store(true)
	}
}

// lockWithPressureFastMiss samples a fresh pressure reading outside mu.Lock()
// on cold start, post-reclamation refresh, or 256-write window expiration, then
// acquires mu.Lock() and applies or adopts a causally valid sample.
func (p *pressureState) lockWithPressureFastMiss(mu *sync.RWMutex) (uint64, float64) {
	if p.windowSampleDue.Load() {
		p.windowSampleDue.Store(false)
	}
	coord := p.coord()
	s := coord.samplePressureFreshOnCoord(p)
	mu.Lock()
	if p.windowSampleDue.Load() {
		p.windowSampleDue.Store(false)
	}
	p.advanceLocalWriteSeqLocked()
	if s.epoch == coord.reclaimEpoch.Load() && !(s.valid && p.isElevatedSampleStaleLocked(s.val, s.belowTier1, s.belowTier2, s.invokeSeq)) {
		if !s.valid && p.isSamplingGoroutine() {
			p.hasValidSample = false
			p.cachedAppliedPubSeq = 0
			return p.reclaimEpoch.Load(), 0.0
		}
		p.hasValidSample = s.valid
		p.sampledCoordEpoch = s.epoch
		p.syncZeroWatermarkLocked(s.belowTier1, s.belowTier2, s.invokeSeq, s.val)
		p.tryCacheFreshSamplePubSeqLocked(coord, s.invokeSeq, s.epoch, s.val)
		if coord == p {
			return s.epoch, s.val
		}
		return p.reclaimEpoch.Load(), s.val
	}
	if sampledEpoch, pressure, ok := p.adoptCoordCachedSampleLocked(coord); ok {
		return sampledEpoch, pressure
	}
	p.cachedAppliedPubSeq = 0
	mu.Unlock()
	return p.lockWithPressureSlow(mu)
}

// lockWithPressure acquires mu.Lock() and returns the shard's reclamation epoch
// and effective memory pressure. When using the default runtime pressure probe,
// writes within the 256-write amortization window reuse or adopt the coordinator's
// cached sample under a single lock acquisition without pre-lock atomic RMWs.
func (p *pressureState) lockWithPressure(mu *sync.RWMutex, fresh bool) (uint64, float64) {
	coord := p.coord()
	if !fresh && !coord.options.hasCustomPressureFunc {
		if coord.pressureInitialized.Load() && !coord.pressureNeedsRefresh.Load() &&
			(!p.windowSampleDue.Load() || !p.windowSampleDue.CompareAndSwap(true, false)) {
			mu.Lock()
			if p.canReuseAppliedLowPressureLocked(coord) {
				p.advanceLocalWriteSeqLocked()
				p.resetZeroWatermarkBelowTier2(p.cachedAppliedPressure)
				if coord == p {
					return p.sampledCoordEpoch, p.cachedAppliedPressure
				}
				return p.reclaimEpoch.Load(), p.cachedAppliedPressure
			}
			if sampledEpoch, pressure, ok := p.adoptCoordCachedSampleLocked(coord); ok {
				p.advanceLocalWriteSeqLocked()
				return sampledEpoch, pressure
			}
			mu.Unlock()
		}
		return p.lockWithPressureFastMiss(mu)
	}
	return p.lockWithPressureSlow(mu)
}

func (p *pressureState) canReuseShardSample(validSample bool) bool {
	return validSample || p.isSamplingGoroutine()
}

func (p *pressureState) adoptCachedShardSampleLocked(minSeq uint64, sample *shardSample) bool {
	coord := p.coord()
	curCoordEpoch := coord.reclaimEpoch.Load()
	val, belowTier1, belowTier2, seq, _, ok := coord.readValidCachedSampleWithPubSeq(curCoordEpoch)
	if !ok || seq < minSeq || seq < p.sampledPressureSeq {
		return false
	}
	if p.isSampleRecoveryStale(val, belowTier1, belowTier2) {
		return false
	}
	*sample = shardSample{
		hasSample:  true,
		valid:      true,
		pressure:   val,
		coordEpoch: curCoordEpoch,
		belowTier1: belowTier1,
		belowTier2: belowTier2,
		seq:        seq,
	}
	p.hasValidSample = true
	p.sampledCoordEpoch = curCoordEpoch
	p.syncZeroWatermarkLocked(sample.belowTier1, sample.belowTier2, sample.seq, sample.pressure)
	return true
}

func (p *pressureState) tryApplyShardSampleLocked(fresh bool, sample *shardSample) bool {
	if !sample.hasSample {
		return false
	}
	if !sample.valid {
		if !p.isSamplingGoroutine() {
			return false
		}
		p.hasValidSample = false
		p.cachedAppliedPubSeq = 0
		return true
	}
	coord := p.coord()
	epochMismatch := coord.reclaimEpoch.Load() != sample.coordEpoch
	causallyStale := p.isSampleCausallyStaleLocked(sample.pressure, sample.belowTier1, sample.belowTier2, sample.seq)
	if epochMismatch || causallyStale {
		if !fresh || !epochMismatch {
			minSeq := sample.seq
			if !epochMismatch {
				minSeq++
			}
			if p.adoptCachedShardSampleLocked(minSeq, sample) {
				return true
			}
		}
		return false
	}
	p.hasValidSample = true
	p.sampledCoordEpoch = sample.coordEpoch
	p.syncZeroWatermarkLocked(sample.belowTier1, sample.belowTier2, sample.seq, sample.pressure)
	return true
}

func (p *pressureState) lockShardWithSample(mu *sync.RWMutex, fresh bool, sample shardSample) (uint64, shardSample) {
	if sample.hasSample {
		mu.Lock()
		if p.tryApplyShardSampleLocked(fresh, &sample) {
			return p.reclaimEpoch.Load(), sample
		}
		mu.Unlock()
	}
	sampledEpoch, resolvedPressure := p.lockWithPressure(mu, fresh)
	valid := p.hasValidSample
	var coordEpoch, belowTier1, belowTier2, seq uint64
	if valid {
		coordEpoch = p.sampledCoordEpoch
		belowTier1 = p.sampledBelowTier1Epoch
		belowTier2 = p.sampledBelowTier2Epoch
		seq = p.sampledPressureSeq
	}
	return sampledEpoch, shardSample{
		hasSample:  p.canReuseShardSample(valid),
		valid:      valid,
		pressure:   resolvedPressure,
		coordEpoch: coordEpoch,
		belowTier1: belowTier1,
		belowTier2: belowTier2,
		seq:        seq,
	}
}

func (p *pressureState) recordLastSampledTelemetryLocked(originalEpoch, epoch, invokeSeq uint64, val float64, willStore, elevatedStale bool) bool {
	if elevatedStale {
		return false
	}
	if !willStore && p.reclaimEpoch.Load() != epoch {
		return false
	}
	if !willStore && p.pressureInitialized.Load() && p.cachedPressureEpoch.Load() == p.reclaimEpoch.Load() {
		return false
	}
	lastSeq := p.lastSampledSeq.Load()
	if invokeSeq >= lastSeq || (willStore && originalEpoch > p.lastSampledEpoch) {
		if invokeSeq > lastSeq {
			p.lastSampledSeq.Store(invokeSeq)
		}
		p.lastSampledEpoch = epoch
		p.lastSampledPressureBits.Store(math.Float64bits(val))
		return true
	}
	return false
}

func (p *pressureState) canFastForwardLowPressureEpochLocked(val float64) bool {
	if val >= p.options.CompactionThreshold {
		return false
	}
	curEpoch := p.reclaimEpoch.Load()
	return !p.pressureInitialized.Load() ||
		p.cachedPressureEpoch.Load() != curEpoch ||
		math.Float64frombits(p.cachedPressureBits.Load()) < p.options.CompactionThreshold
}

func isSoleReentrantReclaimer(selfCount, curEpoch, startEpoch uint64, noPeerPanic bool) bool {
	return noPeerPanic && curEpoch > startEpoch && selfCount == curEpoch-startEpoch
}

func (p *pressureState) resolveTargetShardEpochLocked(targetShard *pressureState, shardEpoch, shardExtEpoch, shardSelfCount uint64, noPeerPanic bool, val float64) uint64 {
	if targetShard == p {
		return shardEpoch
	}
	curShardEpoch := targetShard.reclaimEpoch.Load()
	if curShardEpoch == shardEpoch || targetShard.externalReclaimEpoch.Load() != shardExtEpoch {
		return shardEpoch
	}
	if isSoleReentrantReclaimer(shardSelfCount, curShardEpoch, shardEpoch, noPeerPanic) || p.canFastForwardLowPressureEpochLocked(val) {
		return curShardEpoch
	}
	return shardEpoch
}

func (p *pressureState) resolveSampleEpochsLocked(targetShard *pressureState, shardEpoch, shardExtEpoch, epoch, extEpoch uint64, val float64, gid uint64, slot int, noPeerPanic bool) (uint64, uint64, bool) {
	curEpoch := p.reclaimEpoch.Load()
	allowStore := curEpoch == epoch
	if !p.options.hasCustomPressureFunc {
		return epoch, shardEpoch, allowStore
	}

	selfCount := p.takeReentrantReclaimCount(gid, slot)
	var shardSelfCount uint64
	if targetShard != p {
		shardSelfCount = targetShard.takeReentrantReclaimCount(gid, slot)
	}
	p.clearChildShardsReentrantSlot(targetShard, gid, slot)

	if !allowStore && p.externalReclaimEpoch.Load() == extEpoch {
		switch {
		case isSoleReentrantReclaimer(selfCount, curEpoch, epoch, noPeerPanic):
			epoch = curEpoch
			shardEpoch = targetShard.reclaimEpoch.Load()
			allowStore = true
		case p.canFastForwardLowPressureEpochLocked(val):
			epoch = curEpoch
			shardEpoch = targetShard.reclaimEpoch.Load()
		}
	}
	shardEpoch = p.resolveTargetShardEpochLocked(targetShard, shardEpoch, shardExtEpoch, shardSelfCount, noPeerPanic, val)
	return epoch, shardEpoch, allowStore
}

func (p *pressureState) decideOlderInvokeSeqLocked(originalEpoch, epoch, invokeSeq uint64, val float64, hasCachedAtEpoch bool) (uint64, float64, bool, int) {
	if p.lastSampledEpoch == epoch {
		if !hasCachedAtEpoch {
			p.pressureNeedsRefresh.Store(true)
		}
		return p.lastSampledSeq.Load(), math.Float64frombits(p.lastSampledPressureBits.Load()), false, sampleStoreAdoptedLast
	}
	if epoch > originalEpoch && epoch > p.lastSampledEpoch {
		return p.pressureInvokeSeq.Add(1), val, true, sampleStoreNormal
	}
	if originalEpoch <= p.lastSampledEpoch {
		if !hasCachedAtEpoch {
			p.pressureNeedsRefresh.Store(true)
		}
		return invokeSeq, val, false, sampleStoreNormal
	}
	return invokeSeq, val, true, sampleStoreNormal
}

func (p *pressureState) decideSampleStoreLocked(originalEpoch, epoch, curEpoch, invokeSeq uint64, val float64, allowStore bool) (uint64, float64, bool, int) {
	if !allowStore {
		if !p.pressureInitialized.Load() || p.cachedPressureEpoch.Load() != curEpoch {
			p.pressureNeedsRefresh.Store(true)
		}
		return invokeSeq, val, false, sampleStoreNormal
	}
	hasCachedAtEpoch := p.pressureInitialized.Load() && !p.pressureNeedsRefresh.Load() && p.cachedPressureEpoch.Load() == epoch
	if hasCachedAtEpoch && invokeSeq != 0 && invokeSeq < p.cachedPressureSeq.Load() {
		return p.cachedPressureSeq.Load(), math.Float64frombits(p.cachedPressureBits.Load()), false, sampleStoreAdoptedCached
	}
	if invokeSeq != 0 && invokeSeq < p.lastSampledSeq.Load() {
		return p.decideOlderInvokeSeqLocked(originalEpoch, epoch, invokeSeq, val, hasCachedAtEpoch)
	}
	return invokeSeq, val, true, sampleStoreNormal
}

func (p *pressureState) finishFastPrimaryLocked() {
	endSampleSeq(&p.primarySampleSeq)
	p.primarySlotTag.Store(0)
	exitingGID := p.resolveExitingPrimaryGID(0, true)
	p.recordExitedSamplerGID(exitingGID)
	p.samplingActive.Store(false)
	p.clearActiveFastPrimaryTag()
	var lateGID uint64
	if p.samplingContended.Load() || p.samplingGID.Load() != 0 {
		p.samplingResolveMu.Lock()
		lateGID = p.samplingGID.Load()
		p.samplingGID.Store(0)
		p.samplingParentGID.Store(0)
		p.nonDescendantSeq.Store(0)
		p.samplingContended.Store(false)
		p.samplingResolveMu.Unlock()
	}
	if lateGID != 0 && lateGID != exitingGID {
		p.recordExitedSamplerGID(lateGID)
	}
	p.samplingPressure.Store(false)
}

func (p *pressureState) storeSampledPressureWithSeq(targetShard *pressureState, shardEpoch, shardExtEpoch, epoch, extEpoch, preBelowTier1, preBelowTier2, invokeSeq uint64, val float64, gid uint64, slot int, noPeerPanic, releaseFastPrimary bool) (uint64, uint64, uint64, uint64, uint64, float64) {
	p.pressureWriteMu.Lock()

	originalEpoch := epoch
	curEpoch := p.reclaimEpoch.Load()
	elevatedStale := p.isPreSampleElevatedCausallyStaleLocked(val, preBelowTier1, preBelowTier2)
	epoch, shardEpoch, allowStore := p.resolveSampleEpochsLocked(targetShard, shardEpoch, shardExtEpoch, epoch, extEpoch, val, gid, slot, noPeerPanic)
	invokeSeq, val, willStore, storeMode := p.decideSampleStoreLocked(originalEpoch, epoch, curEpoch, invokeSeq, val, allowStore)

	var pubSeq uint64
	if willStore {
		pubSeq = p.beginCachedPublishLocked()
	}

	var belowTier1, belowTier2 uint64
	switch {
	case storeMode == sampleStoreAdoptedCached:
		belowTier1 = p.cachedBelowTier1Epoch.Load()
		belowTier2 = p.cachedBelowTier2Epoch.Load()
	case storeMode == sampleStoreAdoptedLast:
		belowTier1 = p.belowTier1Epoch.Load()
		belowTier2 = p.belowTier2Epoch.Load()
	case p.recordLastSampledTelemetryLocked(originalEpoch, epoch, invokeSeq, val, willStore, elevatedStale):
		belowTier1, belowTier2 = p.advanceRecoveryEpochsForValLocked(val, preBelowTier1, preBelowTier2)
	default:
		belowTier1 = preBelowTier1
		belowTier2 = preBelowTier2
	}

	if willStore {
		p.publishCachedPressureLocked(pubSeq, epoch, belowTier1, belowTier2, invokeSeq, val, elevatedStale)
	}
	if releaseFastPrimary {
		p.finishFastPrimaryLocked()
	}
	p.pressureWriteMu.Unlock()
	return epoch, shardEpoch, belowTier1, belowTier2, invokeSeq, val
}

func (p *pressureState) sanitizePressureValue(val float64) float64 {
	if math.IsNaN(val) || val < 0.0 {
		return 0.0
	}
	if math.IsInf(val, 1) {
		return max(1.0, p.options.CompactionThreshold, p.options.EvictionThreshold)
	}
	return val
}

func (p *pressureState) samplerInHookSeq(slot int, overflowInHook *atomic.Uint64) *atomic.Uint64 {
	switch slot {
	case samplerSlotPrimary:
		return &p.primaryInHookSeq
	case samplerSlotFallback:
		return &p.fallbackInHookSeq
	default:
		return overflowInHook
	}
}

func (p *pressureState) beginSamplerInHook(slot int, overflowInHook *atomic.Uint64) {
	if seq := p.samplerInHookSeq(slot, overflowInHook); seq != nil {
		beginSampleSeq(seq)
	}
}

func (p *pressureState) endSamplerInHook(slot int, overflowInHook *atomic.Uint64) {
	if seq := p.samplerInHookSeq(slot, overflowInHook); seq != nil {
		endSampleSeq(seq)
	}
}

func (p *pressureState) prepareFastPrimarySamplerGID() bool {
	if fastGID, fastParent, ok := currentGoidAndParentFast(); ok {
		if fastGID != p.primaryFastSamplerGIDVal {
			p.primaryFastSamplerParentGID.Store(fastParent)
			p.primaryFastSamplerGID.Store(fastGID)
			p.primaryFastSamplerGIDVal = fastGID
		}
		return true
	}
	if p.primaryFastSamplerGIDVal != 0 {
		p.primaryFastSamplerGID.Store(0)
		p.primaryFastSamplerGIDVal = 0
	}
	return !hasDeepLogicalOuterStack()
}

//go:noinline
func (p *pressureState) invokeAndStorePressure(targetShard *pressureState, gid uint64, slot int, fastPrimary bool, tag uint32, tagState samplerTagState, startPanicEpoch uint64, overflowInHook *atomic.Uint64) pressureSample {
	completed := false
	releasedPrimary := false
	if p.options.hasCustomPressureFunc {
		p.clearReentrantSlotOnEntry(gid, slot)
		defer func() {
			if !completed {
				p.endSamplerInHook(slot, overflowInHook)
			}
			if !tagState.restored {
				p.finishSamplerSlotTag(gid, slot, &tagState, false)
			}
			if !completed {
				p.recordAbnormalSamplerExit(gid, slot)
			}
			if fastPrimary && !releasedPrimary {
				p.releasePrimarySamplerSlot(gid, true, completed)
			}
			runtime.KeepAlive(tagState.heldTag)
		}()
	}
	shardExtEpoch := targetShard.externalReclaimEpoch.Load()
	shardEpoch := targetShard.reclaimEpoch.Load()
	extEpoch := p.externalReclaimEpoch.Load()
	epoch := p.reclaimEpoch.Load()
	preBelowTier1 := p.belowTier1Epoch.Load()
	preBelowTier2 := p.belowTier2Epoch.Load()
	invokeSeq := p.pressureInvokeSeq.Add(1)
	if p.options.hasCustomPressureFunc {
		p.beginSamplerInHook(slot, overflowInHook)
	}
	var val float64
	if fastPrimary {
		val = p.dispatchFastPrimaryPressure(tag)
	} else {
		val = p.options.PressureFunc()
	}
	if p.options.hasCustomPressureFunc {
		p.endSamplerInHook(slot, overflowInHook)
	}
	completed = true
	if p.options.hasCustomPressureFunc {
		p.finishSamplerSlotTag(gid, slot, &tagState, true)
	}
	val = p.sanitizePressureValue(val)
	noPeerPanic := p.panickedSamplerEpoch.Load() == startPanicEpoch
	var belowTier1, belowTier2 uint64
	epoch, shardEpoch, belowTier1, belowTier2, invokeSeq, val = p.storeSampledPressureWithSeq(targetShard, shardEpoch, shardExtEpoch, epoch, extEpoch, preBelowTier1, preBelowTier2, invokeSeq, val, gid, slot, noPeerPanic, fastPrimary)
	releasedPrimary = fastPrimary
	runtime.KeepAlive(tagState.heldTag)
	return pressureSample{
		epoch:         epoch,
		shardEpoch:    shardEpoch,
		shardExtEpoch: shardExtEpoch,
		extEpoch:      extEpoch,
		invokeSeq:     invokeSeq,
		belowTier1:    belowTier1,
		belowTier2:    belowTier2,
		val:           val,
		valid:         true,
	}
}

//go:noinline
func (p *pressureState) invokeFastPrimaryPressure0() float64 {
	return p.options.PressureFunc()
}

//go:noinline
func (p *pressureState) invokeFastPrimaryPressure1() float64 {
	return p.options.PressureFunc()
}

//go:noinline
func (p *pressureState) invokeFastPrimaryPressure2() float64 {
	return p.options.PressureFunc()
}

//go:noinline
func (p *pressureState) invokeFastPrimaryPressure3() float64 {
	return p.options.PressureFunc()
}

//go:noinline
func (p *pressureState) invokeFastPrimaryPressure4() float64 {
	return p.options.PressureFunc()
}

//go:noinline
func (p *pressureState) invokeFastPrimaryPressure5() float64 {
	return p.options.PressureFunc()
}

//go:noinline
func (p *pressureState) invokeFastPrimaryPressure6() float64 {
	return p.options.PressureFunc()
}

//go:noinline
func (p *pressureState) invokeFastPrimaryPressure7() float64 {
	return p.options.PressureFunc()
}

func (p *pressureState) dispatchFastPrimaryPressure(tag uint32) float64 {
	switch tag {
	case 0:
		return p.invokeFastPrimaryPressure0()
	case 1:
		return p.invokeFastPrimaryPressure1()
	case 2:
		return p.invokeFastPrimaryPressure2()
	case 3:
		return p.invokeFastPrimaryPressure3()
	case 4:
		return p.invokeFastPrimaryPressure4()
	case 5:
		return p.invokeFastPrimaryPressure5()
	case 6:
		return p.invokeFastPrimaryPressure6()
	default:
		return p.invokeFastPrimaryPressure7()
	}
}

func (p *pressureState) ensureSamplingGID(gid, parentGID uint64) (uint64, uint64) {
	if p.options.hasCustomPressureFunc && gid == 0 {
		stack, bufPtr := captureCurrentGoroutineStack()
		gid, parentGID = parseStackGoroutineAndParentID(stack)
		releaseCurrentGoroutineStack(bufPtr)
	}
	return gid, parentGID
}

func (p *pressureState) resolveExitingPrimaryGID(gid uint64, completed bool) uint64 {
	if gid == 0 {
		gid = p.samplingGID.Load()
	}
	if gid == 0 && (!completed || p.fallbackSampling.Load() || p.overflowSamplingCount.Load() > 0) {
		gid, _ = p.ensureSamplingGID(0, 0)
	}
	return gid
}

func (p *pressureState) releasePrimarySamplerSlot(gid uint64, fastPrimary, completed bool) {
	p.pressureWriteMu.Lock()
	endSampleSeq(&p.primarySampleSeq)
	p.primarySlotTag.Store(0)
	exitingGID := p.resolveExitingPrimaryGID(gid, completed)
	p.recordExitedSamplerGID(exitingGID)
	_ = p.takeReentrantReclaimCount(exitingGID, samplerSlotPrimary)
	p.clearChildShardsReentrantSlot(nil, exitingGID, samplerSlotPrimary)
	p.samplingActive.Store(false)
	if fastPrimary {
		if !completed {
			p.taintActiveFastPrimaryTag(exitingGID)
		} else {
			p.clearActiveFastPrimaryTag()
		}
	}
	if !fastPrimary || p.samplingContended.Load() || p.samplingGID.Load() != 0 {
		p.samplingResolveMu.Lock()
		p.samplingGID.Store(0)
		p.samplingParentGID.Store(0)
		p.nonDescendantSeq.Store(0)
		p.samplingContended.Store(false)
		p.samplingResolveMu.Unlock()
	}
	p.samplingPressure.Store(false)
	p.pressureWriteMu.Unlock()
}

func (p *pressureState) prepareSamplerLineageWithSample(canPrune bool, sampleBuf *[1]metrics.Sample) (panicEpoch, startExitedSeq, snapSeq, snapG uint64) {
	panicEpoch = p.panickedSamplerEpoch.Load()
	startExitedSeq = p.exitedSamplerSeq.Load()
	snapSeq, snapG = p.observePreHookLiveGIDsWithSample(canPrune, false, true, sampleBuf)
	return panicEpoch, startExitedSeq, snapSeq, snapG
}

func (p *pressureState) prepareSamplerLineage(canPrune bool) (panicEpoch, startExitedSeq, snapSeq uint64) {
	panicEpoch, startExitedSeq, snapSeq, _ = p.prepareSamplerLineageWithSample(canPrune, nil)
	return panicEpoch, startExitedSeq, snapSeq
}

func (p *pressureState) canSkipPrimaryPreHookProbe() bool {
	if p.primaryStartSnapSeq.Load() == 0 || p.fallbackSampling.Load() || p.overflowSamplingCount.Load() > 0 {
		return false
	}
	if p.preHookPruning.Load() || p.primaryStartSnapSeq.Load() != p.preHookSnapSeq.Load() {
		return false
	}
	return matchesGoidFastSnap(&p.primaryGoidSnap)
}

func (p *pressureState) trySkipPrimaryQuiescentSnap(fastSnap goidFastSnap, fastOK bool) bool {
	if !fastOK || p.primaryStartSnapSeq.Load() == 0 || !fastSnap.matchesQuiescent(&p.primaryGoidSnap) {
		return false
	}
	p.preHookSnapWaiters.Add(-1)
	if !p.preHookPruning.Load() &&
		p.primaryStartSnapSeq.Load() == p.preHookSnapSeq.Load() &&
		!p.fallbackSampling.Load() && p.overflowSamplingCount.Load() == 0 {
		p.primaryGoidSnap = fastSnap
		return true
	}
	p.preHookSnapWaiters.Add(1)
	return false
}

func (p *pressureState) preparePrimarySamplerLineage(canPrune bool) uint64 {
	panicEpoch := p.panickedSamplerEpoch.Load()
	if p.primaryStartPanicEpoch.Load() != panicEpoch {
		p.primaryStartPanicEpoch.Store(panicEpoch)
	}
	if curExited := p.exitedSamplerSeq.Load(); p.primaryStartExitedSeq.Load() != curExited {
		p.primaryStartExitedSeq.Store(curExited)
	}
	if p.canSkipPrimaryPreHookProbe() {
		return panicEpoch
	}
	p.preHookSnapWaiters.Add(1)
	fastSnap, fastOK := captureQuiescentGoidFastSnap(&p.primaryGoidSnap)
	if p.trySkipPrimaryQuiescentSnap(fastSnap, fastOK) {
		return panicEpoch
	}
	snapSeq, snapG := p.observePreHookLiveGIDsWithWaiter(canPrune, false, true, &p.primaryGCreatedSample)
	if p.primaryStartSnapSeq.Load() != snapSeq {
		p.primaryStartSnapSeq.Store(snapSeq)
	}
	p.primarySnapGCreated = snapG
	if fastOK {
		p.primaryGoidSnap = fastSnap
	} else {
		p.primaryGoidSnap.clear()
	}
	return panicEpoch
}

//go:noinline
func (p *pressureState) sampleWithSlot(targetShard *pressureState, gid, parentGID uint64, canPrune bool) pressureSample {
	if !p.options.hasCustomPressureFunc {
		defer p.samplingPressure.Store(false)
		return p.invokeAndStorePressure(targetShard, 0, samplerSlotPrimary, false, 0, samplerTagState{}, 0, nil)
	}
	p.activeSnapSamplers.Add(1)
	defer p.activeSnapSamplers.Add(-1)
	startPanicEpoch := p.preparePrimarySamplerLineage(canPrune)
	tagState := p.enterSamplerSlotTag(samplerSlotPrimary)
	p.primarySlotTag.Store(uintptr(tagState.heldTag))
	if gid == 0 && tagState.heldTag != nil && p.prepareFastPrimarySamplerGID() {
		if slot := p.primaryFastSlot; slot != nil && slot.CompareAndSwap(p.primaryFastIdle, p.primaryFastIdle|1) {
			beginSampleSeq(&p.primarySampleSeq)
			p.samplingActive.Store(true)
			s := p.invokeAndStorePressure(targetShard, 0, samplerSlotPrimary, true, p.primaryFastTag, tagState, startPanicEpoch, nil)
			runtime.KeepAlive(tagState.heldTag)
			return s
		}
		if tag, ok := p.claimFastPrimaryTagSlow(); ok {
			beginSampleSeq(&p.primarySampleSeq)
			p.samplingActive.Store(true)
			s := p.invokeAndStorePressure(targetShard, 0, samplerSlotPrimary, true, tag, tagState, startPanicEpoch, nil)
			runtime.KeepAlive(tagState.heldTag)
			return s
		}
	}
	gid, parentGID = p.ensureSamplingGID(gid, parentGID)
	p.samplingResolveMu.Lock()
	p.samplingParentGID.Store(parentGID)
	p.samplingGID.Store(gid)
	beginSampleSeq(&p.primarySampleSeq)
	p.samplingActive.Store(true)
	p.samplingResolveMu.Unlock()
	completed := false
	defer func() {
		p.releasePrimarySamplerSlot(gid, false, completed)
		runtime.KeepAlive(tagState.heldTag)
	}()
	s := p.invokeAndStorePressure(targetShard, gid, samplerSlotPrimary, false, 0, tagState, startPanicEpoch, nil)
	completed = true
	return s
}

//go:noinline
func (p *pressureState) sampleWithFallbackSlot(targetShard *pressureState, gid, parentGID uint64) pressureSample {
	var tagState samplerTagState
	var startPanicEpoch uint64
	if p.options.hasCustomPressureFunc {
		gid, parentGID = p.ensureSamplingGID(gid, parentGID)
		var registeredGID uint64
		acquiredSnap := false
		defer func() {
			p.pressureWriteMu.Lock()
			endSampleSeq(&p.fallbackSampleSeq)
			p.fallbackSlotTag.Store(0)
			p.recordExitedSamplerGID(registeredGID)
			_ = p.takeReentrantReclaimCount(registeredGID, samplerSlotFallback)
			p.clearChildShardsReentrantSlot(nil, registeredGID, samplerSlotFallback)
			p.fallbackGID.Store(0)
			p.fallbackParentGID.Store(0)
			p.fallbackSampling.Store(false)
			if acquiredSnap {
				p.activeSnapSamplers.Add(-1)
			}
			p.pressureWriteMu.Unlock()
			runtime.KeepAlive(tagState.heldTag)
		}()
		p.activeSnapSamplers.Add(1)
		acquiredSnap = true
		var startExitedSeq, snapSeq, snapG uint64
		startPanicEpoch, startExitedSeq, snapSeq, snapG = p.prepareSamplerLineageWithSample(true, &p.fallbackGCreatedSample)
		p.fallbackSnapGCreated = snapG
		tagState = p.enterSamplerSlotTag(samplerSlotFallback)
		p.fallbackStartPanicEpoch.Store(startPanicEpoch)
		p.fallbackStartSnapSeq.Store(snapSeq)
		p.fallbackStartExitedSeq.Store(startExitedSeq)
		p.fallbackSlotTag.Store(uintptr(tagState.heldTag))
		p.fallbackParentGID.Store(parentGID)
		p.fallbackGID.Store(gid)
		registeredGID = gid
		beginSampleSeq(&p.fallbackSampleSeq)
	} else {
		defer p.fallbackSampling.Store(false)
	}
	return p.invokeAndStorePressure(targetShard, gid, samplerSlotFallback, false, 0, tagState, startPanicEpoch, nil)
}

func (p *pressureState) sampleWithOverflowSlot(targetShard *pressureState, gid, parentGID uint64) pressureSample {
	p.overflowSamplingCount.Add(1)
	var storedGID uint64
	var tagState samplerTagState
	var startPanicEpoch uint64
	var overflowInHook *atomic.Uint64
	acquiredSnap := false
	defer func() {
		if p.options.hasCustomPressureFunc {
			p.pressureWriteMu.Lock()
			if storedGID != 0 {
				p.overflowSamplingGIDs.Delete(storedGID)
			}
			p.recordExitedSamplerGID(storedGID)
			p.overflowSamplingCount.Add(-1)
			if acquiredSnap {
				p.activeSnapSamplers.Add(-1)
			}
			_ = p.takeReentrantReclaimCount(storedGID, samplerSlotOverflow)
			p.clearChildShardsReentrantSlot(nil, storedGID, samplerSlotOverflow)
			p.pressureWriteMu.Unlock()
			runtime.KeepAlive(tagState.heldTag)
			return
		}
		p.overflowSamplingCount.Add(-1)
	}()
	if p.options.hasCustomPressureFunc {
		gid, parentGID = p.ensureSamplingGID(gid, parentGID)
		p.activeSnapSamplers.Add(1)
		acquiredSnap = true
		var startExitedSeq, snapSeq uint64
		startPanicEpoch, startExitedSeq, snapSeq = p.prepareSamplerLineage(true)
		tagState = p.enterSamplerSlotTag(samplerSlotOverflow)
		storedGID = gid
		sampleSeq := p.overflowSampleSeq.Add(1)
		overflowInHook = new(atomic.Uint64)
		p.overflowSamplingGIDs.Store(gid, overflowSamplerInfo{
			parentGID:       parentGID,
			startPanicEpoch: startPanicEpoch,
			startSnapSeq:    snapSeq,
			startExitedSeq:  startExitedSeq,
			sampleSeq:       sampleSeq,
			slotTagAddr:     uintptr(tagState.heldTag),
			inHookSeq:       overflowInHook,
		})
	}
	return p.invokeAndStorePressure(targetShard, gid, samplerSlotOverflow, false, 0, tagState, startPanicEpoch, overflowInHook)
}

func (p *pressureState) reentrantFallbackPressureSample(targetShard *pressureState) pressureSample {
	shardEpoch := targetShard.reclaimEpoch.Load()
	return pressureSample{
		epoch:      p.reclaimEpoch.Load(),
		shardEpoch: shardEpoch,
		belowTier1: p.belowTier1Epoch.Load(),
		belowTier2: p.belowTier2Epoch.Load(),
	}
}

// samplePressureFreshOnCoord evaluates p.options.PressureFunc lock-free outside the cache lock
// with a goroutine-aware re-entrancy guard and cold-start fallback.
func (p *pressureState) samplePressureFreshOnCoord(targetShard *pressureState) pressureSample {
	if p.options.PressureFunc == nil {
		shardEpoch := targetShard.reclaimEpoch.Load()
		extEpoch := p.externalReclaimEpoch.Load()
		return pressureSample{
			epoch:      p.reclaimEpoch.Load(),
			shardEpoch: shardEpoch,
			extEpoch:   extEpoch,
			belowTier1: p.belowTier1Epoch.Load(),
			belowTier2: p.belowTier2Epoch.Load(),
			valid:      true,
		}
	}
	hadActive := p.hasActiveSampler()
	var sampling bool
	var gid, parentGID uint64
	if p.options.hasCustomPressureFunc {
		sampling, gid, parentGID = p.checkSamplingGoroutineOrChildSlow()
		if sampling {
			return p.reentrantFallbackPressureSample(targetShard)
		}
	}
	if p.samplingPressure.CompareAndSwap(false, true) {
		return p.sampleWithSlot(targetShard, gid, parentGID, true)
	}
	if p.options.hasCustomPressureFunc {
		if !hadActive {
			sampling, gid, parentGID = p.checkSamplingGoroutineOrChildSlow()
			if sampling {
				return p.reentrantFallbackPressureSample(targetShard)
			}
		}
		gid, parentGID = p.ensureSamplingGID(gid, parentGID)
	}
	if p.fallbackSampling.CompareAndSwap(false, true) {
		return p.sampleWithFallbackSlot(targetShard, gid, parentGID)
	}
	return p.sampleWithOverflowSlot(targetShard, gid, parentGID)
}

func (p *pressureState) onEntryPut(newLen int, size uint64) {
	if newLen > p.peakEntryLen {
		p.peakEntryLen = newLen
	}
	if size == 0 {
		p.zeroSizeCount++
	}
}

func (p *pressureState) onEntrySizeUpdated(oldSize, newSize uint64) {
	if oldSize == 0 && newSize > 0 && p.zeroSizeCount > 0 {
		p.zeroSizeCount--
		if p.zeroSizeCount < p.lastReclaimedZeroCount {
			p.lastReclaimedZeroCount = p.zeroSizeCount
		}
		if p.zeroSizeCount == 0 {
			p.lastReclaimedLen = 0
		}
	} else if oldSize > 0 && newSize == 0 {
		p.zeroSizeCount++
		p.lastReclaimedLen = 0
	}
}

func (p *pressureState) onEntryDeleted(size uint64, newLen int) {
	p.deletedSinceCompact = saturatingAddInt(p.deletedSinceCompact, 1)
	if size == 0 {
		if p.zeroSizeCount > 0 {
			p.zeroSizeCount--
			if p.zeroSizeCount < p.lastReclaimedZeroCount {
				p.lastReclaimedZeroCount = p.zeroSizeCount
			}
		}
		if p.zeroSizeCount == 0 {
			p.lastReclaimedLen = 0
		} else if newLen < p.lastReclaimedLen {
			p.lastReclaimedLen = newLen
		}
	} else {
		p.lastReclaimedLen = 0
	}
}

func (p *pressureState) reconcileZeroPutWatermarksAfterEvict(prevZeroWatermark, prevLenWatermark, newLen int, evictedWeighted bool) {
	p.lastReclaimedZeroCount = min(prevZeroWatermark, p.zeroSizeCount)
	if evictedWeighted || p.zeroSizeCount == 0 {
		p.lastReclaimedLen = 0
	} else {
		p.lastReclaimedLen = min(prevLenWatermark, newLen)
	}
}

func (p *pressureState) resetWatermarks() {
	p.peakEntryLen = 0
	p.deletedSinceCompact = 0
	p.zeroSizeCount = 0
	p.lastReclaimedZeroCount = 0
	p.lastReclaimedLen = 0
}

func (p *pressureState) onCompacted(newLen int) {
	p.deletedSinceCompact = 0
	p.peakEntryLen = newLen
	if p.zeroSizeCount < p.lastReclaimedZeroCount {
		p.lastReclaimedZeroCount = p.zeroSizeCount
	}
	if p.zeroSizeCount == 0 {
		p.lastReclaimedLen = 0
	} else if newLen < p.lastReclaimedLen {
		p.lastReclaimedLen = newLen
	}
}

func exceedsQuarterThreshold(count, peak int) bool {
	return count > math.MaxInt/slackQuarterMultiplier || uint64(count)*slackQuarterMultiplier >= uint64(peak)
}

func (p *pressureState) shouldAutoCompactEntryCounts(isDirty, isBackground bool, currentLen int) bool {
	if isBackground {
		return isDirty
	}
	if !isDirty {
		return false
	}
	if p.peakEntryLen > minPeakSlackEntries && p.peakEntryLen > currentLen && p.peakEntryLen-currentLen >= 2 && exceedsQuarterThreshold(p.peakEntryLen-currentLen, p.peakEntryLen) {
		return true
	}
	return p.deletedSinceCompact >= minChurnCompactDeletes && p.deletedSinceCompact >= currentLen
}

func (p *pressureState) shouldAutoCompactMap(dirty, isBackground bool, currentLen int) bool {
	return p.shouldAutoCompactEntryCounts(dirty && (currentLen < p.peakEntryLen || p.deletedSinceCompact >= minChurnCompactDeletes), isBackground, currentLen)
}

func (p *pressureState) needsMutationReclaim(reclaimedPre bool, currentSize, sizeBefore uint64, pressure float64) bool {
	return reclaimedPre || currentSize < sizeBefore || pressure >= p.options.CompactionThreshold || pressure >= p.options.EvictionThreshold
}

func (p *pressureState) hasEmptyDeleteSlack(extraSlack bool) bool {
	return extraSlack || p.peakEntryLen > minPeakSlackEntries || p.deletedSinceCompact >= minChurnCompactDeletes
}

func (p *pressureState) shouldReclaimSingleSurvivorOnDelete(currentLen int, isDirty, extraChurn bool) bool {
	return currentLen == 1 && isDirty && (extraChurn || p.peakEntryLen >= minChurnCompactDeletes || p.deletedSinceCompact >= minChurnCompactDeletes)
}

//go:noinline
func (p *pressureState) shouldReclaimEmptyPrePutSlow(extraChurn, evictedPre bool, newSize, sizeBefore uint64, pressure float64) bool {
	return extraChurn || p.peakEntryLen >= minChurnCompactDeletes || p.deletedSinceCompact >= minChurnCompactDeletes || (evictedPre && newSize < sizeBefore && p.hasElevatedPressureToInvalidate(pressure))
}

func (p *pressureState) shouldReclaimEmptyPrePut(currentLen int, extraChurn, evictedPre bool, newSize, sizeBefore uint64, pressure float64) bool {
	if currentLen == 0 {
		return p.shouldReclaimEmptyPrePutSlow(extraChurn, evictedPre, newSize, sizeBefore, pressure)
	}
	return false
}

//go:noinline
func (p *pressureState) shouldReclaimSingleSurvivorSlow(currentLen int, extraChurn, evictedPre bool, postSize, sizeBefore uint64, pressure float64) bool {
	if currentLen != 1 && (!evictedPre || currentLen-p.zeroSizeCount > 1) {
		return false
	}
	return extraChurn || p.peakEntryLen >= minChurnCompactDeletes || p.deletedSinceCompact >= minChurnCompactDeletes ||
		(currentLen == 1 && postSize < sizeBefore && p.hasElevatedPressureToInvalidate(pressure))
}

func (p *pressureState) shouldReclaimSingleSurvivorOnMutation(currentLen int, isDirty, extraChurn, evictedPre bool, postSize, sizeBefore uint64, pressure float64) bool {
	if isDirty && (currentLen <= 1 || p.zeroSizeCount > 0) {
		return p.shouldReclaimSingleSurvivorSlow(currentLen, extraChurn, evictedPre, postSize, sizeBefore, pressure)
	}
	return false
}

func (p *pressureState) shouldCompactAfterMutation(reclaimedPre, netByteReduced, isDirty bool, pressure float64) bool {
	return isDirty && (reclaimedPre || (netByteReduced && pressure >= p.options.CompactionThreshold && exceedsQuarterThreshold(p.deletedSinceCompact, p.peakEntryLen)))
}

func (p *pressureState) shouldMarkReclaimedAfterMutation(reclaimedPre, netByteReduced bool, sampledEpoch uint64, pressure float64) bool {
	return (reclaimedPre || netByteReduced) && p.shouldInvalidatePressureOnReclaim(pressure) && p.reclaimEpoch.Load() == sampledEpoch
}

func (p *pressureState) computeZeroShedTargets(retention float64, hasProtected bool, protectedSize uint64) (targetZeroCount, unprotectedZeroTarget int) {
	if p.zeroSizeCount <= 0 {
		return 0, 0
	}
	unprotectedZeroTarget = max(int(float64(p.zeroSizeCount)*retention), p.lastReclaimedZeroCount)
	targetZeroCount = unprotectedZeroTarget
	if hasProtected && protectedSize == 0 && targetZeroCount < 1 {
		targetZeroCount = 1
	}
	return targetZeroCount, unprotectedZeroTarget
}

func (p *pressureState) computeShedTargets(targetSize uint64, retention float64, currentLen int, hasProtected bool, protectedSize uint64) (effectiveTarget uint64, targetLen, targetZeroCount, unprotectedZeroTarget int) {
	effectiveTarget = targetSize
	if retention <= 0.0 {
		return effectiveTarget, 0, 0, 0
	}
	if hasProtected && protectedSize > effectiveTarget {
		effectiveTarget = protectedSize
	}
	if p.zeroSizeCount > 0 {
		if currentLen > 0 {
			targetLen = int(float64(currentLen) * retention)
			if (!hasProtected || protectedSize <= targetSize) && p.lastReclaimedLen > targetLen {
				targetLen = p.lastReclaimedLen
			}
		}
		targetZeroCount, unprotectedZeroTarget = p.computeZeroShedTargets(retention, hasProtected, protectedSize)
	}
	return effectiveTarget, targetLen, targetZeroCount, unprotectedZeroTarget
}

func (p *pressureState) updateZeroWatermarkAfterShed(retention float64, currentLen int, unprotectedLenAllowed bool, unprotectedZeroTarget, targetLen int) {
	if retention > 0.0 && p.zeroSizeCount > 0 {
		p.lastReclaimedZeroCount = min(p.zeroSizeCount, unprotectedZeroTarget)
		if unprotectedLenAllowed && currentLen > p.zeroSizeCount {
			p.lastReclaimedLen = min(currentLen, targetLen)
		} else {
			p.lastReclaimedLen = 0
		}
		p.zeroWatermarkTier2Epoch = p.sampledBelowTier2Epoch
		p.zeroWatermarkSeq = p.sampledPressureSeq
	} else {
		p.lastReclaimedZeroCount = 0
		p.lastReclaimedLen = 0
	}
}

func (p *pressureState) shouldContinueShedding(currentSize, effectiveTarget uint64, needFullFlush bool, targetZeroCount, currentLen, targetLen int) (needByteShed, needZeroShed bool) {
	needByteShed = currentSize > effectiveTarget || needFullFlush
	needZeroShed = !needFullFlush && p.zeroSizeCount > targetZeroCount && currentLen > targetLen
	return needByteShed, needZeroShed
}

func (p *pressureState) shouldEvictShedVictim(isProtected bool, size uint64, needFullFlush, needByteShed bool, targetZeroCount int) bool {
	if isProtected {
		return false
	}
	if needFullFlush || (needByteShed && p.zeroSizeCount > targetZeroCount) {
		return true
	}
	if needByteShed {
		return size > 0
	}
	return size == 0
}

func (p *pressureState) recordPressureShed(isBackground bool) {
	if isBackground {
		p.pressureShedsExplicit++
	} else {
		p.pressureShedsInline++
	}
}

func (p *pressureState) shouldEvictZeroWeightOnInsert(valueSize, maxSize, currentSize uint64, currentLen int) bool {
	if currentLen <= 0 {
		return false
	}
	if valueSize == 0 {
		return (currentSize >= maxSize && uint64(currentLen) >= maxSize) || uint64(p.zeroSizeCount) >= maxSize
	}
	return uint64(p.zeroSizeCount) > maxSize && uint64(p.zeroSizeCount)-maxSize > maxSize-currentSize-valueSize
}

func (p *pressureState) shouldEvictPreInsertOnPut(valueSize, maxSize, currentSize uint64, currentLen int, evictedPrePut bool) bool {
	if valueSize > maxSize-currentSize {
		return true
	}
	if valueSize == 0 && evictedPrePut {
		return false
	}
	return p.shouldEvictZeroWeightOnInsert(valueSize, maxSize, currentSize, currentLen)
}

func (p *pressureState) shouldEvictOnZeroWeightShrink(oldSize, newSize, maxSize uint64) bool {
	return oldSize > 0 && newSize == 0 && uint64(p.zeroSizeCount) >= maxSize
}

func (p *pressureState) maybeMarkReclaimed(reclaimedOrReduced bool, sampledEpoch uint64, pressure float64) {
	if reclaimedOrReduced && p.shouldInvalidatePressureOnReclaim(pressure) && p.reclaimEpoch.Load() == sampledEpoch {
		p.markReclaimedLocked()
	}
}

func (p *pressureState) finishClearAllLocked(hadCompactionSlack, hadReclaimable bool, sampledEpoch uint64, pressure float64) {
	if hadCompactionSlack {
		p.recordCompactionByPressure(pressure)
	}
	p.maybeMarkReclaimed(hadCompactionSlack || hadReclaimable, sampledEpoch, pressure)
}

type evictEvent[V any] struct {
	key    string
	value  V
	reason EvictionReason
}

// evictCallbackQueue buffers eviction events on the stack during a cache mutation
// so user OnEvictValue / OnEvictEntry callbacks execute only after all internal
// structural invariants are restored and c.mu.Unlock() has completed.
type evictCallbackQueue[V any] struct {
	buf       [2]evictEvent[V]
	overflow  []evictEvent[V]
	n         int
	exactSnap bool
}

func (q *evictCallbackQueue[V]) enqueue(key string, value V, reason EvictionReason) {
	if q.n < len(q.buf) {
		q.buf[q.n] = evictEvent[V]{key: key, value: value, reason: reason}
		q.n++
		return
	}
	q.overflow = append(q.overflow, evictEvent[V]{key: key, value: value, reason: reason})
	q.n++
}

func (p *pressureState) activeFastEvictTag() (uint32, bool) {
	seq := p.evictHoldSeq.Load()
	if (seq&(evictHoldActiveBit|evictHoldFastTagBit)) == (evictHoldActiveBit|evictHoldFastTagBit) && !p.evictCallbackActive.Load() {
		return uint32((seq >> evictHoldTagShift) & evictHoldTagMask), true
	}
	return 0, false
}

func (p *pressureState) isEvictCallbackActive() bool {
	if _, ok := p.activeFastEvictTag(); ok {
		return true
	}
	return p.evictCallbackActive.Load()
}

func (p *pressureState) matchCandidateEvictCallbackGIDForSeq(allStacks, targetFrame []byte, expectedHoldSeq uint64) uint64 {
	rem := allStacks
	for len(rem) > 0 {
		var blk []byte
		blk, rem = nextGoroutineBlock(rem)
		if !bytes.Contains(blk, targetFrame) {
			continue
		}
		gid, parentGID := parseStackGoroutineAndParentID(blk)
		if gid == 0 {
			continue
		}
		active := p.isEvictCallbackActive()
		if expectedHoldSeq != 0 {
			active = p.evictHoldSeq.Load() == expectedHoldSeq && !p.evictCallbackActive.Load()
		}
		if active {
			p.evictCallbackParentGID.Store(parentGID)
			p.evictCallbackGID.Store(gid)
			return gid
		}
	}
	return 0
}

func (p *pressureState) matchCandidateEvictCallbackGID(allStacks []byte, targetFrame []byte) uint64 {
	return p.matchCandidateEvictCallbackGIDForSeq(allStacks, targetFrame, 0)
}

func (p *pressureState) resolveEvictCallbackHolderFromAllStacksLocked() uint64 {
	p.evictCallbackResolveMu.Lock()
	defer p.evictCallbackResolveMu.Unlock()
	p.evictCallbackContended.Store(true)
	if !p.isEvictCallbackActive() {
		if p.evictCallbackGID.Load() == 0 {
			p.evictCallbackContended.Store(false)
		}
		return 0
	}
	if gid := p.evictCallbackGID.Load(); gid != 0 {
		return gid
	}
	holdSeq := p.evictHoldSeq.Load()
	const fastActiveMask = evictHoldActiveBit | evictHoldFastTagBit
	if (holdSeq&fastActiveMask) != fastActiveMask || p.evictCallbackActive.Load() {
		return p.evictCallbackGID.Load()
	}
	if fastGID := p.evictFastHolderGID.Load(); fastGID != 0 {
		fastParent := p.evictFastHolderParentGID.Load()
		if p.evictHoldSeq.Load() == holdSeq && !p.evictCallbackActive.Load() {
			p.evictCallbackParentGID.Store(fastParent)
			p.evictCallbackGID.Store(fastGID)
			return fastGID
		}
		return p.evictCallbackGID.Load()
	}
	tag := uint32((holdSeq >> evictHoldTagShift) & evictHoldTagMask)
	allStacks, poolBuf := captureAllGoroutineStacks()
	defer releaseAllGoroutineStacks(poolBuf)
	if gid := p.matchCandidateEvictCallbackGIDForSeq(allStacks, fastEvictCallbackMarkers[tag], holdSeq); gid != 0 {
		return gid
	}
	return p.evictCallbackGID.Load()
}

//go:noinline
func (p *pressureState) registerSlowEvictHolder(gid, parentGID uint64) uint64 {
	if gid == 0 || parentGID == 0 {
		stack, bufPtr := captureCurrentGoroutineStack()
		parsedGID, parsedParentGID, _ := parseStackGoroutineParentAndCreator(stack)
		releaseCurrentGoroutineStack(bufPtr)
		if gid == 0 {
			gid = parsedGID
		}
		if parentGID == 0 {
			parentGID = parsedParentGID
		}
	}
	p.evictCallbackResolveMu.Lock()
	p.evictCallbackContended.Store(true)
	p.evictCallbackParentGID.Store(parentGID)
	p.evictCallbackGID.Store(gid)
	p.evictCallbackActive.Store(true)
	p.evictCallbackResolveMu.Unlock()
	return gid
}

func (p *pressureState) resolveActiveEvictCallbackHolder(gid, parentGID uint64, isMyTagFrame bool) uint64 {
	if holder := p.evictCallbackGID.Load(); holder != 0 {
		return holder
	}
	if isMyTagFrame && gid != 0 {
		p.evictCallbackResolveMu.Lock()
		if _, ok := p.activeFastEvictTag(); ok {
			p.evictCallbackContended.Store(true)
			if p.evictCallbackGID.Load() == 0 {
				p.evictCallbackParentGID.Store(parentGID)
				p.evictCallbackGID.Store(gid)
			}
		}
		p.evictCallbackResolveMu.Unlock()
	}
	if holder := p.evictCallbackGID.Load(); holder != 0 {
		return holder
	}
	if p.isEvictCallbackActive() {
		return p.resolveEvictCallbackHolderFromAllStacksLocked()
	}
	return 0
}

func (p *pressureState) isCachedNonDescendantEvictParent(parentGID, holdSeq uint64) bool {
	return parentGID != 0 && holdSeq != 0 &&
		p.evictNonDescendantHolder.Load() == holdSeq &&
		p.evictNonDescendantParent.Load() == parentGID
}

func (p *pressureState) isCachedConfirmedEvictChild(gid, holdSeq uint64) bool {
	return gid != 0 && holdSeq != 0 &&
		p.evictConfirmedChildHold.Load() == holdSeq &&
		p.evictConfirmedChildGID.Load() == gid
}

func (p *pressureState) cacheConfirmedEvictChild(gid, holder, holdSeq uint64) {
	if gid != 0 && p.isSameActiveEvictHold(holder, holdSeq) {
		p.evictConfirmedChildGID.Store(gid)
		p.evictConfirmedChildHold.Store(holdSeq)
	}
}

func (p *pressureState) isSameActiveEvictHold(holder, holdSeq uint64) bool {
	return holdSeq != 0 && p.evictHoldSeq.Load() == holdSeq && p.evictCallbackGID.Load() == holder
}

func (p *pressureState) hasGoroutinesCreatedSinceEvictSnap() bool {
	return p.evictSnapGCreated == 0 || readGoroutinesCreatedInto(&p.evictGCreatedSample) != p.evictSnapGCreated
}

func (p *pressureState) refreshEvictSnapLocked() {
	if p.evictFastMode.Load() {
		p.evictFastMode.Store(false)
	}
	fastSnap, fastOK := captureQuiescentGoidFastSnap(&p.evictGoidSnap)
	snap, snapG := p.observePreHookLiveGIDsWithSample(true, true, false, &p.evictGCreatedSample)
	p.evictStartSnapSeq.Store(snap)
	p.evictSnapGCreated = snapG
	if fastOK {
		p.evictGoidSnap = fastSnap
	} else {
		p.evictGoidSnap.clear()
	}
	p.evictSnapStale = false
	if !p.evictExactSnap.Load() {
		p.evictExactSnap.Store(true)
	}
}

func (p *pressureState) refreshFastEvictSnapLocked() {
	fastSnap, fastOK := captureQuiescentGoidFastSnap(&p.evictGoidSnap)
	snap, snapG := p.observePreHookLiveGIDsWithSample(true, true, false, &p.evictGCreatedSample)
	p.evictStartSnapSeq.Store(snap)
	p.evictSnapGCreated = snapG
	if fastOK {
		p.evictGoidSnap = fastSnap
	} else {
		p.evictGoidSnap.clear()
	}
	p.evictSnapStale = false
}

func (p *pressureState) hasEvictSnapGoroutinesCreated() bool {
	if matchesGoidFastSnap(&p.evictGoidSnap) {
		return false
	}
	return p.hasEvictSnapGoroutinesCreatedSlow()
}

//go:noinline
func (p *pressureState) hasEvictSnapGoroutinesCreatedSlow() bool {
	preSnap, preOK := captureQuiescentGoidFastSnap(&p.evictGoidSnap)
	if preOK && preSnap.matchesQuiescent(&p.evictGoidSnap) {
		p.evictGoidSnap = preSnap
		return false
	}
	if p.hasGoroutinesCreatedSinceEvictSnap() {
		p.evictSnapStale = true
		return true
	}
	if preOK {
		p.evictGoidSnap = preSnap
	}
	return false
}

func (p *pressureState) canEnterFastEvictHold(exact bool, holdIdx uint64) bool {
	if exact || p.evictSnapStale || p.evictSnapGCreated == 0 || (holdIdx&evictLabelRingMask) == 0 ||
		!p.evictFastMode.Load() || runtimeGetProfLabel() != nil {
		return false
	}
	return !p.hasEvictSnapGoroutinesCreated()
}

func (p *pressureState) maybeRotateEvictLabelRingLocked(ring *[evictLabelRingSize]unsafe.Pointer) (*[evictLabelRingSize]unsafe.Pointer, bool) {
	if ring == nil {
		return nil, true
	}
	curG := readGoroutinesCreated()
	if curG == 0 || curG != p.evictRingEpochGCreated {
		p.prevEvictLabelRing.Store(ring)
		ring = newEvictLabelRing(p.coordID())
		p.evictLabelRing.Store(ring)
		p.evictRingEpochGCreated = readGoroutinesCreated()
		return ring, true
	}
	return ring, false
}

func nextEvictHoldIdx(prev uint64) uint64 {
	return (prev >> evictHoldIdxShift) + (prev & evictHoldActiveBit)
}

func makeSlowActiveEvictHoldSeq(holdIdx uint64) uint64 {
	return (holdIdx << evictHoldIdxShift) | evictHoldActiveBit
}

func makeFastActiveEvictHoldSeq(holdIdx uint64, tag uint32) uint64 {
	return (holdIdx << evictHoldIdxShift) | (uint64(tag) << evictHoldTagShift) | evictHoldFastTagBit | evictHoldActiveBit
}

func makeIdleEvictHoldSeq(holdIdx uint64) uint64 {
	return (holdIdx + 1) << evictHoldIdxShift
}

func (p *pressureState) needsExactEvictSnap(exact, ringRotated, hasCallerLabel bool, ring *[evictLabelRingSize]unsafe.Pointer) bool {
	return exact || ringRotated || p.evictProbedUnlabeledHolds < 4 ||
		p.evictSnapGCreated == 0 || hasCallerLabel || ring == nil ||
		p.evictLabelTampered.Load() || p.evictCallbackEverContended.Load()
}

func (p *pressureState) prepareEvictSnapForHoldLocked(exactSnap bool) bool {
	if exactSnap {
		p.refreshEvictSnapLocked()
		return true
	}
	if p.evictSnapStale || p.hasGoroutinesCreatedSinceEvictSnap() {
		p.refreshFastEvictSnapLocked()
	}
	if p.evictSnapGCreated == 0 {
		if p.evictFastMode.Load() {
			p.evictFastMode.Store(false)
		}
		if !p.evictExactSnap.Load() {
			p.evictExactSnap.Store(true)
		}
		return true
	}
	if p.evictExactSnap.Load() {
		p.evictExactSnap.Store(false)
	}
	return false
}

func (p *pressureState) resolveSlowHoldSeqLocked(wantFastTag bool, holdIdx uint64) (uint64, bool) {
	p.evictCurHoldIdx = holdIdx
	if wantFastTag && !p.evictFastOwned {
		p.tryAcquireFastEvictLeaseLocked()
	}
	if wantFastTag && p.evictFastOwned {
		return makeFastActiveEvictHoldSeq(holdIdx, p.evictFastTag), true
	}
	return makeSlowActiveEvictHoldSeq(holdIdx), false
}

func (p *pressureState) installEvictTagLocked(ring *[evictLabelRingSize]unsafe.Pointer, holdIdx uint64, callerLabel unsafe.Pointer, exactSnap bool) {
	if callerLabel == nil && p.evictProbedUnlabeledHolds < 4 {
		p.evictProbedUnlabeledHolds++
	}
	tag := ring[holdIdx&evictLabelRingMask]
	p.evictHeldTagAddr = uintptr(tag)
	p.evictRestoreLabel = callerLabel
	if !p.evictHasActiveRingTag.Load() {
		p.evictHasActiveRingTag.Store(true)
	}
	if callerLabel == nil && !exactSnap && !p.evictFastMode.Load() {
		p.evictFastMode.Store(true)
	}
	runtimeSetProfLabel(tag)
}

func (p *pressureState) clearActiveEvictTagLocked() {
	p.evictHeldTagAddr = 0
	p.evictRestoreLabel = nil
	if p.evictFastMode.Load() {
		p.evictFastMode.Store(false)
	}
	if p.evictHasActiveRingTag.Load() {
		p.evictHasActiveRingTag.Store(false)
	}
}

//go:noinline
func (p *pressureState) beginEvictCallbackHoldSlow(exact, wantFastTag bool, holdIdx uint64, callerLabel unsafe.Pointer) (uint64, bool) {
	hasCallerLabel := callerLabel != nil
	ring := p.evictLabelRing.Load()
	ringRotated := false
	if holdIdx == 0 {
		p.evictRingEpochGCreated = readGoroutinesCreated()
	} else if (holdIdx & evictLabelRingMask) == 0 {
		ring, ringRotated = p.maybeRotateEvictLabelRingLocked(ring)
	}
	canInstallRingTag := ring != nil && (!hasCallerLabel || p.isEvictRingTag(callerLabel))
	seq, useFastTag := p.resolveSlowHoldSeqLocked(wantFastTag && canInstallRingTag, holdIdx)
	exactSnap := p.prepareEvictSnapForHoldLocked(p.needsExactEvictSnap(exact, ringRotated, hasCallerLabel, ring))
	if canInstallRingTag {
		p.installEvictTagLocked(ring, holdIdx, callerLabel, exactSnap)
	} else {
		p.clearActiveEvictTagLocked()
	}
	if !useFastTag {
		p.evictHoldSeq.Store(seq)
	}
	return seq, useFastTag
}

func (p *pressureState) beginEvictCallbackHold(exact bool) {
	holdIdx := nextEvictHoldIdx(p.evictHoldSeq.Load())
	p.evictCurHoldIdx = holdIdx
	if p.canEnterFastEvictHold(exact, holdIdx) {
		tag := p.evictLabelRing.Load()[holdIdx&evictLabelRingMask]
		p.evictHeldTagAddr = uintptr(tag)
		p.evictRestoreLabel = nil
		runtimeSetProfLabel(tag)
		p.evictHoldSeq.Store(makeSlowActiveEvictHoldSeq(holdIdx))
		return
	}
	_, _ = p.beginEvictCallbackHoldSlow(exact, false, holdIdx, runtimeGetProfLabel())
}

func (p *pressureState) latchEvictLabelTampered() {
	if !p.evictLabelTampered.Load() {
		p.evictLabelTampered.Store(true)
	}
	if p.evictFastMode.Load() {
		p.evictFastMode.Store(false)
	}
}

func (p *pressureState) isEvictRingTag(label unsafe.Pointer) bool {
	if label == nil {
		return false
	}
	if ring := p.evictLabelRing.Load(); ring != nil && slices.Contains(ring[:], label) {
		return true
	}
	if prev := p.prevEvictLabelRing.Load(); prev != nil && slices.Contains(prev[:], label) {
		return true
	}
	return isCoordEvictRingTag(label, p.coordIDVal.Load())
}

func (p *pressureState) clearHeldEvictLabelLocked() {
	if !p.evictSnapStale {
		_ = p.hasEvictSnapGoroutinesCreated()
	}
	tagAddr := p.evictHeldTagAddr
	restoreLabel := p.evictRestoreLabel
	p.evictRestoreLabel = nil
	if tagAddr == 0 {
		return
	}
	p.evictHeldTagAddr = 0
	if uintptr(runtimeGetProfLabel()) == tagAddr {
		runtimeSetProfLabel(restoreLabel)
		return
	}
	p.latchEvictLabelTampered()
}

func (p *pressureState) preRejectEvictDescendant(gid, parentGID, holder, holdSeq, startSnap uint64) bool {
	if !canBeDescendantOf(gid, parentGID, holder, p.evictCallbackParentGID.Load()) {
		return true
	}
	if p.wasLiveAtOrBeforeSnap(gid, startSnap) {
		return true
	}
	if parentGID == holder {
		return false
	}
	return p.isCachedNonDescendantEvictParent(parentGID, holdSeq) || p.wasLiveAtOrBeforeSnap(parentGID, startSnap)
}

func (p *pressureState) cacheNonDescendantEvictParent(parentGID, holder, holdSeq uint64) {
	if parentGID != holder && p.isSameActiveEvictHold(holder, holdSeq) {
		p.evictNonDescendantParent.Store(parentGID)
		p.evictNonDescendantHolder.Store(holdSeq)
	}
}

func (p *pressureState) beginEvictCallbackPhase() {
	beginSampleSeq(&p.evictCallbackPhaseSeq)
}

func (p *pressureState) endEvictCallbackPhase() {
	endSampleSeq(&p.evictCallbackPhaseSeq)
}

func (p *pressureState) currentEvictHookPhase() (phase uint64, isFast, inHook bool) {
	seq := p.evictHoldSeq.Load()
	if (seq & evictHoldActiveBit) == 0 {
		return 0, false, false
	}
	if (seq&evictHoldFastTagBit) != 0 && !p.evictFastOutsideHook.Load() {
		if p.evictHoldSeq.Load() == seq {
			return seq, true, true
		}
		return 0, false, false
	}
	ps := p.evictCallbackPhaseSeq.Load()
	return ps, false, (ps & 1) != 0
}

func (p *pressureState) captureAllStacksWithEvictInHook() (allStacks []byte, bufPtr *[16384]byte, inHook bool) {
	for attempt := range 2 {
		phaseBefore, fastBefore, inBefore := p.currentEvictHookPhase()
		allStacks, bufPtr = captureAllGoroutineStacks()
		phaseAfter, fastAfter, inAfter := p.currentEvictHookPhase()
		inHook = inBefore && inAfter && fastBefore == fastAfter && phaseBefore == phaseAfter
		if inHook || attempt == 1 || !inAfter {
			return allStacks, bufPtr, inHook
		}
		releaseAllGoroutineStacks(bufPtr)
	}
	return nil, nil, false
}

func (p *pressureState) evictAncestorElidedOpts(allowElidedHook bool) ancestorElidedOpts {
	opts := ancestorElidedOpts{
		allowElidedHook: allowElidedHook,
	}
	if p.options.OnEvictValue != nil || p.options.OnEvictEntry != nil {
		opts.matchCallbackSym = p.matchesRegisteredEvictCallbackSym
	}
	if fastTag, ok := p.activeFastEvictTag(); ok {
		opts.fastHookMarker = fastEvictCallbackMarkers[fastTag]
	}
	return opts
}

func (p *pressureState) findExactEvictHolder(allStacks, stack []byte, parentGID uint64, creatorFunc []byte, holder, holdSeq, startSnap uint64, allowElidedHook bool) bool {
	rejectFn := func(ancGID uint64) bool {
		return ancGID != holder && p.wasLiveAtOrBeforeSnap(ancGID, startSnap)
	}
	elidedOpts := p.evictAncestorElidedOpts(allowElidedHook)
	_, ok, _ := findAncestorCreatorAboveHookOpts(allStacks, stack, parentGID, creatorFunc, []byte("deliverCallbacks"), func(ancGID uint64) bool {
		return ancGID == holder
	}, rejectFn, elidedOpts)
	if ok {
		return true
	}
	p.cacheNonDescendantEvictParent(parentGID, holder, holdSeq)
	return false
}

func (p *pressureState) resolveHolderEvictHookIdx(holderBlk []byte, allowElidedHook bool) int {
	holderBlk = trimGoroutineAncestors(holderBlk)
	return resolveHookSplitIdx(holderBlk, []byte("deliverCallbacks"), p.evictAncestorElidedOpts(allowElidedHook))
}

func (p *pressureState) verifyFastMismatchLayer1(allStacks, stack []byte, parentGID uint64, creatorFunc []byte, holder, startSnap uint64, allowElidedHook bool) bool {
	rejectFn := func(ancGID uint64) bool {
		return ancGID != holder && p.wasLiveAtOrBeforeSnap(ancGID, startSnap)
	}
	elidedOpts := p.evictAncestorElidedOpts(allowElidedHook)
	if _, matched, _ := findAncestorCreatorAboveHookOpts(allStacks, stack, parentGID, creatorFunc, []byte("deliverCallbacks"), func(ancGID uint64) bool {
		return ancGID == holder
	}, rejectFn, elidedOpts); !matched {
		return false
	}
	holderBlk, _, _, found := findGoroutineBlockByID(allStacks, holder)
	if !found {
		return false
	}
	if hookIdx := p.resolveHolderEvictHookIdx(holderBlk, allowElidedHook); hookIdx > 0 {
		return hasCallFrameAboveHook(holderBlk[:hookIdx])
	}
	return allowElidedHook && bytes.Contains(trimGoroutineAncestors(holderBlk), framesElidedMarker)
}

//go:noinline
func (p *pressureState) resolveFastModeEvictMismatch(stack []byte, gid, parentGID uint64, creatorFunc []byte, holder, holdSeq, startSnap uint64, callerLabel unsafe.Pointer) bool {
	if !isAnyEvictRingTag(callerLabel) {
		p.latchEvictLabelTampered()
	}
	allStacks, bufPtr, inHook := p.captureAllStacksWithEvictInHook()
	ok := p.verifyFastMismatchLayer1(allStacks, stack, parentGID, creatorFunc, holder, startSnap, inHook)
	releaseAllGoroutineStacks(bufPtr)
	if ok {
		p.cacheConfirmedEvictChild(gid, holder, holdSeq)
		return true
	}
	p.cacheNonDescendantEvictParent(parentGID, holder, holdSeq)
	return false
}

//go:noinline
func (p *pressureState) isDescendantOfEvictHolder(stack []byte, gid, parentGID uint64, creatorFunc []byte, holder, holdSeq, startSnap uint64, exactSnap bool, activeTag, callerLabel unsafe.Pointer) bool {
	if p.isCachedConfirmedEvictChild(gid, holdSeq) {
		return true
	}
	if p.preRejectEvictDescendant(gid, parentGID, holder, holdSeq, startSnap) {
		return false
	}
	if activeTag != nil && callerLabel == activeTag {
		return true
	}
	if callerLabel != nil && callerLabel != activeTag && p.isEvictRingTag(callerLabel) {
		p.cacheNonDescendantEvictParent(parentGID, holder, holdSeq)
		return false
	}
	if !exactSnap {
		return p.resolveFastModeEvictMismatch(stack, gid, parentGID, creatorFunc, holder, holdSeq, startSnap, callerLabel)
	}
	allStacks, bufPtr, inHook := p.captureAllStacksWithEvictInHook()
	ok := p.findExactEvictHolder(allStacks, stack, parentGID, creatorFunc, holder, holdSeq, startSnap, inHook)
	releaseAllGoroutineStacks(bufPtr)
	return ok
}

func (p *pressureState) activeEvictRingTagForSeq(holdSeq uint64) unsafe.Pointer {
	if !p.evictHasActiveRingTag.Load() {
		return nil
	}
	ring := p.evictLabelRing.Load()
	if ring == nil {
		return nil
	}
	return ring[(holdSeq>>evictHoldIdxShift)&evictLabelRingMask]
}

func (p *pressureState) isEvictChildWithUnresolvedHolder(gid, parentGID, holdSeq uint64) bool {
	if parentGID == 0 {
		return false
	}
	activeTag := p.activeEvictRingTagForSeq(holdSeq)
	startSnap := p.evictStartSnapSeq.Load()
	if activeTag == nil || runtimeGetProfLabel() != activeTag {
		return false
	}
	return p.evictHoldSeq.Load() == holdSeq &&
		!p.wasLiveAtOrBeforeSnap(gid, startSnap) &&
		p.evictHoldSeq.Load() == holdSeq
}

func (p *pressureState) activeEvictHookPhaseForHold(holdSeq uint64) (phase uint64, isFast, ok bool) {
	phase, isFast, inHook := p.currentEvictHookPhase()
	if !inHook || (isFast && phase != holdSeq) || p.evictHoldSeq.Load() != holdSeq {
		return 0, false, false
	}
	return phase, isFast, true
}

func (p *pressureState) isSameEvictHookPhase(holdSeq, phase uint64, isFast bool) bool {
	phaseAfter, isFastAfter, inHookAfter := p.currentEvictHookPhase()
	return inHookAfter && isFastAfter == isFast && phaseAfter == phase && p.evictHoldSeq.Load() == holdSeq
}

func (p *pressureState) canEnqueueForMatchedHold(matchedHoldSeq uint64) bool {
	if matchedHoldSeq == 0 {
		return true
	}
	if (matchedHoldSeq & 1) == 0 {
		return false
	}
	_, _, ok := p.activeEvictHookPhaseForHold(matchedHoldSeq)
	return ok
}

func (p *pressureState) isContendedCallerEvictChild(stack []byte, gid, parentGID uint64, creatorFunc []byte, holder uint64) (bool, uint64) {
	holdSeq := p.evictHoldSeq.Load()
	if (holdSeq & 1) == 0 {
		return false, 0
	}
	if holder != 0 && holder == gid {
		if p.evictHoldSeq.Load() == holdSeq {
			return true, holdSeq
		}
		return false, 0
	}
	phase, isFast, ok := p.activeEvictHookPhaseForHold(holdSeq)
	if !ok {
		return false, 0
	}
	if holder == 0 {
		if p.isEvictChildWithUnresolvedHolder(gid, parentGID, holdSeq) &&
			p.isSameEvictHookPhase(holdSeq, phase, isFast) {
			return true, holdSeq
		}
		return false, 0
	}
	activeTag := p.activeEvictRingTagForSeq(holdSeq)
	exactSnap := p.evictExactSnap.Load()
	startSnap := p.evictStartSnapSeq.Load()
	if p.evictCallbackGID.Load() != holder || p.evictHoldSeq.Load() != holdSeq {
		return false, 0
	}
	if p.isDescendantOfEvictHolder(stack, gid, parentGID, creatorFunc, holder, holdSeq, startSnap, exactSnap, activeTag, runtimeGetProfLabel()) &&
		p.isSameEvictHookPhase(holdSeq, phase, isFast) {
		return true, holdSeq
	}
	return false, 0
}

//go:noinline
func (p *pressureState) lockEvictCallbackSlow() (bool, uint64) {
	p.evictCallbackEverContended.Store(true)
	if p.evictFastMode.Load() {
		p.evictFastMode.Store(false)
	}
	stack, bufPtr := captureCurrentGoroutineStack()
	gid, parentGID, creatorFunc := parseStackGoroutineParentAndCreator(stack)
	fastTag, hasFastTag := p.activeFastEvictTag()
	isMyTagFrame := hasFastTag && currentStackHasFastEvictTag(stack, fastTag)

	holder := p.resolveActiveEvictCallbackHolder(gid, parentGID, isMyTagFrame)
	isChild, matchedHoldSeq := p.isContendedCallerEvictChild(stack, gid, parentGID, creatorFunc, holder)
	releaseCurrentGoroutineStack(bufPtr)

	if isChild {
		return false, matchedHoldSeq
	}

	p.evictSlowWaiters.Add(1)
	p.evictCallbackMu.Lock()
	p.evictSlowWaiters.Add(-1)
	p.beginEvictCallbackHold(true)
	p.registerSlowEvictHolder(gid, parentGID)
	return true, 0
}

//go:noinline
func (p *pressureState) deliverCallbacksPendingBatch(queue []func()) {
	defer func() {
		p.endEvictCallbackPhase()
		clear(queue)
	}()
	p.beginEvictCallbackPhase()
	for i, fn := range queue {
		queue[i] = nil
		fn()
	}
	p.endEvictCallbackPhase()
}

func (p *pressureState) drainPendingEvictCallbacks() {
	for p.evictPendingEnqueues.Load() != 0 {
		p.evictCallbackResolveMu.Lock()
		queue := p.pendingEvictCallbacks
		p.pendingEvictCallbacks = nil
		p.evictPendingEnqueues.Store(0)
		p.evictCallbackResolveMu.Unlock()
		if len(queue) > 0 {
			p.deliverCallbacksPendingBatch(queue)
		}
	}
}

func (p *pressureState) assignFastEvictTagLocked(id uint64, base, tag uint32) {
	if tag != base {
		p.setEvictTag(id, tag)
	}
	fastEvictTagOwners[tag] = weak.Make(p)
	p.evictFastTag = tag
	p.evictFastOwned = true
}

func (p *pressureState) taintFastEvictTagLocked(tag uint32) {
	stack, bufPtr := captureCurrentGoroutineStack()
	gid, _ := parseStackGoroutineAndParentID(stack)
	releaseCurrentGoroutineStack(bufPtr)

	fastEvictTagLeaseMu.Lock()
	p.evictFastOwned = false
	if fastEvictTagOwners[tag].Value() == p {
		fastEvictTagOwners[tag] = weak.Pointer[pressureState]{}
	}
	fastEvictTaintedGIDs[tag] = gid
	fastEvictTaintedMask |= uint8(1) << tag
	fastEvictTagLeaseMu.Unlock()
}

func reclaimTaintedFastEvictTagsLocked() bool {
	if fastEvictTaintedMask == 0 {
		return false
	}
	allStacks, bufPtr := captureAllGoroutineStacks()
	reclaimed := false
	for tag := range uint32(numPressureHookTags) {
		bit := uint8(1) << tag
		if (fastEvictTaintedMask & bit) == 0 {
			continue
		}
		if isTaintedTagClearInStacks(allStacks, fastEvictTaintedGIDs[tag], fastEvictCallbackMarkers[tag]) {
			fastEvictTaintedMask &^= bit
			fastEvictTaintedGIDs[tag] = 0
			reclaimed = true
		}
	}
	releaseAllGoroutineStacks(bufPtr)
	return reclaimed
}

func (p *pressureState) tryAcquireFreeUntaintedFastEvictTagLocked(id uint64, base uint32) bool {
	for offset := range uint32(numPressureHookTags) {
		tag := (base + offset) & (numPressureHookTags - 1)
		if (fastEvictTaintedMask & (uint8(1) << tag)) != 0 {
			continue
		}
		owner := fastEvictTagOwners[tag].Value()
		if owner == nil || owner == p {
			p.assignFastEvictTagLocked(id, base, tag)
			return true
		}
	}
	return false
}

func (p *pressureState) tryStealUntaintedFastEvictTagLocked(id uint64, base uint32) bool {
	for offset := range uint32(numPressureHookTags) {
		tag := (base + offset) & (numPressureHookTags - 1)
		if (fastEvictTaintedMask & (uint8(1) << tag)) != 0 {
			continue
		}
		owner := fastEvictTagOwners[tag].Value()
		if owner == nil {
			p.assignFastEvictTagLocked(id, base, tag)
			return true
		}
		if owner != p && owner.evictCallbackMu.TryLock() {
			owner.evictFastOwned = false
			owner.evictCallbackMu.Unlock()
			p.assignFastEvictTagLocked(id, base, tag)
			return true
		}
	}
	return false
}

func (p *pressureState) tryAcquireFastEvictLeaseLocked() bool {
	if p.evictFastOwned {
		return true
	}
	id := p.hookIDVal.Load()
	if id == 0 {
		id = p.hookID()
	}
	base := p.evictTag(id)
	fastEvictTagLeaseMu.Lock()
	defer fastEvictTagLeaseMu.Unlock()
	if p.tryAcquireFreeUntaintedFastEvictTagLocked(id, base) {
		return true
	}
	if fastEvictTaintedMask != 0 && reclaimTaintedFastEvictTagsLocked() &&
		p.tryAcquireFreeUntaintedFastEvictTagLocked(id, base) {
		return true
	}
	return p.tryStealUntaintedFastEvictTagLocked(id, base)
}

//go:noinline
func (p *pressureState) drainPendingEvictCallbacksSlow() {
	p.unlockEvictCallbackSlow(true)
}

func (p *pressureState) tryDrainPostUnlock() {
	if p.evictPendingEnqueues.Load() != 0 && p.evictCallbackMu.TryLock() {
		p.beginEvictCallbackHold(true)
		p.drainPendingEvictCallbacksSlow()
	}
}

func (p *pressureState) prepareSlowEvictDrain() {
	p.evictCallbackEverContended.Store(true)
	if p.evictFastMode.Load() {
		p.evictFastMode.Store(false)
	}
	if (p.evictHoldSeq.Load() & evictHoldActiveBit) == 0 {
		p.evictHoldSeq.Store(makeSlowActiveEvictHoldSeq(p.evictCurHoldIdx))
	}
	if p.evictCallbackGID.Load() == 0 {
		p.registerSlowEvictHolder(0, 0)
		return
	}
	p.evictCallbackResolveMu.Lock()
	p.evictCallbackActive.Store(true)
	p.evictCallbackResolveMu.Unlock()
}

func (p *pressureState) resetEvictHolderStateLocked() {
	p.evictCallbackActive.Store(false)
	p.evictCallbackGID.Store(0)
	p.evictCallbackParentGID.Store(0)
	p.evictFastHolderGIDVal = 0
	p.evictFastHolderGID.Store(0)
	p.evictFastOutsideHook.Store(false)
	p.evictNonDescendantHolder.Store(0)
	p.evictConfirmedChildHold.Store(0)
	p.evictCallbackContended.Store(false)
}

func (p *pressureState) advanceEvictHoldSeqToIdleLocked() {
	if cur := p.evictHoldSeq.Load(); (cur & evictHoldActiveBit) != 0 {
		p.evictHoldSeq.Store(makeIdleEvictHoldSeq(cur >> evictHoldIdxShift))
	}
}

func (p *pressureState) ensureSlowEvictDrainReady() {
	p.evictCallbackEverContended.Store(true)
	if p.evictFastMode.Load() {
		p.evictFastMode.Store(false)
	}
	if p.evictCallbackGID.Load() == 0 {
		p.registerSlowEvictHolder(0, 0)
		return
	}
	if !p.evictCallbackActive.Load() {
		p.evictCallbackResolveMu.Lock()
		p.evictCallbackActive.Store(true)
		p.evictCallbackResolveMu.Unlock()
	}
}

func (p *pressureState) drainAndFinalizeEvictCallbackSlow() {
	for {
		if p.evictPendingEnqueues.Load() != 0 {
			p.ensureSlowEvictDrainReady()
			p.drainPendingEvictCallbacks()
		}
		p.evictCallbackResolveMu.Lock()
		if p.evictPendingEnqueues.Load() == 0 && len(p.pendingEvictCallbacks) == 0 {
			p.advanceEvictHoldSeqToIdleLocked()
			p.resetEvictHolderStateLocked()
			p.evictCallbackResolveMu.Unlock()
			return
		}
		p.evictCallbackResolveMu.Unlock()
	}
}

func (p *pressureState) finishEvictCallbackUnlock(panicked bool) {
	if panicked {
		p.evictCallbackResolveMu.Lock()
		clear(p.pendingEvictCallbacks)
		p.pendingEvictCallbacks = nil
		p.evictPendingEnqueues.Store(0)
		p.advanceEvictHoldSeqToIdleLocked()
		p.resetEvictHolderStateLocked()
		p.evictCallbackResolveMu.Unlock()
	}
	p.clearHeldEvictLabelLocked()
	p.evictCallbackMu.Unlock()
	p.tryDrainPostUnlock()
}

func (p *pressureState) unlockEvictCallbackSlow(completed bool) {
	panicked := true
	defer func() {
		p.finishEvictCallbackUnlock(panicked)
	}()
	if !completed {
		return
	}
	p.drainAndFinalizeEvictCallbackSlow()
	panicked = false
}

func (q *evictCallbackQueue[V]) reset() {
	if q.n > 0 {
		q.buf = [2]evictEvent[V]{}
		if q.overflow != nil {
			clear(q.overflow)
			q.overflow = nil
		}
		q.n = 0
	}
}

func (q *evictCallbackQueue[V]) takeEvents() []evictEvent[V] {
	events := make([]evictEvent[V], 0, q.n)
	inlineCount := min(q.n, len(q.buf))
	for i := range inlineCount {
		events = append(events, q.buf[i])
	}
	events = append(events, q.overflow...)
	q.reset()
	return events
}

//go:noinline
func (q *evictCallbackQueue[V]) tryEnqueuePendingCallback(p *pressureState, matchedHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) bool {
	if !p.canEnqueueForMatchedHold(matchedHoldSeq) {
		return false
	}
	p.evictCallbackResolveMu.Lock()
	if !p.canEnqueueForMatchedHold(matchedHoldSeq) {
		p.evictCallbackResolveMu.Unlock()
		return false
	}
	events := q.takeEvents()
	p.pendingEvictCallbacks = append(p.pendingEvictCallbacks, func() {
		defer clear(events)
		for i := range events {
			ev := events[i]
			events[i] = evictEvent[V]{}
			if onVal != nil {
				onVal(ev.value, ev.reason)
			}
			if onEntry != nil {
				onEntry(ev.key, ev.value, ev.reason)
			}
		}
	})
	p.evictPendingEnqueues.Store(1)
	p.evictCallbackResolveMu.Unlock()

	if matchedHoldSeq == 0 && p.evictPendingEnqueues.Load() != 0 && p.evictCallbackMu.TryLock() {
		p.beginEvictCallbackHold(true)
		p.drainPendingEvictCallbacksSlow()
	}
	return true
}

func (q *evictCallbackQueue[V]) enqueuePendingCallback(p *pressureState, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) {
	_ = q.tryEnqueuePendingCallback(p, 0, onVal, onEntry)
}

func (q *evictCallbackQueue[V]) deliverMultiCallbacks(onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) {
	defer q.reset()
	inlineCount := min(q.n, len(q.buf))
	for i := range inlineCount {
		ev := q.buf[i]
		q.buf[i] = evictEvent[V]{}
		if onVal != nil {
			onVal(ev.value, ev.reason)
		}
		if onEntry != nil {
			onEntry(ev.key, ev.value, ev.reason)
		}
	}
	for i := range q.overflow {
		ev := q.overflow[i]
		q.overflow[i] = evictEvent[V]{}
		if onVal != nil {
			onVal(ev.value, ev.reason)
		}
		if onEntry != nil {
			onEntry(ev.key, ev.value, ev.reason)
		}
	}
	if q.overflow != nil {
		q.overflow = nil
	}
	q.n = 0
}

//go:noinline
func (p *pressureState) tryPostFastUnlockDrain() bool {
	if p.evictPendingEnqueues.Load() != 0 && p.evictCallbackMu.TryLock() {
		p.beginEvictCallbackHold(true)
		p.prepareSlowEvictDrain()
		return true
	}
	return false
}

//go:noinline
func (p *pressureState) finishFastEvictDeliverySlow() bool {
	p.clearHeldEvictLabelLocked()
	p.advanceEvictHoldSeqToIdleLocked()
	p.evictCallbackMu.Unlock()
	return p.tryPostFastUnlockDrain()
}

func (p *pressureState) tryFastUnlockEvictSlot() (uncontended, fastReady bool) {
	if p.evictCallbackContended.Load() || p.evictPendingEnqueues.Load() != 0 {
		return false, false
	}
	p.evictHoldSeq.Store(makeIdleEvictHoldSeq(p.evictCurHoldIdx))
	if p.evictCallbackContended.Load() || p.evictPendingEnqueues.Load() != 0 {
		return false, false
	}
	return true, p.evictHeldTagAddr != 0 && p.evictRestoreLabel == nil && p.evictFastMode.Load()
}

//go:noinline
func (q *evictCallbackQueue[V]) deliverCallbacks(p *pressureState, fastHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) (uncontended, fastReady bool) {
	p.evictHoldSeq.Store(fastHoldSeq)
	if q.n == 1 {
		ev := q.buf[0]
		q.buf[0] = evictEvent[V]{}
		q.n = 0
		if onVal != nil {
			onVal(ev.value, ev.reason)
		}
		if onEntry != nil {
			onEntry(ev.key, ev.value, ev.reason)
		}
	} else {
		q.deliverMultiCallbacks(onVal, onEntry)
	}
	uncontended, fastReady = p.tryFastUnlockEvictSlot()
	if !uncontended {
		p.evictFastOutsideHook.Store(true)
	}
	return uncontended, fastReady
}

//go:noinline
func (q *evictCallbackQueue[V]) deliverCallbacksSlow(p *pressureState, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) {
	panicked := true
	defer func() {
		p.endEvictCallbackPhase()
		if panicked {
			p.unlockEvictCallbackSlow(false)
		}
	}()
	p.beginEvictCallbackPhase()
	q.deliverMultiCallbacks(onVal, onEntry)
	p.endEvictCallbackPhase()
	panicked = false
}

//go:noinline
func (q *evictCallbackQueue[V]) invokeFastEvictCallbacks0(p *pressureState, fastHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) (bool, bool) {
	return q.deliverCallbacks(p, fastHoldSeq, onVal, onEntry)
}

//go:noinline
func (q *evictCallbackQueue[V]) invokeFastEvictCallbacks1(p *pressureState, fastHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) (bool, bool) {
	return q.deliverCallbacks(p, fastHoldSeq, onVal, onEntry)
}

//go:noinline
func (q *evictCallbackQueue[V]) invokeFastEvictCallbacks2(p *pressureState, fastHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) (bool, bool) {
	return q.deliverCallbacks(p, fastHoldSeq, onVal, onEntry)
}

//go:noinline
func (q *evictCallbackQueue[V]) invokeFastEvictCallbacks3(p *pressureState, fastHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) (bool, bool) {
	return q.deliverCallbacks(p, fastHoldSeq, onVal, onEntry)
}

//go:noinline
func (q *evictCallbackQueue[V]) invokeFastEvictCallbacks4(p *pressureState, fastHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) (bool, bool) {
	return q.deliverCallbacks(p, fastHoldSeq, onVal, onEntry)
}

//go:noinline
func (q *evictCallbackQueue[V]) invokeFastEvictCallbacks5(p *pressureState, fastHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) (bool, bool) {
	return q.deliverCallbacks(p, fastHoldSeq, onVal, onEntry)
}

//go:noinline
func (q *evictCallbackQueue[V]) invokeFastEvictCallbacks6(p *pressureState, fastHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) (bool, bool) {
	return q.deliverCallbacks(p, fastHoldSeq, onVal, onEntry)
}

//go:noinline
func (q *evictCallbackQueue[V]) invokeFastEvictCallbacks7(p *pressureState, fastHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) (bool, bool) {
	return q.deliverCallbacks(p, fastHoldSeq, onVal, onEntry)
}

//go:noinline
func (p *pressureState) finishNonFastEvictDelivery(uncontended bool) {
	if !uncontended {
		p.prepareSlowEvictDrain()
		p.drainPendingEvictCallbacksSlow()
		return
	}
	if p.finishFastEvictDeliverySlow() {
		p.drainPendingEvictCallbacksSlow()
	}
}

//go:noinline
func (p *pressureState) unlockPanickedFastEvictCallback() {
	p.evictFastOutsideHook.Store(true)
	p.taintFastEvictTagLocked(p.evictFastTag)
	p.unlockEvictCallbackSlow(false)
}

func (q *evictCallbackQueue[V]) dispatchFastCallbacks(p *pressureState, tag uint32, fastHoldSeq uint64, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) {
	panicked := true
	defer func() {
		if panicked {
			p.unlockPanickedFastEvictCallback()
		}
	}()
	var uncontended, fastReady bool
	switch tag {
	case 0:
		uncontended, fastReady = q.invokeFastEvictCallbacks0(p, fastHoldSeq, onVal, onEntry)
	case 1:
		uncontended, fastReady = q.invokeFastEvictCallbacks1(p, fastHoldSeq, onVal, onEntry)
	case 2:
		uncontended, fastReady = q.invokeFastEvictCallbacks2(p, fastHoldSeq, onVal, onEntry)
	case 3:
		uncontended, fastReady = q.invokeFastEvictCallbacks3(p, fastHoldSeq, onVal, onEntry)
	case 4:
		uncontended, fastReady = q.invokeFastEvictCallbacks4(p, fastHoldSeq, onVal, onEntry)
	case 5:
		uncontended, fastReady = q.invokeFastEvictCallbacks5(p, fastHoldSeq, onVal, onEntry)
	case 6:
		uncontended, fastReady = q.invokeFastEvictCallbacks6(p, fastHoldSeq, onVal, onEntry)
	default:
		uncontended, fastReady = q.invokeFastEvictCallbacks7(p, fastHoldSeq, onVal, onEntry)
	}
	panicked = false
	if fastReady && uintptr(runtimeGetProfLabel()) == p.evictHeldTagAddr {
		p.evictHeldTagAddr = 0
		runtimeSetProfLabel(nil)
		p.evictCallbackMu.Unlock()
		if p.evictPendingEnqueues.Load() != 0 && p.tryPostFastUnlockDrain() {
			p.drainPendingEvictCallbacksSlow()
		}
		return
	}
	p.finishNonFastEvictDelivery(uncontended)
}

func (p *pressureState) prepareFastEvictHolderGID() bool {
	if fastGID, fastParent, ok := currentGoidAndParentFast(); ok {
		if fastGID != p.evictFastHolderGIDVal {
			p.evictFastHolderParentGID.Store(fastParent)
			p.evictFastHolderGID.Store(fastGID)
			p.evictFastHolderGIDVal = fastGID
		}
		return true
	}
	if p.evictFastHolderGIDVal != 0 {
		p.evictFastHolderGID.Store(0)
		p.evictFastHolderGIDVal = 0
	}
	return !hasDeepLogicalOuterStack()
}

//go:noinline
func (q *evictCallbackQueue[V]) invokeLockedNoFastTagSlow(p *pressureState, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) {
	if !p.evictExactSnap.Load() {
		p.refreshEvictSnapLocked()
	}
	p.registerSlowEvictHolder(0, 0)
	q.deliverCallbacksSlow(p, onVal, onEntry)
	p.unlockEvictCallbackSlow(true)
}

//go:noinline
func (q *evictCallbackQueue[V]) invokeSlow(p *pressureState, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) {
	if onVal == nil && onEntry == nil {
		q.reset()
		return
	}
	for {
		locked, matchedHoldSeq := p.lockEvictCallbackSlow()
		if locked {
			q.deliverCallbacksSlow(p, onVal, onEntry)
			p.unlockEvictCallbackSlow(true)
			return
		}
		if q.tryEnqueuePendingCallback(p, matchedHoldSeq, onVal, onEntry) {
			return
		}
	}
}

func (q *evictCallbackQueue[V]) invokeNonEmpty(p *pressureState, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) {
	p = p.coord()
	if (onVal != nil || onEntry != nil) && p.evictCallbackMu.TryLock() {
		holdIdx := nextEvictHoldIdx(p.evictHoldSeq.Load())
		p.evictCurHoldIdx = holdIdx
		allowFastTag := p.prepareFastEvictHolderGID()
		if allowFastTag && p.evictFastOwned && p.canEnterFastEvictHold(q.exactSnap, holdIdx) {
			tag := p.evictLabelRing.Load()[holdIdx&evictLabelRingMask]
			p.evictHeldTagAddr = uintptr(tag)
			runtimeSetProfLabel(tag)
			fastHoldSeq := makeFastActiveEvictHoldSeq(holdIdx, p.evictFastTag)
			q.dispatchFastCallbacks(p, p.evictFastTag, fastHoldSeq, onVal, onEntry)
			return
		}
		if fastHoldSeq, useFastTag := p.beginEvictCallbackHoldSlow(q.exactSnap, allowFastTag, holdIdx, runtimeGetProfLabel()); useFastTag {
			q.dispatchFastCallbacks(p, p.evictFastTag, fastHoldSeq, onVal, onEntry)
			return
		}
		q.invokeLockedNoFastTagSlow(p, onVal, onEntry)
		return
	}
	q.invokeSlow(p, onVal, onEntry)
}

func (q *evictCallbackQueue[V]) invoke(p *pressureState, onVal func(V, EvictionReason), onEntry func(string, V, EvictionReason)) {
	if q.n != 0 {
		q.invokeNonEmpty(p, onVal, onEntry)
	}
}

func appendEvicted[V any](base, extra []V) []V {
	if len(base) == 0 {
		return extra
	}
	if len(extra) > 0 {
		return append(base, extra...)
	}
	return base
}

func (p *pressureState) resetZeroWatermarkBelowTier2Slow(pressure float64) {
	if p.options.PressureFunc == nil ||
		(p.hasValidSample &&
			pressure < p.options.EvictionThreshold &&
			p.sampledPressureSeq >= p.zeroWatermarkSeq &&
			!p.isSamplingGoroutine()) {
		p.lastReclaimedZeroCount = 0
		p.lastReclaimedLen = 0
	}
}

func (p *pressureState) resetZeroWatermarkBelowTier2(pressure float64) {
	if p.lastReclaimedZeroCount != 0 || p.lastReclaimedLen != 0 {
		p.resetZeroWatermarkBelowTier2Slow(pressure)
	}
}

func (p *pressureState) syncZeroWatermarkLocked(belowTier1, belowTier2, sampleSeq uint64, pressure float64) {
	p.cachedAppliedPubSeq = 0
	if !p.hasValidSample || p.isSamplingGoroutine() {
		return
	}
	if sampleSeq != 0 && sampleSeq < p.sampledPressureSeq {
		p.hasValidSample = false
		return
	}
	p.sampledBelowTier1Epoch = max(p.sampledBelowTier1Epoch, belowTier1)
	p.sampledBelowTier2Epoch = max(p.sampledBelowTier2Epoch, belowTier2)
	p.sampledPressureSeq = sampleSeq
	if (p.lastReclaimedZeroCount != 0 || p.lastReclaimedLen != 0) && belowTier2 > p.zeroWatermarkTier2Epoch {
		p.zeroWatermarkTier2Epoch = belowTier2
		p.lastReclaimedZeroCount = 0
		p.lastReclaimedLen = 0
	}
	p.resetZeroWatermarkBelowTier2(pressure)
}

func (p *pressureState) recordEviction(reason EvictionReason, weight uint64) {
	switch reason {
	case EvictionReasonCapacity:
		p.evictionsCapacity++
		p.evictedWeightCapacity = saturatingAddUint64(p.evictedWeightCapacity, weight)
	case EvictionReasonPressure:
		p.evictionsPressure++
		p.evictedWeightPressure = saturatingAddUint64(p.evictedWeightPressure, weight)
	case EvictionReasonDeleted:
		p.evictionsDeleted++
		p.evictedWeightDeleted = saturatingAddUint64(p.evictedWeightDeleted, weight)
	case EvictionReasonReplaced:
		p.evictionsReplaced++
		p.evictedWeightReplaced = saturatingAddUint64(p.evictedWeightReplaced, weight)
	}
}

func (p *pressureState) recordCompactionByPressure(pressure float64) {
	switch {
	case pressure >= p.options.EvictionThreshold:
		p.compactionsPressureTier2++
	case pressure >= p.options.CompactionThreshold:
		p.compactionsPressureTier1++
	default:
		p.compactionsAutoSlack++
	}
}

func (p *pressureState) snapshotBaseStats(backend Backend, currentSize, maxSize uint64, entryLen int) Stats {
	coord := p.coord()
	return Stats{
		Backend:                  backend,
		GetHits:                  p.getHits,
		GetMisses:                p.getMisses,
		PeekHits:                 p.peekHits.Load(),
		PeekMisses:               p.peekMisses.Load(),
		EvictionsCapacity:        p.evictionsCapacity,
		EvictionsPressure:        p.evictionsPressure,
		EvictionsDeleted:         p.evictionsDeleted,
		EvictionsReplaced:        p.evictionsReplaced,
		EvictedWeightCapacity:    p.evictedWeightCapacity,
		EvictedWeightPressure:    p.evictedWeightPressure,
		EvictedWeightDeleted:     p.evictedWeightDeleted,
		EvictedWeightReplaced:    p.evictedWeightReplaced,
		CurrentSize:              currentSize,
		MaxSize:                  maxSize,
		Len:                      entryLen,
		ZeroSizeCount:            p.zeroSizeCount,
		PutInserted:              p.putInserted,
		PutUpdated:               p.putUpdated,
		PutRejectedOversized:     p.putRejectedOversized.Load(),
		ReplaceUpdated:           p.replaceUpdated,
		ReplaceNotFound:          p.replaceNotFound,
		ReplaceSelfEvicted:       p.replaceSelfEvicted,
		DeleteDeleted:            p.deleteDeleted,
		DeleteNotFound:           p.deleteNotFound,
		DeletePrefixExecuted:     p.deletePrefixExecuted,
		MemoryPressure:           math.Float64frombits(coord.lastSampledPressureBits.Load()),
		CompactionsExplicit:      p.compactionsExplicit,
		CompactionsPressureTier1: p.compactionsPressureTier1,
		CompactionsPressureTier2: p.compactionsPressureTier2,
		CompactionsAutoSlack:     p.compactionsAutoSlack,
		PressureShedsInline:      p.pressureShedsInline,
		PressureShedsExplicit:    p.pressureShedsExplicit,
		ReclaimEpoch:             coord.reclaimEpoch.Load(),
		DeletedSinceCompact:      p.deletedSinceCompact,
		PeakEntryLen:             p.peakEntryLen,
	}
}

func (p *pressureState) checkWatermarkInvariants(currentLen int) {
	if p.zeroSizeCount < 0 || p.zeroSizeCount > currentLen {
		panic(fmt.Sprintf("lru invariant violation: invalid zeroSizeCount %d for len %d", p.zeroSizeCount, currentLen))
	}
	if p.lastReclaimedLen < 0 || p.lastReclaimedLen > currentLen {
		panic(fmt.Sprintf("lru invariant violation: invalid lastReclaimedLen %d for len %d", p.lastReclaimedLen, currentLen))
	}
	if p.zeroSizeCount == 0 && p.lastReclaimedLen != 0 {
		panic(fmt.Sprintf("lru invariant violation: non-zero lastReclaimedLen %d with zeroSizeCount == 0", p.lastReclaimedLen))
	}
	if p.deletedSinceCompact < 0 {
		panic(fmt.Sprintf("lru invariant violation: negative deletedSinceCompact %d", p.deletedSinceCompact))
	}
	if p.peakEntryLen < 0 {
		panic(fmt.Sprintf("lru invariant violation: negative peakEntryLen %d", p.peakEntryLen))
	}
	if p.putInserted > 0 && currentLen > p.peakEntryLen {
		panic(fmt.Sprintf("lru invariant violation: currentLen %d exceeds peakEntryLen %d", currentLen, p.peakEntryLen))
	}
	lastPressure := math.Float64frombits(p.coord().lastSampledPressureBits.Load())
	if math.IsNaN(lastPressure) || math.IsInf(lastPressure, 0) || lastPressure < 0.0 {
		panic(fmt.Sprintf("lru invariant violation: invalid lastSampledPressure %v", lastPressure))
	}
}

func (p *pressureState) checkCounterInvariants(currentLen int) {
	totalRemovals := p.evictionsCapacity + p.evictionsPressure + p.evictionsDeleted
	if p.deleteDeleted > p.evictionsDeleted {
		panic(fmt.Sprintf("lru invariant violation: deleteDeleted %d exceeds evictionsDeleted %d", p.deleteDeleted, p.evictionsDeleted))
	}
	if p.replaceSelfEvicted > p.evictionsCapacity {
		panic(fmt.Sprintf("lru invariant violation: replaceSelfEvicted %d exceeds evictionsCapacity %d", p.replaceSelfEvicted, p.evictionsCapacity))
	}
	if p.putUpdated+p.replaceUpdated != p.evictionsReplaced {
		panic(fmt.Sprintf("lru invariant violation: putUpdated (%d) + replaceUpdated (%d) != evictionsReplaced (%d)", p.putUpdated, p.replaceUpdated, p.evictionsReplaced))
	}
	if p.pressureShedsInline+p.pressureShedsExplicit > p.evictionsPressure {
		panic(fmt.Sprintf("lru invariant violation: pressureSheds (%d) exceeds evictionsPressure (%d)", p.pressureShedsInline+p.pressureShedsExplicit, p.evictionsPressure))
	}
	if p.putInserted > 0 && uint64(currentLen)+totalRemovals != p.putInserted {
		panic(fmt.Sprintf("lru invariant violation: currentLen (%d) + totalRemovals (%d) != putInserted (%d)", currentLen, totalRemovals, p.putInserted))
	}
}

func (p *pressureState) checkTelemetryInvariants(currentLen int) {
	p.checkWatermarkInvariants(currentLen)
	p.checkCounterInvariants(currentLen)
}
