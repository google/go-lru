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

package main

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
)

// MetricDirection defines whether lower or higher values represent better performance.
type MetricDirection int

const (
	// DirectionLowerIsBetter indicates that smaller metric values are better
	// (e.g., ns/op, B/op, allocs/op, heap-B/entry), so an increase is a regression.
	DirectionLowerIsBetter MetricDirection = iota
	// DirectionHigherIsBetter indicates that larger metric values are better
	// (e.g., reclaimed-B/op, MB/s, ops/s), so a decrease is a regression.
	DirectionHigherIsBetter
)

// ErrNoMatchingBenchmarks is returned when baseline and candidate suites share zero benchmark names.
var ErrNoMatchingBenchmarks = errors.New("no matching benchmarks between baseline and candidate")

// DirectionForUnit returns the MetricDirection for a benchmark metric unit.
func DirectionForUnit(unit string) MetricDirection {
	switch unit {
	case UnitReclaimedBytesOp, "MB/s", "ops/s":
		return DirectionHigherIsBetter
	default:
		return DirectionLowerIsBetter
	}
}

// ComparisonConfig holds relative regression thresholds and minimum absolute noise floors.
type ComparisonConfig struct {
	MaxNsRegression     float64
	MaxBytesRegression  float64
	MaxAllocsRegression float64
	MaxCustomRegression float64

	MinNsDelta     float64
	MinBytesDelta  float64
	MinAllocsDelta float64
	MinCustomDelta float64

	StrictMissing      bool
	AllowWithinTargets bool
	TargetRules        []TargetRule
}

// DefaultComparisonConfig returns the default relative regression thresholds and noise floors.
func DefaultComparisonConfig() ComparisonConfig {
	return ComparisonConfig{
		MaxNsRegression:     0.35,
		MaxBytesRegression:  0.25,
		MaxAllocsRegression: 0.10,
		MaxCustomRegression: 0.15,
		MinNsDelta:          15.0,
		MinBytesDelta:       16.0,
		MinAllocsDelta:      1.0,
		MinCustomDelta:      1.0,
		StrictMissing:       false,
		AllowWithinTargets:  true,
	}
}

// Validate checks that all configured thresholds, noise floors, and target rules are valid.
func (c ComparisonConfig) Validate() error {
	fields := []struct {
		name string
		val  float64
	}{
		{"max-ns-regression", c.MaxNsRegression},
		{"max-bytes-regression", c.MaxBytesRegression},
		{"max-allocs-regression", c.MaxAllocsRegression},
		{"max-custom-regression", c.MaxCustomRegression},
		{"min-ns-delta", c.MinNsDelta},
		{"min-bytes-delta", c.MinBytesDelta},
		{"min-allocs-delta", c.MinAllocsDelta},
		{"min-custom-delta", c.MinCustomDelta},
	}
	for _, f := range fields {
		if math.IsNaN(f.val) || math.IsInf(f.val, 0) || f.val < 0 {
			return fmt.Errorf("invalid %s value %v: must be finite and >= 0", f.name, f.val)
		}
	}
	if len(c.TargetRules) > 0 {
		if _, err := validateTargetRules(c.TargetRules); err != nil {
			return err
		}
	}
	return nil
}

func (c ComparisonConfig) thresholdForUnit(unit string) float64 {
	switch unit {
	case UnitNsPerOp:
		return c.MaxNsRegression
	case UnitBytesPerOp:
		return c.MaxBytesRegression
	case UnitAllocsPerOp:
		return c.MaxAllocsRegression
	default:
		return c.MaxCustomRegression
	}
}

func (c ComparisonConfig) minDeltaForUnit(unit string) float64 {
	switch unit {
	case UnitNsPerOp:
		return c.MinNsDelta
	case UnitBytesPerOp:
		return c.MinBytesDelta
	case UnitAllocsPerOp:
		return c.MinAllocsDelta
	default:
		return c.MinCustomDelta
	}
}

// MetricDelta captures the baseline-to-candidate comparison for a single benchmark and metric unit.
type MetricDelta struct {
	Benchmark   string
	Unit        string
	Direction   MetricDirection
	BaseValue   float64
	CandValue   float64
	AbsDelta    float64
	RelChange   float64
	MaxAllowed  float64
	MinAbsFloor float64
	Regressed   bool
	Message     string
}

// BenchmarkComparison holds all metric comparisons for a single benchmark present in both suites.
type BenchmarkComparison struct {
	Benchmark string
	Deltas    map[string]MetricDelta
	Order     []string
	Regressed bool
}

// ComparisonReport summarizes the full baseline-vs-candidate suite comparison.
type ComparisonReport struct {
	Config             ComparisonConfig
	MatchedBenchmarks  []string
	MissingInCandidate []string
	NewInCandidate     []string
	Comparisons        map[string]*BenchmarkComparison
	Regressions        []MetricDelta
}

// Passed reports whether the comparison detected zero regressions (and zero missing
// baseline benchmarks when StrictMissing is enabled).
func (r *ComparisonReport) Passed() bool {
	if r == nil {
		return true
	}
	if len(r.Regressions) > 0 {
		return false
	}
	if r.Config.StrictMissing && len(r.MissingInCandidate) > 0 {
		return false
	}
	return true
}

// CompareSuites compares candidate benchmark results against baseline results using cfg.
func CompareSuites(base, cand *Suite, cfg ComparisonConfig) (*ComparisonReport, error) {
	if base == nil || len(base.Results) == 0 {
		return nil, fmt.Errorf("baseline: %w", ErrNoBenchmarksFound)
	}
	if cand == nil || len(cand.Results) == 0 {
		return nil, fmt.Errorf("candidate: %w", ErrNoBenchmarksFound)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	report := &ComparisonReport{
		Config:      cfg,
		Comparisons: make(map[string]*BenchmarkComparison),
	}

	for _, name := range cand.Order {
		candRes := cand.Results[name]
		baseRes, exists := base.Results[name]
		if !exists {
			report.NewInCandidate = append(report.NewInCandidate, name)
			continue
		}

		report.MatchedBenchmarks = append(report.MatchedBenchmarks, name)
		benchCmp := &BenchmarkComparison{
			Benchmark: name,
			Deltas:    make(map[string]MetricDelta),
		}
		report.Comparisons[name] = benchCmp

		units := orderedSharedUnits(baseRes.Metrics, candRes.Metrics)
		for _, unit := range units {
			delta := evaluateMetricDelta(name, unit, baseRes, candRes, cfg)
			benchCmp.Deltas[unit] = delta
			benchCmp.Order = append(benchCmp.Order, unit)
			if delta.Regressed {
				benchCmp.Regressed = true
				report.Regressions = append(report.Regressions, delta)
			}
		}
	}

	for _, name := range base.Order {
		if _, exists := cand.Results[name]; !exists {
			report.MissingInCandidate = append(report.MissingInCandidate, name)
		}
	}

	if len(report.MatchedBenchmarks) == 0 {
		return nil, ErrNoMatchingBenchmarks
	}

	return report, nil
}

func orderedSharedUnits(baseMetrics, candMetrics map[string]float64) []string {
	standardOrder := []string{UnitNsPerOp, UnitBytesPerOp, UnitAllocsPerOp}
	var units []string
	seen := make(map[string]bool)

	for _, u := range standardOrder {
		if _, ok1 := baseMetrics[u]; ok1 {
			if _, ok2 := candMetrics[u]; ok2 {
				units = append(units, u)
				seen[u] = true
			}
		}
	}

	var custom []string
	for u := range candMetrics {
		if seen[u] {
			continue
		}
		if _, ok := baseMetrics[u]; ok {
			custom = append(custom, u)
		}
	}
	slices.Sort(custom)
	return append(units, custom...)
}

func evaluateMetricDelta(
	benchName, unit string,
	baseRes, candRes *BenchmarkResult,
	cfg ComparisonConfig,
) MetricDelta {
	baseVal := baseRes.Metrics[unit]
	candVal := candRes.Metrics[unit]
	dir := DirectionForUnit(unit)
	threshold := cfg.thresholdForUnit(unit)
	minDelta := effectiveMinDelta(benchName, unit, baseRes, candRes, cfg)

	d := MetricDelta{
		Benchmark:   benchName,
		Unit:        unit,
		Direction:   dir,
		BaseValue:   baseVal,
		CandValue:   candVal,
		AbsDelta:    candVal - baseVal,
		MaxAllowed:  threshold,
		MinAbsFloor: minDelta,
	}

	if dir == DirectionLowerIsBetter {
		d = evaluateLowerIsBetterDelta(d, baseVal, candVal, minDelta, threshold)
	} else {
		d = evaluateHigherIsBetterDelta(d, baseVal, candVal, minDelta, threshold)
	}
	if d.Regressed && cfg.AllowWithinTargets && isWithinTargetBudget(benchName, unit, candVal, cfg.TargetRules) {
		d.Regressed = false
		d.Message = ""
	}
	return d
}

func evaluateLowerIsBetterDelta(d MetricDelta, baseVal, candVal, minDelta, threshold float64) MetricDelta {
	if baseVal == 0 {
		if candVal == 0 {
			d.RelChange = 0
			d.Regressed = false
		} else {
			d.RelChange = math.Inf(1)
			d.Regressed = d.AbsDelta >= minDelta
		}
	} else {
		d.RelChange = d.AbsDelta / baseVal
		d.Regressed = d.AbsDelta > 0 && d.AbsDelta >= minDelta && d.RelChange > threshold
	}
	if d.Regressed {
		if math.IsInf(d.RelChange, 1) {
			d.Message = fmt.Sprintf(
				"%s increased from %s to %s (+%s, >= min delta %s)",
				d.Unit,
				formatMetricValue(d.Unit, baseVal),
				formatMetricValue(d.Unit, candVal),
				formatMetricValue(d.Unit, d.AbsDelta),
				formatMetricValue(d.Unit, minDelta),
			)
		} else {
			d.Message = fmt.Sprintf(
				"%s increased by +%.1f%% (%s -> %s, max allowed +%.1f%%)",
				d.Unit,
				d.RelChange*100,
				formatMetricValue(d.Unit, baseVal),
				formatMetricValue(d.Unit, candVal),
				threshold*100,
			)
		}
	}
	return d
}

func evaluateHigherIsBetterDelta(d MetricDelta, baseVal, candVal, minDelta, threshold float64) MetricDelta {
	// DirectionHigherIsBetter (e.g., reclaimed-B/op): a decrease is a regression.
	adverseLoss := baseVal - candVal
	if baseVal <= 0 {
		if baseVal == 0 && candVal > 0 {
			d.RelChange = math.Inf(1)
		} else {
			d.RelChange = 0
		}
		d.Regressed = false
		return d
	}

	d.RelChange = d.AbsDelta / baseVal
	adverseRatio := adverseLoss / baseVal
	d.Regressed = adverseLoss > 0 && adverseLoss >= minDelta && adverseRatio > threshold
	if d.Regressed {
		d.Message = fmt.Sprintf(
			"%s decreased by -%.1f%% (%s -> %s, max allowed drop -%.1f%%)",
			d.Unit,
			adverseRatio*100,
			formatMetricValue(d.Unit, baseVal),
			formatMetricValue(d.Unit, candVal),
			threshold*100,
		)
	}
	return d
}

// isWithinTargetBudget reports whether candVal satisfies all matching TargetRule bounds
// for (benchName, unit) and at least one matching rule defines an explicit bound for unit.
func isWithinTargetBudget(benchName, unit string, candVal float64, rules []TargetRule) bool {
	if len(rules) == 0 {
		return false
	}
	hasBound := false
	for _, rule := range rules {
		if !matchTargetPattern(benchName, rule.Pattern, nil) {
			continue
		}
		matched, satisfied := checkRuleMetricBound(rule, unit, candVal)
		if !matched {
			continue
		}
		hasBound = true
		if !satisfied {
			return false
		}
	}
	return hasBound
}

func checkRuleMetricBound(rule TargetRule, unit string, actual float64) (hasBound, satisfied bool) {
	switch unit {
	case UnitNsPerOp:
		return rule.MaxNsPerOp != nil, rule.MaxNsPerOp != nil && actual <= *rule.MaxNsPerOp
	case UnitBytesPerOp:
		return rule.MaxBytesPerOp != nil, rule.MaxBytesPerOp != nil && actual <= *rule.MaxBytesPerOp
	case UnitAllocsPerOp:
		return rule.MaxAllocsPerOp != nil, rule.MaxAllocsPerOp != nil && actual <= *rule.MaxAllocsPerOp
	case UnitHeapBytesPerEnt:
		return rule.MaxHeapBytesPerEnt != nil, rule.MaxHeapBytesPerEnt != nil && actual <= *rule.MaxHeapBytesPerEnt
	case UnitReclaimedBytesOp:
		return rule.MinReclaimedBytesOp != nil, rule.MinReclaimedBytesOp != nil && actual >= *rule.MinReclaimedBytesOp
	default:
		return false, false
	}
}

// effectiveMinDelta returns the minimum absolute delta floor for a benchmark metric,
// accounting for amortized one-time warmup bytes on 0-alloc/op benchmarks and low-iteration
// setup amortization when b.N varies across live runs.
func effectiveMinDelta(
	benchName, unit string,
	baseRes, candRes *BenchmarkResult,
	cfg ComparisonConfig,
) float64 {
	minDelta := cfg.minDeltaForUnit(unit)

	// When both baseline and candidate report 0 allocs/op on warmup/batch-amortized
	// benchmarks (such as ParallelThroughput_*, Put_UnitWeight_*, DeletePrefix_*, Delete_*),
	// non-zero B/op values are one-time setup bytes divided by b.N.
	if isZeroAllocWarmupBytesJitter(benchName, unit, baseRes, candRes) {
		minDelta = max(minDelta, 160.0)
	}

	// Parallel multi-core contention benchmarks (b.RunParallel across GOMAXPROCS cores)
	// and cold-to-warm loop benchmarks exhibit natural scheduler/lock contention jitter
	// (~100-250 ns/op) on short -benchtime=10ms runs.
	if isParallelOrUnitWeightNsJitter(benchName, unit) {
		minDelta = max(minDelta, 300.0)
	}

	// Benchmark_ArenaRadixCache_Compact invokes b.StopTimer()/b.StartTimer() around
	// 10,000 Puts + 5,000 Deletes per iteration and calls runtime.GC() on iter == b.N-1
	// (b.N ~ 12..25 at -benchtime=10ms), causing ~200-250 us/op of GC/timer jitter.
	if isCompactLowIterNsJitter(benchName, unit, baseRes, candRes) {
		minDelta = max(minDelta, 250000.0)
	}

	// Benchmark_LargeScale_DeletePrefix_100K/* runs low iteration counts at -benchtime=10ms
	// while rebuilding 100,000 entries inside b.StopTimer(), causing GC sweep and timer
	// variance across MapCache (b.N=1..2), RadixCache (b.N~15), and ArenaRadixCache (b.N~3).
	if floor := largeScaleDeletePrefixMinDelta(benchName, unit, baseRes, candRes); floor > 0 {
		minDelta = max(minDelta, floor)
	}

	return minDelta
}

func isZeroAllocWarmupBytesJitter(
	benchName, unit string,
	baseRes, candRes *BenchmarkResult,
) bool {
	if unit != UnitBytesPerOp || !isWarmupAmortizedZeroAllocBenchmark(benchName) {
		return false
	}
	baseAllocs, ok1 := baseRes.Metrics[UnitAllocsPerOp]
	candAllocs, ok2 := candRes.Metrics[UnitAllocsPerOp]
	return ok1 && ok2 && baseAllocs == 0 && candAllocs == 0 && candRes.Metrics[UnitBytesPerOp] <= 320
}

func isParallelOrUnitWeightNsJitter(benchName, unit string) bool {
	if unit != UnitNsPerOp {
		return false
	}
	return strings.HasPrefix(benchName, "Benchmark_ParallelThroughput_") ||
		strings.HasPrefix(benchName, "Benchmark_Put_UnitWeight_") ||
		strings.HasSuffix(benchName, "/Parallel")
}

func isCompactLowIterNsJitter(
	benchName, unit string,
	baseRes, candRes *BenchmarkResult,
) bool {
	if benchName != "Benchmark_ArenaRadixCache_Compact" || unit != UnitNsPerOp {
		return false
	}
	return baseRes.Iterations < 100 || candRes.Iterations < 100
}

func largeScaleDeletePrefixMinDelta(
	benchName, unit string,
	baseRes, candRes *BenchmarkResult,
) float64 {
	if !strings.HasPrefix(benchName, "Benchmark_LargeScale_DeletePrefix_100K/") {
		return 0
	}
	if baseRes.Iterations >= 100 && candRes.Iterations >= 100 {
		return 0
	}
	switch benchName {
	case "Benchmark_LargeScale_DeletePrefix_100K/MapCache":
		return mapLargeScaleDeletePrefixMinDelta(unit, baseRes, candRes)
	case "Benchmark_LargeScale_DeletePrefix_100K/RadixCache":
		if unit == UnitNsPerOp {
			return 500000.0
		}
	case "Benchmark_LargeScale_DeletePrefix_100K/ArenaRadixCache":
		if unit == UnitNsPerOp {
			return 1500000.0
		}
	}
	return 0
}

func mapLargeScaleDeletePrefixMinDelta(unit string, baseRes, candRes *BenchmarkResult) float64 {
	if baseRes.Iterations > 10 && candRes.Iterations > 10 {
		return 0
	}
	switch unit {
	case UnitNsPerOp:
		return 6500000.0
	case UnitBytesPerOp:
		return 256.0
	case UnitAllocsPerOp:
		return 4.0
	default:
		return 0
	}
}

func isWarmupAmortizedZeroAllocBenchmark(name string) bool {
	return strings.HasPrefix(name, "Benchmark_ParallelThroughput_") ||
		strings.HasPrefix(name, "Benchmark_Put_UnitWeight_") ||
		strings.HasPrefix(name, "Benchmark_Put_ArenaRadixCache/") ||
		name == "Benchmark_Put_WithOnEvictValue/ArenaRadixCache" ||
		name == "Benchmark_ArenaRadixCache_PutUnderPressure" ||
		strings.HasPrefix(name, "Benchmark_LargeScale_DeletePrefix_100K/") ||
		strings.HasPrefix(name, "Benchmark_DeletePrefix_") ||
		strings.HasPrefix(name, "Benchmark_Delete_")
}
