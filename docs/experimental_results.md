# Experimental Results

## 1. Summary

The adaptive policy achieved Recall@10 of 1.0 and a 0% incomplete-query rate at all nine tested selectivity levels.

At low selectivity, exact filter-first search was faster. At higher selectivity, candidate-first retrieval was generally faster. The adaptive policy selected the corresponding strategy using a threshold of 0.275.

The threshold is provisional and was evaluated on the same workload used to report these results. It should not be interpreted as a validated universal crossover point.

## 2. Final consolidated results

| Selectivity | Adaptive latency (ms) | Recall@10 | Incomplete (%) | Fallback (%) | Exact latency (ms) | Candidate-first latency (ms) | Speedup vs Exact (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | 0.1461 | 1.000 | 0 | 0 | 0.1451 | 1.6869 | -0.69 |
| 5% | 0.5194 | 1.000 | 0 | 0 | 0.5137 | 1.8105 | -1.11 |
| 10% | 0.8903 | 1.000 | 0 | 0 | 0.8854 | 1.9391 | -0.55 |
| 25% | 1.6906 | 1.000 | 0 | 0 | 1.6870 | 2.2816 | -0.21 |
| 30% | 2.0205 | 1.000 | 0 | 0 | 2.7036 | 2.0262 | 25.27 |
| 35% | 1.8913 | 1.000 | 0 | 0 | 2.8521 | 1.8853 | 33.69 |
| 40% | 1.8625 | 1.000 | 0 | 0 | 3.1613 | 1.8482 | 41.08 |
| 45% | 1.8824 | 1.000 | 0 | 0 | 3.5239 | 1.8867 | 46.58 |
| 50% | 1.8841 | 1.000 | 0 | 0 | 3.8455 | 1.8796 | 51.01 |

Negative speedup means the adaptive policy was slightly slower than Always Exact at that selectivity.

## 3. Main observations

### Low selectivity

At 1%, 5%, 10%, and 25% selectivity, exact filter-first search was the selected strategy. Adaptive latency was close to exact-search latency, with small additional policy overhead.

### Higher selectivity

At 30% through 50% selectivity, candidate-first retrieval was selected. Relative to Always Exact, the measured adaptive latency reductions were approximately:

- 30% selectivity: 25.27%.
- 35% selectivity: 33.69%.
- 40% selectivity: 41.08%.
- 45% selectivity: 46.58%.
- 50% selectivity: 51.01%.

These are results from this dataset, workload, index configuration, and runtime. They should not be generalized beyond the tested conditions.

### Result quality and completeness

The adaptive policy recorded Recall@10 = 1.0, incomplete-query rate = 0%, and fallback rate = 0% at all nine tested selectivity levels.

This does not establish that candidate-first retrieval is generally exact. At 1% selectivity, Always Candidate-First had Recall@10 of approximately 0.579 and an incomplete-query rate of 96%. The adaptive policy avoided this low-selectivity failure by choosing exact search.

## 4. Paired overhead analysis

The paired comparison against the selected fixed baseline found that eight of the nine 95% query-bootstrap confidence intervals included zero. The 40% selectivity interval excluded zero.

The intervals were calculated by resampling query IDs and are conditional on the measured runtime. Small latency differences should therefore be interpreted cautiously.

## 5. Figures

The final benchmark figures are stored in `results/figures/`:

- `latency_vs_selectivity.png`
- `recall_vs_selectivity.png`
- `speedup_vs_exact.png`
- `adaptive_policy_overhead.png`

Exploratory figures are kept separately in `results/figures/exploratory/`.

## 6. Interpretation

The results support the feasibility of a simple selectivity-aware execution policy for this synthetic workload. They show that the best fixed execution strategy changes across the tested selectivity range.

They do not yet demonstrate a general-purpose hardware-aware search algorithm, a learned policy, or robust performance across hardware platforms.
