# Limitations and Threats to Validity

## 1. Synthetic data

The database and queries are synthetic, generated from normalized random vectors with Gaussian perturbations. Real embedding distributions may have different neighborhood structure, anisotropy, clustering, and score distributions.

Consequently, the measured crossover behavior may change substantially on real datasets.

## 2. Synthetic filter workload

The benchmark uses uniformly random fixed-size masks. It does not model realistic metadata distributions, correlated predicates, category-conditioned filtering, or skewed filter selectivity.

The dataset includes metadata categories, but the benchmark masks are not constructed from those categories.

## 3. Query-source inclusion differs across workloads

The original selectivity levels explicitly include each query's source vector in its mask. The intermediate selectivity levels do not.

This difference is part of the recorded workload provenance and may affect result difficulty. Comparisons across all nine levels should account for it.

## 4. Candidate-first configuration

The FAISS index uses IVF-Flat with `nlist=100` and `nprobe=100`. All IVF lists are probed. Therefore, this study does not demonstrate gains from reducing the number of probed lists.

Candidate-first retrieval is also constrained by a fixed global candidate budget of 500. Different candidate budgets and index configurations may change recall, completeness, and latency.

## 5. Threshold selection and generalization

The adaptive threshold of 0.275 lies between the tested 25% and 30% selectivity levels. It is a provisional threshold selected and evaluated on the same workload.

There is no independent held-out workload validating this threshold. A stronger evaluation would tune the policy on training workloads and evaluate it on unseen queries, masks, datasets, and selectivity distributions.

## 6. Hardware scope

The benchmark was run in a Google Colab Linux runtime with two logical CPUs. FAISS and BLAS were configured to use one thread.

The runtime reported a generic x86_64 processor description rather than a verified physical CPU model. No multi-hardware comparison was conducted.

The current evidence therefore does not establish hardware-aware adaptation or portability across CPU architectures, accelerators, or memory systems.

## 7. Timing uncertainty

The benchmark used interleaved paired measurements and query-level bootstrap confidence intervals. The bootstrap resampled query IDs conditional on the observed runtime.

It does not quantify variation across independent runtime sessions, machine allocations, thermal states, or system load conditions.

Very small latency differences may be within practical measurement noise.

## 8. Scope of quality guarantees

The exact search path returns exact filtered top-k results. Candidate-first retrieval can miss exact neighbors even when it returns at least 10 eligible candidates.

The adaptive fallback is triggered only when candidate-first retrieval returns fewer than k eligible results. It ensures completeness under the stated eligibility assumption, but it does not independently guarantee exact recall in every candidate-first case.

## 9. Future work

Useful next experiments include:

1. Evaluate real embedding datasets and realistic metadata filters.
2. Compare category-conditioned, correlated, and skewed filters.
3. Evaluate multiple candidate budgets and IVF configurations.
4. Tune the threshold on separate workloads and test on held-out workloads.
5. Repeat experiments across independent runtime sessions.
6. Compare multiple CPU and accelerator configurations.
7. Measure memory use, index build cost, and throughput under concurrent queries.
8. Investigate policies that account for candidate budget, filter cardinality, and measured hardware characteristics.
