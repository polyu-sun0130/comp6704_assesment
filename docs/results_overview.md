# Executed results overview

This document summarizes the recorded numerical experiments in `results/benchmarks/summary.csv`. The synthetic experiments use controlled data generation. The diagnostic benchmark uses real, non-wearable data. PhysioNet evaluation is outside the completed experiments in this release.

## Execution audit

- Total runs: 168. Converged: 160; capped: 8. All capped runs belong to PGM.
- Maximum best-primal minus best-dual reference certificate gap across cases: 8.907e-07. Maximum absolute dual balance error: 1.697e-15. Maximum recorded group feasibility violation: 0.000e+00.
- Common tolerance: 1e-6, maximum 1,500 outer iterations.
- Runtime: single-threaded CPU (AMD EPYC 9V74 virtualized environment), one timing per run; not a GPU benchmark.

## Conditioning: median iterations over three seeds

| Mode | Population condition | PGM | FISTA | R-FISTA | BP no restart | BP-FISTA | ADMM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| between | 10 | 222 | 199 | 52 | 59 | 21 | 70 |
| between | 100 | 1052 | 483 | 122 | 45 | 19 | 106 |
| between | 1000 | 1500 (cap) | 614 | 239 | 39 | 17 | 163 |
| within | 10 | 214 | 178 | 61 | 168 | 55 | 81 |
| within | 100 | 752 | 460 | 129 | 467 | 133 | 144 |
| within | 1000 | 1209 | 657 | 172 | 641 | 168 | 159 |

A cap indicates failure to reach tolerance; it is not an iteration-to-convergence result. At between-block condition 1000, BP-FISTA reached tolerance in a median of 17 iterations, versus 239 for restart-only FISTA and 614 for FISTA. At within-block condition 1000, it took 168 vs 172 for restart-only FISTA; ADMM took 159 outer iterations, with internal L-BFGS work. At within-block condition 100, BP-FISTA took 133 vs 129 for restart-only FISTA. This is the negative control: group-scalar scaling targets between-group conditioning rather than within-group anisotropy.

## Empirical condition numbers of the global Hessian upper bound

| Mode | Population condition | Original bound | Preconditioned bound |
| --- | --- | --- | --- |
| between | 10 | 14.67 | 2.13 |
| between | 100 | 143.49 | 2.13 |
| between | 1000 | 1425.81 | 2.13 |
| within | 10 | 13.53 | 13.63 |
| within | 100 | 131.85 | 132.49 |
| within | 1000 | 1306.35 | 1321.77 |

The quantities above are condition numbers of the global Hessian **bound**, not necessarily the Hessian at the optimum.

## Largest synthetic scale (20,000 samples, 300 features; one seed)

| Solver | Iterations | Seconds | Final objective | Relative KKT |
| --- | --- | --- | --- | --- |
| PGM | 925 | 10.548 | 0.51067529 | 9.99e-07 |
| FISTA | 376 | 4.061 | 0.51067529 | 7.73e-07 |
| Restart-FISTA | 111 | 1.291 | 0.51067529 | 9.84e-07 |
| BP-FISTA-no-restart | 46 | 0.536 | 0.51067529 | 3.15e-07 |
| BP-FISTA | 18 | 0.236 | 0.51067529 | 6.20e-07 |
| ADMM | 98 | 7.448 | 0.51067529 | 9.42e-07 |

All six solvers reached the threshold, and their final objectives agree closely. The measured solver-time speedup over PGM is approximately 44.7x for this single problem and measurement, not a universal speedup.

## Regularization sensitivity

At alpha=0.5, increasing lambda/lambda_max from 0.01 to 0.20 reduced retained features from 56 to 9, while validation macro-F1 decreased from 0.765 to 0.702. These are validation scores on synthetic logistic samples, not real stress classification. See Figure 06 for all twelve settings.

## Real diagnostic data (five test folds, mean)

| Solver | Iterations | Seconds | Macro-F1 | AUROC | Converged folds |
| --- | --- | --- | --- | --- | --- |
| PGM | 1500.0 | 0.1407 | 0.9717 | 0.9930 | 0/5 |
| FISTA | 973.6 | 0.0949 | 0.9698 | 0.9927 | 5/5 |
| Restart-FISTA | 284.4 | 0.0254 | 0.9698 | 0.9927 | 5/5 |
| BP-FISTA-no-restart | 1025.6 | 0.0908 | 0.9698 | 0.9927 | 5/5 |
| BP-FISTA | 288.8 | 0.0273 | 0.9698 | 0.9927 | 5/5 |
| ADMM | 270.4 | 0.1685 | 0.9698 | 0.9927 | 5/5 |

The five converged methods give the same fold-level classification scores at the reported precision. PGM was capped in every fold; its slightly different scores must not be interpreted as superior optimization. BP-FISTA and restart-only FISTA have nearly identical convergence costs, with no clear block-metric benefit after real-data standardization. This is a general numerical optimization benchmark, not wearable stress evidence.

## Optional extension

The `run_physionet.sh` entry point supports a separate wearable-data evaluation if the canonical Verified29 data and split files are available. The current results do not include genuine PhysioNet measurements or stress classification scores.
