# Block-Preconditioned Accelerated Proximal Optimization for Structured Sparse Classification

**COMP6704: Advanced Topics in Optimization | Individual Assignment | PolyU, Fall 2026**

This repository accompanies the course report of the same title. The study investigates how block preconditioning and objective-based momentum restart affect the numerical solution of sparse-group regularized logistic regression. It compares six optimization algorithms under a common objective and stopping criterion, with particular attention to conditioning, convergence, computational cost and sparsity.

## Main method

The objective consists of a class-weighted logistic loss, an L1 penalty and a group L2 penalty. The intercept is unregularized. The proposed BP-FISTA variant uses a fixed, group-scalar metric constructed from a global Hessian upper bound. A global scaling factor accounts for cross-group curvature and ensures that the metric majorizes the smooth loss. The method combines an exact metric proximal step with accelerated updates and objective-based restart.

The six implementations are PGM, FISTA, Restart-FISTA, BP-FISTA without restart, BP-FISTA, and ADMM. The comparison isolates the effects of preconditioning and restart. All solvers use the same objective, initialization, class weights and relative Euclidean proximal-gradient residual for termination. Details of the objective, proximal map, global majorization, dual certificate and theoretical assumptions are given in [the method notes](docs/method_derivation.md).

## Experimental design

| Study | Settings | Solver runs |
| --- | --- | ---: |
| Conditioning | Between-group and within-group covariance conditions of 10, 100 and 1,000; three seeds (123–125); 1,600 samples and 60 features | 108 |
| Scalability | (1,000, 30), (5,000, 100), and (20,000, 300) sample-feature pairs | 18 |
| Regularization sensitivity | Three mixing weights and four penalty fractions; synthetic validation set | 12 |
| Real-data benchmark | Wisconsin Diagnostic Breast Cancer dataset; five stratified test folds | 30 |
| **Total** | | **168** |

The synthetic data are generated with controlled covariance structures and sparse logistic labels. The real-data benchmark uses the 569 observations and 30 features distributed with scikit-learn, grouped according to their mean, standard error and worst-value feature categories. Scaling is fitted on training data only. Synthetic features are not standardized, in order to preserve the controlled covariance manipulation.

The primary stopping tolerance is `1e-6`, with a maximum of 1,500 outer iterations. An additional threshold of `1e-4` is evaluated from the saved trajectories. A Fenchel dual certificate supplies a numerical lower bound on the optimal objective value. Results for all runs, including those that reach the iteration cap, are included.

## Selected results

Of the 168 solver runs, 160 met the primary stopping tolerance. The eight capped runs were produced by PGM.

Median outer iterations across three seeds in the between-group conditioning experiment:

| Method | Condition 10 | Condition 100 | Condition 1,000 |
| --- | ---: | ---: | ---: |
| PGM | 222 | 1,052 | 1,500* |
| FISTA | 199 | 483 | 614 |
| Restart-FISTA | 52 | 122 | 239 |
| BP-FISTA without restart | 59 | 45 | 39 |
| ADMM | 70 | 106 | 163 |
| **BP-FISTA** | **21** | **19** | **17** |

*The iteration cap is not evidence of convergence.*

![Convergence and conditioning experiments](results/benchmarks/figures/01_condition_convergence.png)

On the largest synthetic problem (20,000 samples and 300 features), BP-FISTA reached tolerance in 18 iterations and 0.236 seconds, compared with 925 iterations and 10.548 seconds for PGM. These timings are single-run, single-thread CPU measurements. All six methods reached tolerance with closely matching objective values on this problem.

The benefit of block scaling is most evident when poor conditioning arises between groups. It is limited when the ill-conditioning is primarily within groups. On the standardized Wisconsin data, BP-FISTA and Restart-FISTA have similar convergence costs. The five methods that converged in all diagnostic folds attained matching classification scores at the reported precision. These observations delimit the applicable conditions of the method rather than establish universal superiority.

The full results and interpretation are available in [the experimental summary](docs/results_overview.md).

## Reproduction

The experiments require no GPU or external data download. The reference run used Python 3.13.5 on Linux with a single BLAS thread. The package versions are listed in `requirements-tested.txt`; `requirements.txt` provides compatible dependency ranges. Python 3.13 with the pinned dependencies is recommended for reproducing the recorded environment.

### 1. Installation

```bash
git clone https://github.com/polyu-sun0130/sparse_op.git
cd sparse_op
python -m pip install -r requirements.txt
```

For the exact recorded package versions, use `python -m pip install -r requirements-tested.txt` in a Python 3.13 environment.

### 2. Unit tests

```bash
python -m unittest discover -s tests -v
```

The archived test log records six passing tests, covering gradients, global majorization, proximal optimality, regularization thresholds, solver agreement and the data-adapter checks.

### 3. Reproduce the complete benchmark

On Linux, macOS, WSL or Git Bash:

```bash
bash run_benchmarks.sh
```

This runs the tests, all 168 benchmark solves, and the plotting script. A new timestamped output directory is created to preserve the archived results.

On Windows PowerShell, or on any platform with Python available, the equivalent benchmark and plot commands are:

```bash
python -m experiments.run_benchmarks --out results/reproduction --threads 1
python -m experiments.plot_results --input results/reproduction
```

The destination must not contain an existing `summary.csv`. Select a new output directory for repeated runs.

For a reduced smoke experiment:

```bash
python -m experiments.run_benchmarks --out results/smoke --quick --threads 1
python -m experiments.plot_results --input results/smoke
```

The smoke configuration uses fewer cases and does not reproduce the full 168-run report.

### 4. Regenerate figures without solving again

```bash
python -m experiments.plot_results --input results/benchmarks
```

The numerical records in `results/benchmarks` are supplied with the repository. Floating-point results and runtimes may vary with hardware, BLAS and package versions. Runtime includes solver-specific metric construction and monitoring but excludes common problem construction, final dual certification, plotting and file I/O.

## Repository structure

```text
sparseopt/                 Objective, proximal operators, solvers and datasets
experiments/               Benchmark, optional PhysioNet and plotting entry points
tests/                     Numerical and data-adapter tests
results/benchmarks/        Archived numerical records and figures
results/*.log              Archived execution and test logs
docs/                      Method derivation and result interpretation
run_benchmarks.sh          Full benchmark reproduction
run_physionet.sh           Optional wearable-data experiment
requirements.txt           Dependency ranges
requirements-tested.txt    Reference environment
SHA256SUMS.json            File integrity manifest
```

The main result files are:

| File under `results/benchmarks/` | Contents |
| --- | --- |
| `summary.csv` | Per-run objective, residual, convergence flag, iterations, runtime, sparsity and applicable classification metrics |
| `history.csv.gz` | Per-iteration objective, residual, time and diagnostic information |
| `coefficients.csv` | Optimized parameters and intercepts |
| `aggregate.csv` | Grouped summaries |
| `time_to_tolerance.csv` | First recorded tolerance crossings; missing entries indicate that the threshold was not reached |
| `settings.json` | Run configuration and software versions |
| `figures/` | Eight figures in PNG, PDF and SVG formats |

## Optional extension: multimodal wearable data

A separate adapter is provided for subject-grouped evaluation on preprocessed PhysioNet Verified29 data. It constructs PPG, EDA and ACC features and their personal-reference differences, uses the designated resting enrollment, and fits feature scaling only on training evaluation rows. The adapter checks disjoint subjects, row assignments, reference selection and the specified rest-window embargo.

The source sensor windows and split files are not included. The adapter has been tested with a synthetic fixture, but it has not been evaluated on genuine PhysioNet data in this release. The reported Wisconsin results are a diagnostic classification benchmark, not evidence of stress detection performance.

To run this optional extension, supply an independently available canonical NPZ and the corresponding five-fold split directory:

```bash
python -m experiments.run_physionet --data /path/to/windows_verified29.npz --splits /path/to/splits --out results/physionet
python -m experiments.plot_results --input results/physionet
```

The canonical input requires `subject`, `condition`, `recording_id`, `start_utc`, `ppg`, `eda`, and `acc`. The expected signal shapes are N × 1920, N × 120, and N × 960 × 3, respectively. The split directory must contain `fold_1.json` through `fold_5.json`, with subject lists and reference/evaluation indices (`tr_ref`, `tr_eval`, `va_ref`, `va_eval`, `te_ref`, `te_eval`). The protocol uses 29 subjects, eight earliest-rest reference windows per subject and a 30-second embargo for rest evaluation windows. The default penalty settings are fixed; `--tune` enables validation-only selection shared across all solvers. Raw annotation and preprocessing verification are outside the scope of the adapter.

## References and data source

- Beck, A. and Teboulle, M. (2009). A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems. *SIAM Journal on Imaging Sciences*, 2(1), 183–202. [DOI](https://doi.org/10.1137/080716542).
- Simon, N., Friedman, J., Hastie, T. and Tibshirani, R. (2013). A Sparse-Group Lasso. *Journal of Computational and Graphical Statistics*, 22(2), 231–245. [DOI](https://doi.org/10.1080/10618600.2012.681250).
- Boyd, S. et al. (2011). Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers. *Foundations and Trends in Machine Learning*, 3(1), 1–122. [DOI](https://doi.org/10.1561/2200000016).
- O'Donoghue, B. and Candès, E. (2015). Adaptive Restart for Accelerated Gradient Schemes. *Foundations of Computational Mathematics*, 15, 715–732. [DOI](https://doi.org/10.1007/s10208-013-9150-3).
- Wisconsin Diagnostic Breast Cancer dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic); [scikit-learn data loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).

## Academic use

This repository is the supporting code and numerical record for the individual course report. The study evaluates a combination of established optimization techniques, rather than claiming the invention of FISTA, preconditioning or restart. AI assistance was used in preparing the implementation and documentation. The report and repository should be read together for the experimental assumptions, limitations and interpretation.
