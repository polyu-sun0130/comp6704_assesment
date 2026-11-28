#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-results/reproduction_$(date +%Y%m%d_%H%M%S)}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m experiments.run_benchmarks --out "$OUT" "$@"
python -m experiments.plot_results --input "$OUT"
