#!/usr/bin/env bash
# Optional experiment: read supplied canonical data and create a separate output directory.
set -euo pipefail
cd "$(dirname "$0")"
: "${DATA:?Set DATA to the canonical Verified29 NPZ file}"
: "${SPLITS:?Set SPLITS to the original five-fold split directory}"
OUT="${OUT:-results/physionet_$(date +%Y%m%d_%H%M%S)}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.run_physionet --data "$DATA" --splits "$SPLITS" --out "$OUT" "$@"
python -m experiments.plot_results --input "$OUT"
echo "Results: $OUT"
