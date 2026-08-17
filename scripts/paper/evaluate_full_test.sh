#!/usr/bin/env bash
set -euo pipefail

: "${LIBRIMIX_ROOT:?Set LIBRIMIX_ROOT}"
: "${CHECKPOINT:?Set CHECKPOINT}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR}"
MIX_TYPE="${MIX_TYPE:-mix_clean}"

python -u evaluate_librimix.py \
  --checkpoint "$CHECKPOINT" \
  --librimix-root "$LIBRIMIX_ROOT" \
  --sample-rate 8000 --mode min --subset test --mix-type "$MIX_TYPE" \
  --max-batches 0 --benchmark-batches 100 --warmup-batches 20 \
  --deployment-final-only --metric-set core \
  --export-utterance-metrics --export-dir "$OUTPUT_DIR" --device cuda
