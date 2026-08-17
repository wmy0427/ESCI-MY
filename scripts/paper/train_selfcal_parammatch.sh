#!/usr/bin/env bash
set -euo pipefail

: "${LIBRIMIX_ROOT:?Set LIBRIMIX_ROOT}"
: "${SRSSN_CHECKPOINT:?Set SRSSN_CHECKPOINT}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR}"
SEED="${SEED:-3407}"
MIX_TYPE="${MIX_TYPE:-mix_clean}"

python -u train_librimix.py \
  --librimix-root "$LIBRIMIX_ROOT" \
  --sample-rate 8000 --mode min --mix-type "$MIX_TYPE" \
  --train-subset train-100 --valid-subset dev \
  --model srssn_ecsi --backbone dprnn --num-speakers 2 \
  --coarse-channels 256 --coarse-kernel-size 16 --coarse-stride 8 \
  --bottleneck-channels 64 --hidden-channels 128 \
  --chunk-size 100 --num-blocks 3 --nhead 4 \
  --init-checkpoint "$SRSSN_CHECKPOINT" \
  --srssn-ecsi-control-mode self_calibration \
  --srssn-selfcal-target-params 195524 \
  --srssn-selfcal-param-tolerance 0.03 \
  --srssn-ecsi-insert-position before_refine \
  --srssn-ecsi-freeze-srssn --srssn-ecsi-lr 1e-4 \
  --srssn-ecsi-unfreeze-refine-tail-epoch 5 \
  --srssn-ecsi-unfreeze-refine-tail-blocks 1 \
  --srssn-ecsi-refine-tail-lr 1e-5 \
  --segment-seconds 1.0 --batch-size 1 --accum-steps 4 \
  --epochs 24 --lr 1e-4 --seed "$SEED" --amp --checkpoint-blocks \
  --coarse-loss-weight 1.0 --refine-loss-weight 1.0 \
  --output-dir "$OUTPUT_DIR"
