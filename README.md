# CSCC Speech Separation Reproduction

This directory contains the code used for the paper's matched DPRNN/SRSSN
experiments on 8 kHz two-speaker LibriMix.

## Paper Systems

- `baseline`: compact DPRNN-TasNet reference.
- `srssn`: reproduced coarse-to-fine SRSSN baseline.
- `srssn_ecsi` with `--srssn-ecsi-control-mode cscc`: cross-speaker
  competition calibration (CSCC).
- `srssn` with `--srssn-tailft-enable`: Tail-Only Adaptation control.
- `srssn_ecsi` with `--srssn-ecsi-control-mode self_calibration`:
  parameter-matched speaker-wise SelfCal control. SelfCal shares one module
  across speakers and never reads another speaker's latent representation.

CSCC remains the default for old and new `srssn_ecsi` checkpoints. Old
checkpoints without a control-mode field therefore load as CSCC.

## Layout

```text
common.py                  model construction and checkpoint compatibility
train_librimix.py          training, freezing, and partial adaptation
evaluate_librimix.py       full-test metrics, ablations, and exports
benchmark_fixed8s.py       fixed-duration latency benchmark
srssn/                     DPRNN, SRSSN, CSCC/SelfCal, losses, and metrics
tools/paired_s39_significance.py
scripts/paper/             paper experiment launchers
tests/                     paper-path regression tests
```

## Data

The reported setting is Libri2Mix, 8 kHz, two speakers, `min`, using
`mix_clean` or `mix_both`. A standard tree contains:

```text
Libri2Mix/wav8k/min/{train-100,dev,test}/{mix_clean,mix_both,s1,s2}
```

## Reproduction

The launchers use environment variables so paths remain machine-independent:

```bash
export LIBRIMIX_ROOT=/path/to/LM2Mix
export SRSSN_CHECKPOINT=/path/to/srssn_dprnn_librimix.pt
export OUTPUT_DIR=/path/to/run
export SEED=3407

bash scripts/paper/train_cscc_partial.sh
bash scripts/paper/train_tail_only.sh
bash scripts/paper/train_selfcal_parammatch.sh
```

For a full-test evaluation:

```bash
export CHECKPOINT=/path/to/checkpoint.pt
export OUTPUT_DIR=/path/to/evaluation
bash scripts/paper/evaluate_full_test.sh
```

`evaluate_librimix.py --metric-set core` reports only SI-SNRi, SI-SDRi,
parameter count, memory, and latency. Per-utterance paired statistics are
computed with:

```bash
python tools/paired_s39_significance.py \
  --baseline-csv baseline/utterance_metrics.csv \
  --proposed-csv cscc/utterance_metrics.csv \
  --baseline-name SRSSN --proposed-name CSCC-Partial \
  --stage final --metric SI-SNRi --n-bootstrap 10000 \
  --seed 1234 --out-dir paired_stats
```

## Verification

```bash
python -m py_compile common.py train_librimix.py evaluate_librimix.py \
  srssn/model.py srssn/ecsi.py
pytest -q tests
```

Training and full-test evaluation are intentionally not run as part of source
cleanup.
