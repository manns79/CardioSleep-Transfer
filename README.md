# CardioSleep-Transfer

Improving wearable sleep staging with PSG-scale cardiovascular pretraining.

This repository extends the completed DREAMT wearable sleep-staging work. The
target domain remains DREAMT Empatica E4 data, where epochs are classified into
three PSG-derived classes: Wake, Non-REM, and REM. Larger PSG-scale datasets
such as MESA and SHHS are treated as auxiliary sources for learning
cardiovascular sleep-stage structure, not as replacements for DREAMT.

## Core Design

- Final evaluation is performed only on held-out DREAMT participants.
- DREAMT participants are still present in train and validation so model
  selection remains wearable-domain aware.
- MESA and SHHS use participant-level splits during first-stage pretraining.
- The final model is fine-tuned and selected on DREAMT-only data.
- DREAMT BVP, IBI, and HR are the target cardiovascular signal set.
- MESA/SHHS ECG-derived RR or IBI, heart rate, and pleth/pulse channels are
  harmonized into a cardiovascular-compatible representation.
- Movement can be included as an optional low-cost signal, but it is not the
  central transfer mechanism.

## Recommended DREAMT Split

The default split is participant-level:

- DREAMT train: 60 participants
- DREAMT validation: 20 participants
- DREAMT test: 20 participants

The test split should be frozen before model development begins.

## Modeling Plan

The starting model family carries over from the prior project:

- MSResCNN-style cardiovascular encoder
- MLP fusion block for tabular or derived features
- 61-epoch TCN sequence head
- Transition regularization

The intended training recipe is:

1. Pretrain with source-balanced DREAMT/MESA/SHHS batches.
2. Track domain-aware validation, with DREAMT validation as the model-selection
   anchor.
3. Fine-tune the selected model using DREAMT train only.
4. Select final checkpoint on DREAMT validation macro F1.
5. Evaluate once on the frozen DREAMT test participants.

## Primary Metrics

- Macro F1, used as the primary model-selection metric.
- Per-class precision, recall, and F1.
- Participant-level macro F1 distribution.
- Macro F1 near and away from transition boundaries.
- Predicted vs. true transition matrices.
- REM duration error and total sleep time error.

## Repository Layout

```text
cardiosleep-transfer/
  data/
    raw/
    interim/
    processed/
  notebooks/
  src/
    datasets/
    signals/
  tests/
  results/
```

Raw datasets are intentionally not tracked by Git. See `data/README.md` for the
expected local layout.

## Quick Start

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The code is currently a research scaffold: it defines the shared schemas,
splitting rules, source sampling, cardiovascular harmonization helpers, model
configuration, and evaluation utilities that later notebooks and training jobs
should reuse.
