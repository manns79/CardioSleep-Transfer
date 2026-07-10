# Data Layout

Place source data under `data/raw/` using this layout:

```text
data/raw/
  dreamt/
  mesa/
  shhs/
```

Derived artifacts should be written under:

```text
data/interim/
  manifests/
  epoch_indices/
  splits/
data/processed/
  harmonized/
  features/
  embeddings/
```

Do not commit raw PSG or wearable data. Commit only small metadata fixtures,
schema examples, and reproducible code.

The harmonized epoch schema is:

- `dataset_id`
- `participant_id`
- `recording_id`
- `epoch_id`
- `start_time`
- `end_time`
- `mapped_label`
- `split`
- `available_signals`
- `source_metadata`
