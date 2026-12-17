---
inclusion: fileMatch
fileMatchPattern: "{classifier/**,dataset_creation/**,preprocess/**}"
---

# Data Contracts Between Stages

These formats are the interface between stages. A change to any of them must be made in every stage that reads or writes the format.

## Stage 2 output: preprocessed pulse CSVs

Written by `preprocess/pipeline.py` to `config.OUTPUT_DIR`, mirroring the folder structure of `config.INPUT_DIR`.

- One CSV per input file (WAV or ZC), named `<full file name>.csv` (for example `recording.wav.csv` or `H9140021.26#.csv`), in the matching class subfolder. The full name keeps files that share a stem apart.
- Files that fail and files with zero pulses are not written. They are listed in `config.PREPROCESS_FAILED_FILES_PATH` (`file`, `error`) and `config.PREPROCESS_NO_PULSE_FILES_PATH` (`file`).
- One row per pulse point. Columns include `time_us`, `freq_hz`, `amplitude`, `pulse_id`, `status`, `slope`, `position`.
- The columns in `config.NORMALIZATION_COLUMNS` are already z-score normalized using `preprocess/normalization_stats.json`. Do not normalize them again.
- `pulse_id` identifies each pulse within a file. Values greater than 0 are real pulses.
- Rejection counts per class are written to `config.PULSE_FILTERED_REJECTION_FILE`. `dataset_creation/build_shards.py` writes the same file, in the same format, to the same path. Whichever script runs last overwrites it. Columns: `class`, `total_pulses`, `accepted`, `rejected`, `rejected_fmin`, `rejected_fmax`, `rejected_fc`, `rejected_duration`. A pulse can fail more than one filter, so the `rejected_*` columns can add up to more than `rejected`.

## Stage 3 output: NumPy shards

Written by `dataset_creation/build_shards.py` to `config.SHARD_PARENT_DIR`.

Layout:

```
SHARD_PARENT_DIR/
  class_mapping.json          class name -> integer label (persistent across runs)
  metadata.jsonl              one JSON line per sample, in shard order
  manifest.jsonl              one JSON line per completed shard (resume source of truth)
  train/
    train_000000_features.npy
    train_000000_offsets.npy
    train_000000_labels.npy
    ...
  validation/                 only created when config.VAL_RATIO > 0
```

Array contents for one shard:

- `features`: float32, shape `(total_time_steps, n_features)`. All samples in the shard are concatenated along the first axis. `n_features` is `len(config.NORMALIZATION_COLUMNS)`, and the columns are in the order of that list.
- `offsets`: int64, shape `(num_samples + 1,)`. Sample `i` is `features[offsets[i]:offsets[i+1]]`. The first value is 0.
- `labels`: int64, shape `(num_samples,)`. Integer class label for each sample.

Sample length varies per pulse. Each sample is resampled onto a fixed time grid (`config.PCHIP_TIME_INTERVAL`, in microseconds), so its length depends on pulse duration. Any model must handle variable-length sequences, for example with padding plus a mask or with packed sequences.

`metadata.jsonl` fields per sample: `split`, `wav_path` (relative to `INPUT_DIR`, POSIX style), `pulse_id`, `label`, `num_time_steps`, `shard`, `sample_index`. Use `wav_path` to trace a sample back to its recording. The field name is kept for compatibility with existing shards. It holds the path of any input file, WAV or ZC.

`build_shards.py` also writes `config.SHARD_FAILED_FILES_PATH` (`file`, `error`) and `config.SHARD_NO_PULSE_FILES_PATH` (`file`) at the end of each run. They list files from both splits.

## Stage 4 output: checkpoint

`best_model.pt`, written by `classifier/train.py` to its run folder. It's a dict saved with `torch.save`:

- `model_state`: `PulseLSTM` state dict from the best epoch
- `model_args`: constructor kwargs; rebuild with `PulseLSTM(**model_args)`
- `feature_columns`: `FEATURE_COLUMNS` used for training
- `max_sequence_length`: `MAX_SEQUENCE_LENGTH` used for training
- `class_mapping`: class name to label index, from the training shard dir
- `epoch`: 1-based epoch of the saved model
- `val_loss`: validation loss of that epoch

## Stage 4 output: per-epoch checkpoint

`epochs/epoch_XXX.pt` in the run folder, written by `classifier/train.py` when `SAVE_EVERY_EPOCH` is true and read when `RESUME_FROM` is set. It's a dict saved with `torch.save`. It has the same keys as `best_model.pt` (`model_state` is the state at the end of that epoch, not the best epoch), plus:

- `optimizer_state`: AdamW state dict, including the current learning rate
- `scheduler_state`: `ReduceLROnPlateau` state dict, or `None` when `LR_SCHEDULER` is `"none"`
- `best_loss`: best validation loss so far
- `epochs_without_improvement`: early-stopping counter

## Stage 4 output: duration checkpoint

`train_duration.py` writes `best_model.pt` with the same keys as above, plus `model_type` (`"duration"`). Its `model_args` also holds `time_interval`, `duration_mean` and `duration_std`, so rebuild it with `PulseLSTMDuration(**model_args)`. It has no per-epoch checkpoints. `inference.py` cannot load it, and `inference_duration.py` cannot load a regular checkpoint. The predictions and failed-files CSV formats are the same.

## Stage 4 output: predictions CSV

Written by `classifier/inference.py` to `config.PREDICTIONS_PATH`. There is one row per pulse found in the WAV and ZC files under `config.TEST_DIR`, in sorted file order, then pulse order. Pulses do not go through class-specific filtering. Samples with NaN are dropped. Columns, in order:

1. `file`: full input file path
2. `pulse_id`
3. `ground_truth`: input file parent folder name
4. One column per class, named with the class name, holding the softmax probability (the class columns of a row sum to 1)
5. One `<class>_logit` column per class, holding the raw logit

Both per-class groups are ordered by the checkpoint's label index.

`classifier/validation_inference.py` writes the same format to `config.VAL_PREDICTIONS_PATH` for the validation files listed in `TRAIN_SHARD_DIR/metadata.jsonl`.

## Failed files and no-pulse files CSVs

Every stage that processes a folder writes the same two formats, each even when empty:

- Failed files: columns `file` (full path) and `error` (exception type and message). A failed file could not be read or processed. For ZC files, a bad header gives `ZCFileError`.
- No-pulse files: column `file` (full path). The file was read, but zero pulses survived.

Paths in `config.py`:

| Script | Failed files | No-pulse files |
|---|---|---|
| `preprocess/pipeline.py` | `PREPROCESS_FAILED_FILES_PATH` | `PREPROCESS_NO_PULSE_FILES_PATH` |
| `preprocess/get_normalization_stats.py` | `STATS_FAILED_FILES_PATH` | `STATS_NO_PULSE_FILES_PATH` |
| `dataset_creation/build_shards.py` | `SHARD_FAILED_FILES_PATH` | `SHARD_NO_PULSE_FILES_PATH` |
| `classifier/inference.py` | `FAILED_FILES_PATH` | `NO_PULSE_FILES_PATH` |
| `classifier/validation_inference.py` | `VAL_FAILED_FILES_PATH` | `VAL_NO_PULSE_FILES_PATH` |

Files where class filtering removes every pulse are not listed. They appear in the rejection summary.

## Input points (stage 1 output)

WAV and ZC files both produce a DataFrame with `time_us`, `freq_hz` and `amplitude` before pulse detection. `amplitude` is NaN for ZC files.

## Normalization statistics

`preprocess/normalization_stats.json` holds the mean, standard deviation and count for each feature. It needs an entry for every column in `config.NORMALIZATION_COLUMNS`. It can hold extra entries, which are ignored. Keep the stats file and that list in sync.

`classifier/inference.py` reads this file at run time, and the checkpoint doesn't store the stats. Regenerating the file changes the inputs every existing checkpoint sees. Retrain after regenerating it.

## Changing the feature set

Adding or removing a feature requires all of the following:

1. Update `config.NORMALIZATION_COLUMNS`.
2. Regenerate `normalization_stats.json` with `get_normalization_stats.py`.
3. Rerun `preprocess/pipeline.py` and `build_shards.py` into a new output directory. Existing shards have the old width and are not compatible.
4. Set `FEATURE_COLUMNS` to a subset of the new list and retrain. The model input size follows `len(FEATURE_COLUMNS)`.
