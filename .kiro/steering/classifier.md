---
inclusion: fileMatch
fileMatchPattern: "classifier/**"
---

# Stage 4: Classifier

Folder: `classifier/`. An LSTM that labels each pulse with a class. All settings are in the "Stage 4: Classifier" section of `config.py`.

## Modules

| File | Contents |
|---|---|
| `dataset.py` | `HEAD_METRIC_CHOICES`, `read_manifest`, `check_ram`, `check_head_metrics`, `load_split`, `PulseDataset`, `collate_fn` |
| `model.py` | `PulseLSTM` |
| `train.py` | Entry point: `python classifier/train.py` |
| `inference.py` | Entry point: `python classifier/inference.py`. Also defines `run(file_paths, predictions_path, failed_path, no_pulse_path)` |
| `validation_inference.py` | Entry point: `python classifier/validation_inference.py` |

Run all scripts from the project root. `train.py` does not import from the inference scripts, and they don't import from it. `validation_inference.py` reuses `inference.run` and `dataset.read_manifest`. `train.py` uses the rest of `dataset.py`.

## Training

- Reads the `train` and `validation` splits from `config.TRAIN_SHARD_DIR`, which must be built with `VAL_RATIO > 0`.
- `load_split` reads shards listed in `manifest.jsonl` and checks RAM against `psutil` available memory minus `RAM_RESERVE_GB`. It copies `FEATURE_COLUMNS` into one float32 array, truncates samples to `MAX_SEQUENCE_LENGTH`, and loads the raw `HEAD_METRICS` columns of each sample from the shard's `metrics` array. It drops samples with NaN in the features or in the chosen metrics. Feature column indexes come from each manifest entry's `feature_columns`, metric column indexes from its `metric_columns`. All loaded values are raw. Shards without `feature_columns` hold old normalized features and are rejected.
- Normalization: `train.py::column_stats` computes the mean and population std of each `FEATURE_COLUMNS` column over the loaded training split (kept samples, after truncation), and of each `HEAD_METRICS` metric. It works one column at a time in float64 and raises an error if a std is zero or not finite. The values go into `model_args` as `feature_mean`, `feature_std`, `metric_mean` and `metric_std` (the metric keys only when `HEAD_METRICS` is not empty) and are logged. The validation split is never used for them.
- `collate_fn` zero-pads each batch to its longest sample and returns `(x, lengths, metrics, labels)`. `PulseLSTM` packs the batch with `pack_padded_sequence`, so the LSTM skips padding.
- `PulseLSTM` applies, in order: z-scoring of the raw inputs with `feature_mean` and `feature_std`, a unidirectional LSTM, LayerNorm, dropout, masked attention pooling with attention dropout, then one `Linear(hidden + n_metrics, n_classes)` head that gives a logit per class. The classes compete: training uses softmax cross-entropy with the integer label as the target, and the predicted class is the argmax.
- Training loss is `alpha * step_loss + (1 - alpha) * pooled_loss`, where alpha is `TARGET_REPLICATION_ALPHA`. `pooled_loss` is the cross-entropy of the pooled logits. `step_loss` is the cross-entropy at each real time step against the sample's label, masked and divided by each sample's length. With alpha 0, step logits are not computed. Validation and inference use only the pooled output.
- Uses AdamW and shuffles training batches only. Requires CUDA. DataLoaders use `num_workers=0`, because on Windows each worker would copy the in-RAM dataset.
- Progress bars: `run_epoch` shows a `tqdm` bar over the batches of every training pass and every validation pass, labelled `epoch k/NUM_EPOCHS train` or `epoch k/NUM_EPOCHS validation` (the `desc` argument). Each bar shows the running loss and accuracy and clears when the pass ends. The bars go to the terminal only. The epoch lines in `training_log.txt` are unchanged.
- Learning rate schedule, set by `LR_SCHEDULER`:
  - `"none"` keeps `LEARNING_RATE` constant for the whole run.
  - `"plateau"` uses `torch.optim.lr_scheduler.ReduceLROnPlateau` (`make_scheduler` in `train.py`). Once per epoch, after validation, it multiplies the learning rate by `LR_FACTOR` when the validation loss has gone `LR_PATIENCE + 1` epochs in a row without a new best. The rate never goes below `LR_MIN`. "New best" is a strictly lower validation loss, the same test early stopping uses.
  - Early stopping is independent of the schedule. A reduction needs `LR_PATIENCE + 1` stalled epochs and early stopping needs `PATIENCE`, so only about `PATIENCE / (LR_PATIENCE + 1)` reductions fit before training stops. Keep `PATIENCE` well above `LR_PATIENCE + 1` when `"plateau"` is on.
  - AdamW's weight decay is scaled by the learning rate, so decay weakens as the rate drops.
  - The scheduler state is not stored in `best_model.pt`, and inference does not use it. It is stored in the per-epoch checkpoints.
- Seeding (`SEED`): when not `None`, `seed_epoch(seed, epoch, generator)` seeds `random`, NumPy, torch and the training DataLoader's generator with `SEED + epoch`. It runs before the model is built (epoch 0) and at the start of every epoch, and cuDNN is set to deterministic with benchmark off. Because every epoch is reseeded, a run resumed from an epoch checkpoint sees the same shuffle order and dropout masks as the original run. `None` disables seeding.
- Gradient clipping (`GRAD_CLIP_NORM`): when set, `run_epoch` clips the total gradient norm to this value with `clip_grad_norm_` before each optimizer step. `None` disables it.
- Per-epoch checkpoints (`SAVE_EVERY_EPOCH`): when true, `train.py` writes `run_dir/epochs/epoch_XXX.pt` after every epoch, after the scheduler step and the early-stopping bookkeeping. The format is in `data-contracts.md`.
- Resume (`RESUME_FROM`): the path of an `epoch_XXX.pt`. `train.py` raises an error if the checkpoint's `model_args`, `class_mapping` or `head_metrics` differ from the current ones. Otherwise it loads the model and optimizer state, takes `WEIGHT_DECAY` from the current config, and continues from the next epoch with the saved best loss and patience count. If the checkpoint has scheduler state and a scheduler is on, the schedule continues: the reduced learning rate and plateau counters are kept, and `LR_FACTOR`, `LR_PATIENCE` and `LR_MIN` come from the current config. Otherwise the learning rate resets to `LEARNING_RATE` and the scheduler starts fresh. A resume always writes a new run folder. The saved best loss carries over, so the new folder gets a `best_model.pt` only after an epoch beats it. Until then the best model is in the original run's folder.
- After each epoch it logs the epoch line, then either `saved model (val loss X)` or `no improvement for k/PATIENCE epochs`, then `learning rate reduced to X` if the scheduler lowered the rate. It stops early after `PATIENCE` epochs without improvement.
- Output: `CLASSIFIER_OUTPUT_DIR/run_YYYYMMDD_HHMMSS/` containing `training_log.txt`, `best_model.pt` (written once an epoch has the best validation loss), and `epochs/` when `SAVE_EVERY_EPOCH` is on.

## Inference

- Finds WAV and ZC files (`.wav`, `.zc`, names ending in `#`) recursively under `config.TEST_DIR` with `zc.input_files.iter_input_files`. Each file's parent folder name is its `ground_truth`.
- Each file is processed in a worker process (`NUM_WORKERS`): stage 1 (`zc.pipeline.process_file`, including `clean_pulses`), PCHIP resampling, then slope and position features. The raw features and metrics go to the model, which z-scores them with the statistics in the checkpoint.
- Class-specific pulse filtering (`preprocess/filtering.py`) is not applied. No shards or intermediate files are written.
- Uses the checkpoint's `feature_columns`, `head_metrics`, `max_sequence_length`, `model_args`, and `class_mapping`, not the current config. A checkpoint without `head_metrics` runs with no head metrics. A checkpoint without `feature_mean` in `model_args` was trained on old normalized shards, and `run` raises an error for it.
- Each pulse's head metrics come from the `metrics_df` that `process_file` returns, matched by `pulse_id`. A pulse with NaN in its features or in any of the checkpoint's head metrics is dropped and counted in the printed NaN count.
- The class columns in the predictions CSV are the softmax of the logits, so each row's probabilities sum to 1. The `_logit` columns are the raw logits.
- Results stream back in sorted file order with a bounded number of files in flight. The model runs on the CPU, and rows are appended to `PREDICTIONS_PATH` every `BATCH_SIZE` samples. tqdm shows progress per WAV.
- Files that raise an error are written to `FAILED_FILES_PATH` with columns `file` and `error`. A file with no pulses is not a failure; it has no rows and is written to `NO_PULSE_FILES_PATH` (column `file`). A file whose samples were all dropped for NaN is in neither list; the NaN count is printed.
- ZC files have NaN `amplitude`. If the checkpoint's `feature_columns` include `amplitude`, every ZC sample is dropped as NaN.

## Validation inference

- `validation_inference.py` runs the same pipeline as `inference.py` (`inference.run`) on the validation files (WAV or ZC), so its output is directly comparable to the test predictions.
- The file list is the unique `wav_path` values with `split == "validation"` in `TRAIN_SHARD_DIR/metadata.jsonl`, sorted and joined with `config.INPUT_DIR`. `wav_path` is the metadata field name for any input file, WAV or ZC, and holds the full file name. `INPUT_DIR` must still point at the training files.
- Unreadable metadata lines are skipped and counted. The script raises an error if the readable validation lines don't match the manifest's validation sample count.
- `metadata.jsonl` only lists files that kept at least one pulse after class filtering during the shard build. Validation files with no surviving pulses are not included.
- Writes `VAL_PREDICTIONS_PATH`, `VAL_FAILED_FILES_PATH` and `VAL_NO_PULSE_FILES_PATH`, in the same formats as `PREDICTIONS_PATH`, `FAILED_FILES_PATH` and `NO_PULSE_FILES_PATH`.

## Head metrics

`HEAD_METRICS` lists per-pulse stage 1 metrics (`metrics_df` column names) that are z-scored and concatenated to the attention-pooled vector, so the head takes `hidden_size + len(HEAD_METRICS)` inputs. An empty list gives the plain model.

- Allowed names are in `dataset.HEAD_METRIC_CHOICES`. `train.py` calls `check_head_metrics`, which rejects unknown names, repeated names, and `tstart_us` and `tend_us` (positions in the recording, not pulse properties).
- The values are the exact raw metrics from `zc.pipeline.calculate_all_metrics`, stored per sample in the shards. They do not depend on the PCHIP grid or `MAX_SEQUENCE_LENGTH`. A non-empty `HEAD_METRICS` needs shards that have a `metrics` array; `load_split` raises an error for older shards.
- Their statistics are computed by `train.py::column_stats` over the kept training samples (see "Training"). They are stored in `model_args` as `metric_mean` and `metric_std` only when `HEAD_METRICS` is not empty.
- `PulseLSTM` keeps `feature_mean`, `feature_std`, `metric_mean` and `metric_std` as non-persistent buffers, so they are not in the state dict. The model z-scores the raw features and metrics in `forward(x, lengths, metrics)`.
- With `TARGET_REPLICATION_ALPHA > 0`, the metrics are repeated at every time step before the head is applied to each step.
- Training shards only hold pulses inside each class's `fmin`, `fmax`, `fc` and `duration` ranges (`pulse_class_filters.json`), and inference applies no class filtering. Those metrics can therefore partly encode the class in training and validation. Compare `validation_inference.py` results, not the training log's validation accuracy, between models.

Checkpoint and CSV formats are in `data-contracts.md`.

## Rules for this stage

- Keep the modules short and simple. Do not add modules, class weighting, other schedulers (the only one is `plateau`), or mixed precision unless the user asks.
- Seeding, gradient clipping, per-epoch checkpoints and resume are permanent features of `train.py`. Keep them working when you change the training loop. Their settings are `SEED`, `GRAD_CLIP_NORM`, `SAVE_EVERY_EPOCH` and `RESUME_FROM` in `config.py`.
- Apart from the progress bars, do not add per-step diagnostics, per-class metrics or other debugging output to the training loop unless the user asks.
- Checkpoints trained with the earlier independent sigmoid/BCE head have the same weight shapes and still load, but their outputs were not trained for softmax and their losses are on a different scale. Do not resume them with `RESUME_FROM`, and do not read their softmax confidences as probabilities.
- Keep inference preprocessing in the same order as `preprocess/pipeline.py::process_input_file`, minus class filtering.
- Shard and inference inputs are raw. Normalization happens only inside `PulseLSTM.forward`. Do not normalize them anywhere else.
- Keep the WAV-level split as built. Do not re-split pulses.
- Do not start a training run from the agent shell. The user runs training and inference.
