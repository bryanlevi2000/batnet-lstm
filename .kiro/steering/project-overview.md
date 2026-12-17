# BatNET LSTM: Project Overview

This project turns raw bat echolocation recordings into a labeled dataset and trains an LSTM classifier on it. Recordings can be WAV files or Anabat ZC files (`.zc`, or names ending in `#`, such as `H9140021.26#`). One input folder can mix all three types.

## Pipeline

Data flows through four stages in this order. Each stage reads the output of the previous one.

| Stage | Folder | Status | Entry point | Output |
|---|---|---|---|---|
| 1. Zero-crossing (ZC) extraction | `zc/` | Built | `python zc/pipeline.py` (the `main()` function returns in-memory results only; see the zc steering file) | Pulse point data per input file |
| 2. Preprocessing | `preprocess/` | Built | `python preprocess/pipeline.py` (optional; `build_shards.py` runs this stage itself) | Raw per-pulse CSVs in `config.OUTPUT_DIR`, plus `pulse_rejection_summary.csv`, a failed-files CSV and a no-pulse-files CSV |
| 3. Dataset creation | `dataset_creation/` | Built | `python dataset_creation/build_shards.py` | Resumable NumPy shards of raw features and metrics, `class_mapping.json`, `metadata.jsonl`, `manifest.jsonl` in `config.SHARD_PARENT_DIR`, plus `pulse_rejection_summary.csv`, a failed-files CSV and a no-pulse-files CSV |
| 4. Classifier | `classifier/` | Built | `python classifier/train.py`, `python classifier/inference.py`, `python classifier/validation_inference.py` | Run folder with `training_log.txt` and `best_model.pt` in `config.CLASSIFIER_OUTPUT_DIR`, plus per-epoch checkpoints in `epochs/` when `SAVE_EVERY_EPOCH` is on; predictions, failed-files and no-pulse-files CSVs for the test set and the validation set |

Stage details live in their own steering files:
- `zc-stage.md` for `zc/`
- `preprocess-stage.md` for `preprocess/`
- `dataset-creation.md` for `dataset_creation/`
- `classifier.md` for `classifier/`
- `data-contracts.md` for the file formats passed between stages

## Configuration

All tunable parameters and absolute paths live in `config.py` at the project root. Each stage imports `config` and reads from it.

- Do not hardcode paths, thresholds, or feature lists in stage code. Add them to `config.py`.
- Paths in `config.py` are Windows absolute paths. Use `pathlib.Path` and raw strings when editing them.
- `NUM_WORKERS` controls the process pool size in every stage.
- Changing any parameter that affects features (ZC settings, PCHIP interval, `SHARD_FEATURE_COLUMNS`, class filters) invalidates existing shards. Rebuild them after such a change. Normalization statistics are computed by `train.py` and stored in each checkpoint, so they need no separate step.

## Config values are temporary

This is an experimental codebase. The user runs different experiments, conversions and metric calculations every day, and changes `config.py` between them: input, shard and output paths, feature columns, hyperparameters, and flags such as `SEED`, `GRAD_CLIP_NORM`, `SAVE_EVERY_EPOCH` and `RESUME_FROM`. The user keeps track of the current values.

- The current values in `config.py` are not part of the codebase's design. Do not treat them as correct or as set in stone, do not change them unless asked, and do not report them as mistakes. Examples that are not bugs: two shard directories that point at different datasets, a feature list that differs from an older doc, a flag that is switched off.
- Do not write current config values into steering files: no feature columns or feature counts, no paths, no hyperparameter values, no normalization statistics numbers. Refer to the setting by name (`FEATURE_COLUMNS`, `SHARD_FEATURE_COLUMNS`, `PCHIP_TIME_INTERVAL`) and describe how the code behaves for any value.

## Reviewing and cleaning up the codebase

When asked to check or clean up the codebase, the question is "does the code run and behave as documented once `config.py` is set correctly", not "does it run with the values in `config.py` right now".

- Report: code that fails or behaves wrongly for a valid config, broken imports, code that contradicts the steering files, steering files that describe behavior the code no longer has, dead code, and leftover temporary code.
- Do not report: any current value in `config.py`, or an output folder or checkpoint that does not exist yet.

## Running the pipeline

Run every script from the project root so the `sys.path` setup in each module resolves `config` and the `preprocess` package correctly.

Recommended order for a full run:

1. `dataset_creation/build_shards.py` on the training files with `VAL_RATIO > 0`, writing to `SHARD_PARENT_DIR`. It runs stages 1 and 2 itself. The classifier reads `TRAIN_SHARD_DIR`, a separate setting, so point it at the shards to train on.
2. `classifier/train.py`. It computes the normalization statistics from the training split.
3. Optional: `preprocess/pipeline.py`, only when you want per-file CSVs of the raw preprocessed pulses.
4. `classifier/inference.py` on the files in `TEST_DIR`, after pointing `CHECKPOINT_PATH` at a run's `best_model.pt`. It runs stages 1 and 2 internally, without class filtering, and writes no shards.
5. Optional: `classifier/validation_inference.py`, which runs the same pipeline on the validation files. `INPUT_DIR` must still point at the training files.

Run long jobs in your own terminal. They use multiprocessing and can take hours on the full dataset. Do not start them through the agent shell.

## Conventions

- Python with NumPy, pandas, librosa, and tqdm. Use `ProcessPoolExecutor` with an `initializer` for per-worker setup, as the existing stages do.
- Guard every script entry point with `if __name__ == "__main__":`.
- Keep stage modules importable without side effects. Work happens inside functions.
- Class labels come from the immediate parent folder name of each input file, for example `.../INPUT_DIR/MYTCAL/recording.wav` or `.../INPUT_DIR/MYTCAL/H9140021.26#` has class `MYTCAL`. This rule is used by preprocessing, dataset creation, and inference (`ground_truth`). Keep it consistent.
- Find input files only with `zc.input_files.iter_input_files`. Do not hardcode `.wav` in a stage.
- Files that fail and files that give zero pulses are listed separately, with paths set in `config.py`. Stage 1 raises on failure, and each stage catches the error per file and records the path and reason. Do not add silent `except: pass` blocks.
- ZC files have no amplitude, so `amplitude` is NaN for them. Keep `amplitude` out of `FEATURE_COLUMNS` when training on ZC files.

## Current scope

- Do not change pipeline behavior or refactor stages unless the user asks.
- Keep modules short and simple. Do not overcomment or overengineer.
- Do not add tests unless the user asks for them.
