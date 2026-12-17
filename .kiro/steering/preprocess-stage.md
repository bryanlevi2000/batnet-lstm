---
inclusion: fileMatch
fileMatchPattern: "preprocess/**"
---

# Stage 2: Preprocessing

Folder: `preprocess/`. Takes the per-file pulse data from stage 1 (WAV or ZC files), keeps pulses that match their class, resamples them, and adds features. The output is raw (not normalized).

## Processing order for one input file

Implemented in `preprocess/pipeline.py::process_input_file`. It never raises. It returns a dict with `file_path`, `status`, `dataframe`, `metrics`, `rejection_stats` and `error`. `metrics` is the raw stage 1 `metrics_df` of the pulses accepted by class filtering, set whenever `dataframe` is set. `build_shards.py` stores it per sample; the CSVs written by `main()` do not include it. `status` is `"processed"`, `"no_pulses"` or `"failed"`.

1. Run stage 1 (`zc.pipeline.process_file`). An exception makes the file `"failed"`, with the exception type and message in `error`. Empty pulses make it `"no_pulses"`.
2. Filter pulses with `filtering.filter_file_pulses`. The class is the parent folder name. Each pulse must fall inside the class ranges in `pulse_class_filters.json` for `fmin`, `fmax`, `fc`, and `duration`.
3. Resample each accepted pulse onto a fixed time grid with `pchip.pchip_resample_pulses` (`config.PCHIP_TIME_INTERVAL`).
4. Add `slope` and `position` with `features.process_pulse_dataframe`.
5. `main()` writes one CSV per input file to `config.OUTPUT_DIR`, named with the full input file name plus `.csv` (`recording.wav.csv`, `H9140021.26#.csv`), and accumulates rejection counts per class. It writes `config.PREPROCESS_FAILED_FILES_PATH` (`file`, `error`) and `config.PREPROCESS_NO_PULSE_FILES_PATH` (`file`). A file where class filtering removes every pulse is in neither list; it is counted in the rejection summary. A file whose pulses all drop out during resampling counts as `"no_pulses"`.

## Normalization

This stage does not normalize. `classifier/train.py` computes the mean and population std of each `FEATURE_COLUMNS` column and each `HEAD_METRICS` metric over the training split, stores them in the checkpoint, and `PulseLSTM` z-scores its raw inputs with them. There is no stats script or stats file.

## Rules for this stage

- Class names must match the keys in `pulse_class_filters.json`. An unknown class raises `ValueError`. Keep that behavior.
- Outputs are raw values (Hz, Hz per microsecond, position from 0 to 1). Do not normalize them here.
- `classifier/inference.py` runs steps 3 and 4 itself (PCHIP, features) and skips step 2 (class filtering). When you change any of those steps, update inference to match.
