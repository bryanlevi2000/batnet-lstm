"""Predict a class for every pulse in TEST_DIR with a duration model (train_duration.py).
Run from the project root: python classifier/inference_duration.py

Same as inference.py, except for the model class. The file search, preprocessing,
batching and CSV writing are reused from inference.py.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from inference import find_input_files, stream, write_batch
from model_duration import PulseLSTMDuration
from zc.input_files import write_file_lists


def run(file_paths, predictions_path, failed_path, no_pulse_path):
    """Predict every pulse in file_paths with the duration model at CHECKPOINT_PATH.

    Writes the predictions CSV, the failed-files CSV, and the no-pulse-files CSV.
    """

    checkpoint_path = Path(config.CHECKPOINT_PATH)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if checkpoint.get("model_type") != "duration":
        raise ValueError(
            f"{checkpoint_path} is not a duration model checkpoint. "
            "Use inference.py for checkpoints from train.py."
        )

    model_args = checkpoint["model_args"]

    # The duration is calculated from the number of time steps, so the grid must match.
    if model_args["time_interval"] != config.PCHIP_TIME_INTERVAL:
        raise ValueError(
            f"The checkpoint was trained with PCHIP_TIME_INTERVAL {model_args['time_interval']}, "
            f"but the config has {config.PCHIP_TIME_INTERVAL}."
        )

    model = PulseLSTMDuration(**model_args)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    feature_columns = checkpoint["feature_columns"]
    max_len = checkpoint["max_sequence_length"]
    missing = [c for c in feature_columns if c not in config.NORMALIZATION_COLUMNS]

    if missing:
        raise ValueError(f"Checkpoint features {missing} are not in NORMALIZATION_COLUMNS.")

    # Class names ordered by the training label index.
    mapping = checkpoint["class_mapping"]
    classes = sorted(mapping, key=mapping.get)

    output_path = Path(predictions_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        columns=["file", "pulse_id", "ground_truth", *classes, *[f"{c}_logit" for c in classes]]
    ).to_csv(output_path, index=False)

    batch, failed, no_pulses = [], [], []
    predicted = dropped = 0

    with ProcessPoolExecutor(max_workers=config.NUM_WORKERS) as executor:

        results = stream(executor, file_paths, feature_columns, max_len)

        for file_path, samples, n_dropped, error in tqdm(
            results, total=len(file_paths), desc="Inference", unit="file"
        ):

            if error:
                failed.append({"file": str(file_path), "error": error})
            elif not samples and not n_dropped:
                no_pulses.append({"file": str(file_path)})

            dropped += n_dropped
            batch += [(file_path, pulse_id, sample) for pulse_id, sample in samples]

            if len(batch) >= config.BATCH_SIZE:
                write_batch(model, batch, classes, output_path)
                predicted += len(batch)
                batch = []

    if batch:
        write_batch(model, batch, classes, output_path)
        predicted += len(batch)

    write_file_lists(failed, no_pulses, failed_path, no_pulse_path)

    print(f"Saved {predicted:,} predictions to {output_path}")
    print(f"Dropped {dropped:,} samples with NaN values")
    print(f"{len(failed):,} failed files listed in {failed_path}")
    print(f"{len(no_pulses):,} files with no pulses listed in {no_pulse_path}")


def main():

    file_paths = find_input_files(config.TEST_DIR)

    if not file_paths:
        raise FileNotFoundError(f"No WAV or ZC files found in {config.TEST_DIR}")

    run(file_paths, config.PREDICTIONS_PATH, config.FAILED_FILES_PATH, config.NO_PULSE_FILES_PATH)


if __name__ == "__main__":
    main()
