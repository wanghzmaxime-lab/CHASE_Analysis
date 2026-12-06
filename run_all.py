"""Generate Figures 3–6 from Supplementary Data S1–S4."""
from pathlib import Path
import warnings

import numpy as np

import figure3
import figure4
import figure5
import figure6
from chase_inputs import DATA_DIR, RESULTS_DIR, parse_paths, source_path
from chase_windows import channel, load_windows


def check_raster_timestamps(data_dir: Path) -> None:
    windows, _ = load_windows("raster", data_dir)
    utc, translation, rotation = figure5.relative_telemetry(source_path("S3", data_dir))
    reference = np.column_stack((rotation, translation))
    mismatches = []
    for window in windows:
        samples = np.column_stack([
            channel(window["data"], f"TMF{code:04d}") for code in range(913, 919)
        ])
        starts = np.flatnonzero(np.all(reference == samples[0], axis=1))
        matches = [
            index for index in starts
            if np.array_equal(samples, reference[index:index + len(samples)])
        ]
        if len(matches) != 1 or utc.iloc[matches[0]] != window["start"]:
            mismatches.append(window["id"])
    if mismatches:
        warnings.warn("S2/S3 timestamp mismatch: " + ", ".join(mismatches), stacklevel=2)


def main(data_dir: Path = DATA_DIR, output_dir: Path = RESULTS_DIR) -> None:
    for dataset in ("S1", "S2", "S3", "S4"):
        source_path(dataset, data_dir)
    check_raster_timestamps(data_dir)
    for figure in (figure3, figure4, figure5, figure6):
        figure.main(data_dir, output_dir)


if __name__ == "__main__":
    args = parse_paths(__doc__)
    main(args.data_dir, args.output_dir)
