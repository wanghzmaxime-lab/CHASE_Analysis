"""Locate the supplementary workbooks and configure analysis paths."""
import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

SOURCE_FILENAMES = {
    "S1": (
        "Data_S1_Steady_State_Pointing_Telemetry.xlsx",
        "Data S1. Steady State Pointing Telemetry.xlsx",
        "Data S1. Steady_State_Pointing_Telemetry.xlsx",
    ),
    "S2": (
        "Data_S2_Raster_Scanning_Pointing_Telemetry.xlsx",
        "Data S2. Raster Scanning Pointing Telemetry.xlsx",
        "Data S2. Raster_Scanning_Pointing_Telemetry.xlsx",
    ),
    "S3": (
        "Data S3. Raster_Scanning_6DoF_Relative_Metrology.xlsx",
        "Data_S3_6DoF_Relative_State_Telemetry.xlsx",
        "Data_S3_6DOF.xlsx",
        "ManeuveringNew.xlsx",
    ),
    "S4": (
        "Data_S4_RSM_Halpha_Full_Disk_Scan_202212_202607.xlsx",
        "Data S4. RSM_Halpha_Full-Disk_Scan_202212_202607.xlsx",
        "Data S4. RSM_Hα_Full-Disk_Scan_202212_202607.xlsx",
        "Data_S4_Halpha_Raster_Scan_202212_202607.xlsx",
    ),
}


def source_path(dataset: str, data_dir: Path = DATA_DIR) -> Path:
    """Accept a known filename, including a numeric upload suffix."""
    aliases = {name.casefold() for name in SOURCE_FILENAMES[dataset]}
    matches = sorted(
        path for path in data_dir.iterdir()
        if path.is_file()
        and re.sub(r"\s*\(\d+\)(?=\.xlsx$)", "", path.name.casefold()) in aliases
    ) if data_dir.is_dir() else []
    if not matches:
        raise FileNotFoundError(
            f"Could not find Supplementary Data {dataset} in {data_dir}. "
            f"Expected one of: {', '.join(SOURCE_FILENAMES[dataset])}"
        )
    if len(matches) != 1:
        raise ValueError(
            f"Multiple workbooks match Supplementary Data {dataset} in {data_dir}: "
            f"{', '.join(path.name for path in matches)}. Use one source workbook per dataset."
        )
    return matches[0]


def paths_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    return parser


def parse_paths(description: str) -> argparse.Namespace:
    return paths_parser(description).parse_args()
