"""Read and validate the two-sheet Supplementary Data S1/S2 window structure."""
from pathlib import Path

import numpy as np
import pandas as pd

from chase_inputs import DATA_DIR, source_path

DATASETS = {"steady": "S1", "raster": "S2"}
SAMPLE_COUNT = 401
SAMPLE_RATE_HZ = 8
WINDOW_DURATION_S = 50


def channel(df: pd.DataFrame, code: str) -> np.ndarray:
    """Read one finite numeric telemetry channel by its TMF prefix."""
    matching = [c for c in df.columns if str(c).strip().startswith(code)]
    if len(matching) != 1:
        raise ValueError(f"Expected one {code} column, found {matching}")
    values = pd.to_numeric(df[matching[0]], errors="raise").to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite telemetry in {code}")
    return values


def _representative_flag(value: object) -> bool:
    text = str(value).strip().lower()
    if text in {"1", "1.0", "true", "yes", "y"}:
        return True
    if text in {"0", "0.0", "false", "no", "n"}:
        return False
    raise ValueError(f"Invalid representative-window flag: {value!r}")


def load_windows(mode: str, data_dir: Path = DATA_DIR) -> tuple[list[dict], dict]:
    """Return the 12 selected windows in overview order and the marked example."""
    path = source_path(DATASETS[mode], data_dir)
    raw = pd.read_excel(path, sheet_name="Raw_data")
    summary = pd.read_excel(path, sheet_name="Window_Overview").rename(
        columns=lambda column: str(column).strip().lower()
    )
    if not {"Window ID", "Index in window"}.issubset(raw.columns):
        raise ValueError(f"{path.name}: Raw_data requires Window ID and Index in window")
    required = {
        "window id", "start time utc", "sample count", "sample rate (hz)",
        "duration (s)", "is representative example",
    }
    if not required.issubset(summary.columns):
        raise ValueError(f"{path.name}: Window_Overview lacks {sorted(required - set(summary))}")

    raw_ids = raw["Window ID"].astype("string").str.strip()
    summary_ids = summary["window id"].astype("string").str.strip()
    # Notes below the overview table have no sample count or start time.
    data_row = summary["sample count"].notna() | summary["start time utc"].notna()
    overview = summary.loc[data_row]
    overview_ids = summary_ids.loc[data_row]
    if (
        len(overview) != 12 or overview_ids.duplicated().any()
        or raw_ids.isna().any() or overview_ids.isna().any()
        or set(overview_ids) != set(raw_ids)
    ):
        raise ValueError(f"{path.name}: expected the same 12 unique window IDs in both sheets")

    windows = []
    for idx, row in overview.iterrows():
        window_id = overview_ids.loc[idx]
        samples = raw.loc[raw_ids == window_id].copy()
        indices = pd.to_numeric(samples["Index in window"], errors="raise").to_numpy()
        if not np.array_equal(indices, np.arange(SAMPLE_COUNT)):
            raise ValueError(f"{window_id}: expected consecutive sample indices 0–400")
        expected = {
            "sample count": SAMPLE_COUNT, "sample rate (hz)": SAMPLE_RATE_HZ,
            "duration (s)": WINDOW_DURATION_S,
        }
        if any(float(row[key]) != value for key, value in expected.items()):
            raise ValueError(f"{window_id}: expected 401 samples, 8 Hz and 50 s")
        start = pd.to_datetime(row["start time utc"], utc=True)
        if pd.isna(start):
            raise ValueError(f"{window_id}: missing start time")
        windows.append({
            "id": window_id, "data": samples, "overview": row, "start": start,
            "representative": _representative_flag(row["is representative example"]),
        })
    marked = [window for window in windows if window["representative"]]
    if len(marked) != 1:
        raise ValueError(f"{path.name}: expected exactly one representative example")
    return windows, marked[0]


def assert_overview_value(row: pd.Series, prefix: str, value: float, atol: float = 2e-5) -> None:
    """Cross-check a raw-data result with its stored overview value."""
    keys = [key for key in row.index if key.startswith(prefix.lower())]
    if len(keys) != 1:
        raise ValueError(f"Expected one overview field with prefix {prefix}")
    actual = float(row[keys[0]])
    if not np.isclose(actual, value, rtol=1e-6, atol=atol):
        raise ValueError(
            f"Window_Overview {keys[0]} disagrees with recalculation: {actual:.10g} vs {value:.10g}"
        )
