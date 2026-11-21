"""Data loader and schema validator for real tower logs (logs.csv).

Validates that any real sensor/decision logs CSV conforms exactly to the
required columns and physical/safety value ranges before model training or inference.
"""
from pathlib import Path
from typing import Dict, List, Tuple, Union
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "cycle",
    "day",
    "stage",
    "canopy_cm2",
    "canopy_growth",
    "health",
    "tds",
    "ph",
    "water_c",
    "air_c",
    "rh",
    "dli",
    "prev_tds_drop",
    "prev_ph_drift",
    "tds_drop_24h",
    "ph_drift_24h",
]

# Physical and operational range constraints for each numerical column: (min_val, max_val, description)
VALUE_RANGES: Dict[str, Tuple[float, float, str]] = {
    "day": (0.0, 365.0, "Day count since transplant (must be >= 0 and <= 365)"),
    "stage": (0.0, 2.0, "Growth stage: 0=seedling, 1=vegetative, 2=flowering_fruiting"),
    "canopy_cm2": (0.0, 100000.0, "Canopy area in cm^2 (must be non-negative)"),
    "canopy_growth": (-2000.0, 10000.0, "Daily canopy growth in cm^2/day"),
    "health": (1.0, 5.0, "Plant health score (spec §12: scale 1 to 5)"),
    "tds": (0.0, 3500.0, "TDS reading in ppm (sensor bounds; spec §11 ceiling is 2500 ppm)"),
    "ph": (0.0, 14.0, "Water pH (chemical bounds; hydroponics targets 5.5 to 6.5)"),
    "water_c": (0.0, 50.0, "Water temperature in °C"),
    "air_c": (0.0, 60.0, "Air temperature in °C"),
    "rh": (0.0, 100.0, "Relative humidity percentage (0 to 100%)"),
    "dli": (0.0, 100.0, "Daily Light Integral in mol/m^2/day"),
    "prev_tds_drop": (-500.0, 2000.0, "Previous 24h TDS drop in ppm"),
    "prev_ph_drift": (-5.0, 5.0, "Previous 24h pH drift"),
    "tds_drop_24h": (-500.0, 2000.0, "Target 24h TDS drop in ppm"),
    "ph_drift_24h": (-5.0, 5.0, "Target 24h pH drift"),
}


def validate_dataframe(df: pd.DataFrame, source_name: str = "dataset") -> pd.DataFrame:
    """Validate DataFrame against required columns and physical value ranges.

    Raises ValueError with a descriptive message if any check fails.
    """
    if df.empty:
        raise ValueError(f"Failed to load '{source_name}': DataFrame is empty.")

    # 1. Check required columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Schema validation failed for '{source_name}': Missing required columns: {missing_cols}. "
            f"Expected all of: {REQUIRED_COLUMNS}."
        )

    # 2. Check for null / NaN values
    null_counts = df[REQUIRED_COLUMNS].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        details = ", ".join(f"'{col}': {count} nulls" for col, count in cols_with_nulls.items())
        raise ValueError(f"Data validation failed for '{source_name}': Found null/NaN values in: {details}.")

    # 3. Check cycle column
    if df["cycle"].nunique() == 0:
        raise ValueError(f"Data validation failed for '{source_name}': 'cycle' column has no valid values.")

    # 4. Check stage column integer values
    invalid_stages = df[~df["stage"].isin([0, 1, 2])]
    if not invalid_stages.empty:
        bad_vals = invalid_stages["stage"].unique().tolist()
        raise ValueError(
            f"Data validation failed for '{source_name}': 'stage' column must be 0 (seedling), "
            f"1 (vegetative), or 2 (flowering_fruiting). Found invalid values: {bad_vals}."
        )

    # 5. Check value ranges for each numerical column
    errors: List[str] = []
    for col, (min_v, max_v, desc) in VALUE_RANGES.items():
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isnull().any():
            errors.append(f"Column '{col}' contains non-numeric values.")
            continue
        out_of_bounds = df[(vals < min_v) | (vals > max_v)]
        if not out_of_bounds.empty:
            sample_bad = out_of_bounds[col].iloc[0]
            bad_idx = out_of_bounds.index[0]
            errors.append(
                f"Column '{col}' out of range [{min_v}, {max_v}] at row {bad_idx} "
                f"(found {sample_bad}). Requirement: {desc}"
            )

    if errors:
        error_msg = ";\n  ".join(errors)
        raise ValueError(
            f"Value range validation failed for '{source_name}' with {len(errors)} error(s):\n  {error_msg}"
        )

    return df


def load_logs_csv(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Load and validate real tower logs CSV.

    Ensures proper file existence, CSV format, complete columns, and bounded ranges.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Real logs CSV not found: '{csv_path}'")

    if path.stat().st_size == 0:
        raise ValueError(f"Real logs CSV is empty (0 bytes): '{csv_path}'")

    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV file '{csv_path}': {e}") from e

    return validate_dataframe(df, source_name=str(csv_path))
