from io import BytesIO

import numpy as np
import pandas as pd

from backend.services.dataset_service import COLS


# Validate uploaded C-MAPSS files before saving.
# file_type: train, test or rul.
def validate_dataset(content, file_type):

    if not content:
        raise ValueError("Uploaded file is empty")

    # Read whitespace-separated TXT data.
    df = pd.read_csv(
        BytesIO(content),
        sep=r"\s+",
        header=None
    )

    # Check the expected number of columns.
    expected_columns = (
        1 if file_type == "rul" else len(COLS)
    )

    if df.shape[1] != expected_columns:
        raise ValueError(
            f"Expected {expected_columns} columns, "
            f"found {df.shape[1]}"
        )

    # Ensure all values are numerical.
    df = df.apply(pd.to_numeric, errors="raise")

    missing_values = int(df.isna().sum().sum())

    if missing_values > 0:
        raise ValueError(
            f"Found {missing_values} missing values"
        )

    # Reject infinite numerical values.
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Invalid numerical values found")

    # RUL files contain one label per testing engine.
    if file_type == "rul":

        values = df.iloc[:, 0]

        if ((values < 0) | (values % 1 != 0)).any():
            raise ValueError(
                "RUL values must be non-negative integers"
            )

        return {
            "valid": True,
            "file_type": file_type,
            "total_records": len(df),
            "total_columns": df.shape[1],
            "minimum_rul": int(values.min()),
            "maximum_rul": int(values.max()),
            "missing_values": missing_values
        }

    # Assign standard C-MAPSS column names.
    df.columns = COLS

    # Engine IDs and cycles must be positive integers.
    for col in ["unit", "cycle"]:

        values = df[col]

        if ((values < 1) | (values % 1 != 0)).any():
            raise ValueError(
                f"Invalid values in column: {col}"
            )

    # Each engine-cycle pair should be unique.
    duplicate_records = int(
        df.duplicated(
            subset=["unit", "cycle"]
        ).sum()
    )

    if duplicate_records > 0:
        raise ValueError(
            f"Found {duplicate_records} duplicate "
            "engine-cycle records"
        )

    sensors = [
        col for col in df.columns
        if col.startswith("s")
    ]

    # Return validation results for the frontend.
    return {
        "valid": True,
        "file_type": file_type,
        "total_records": len(df),
        "total_columns": len(df.columns),
        "total_engines": int(df["unit"].nunique()),
        "total_sensors": len(sensors),
        "sensor_names": sensors,
        "missing_values": missing_values,
        "duplicate_records": duplicate_records,
        "message": "Dataset validation successful"
    }