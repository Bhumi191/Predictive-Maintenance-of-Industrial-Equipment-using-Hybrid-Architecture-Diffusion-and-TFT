# Dataset services: read C-MAPSS files and prepare data for frontend APIs.
from pathlib import Path
import pandas as pd

# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Original NASA C-MAPSS column structure
COLS = (
    ["unit", "cycle", "op1", "op2", "op3"]
    + [f"s{i}" for i in range(1, 22)]
)


# Load raw training/test data and assign the 26 C-MAPSS column names.
# Inputs: dataset_id (e.g. FD001), split (train/test). Returns a DataFrame.
def load_dataset(dataset_id, split):

    file_path = RAW_DIR / f"{split}_{dataset_id}.txt"

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path.name}"
        )

    # Read whitespace-separated data without a header.
    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None
    )

    # Reject files with an unexpected number of columns.
    if df.shape[1] != len(COLS):
        raise ValueError("Unexpected dataset column count")

    df.columns = COLS

    return df


# Discover datasets and calculate record, engine and sensor counts.
# Used by the dataset dropdown and overview cards.
# Discover datasets and calculate record, engine and sensor counts.
# Used by the dataset dropdown and overview cards.
def get_available_datasets():

    datasets = []

    # Automatically detect dataset files.
    dataset_ids = sorted({
        file.stem.split("_", 1)[1]
        for pattern in ("train_FD*.txt", "test_FD*.txt")
        for file in RAW_DIR.glob(pattern)
    })

    for dataset_id in dataset_ids:

        info = {
            "id": dataset_id,
            "name": (
                f"NASA C-MAPSS {dataset_id}"
                if dataset_id in {"FD001", "FD002", "FD003", "FD004"}
                else f"Custom C-MAPSS {dataset_id}"
            ),
            "equipment_type": "Aircraft Turbofan Engine",
            "training": None,
            "testing": None,
            "processed_data_available": (
                PROCESSED_DIR /
                f"processed_{dataset_id}.npz"
            ).is_file(),
            "actual_rul_available": (
                RAW_DIR / f"RUL_{dataset_id}.txt"
            ).is_file()
        }

        # Calculate training and testing statistics.
        for split, key in [
            ("train", "training"),
            ("test", "testing")
        ]:

            try:
                df = load_dataset(dataset_id, split)

                info[key] = {
                    "total_records": len(df),
                    "total_engines": int(
                        df["unit"].nunique()
                    ),
                    "total_columns": len(df.columns),
                    "total_sensors": len([
                        c for c in df.columns
                        if c.startswith("s")
                    ]),
                    "sensor_names": [
                        c for c in df.columns
                        if c.startswith("s")
                    ]
                }

            except (FileNotFoundError, ValueError) as error:
                info[f"{key}_error"] = str(error)

        datasets.append(info)

    return datasets
# List all engines for the selected dataset and split.
# Used by the Equipment Explorer and engine dropdown.
def get_all_engines(dataset_id, split):

    df = load_dataset(dataset_id, split)

    # Group records by engine and find its first/latest cycle.
    engine_summary = (
        df.groupby("unit")
        .agg(
            total_records=("cycle", "count"),
            first_cycle=("cycle", "min"),
            latest_cycle=("cycle", "max")
        )
        .reset_index()
    )

    engines = []

    for _, row in engine_summary.iterrows():

        engine_id = int(row["unit"])

        # Combine dataset, split and engine ID to avoid identity collisions.
        engines.append({
            "engine_id": engine_id,
            "engine_name": f"Engine {engine_id:03d}",
            "unique_id": f"{dataset_id}-{split}-{engine_id}",
            "dataset_id": dataset_id,
            "split": split,
            "total_records": int(row["total_records"]),
            "first_cycle": int(row["first_cycle"]),
            "latest_cycle": int(row["latest_cycle"]),
            # Predictions and health status remain unavailable until ML integration.
            "predicted_rul": None,
            "health_status": "Not evaluated"
        })

    return {
        "dataset_id": dataset_id,
        "split": split,
        "total_engines": len(engines),
        "engines": engines
    }

# Return ground-truth RUL at the final recorded cycle, not a prediction.
# Inputs: dataset, split, engine ID and full split DataFrame.
def get_actual_rul(dataset_id, split, engine_id, df):

    # Training engines are recorded until failure
    if split == "train":
        return 0

    # Testing engines have separate RUL labels
    rul_path = RAW_DIR / f"RUL_{dataset_id}.txt"

    if not rul_path.is_file():
        return None

    rul = pd.read_csv(
        rul_path,
        sep=r"\s+",
        header=None
    )

    engine_ids = sorted(
        df["unit"].unique().tolist()
    )

    # Verify standard C-MAPSS label alignment
    if (
        rul.shape[1] != 1
        or len(rul) != len(engine_ids)
        or engine_ids != list(
            range(1, len(engine_ids) + 1)
        )
    ):
        raise ValueError(
            "RUL labels do not match engine IDs"
        )

    # RUL file rows correspond to consecutive engine IDs starting at 1.
    value = rul.iloc[engine_id - 1, 0]

    if pd.isna(value):
        return None

    return int(value)


# Return one engine’s cycle history, sensors, latest settings and actual RUL.
# Used by the engine details page and historical graphs.
def get_engine_details(dataset_id, split, engine_id):

    df = load_dataset(dataset_id, split)

    # Filter the selected engine and sort readings by time (cycle).
    engine_data = (
        df[df["unit"] == engine_id]
        .sort_values("cycle")
    )

    if engine_data.empty:
        raise FileNotFoundError(
            f"Engine {engine_id} not found"
        )

    sensors = [
        col for col in df.columns
        if col.startswith("s")
    ]

    operating_settings = [
        col for col in df.columns
        if col.startswith("op")
    ]

    # The last row contains the latest recorded readings.
    latest = engine_data.iloc[-1]

    actual_rul = get_actual_rul(
        dataset_id,
        split,
        engine_id,
        df
    )

    return {
        "engine_id": engine_id,
        "engine_name": f"Engine {engine_id:03d}",
        "unique_id": f"{dataset_id}-{split}-{engine_id}",
        "dataset_id": dataset_id,
        "split": split,

        "total_records": len(engine_data),
        "first_cycle": int(engine_data["cycle"].min()),
        "latest_cycle": int(engine_data["cycle"].max()),

        "total_sensors": len(sensors),
        "sensor_names": sensors,

        "actual_rul": actual_rul,
        "predicted_rul": None,
        "health_status": "Not evaluated",

        "latest_sensor_readings": {
            sensor: float(latest[sensor])
            for sensor in sensors
        },

        "operating_settings": {
            setting: float(latest[setting])
            for setting in operating_settings
        },

        # Convert all historical rows into records for frontend charts.
        "sensor_history": engine_data.to_dict(
            orient="records"
        )
    }

# Return sensor readings and statistics for one engine.
# Inputs: sensor (all or comma-separated), optional start/end cycles.
# Used by sensor dropdowns, range filters and graphs.
def get_sensor_readings(
    dataset_id,
    split,
    engine_id,
    sensor="all",
    start_cycle=None,
    end_cycle=None
):

    df = load_dataset(dataset_id, split)

    engine_data = (
        df[df["unit"] == engine_id]
        .sort_values("cycle")
    )

    if engine_data.empty:
        raise FileNotFoundError(
            f"Engine {engine_id} not found"
        )

    available_sensors = [
        col for col in df.columns
        if col.startswith("s")
    ]

    # Select requested sensors
    if sensor == "all":
        selected_sensors = available_sensors

    else:
        # Remove duplicate sensor names while retaining selection order.
        selected_sensors = list(dict.fromkeys(
            s.strip() for s in sensor.split(",")
        ))

        invalid_sensors = [
            s for s in selected_sensors
            if s not in available_sensors
        ]

        if invalid_sensors:
            raise ValueError(
                f"Invalid sensors: {invalid_sensors}"
            )

    # Validate cycle range
    if (
        start_cycle is not None
        and end_cycle is not None
        and start_cycle > end_cycle
    ):
        raise ValueError(
            "Start cycle cannot exceed end cycle"
        )

    # Filter by operating cycles
    if start_cycle is not None:
        engine_data = engine_data[
            engine_data["cycle"] >= start_cycle
        ]

    if end_cycle is not None:
        engine_data = engine_data[
            engine_data["cycle"] <= end_cycle
        ]

    if engine_data.empty:
        raise ValueError(
            "No readings in selected cycle range"
        )

    # Calculate statistics
    statistics = {}

    # Calculate statistics only for the filtered readings.
    for s in selected_sensors:

        values = engine_data[s]

        statistics[s] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "average": float(values.mean()),
            # Population standard deviation (ddof=0).
            "standard_deviation": float(
                values.std(ddof=0)
            ),
            "latest": float(values.iloc[-1])
        }

    # Prepare data for frontend graphs
    readings = engine_data[
        ["cycle"] + selected_sensors
    ].to_dict(orient="records")

    return {
        "dataset_id": dataset_id,
        "split": split,
        "engine_id": engine_id,
        "available_sensors": available_sensors,
        "selected_sensors": selected_sensors,
        "total_records": len(engine_data),
        "start_cycle": int(
            engine_data["cycle"].min()
        ),
        "end_cycle": int(
            engine_data["cycle"].max()
        ),
        "statistics": statistics,
        "readings": readings
    }

# Return a paginated dataset preview for the frontend table.
# Inputs: dataset/split, page, page_size, optional engine/cycle/column filters.
def get_dataset_preview(
    dataset_id,
    split,
    page=1,
    page_size=10,
    engine_id=None,
    start_cycle=None,
    end_cycle=None,
    columns="all"
):

    df = load_dataset(dataset_id, split)

    # Keep the original record count and filter options before filtering.
    original_records = len(df)

    available_columns = df.columns.tolist()

    available_engines = sorted(
        df["unit"].unique().tolist()
    )

    # Filter by engine
    if engine_id is not None:
        df = df[df["unit"] == engine_id]

    # Validate cycle range
    if (
        start_cycle is not None
        and end_cycle is not None
        and start_cycle > end_cycle
    ):
        raise ValueError("Invalid cycle range")

    # Filter by cycles
    if start_cycle is not None:
        df = df[df["cycle"] >= start_cycle]

    if end_cycle is not None:
        df = df[df["cycle"] <= end_cycle]

    # Select columns
    if columns != "all":

        # Remove duplicate column selections while retaining their order.
        selected_columns = list(dict.fromkeys(
            c.strip() for c in columns.split(",")
        ))

        invalid_columns = [
            c for c in selected_columns
            if c not in available_columns
        ]

        if invalid_columns:
            raise ValueError(
                f"Invalid columns: {invalid_columns}"
            )

    else:
        selected_columns = available_columns

    # Sort consistently by engine and cycle before pagination.
    df = df.sort_values(["unit", "cycle"])

    total_records = len(df)

    # Pagination
    # Round up to the number of pages needed for all filtered records.
    total_pages = (
        total_records + page_size - 1
    ) // page_size

    # Convert the page number into start and end row indexes.
    start_index = (page - 1) * page_size
    end_index = start_index + page_size

    preview = df.iloc[
        start_index:end_index
    ][selected_columns]

    # Represent missing values as null
    preview = preview.astype(object).where(
        pd.notna(preview), None
    )

    # Return table records, filter options and pagination metadata.
    return {
        "dataset_id": dataset_id,
        "split": split,

        "original_records": original_records,
        "filtered_records": total_records,

        "total_columns": len(available_columns),
        "available_columns": available_columns,
        "selected_columns": selected_columns,

        "available_engines": available_engines,

        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,

        "has_next": page < total_pages,
        "has_previous": page > 1,

        "records": preview.to_dict(
            orient="records"
        )
    }