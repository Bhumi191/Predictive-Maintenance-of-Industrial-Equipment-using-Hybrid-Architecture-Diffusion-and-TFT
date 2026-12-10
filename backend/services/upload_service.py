import os
import re
from io import BytesIO
from tempfile import TemporaryDirectory
from threading import Lock

import pandas as pd
from fastapi import APIRouter, File, Form, UploadFile, HTTPException

from backend.services.dataset_service import RAW_DIR, PROCESSED_DIR
from backend.services.validation_service import validate_dataset


router = APIRouter(prefix="/api/v1", tags=["Dataset Upload"])

MAX_SIZE = 20 * 1024 * 1024
UPLOAD_LOCK = Lock()


# Read and validate one uploaded file.
def read_file(file, file_type):

    if not (file.filename or "").lower().endswith(".txt"):
        raise ValueError("Only TXT files are supported")

    content = file.file.read(MAX_SIZE + 1)

    if len(content) > MAX_SIZE:
        raise HTTPException(
            413, "File exceeds the 20 MB limit"
        )

    result = validate_dataset(content, file_type)

    return content, result


# Check testing engine IDs against RUL labels.
def check_alignment(test_content, rul_result):

    df = pd.read_csv(
        BytesIO(test_content),
        sep=r"\s+",
        header=None
    )

    engines = sorted(df.iloc[:, 0].unique().tolist())

    if engines != list(range(1, len(engines) + 1)):
        raise ValueError(
            "Testing engine IDs must start at 1 "
            "and be consecutive"
        )

    if len(engines) != rul_result["total_records"]:
        raise ValueError(
            "Number of RUL labels must match "
            "the number of testing engines"
        )


# Validate and permanently save a new dataset.
@router.post("/datasets/upload", status_code=201)
def upload_dataset(
    dataset_id: str = Form(...),
    train_file: UploadFile = File(...),
    test_file: UploadFile = File(...),
    rul_file: UploadFile = File(...)
):

    try:
        dataset_id = dataset_id.strip().upper()

        if not re.fullmatch(r"FD[0-9]{3,6}", dataset_id):
            raise ValueError(
                "Use a dataset ID such as FD005"
            )

        if int(dataset_id[2:]) < 5:
            raise ValueError(
                "FD001 to FD004 are reserved"
            )

        train, train_result = read_file(
            train_file, "train"
        )

        test, test_result = read_file(
            test_file, "test"
        )

        rul, rul_result = read_file(
            rul_file, "rul"
        )

        check_alignment(test, rul_result)

        files = {
            f"train_{dataset_id}.txt": train,
            f"test_{dataset_id}.txt": test,
            f"RUL_{dataset_id}.txt": rul
        }

        RAW_DIR.mkdir(parents=True, exist_ok=True)

        # Prevent overwriting and clean up failed saves.
        with UPLOAD_LOCK:

            if any((RAW_DIR / name).exists()
                   for name in files):
                raise HTTPException(
                    409, "Dataset ID already exists"
                )

            if (PROCESSED_DIR /
                f"processed_{dataset_id}.npz").exists():
                raise HTTPException(
                    409, "Processed data already exists for this ID"
                )

            saved = []

            try:
                with TemporaryDirectory(dir=RAW_DIR) as temp:
                    from pathlib import Path

                    for name, content in files.items():
                        (Path(temp) / name).write_bytes(content)

                    for name in files:
                        destination = RAW_DIR / name
                        os.link(Path(temp) / name, destination)
                        saved.append(destination)

            except Exception:
                for path in saved:
                    path.unlink(missing_ok=True)
                raise

        return {
            "dataset_id": dataset_id,
            "available": True,
            "message": "Dataset uploaded successfully",
            "training": train_result,
            "testing": test_result,
            "rul": rul_result,
            "saved_files": list(files),
            "processed_data_available": False
        }

    except ValueError as error:
        raise HTTPException(400, str(error))

    except FileExistsError:
        raise HTTPException(409, "Dataset ID already exists")

    except OSError:
        raise HTTPException(500, "Dataset could not be saved")

    finally:
        for file in (train_file, test_file, rul_file):
            file.file.close()