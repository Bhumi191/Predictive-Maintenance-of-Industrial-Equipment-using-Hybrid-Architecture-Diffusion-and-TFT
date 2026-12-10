# FastAPI entry point: validates requests and connects the frontend to dataset services.
# Literal restricts allowed values; Optional allows missing parameters.
from typing import Literal, Optional
from fastapi.middleware.cors import CORSMiddleware
from backend.services.research_service import router as research_router
from backend.services.upload_service import router as upload_router
from backend.services.research_interactive import router as interactive_router
from backend.services.tft_service import router as tft_router
from backend.services.fleet_service import router as fleet_router


from fastapi import (
    FastAPI, HTTPException, Query, File, UploadFile
)

# Import functions that read and process actual dataset records.
from backend.services.dataset_service import (
    get_available_datasets,
    get_all_engines,
    get_engine_details,
    get_sensor_readings,
    get_dataset_preview
)
from backend.services.validation_service import (
    validate_dataset
)
# Initialise the API and its Swagger documentation.
app = FastAPI(
    title="Predictive Maintenance API",
    description="Backend API for Diffusion and TFT based Predictive Maintenance",
    version="1.0.0"
)
# Allow local frontend requests.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8443",
        "http://127.0.0.1:8443"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Return project information and confirm that the backend responds.
@app.get("/")
def home():

    return {
        "project": "Predictive Maintenance of Industrial Equipment",
        "architecture": "Diffusion and TFT",
        "message": "Backend is running successfully"
    }


# Check API availability for the frontend connection indicator.
# Does not check dataset or model readiness.
@app.get("/api/v1/health")
def health_check():

    return {
        "status": "ok",
        "api_version": "v1"
    }


# Discover available datasets and return their statistics for the dataset dropdown.
@app.get("/api/v1/datasets")
def datasets():

    available = get_available_datasets()

    return {
        "total_datasets": len(available),
        "datasets": available
    }


# List all engines in a dataset and split for the Equipment Explorer.
# dataset_id: FD followed by digits; split: train or test.
@app.get("/api/v1/engines")
def engines(
    dataset_id: str = Query(
        ...,
        pattern=r"^FD[0-9]+$"
    ),
    split: Literal["train", "test"] = "test"
):

    try:

        return get_all_engines(
            dataset_id,
            split
        )

    # 404: requested file or engine not found.
    except FileNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    # 400: invalid dataset content or filter selection.
    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

# Return one engine's sensor history, operating settings and available RUL.
# engine_id comes from the URL; dataset_id and split identify the dataset.
@app.get("/api/v1/engines/{engine_id}")
def engine_details(
    engine_id: int,
    dataset_id: str = Query(
        ...,
        pattern=r"^FD[0-9]+$"
    ),
    split: Literal["train", "test"] = "test"
):

    try:

        return get_engine_details(
            dataset_id,
            split,
            engine_id
        )

    # 404: requested file or engine not found.
    except FileNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    # 400: invalid dataset content or filter selection.
    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

# Return filtered sensor readings and statistics for frontend graphs.
# Select an engine, sensor(s) and optional inclusive cycle range.
@app.get("/api/v1/sensor-readings")
def sensor_readings(

    dataset_id: str = Query(
        ...,
        pattern=r"^FD[0-9]+$"
    ),

    engine_id: int = Query(..., ge=1),

    split: Literal["train", "test"] = "test",

    # Accept all sensors or comma-separated names such as s2,s3.
    sensor: str = "all",

    # Optional lower cycle limit; None means no lower filter.
    start_cycle: Optional[int] = Query(
        None, ge=1
    ),

    # Optional upper cycle limit; None means no upper filter.
    end_cycle: Optional[int] = Query(
        None, ge=1
    )
):

    try:

        return get_sensor_readings(
            dataset_id,
            split,
            engine_id,
            sensor,
            start_cycle,
            end_cycle
        )

    # 404: requested file or engine not found.
    except FileNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    # 400: invalid dataset content or filter selection.
    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

# Return filtered and paginated records for the dataset preview table.
# Supports engine, cycle and column filters.
@app.get("/api/v1/datasets/preview")
def dataset_preview(

    dataset_id: str = Query(
        ...,
        pattern=r"^FD[0-9]+$"
    ),

    split: Literal["train", "test"] = "train",

    # Page numbering starts at 1.
    page: int = Query(1, ge=1),

    # Return 1 to 100 records per page (default 10).
    page_size: int = Query(
        10, ge=1, le=100
    ),

    # Leave empty to include all engines.
    engine_id: Optional[int] = Query(
        None, ge=1
    ),

    # Optional lower cycle limit; None means no lower filter.
    start_cycle: Optional[int] = Query(
        None, ge=1
    ),

    # Optional upper cycle limit; None means no upper filter.
    end_cycle: Optional[int] = Query(
        None, ge=1
    ),

    # Accept all columns or comma-separated column names.
    columns: str = "all"

):

    try:

        return get_dataset_preview(
            dataset_id,
            split,
            page,
            page_size,
            engine_id,
            start_cycle,
            end_cycle,
            columns
        )

    # 404: requested file or engine not found.
    except FileNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    # 400: invalid dataset content or filter selection.
    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

# Validate an uploaded file without saving it.
# Used by the frontend dataset upload form.
@app.post("/api/v1/datasets/validate")
def dataset_validation(

    file_type: Literal["train", "test", "rul"],

    file: UploadFile = File(...)

):

    try:

        # Currently accept C-MAPSS TXT files only.
        if not (file.filename or "").lower().endswith(".txt"):
            raise ValueError("Please upload a TXT file")

        # Limit file content to 20 MB.
        max_size = 20 * 1024 * 1024

        content = file.file.read(max_size + 1)

        if len(content) > max_size:
            raise HTTPException(
                status_code=413,
                detail="File exceeds the 20 MB limit"
            )

        result = validate_dataset(
            content,
            file_type
        )

        return {
            "filename": file.filename,
            "file_size_bytes": len(content),
            **result
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    finally:
        file.file.close()
# Include the routers for the various services.
app.include_router(interactive_router)
app.include_router(research_router)
app.include_router(upload_router)
app.include_router(interactive_router)
app.include_router(tft_router)
app.include_router(fleet_router)