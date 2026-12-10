import json
import re
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from backend.services.research_interactive import npz_summary_fast



router = APIRouter(prefix="/api/v1", tags=["Research"])

ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "data" / "processed"
JOINT = ROOT / "outputs" / "diffusion_joint"


# Validate dataset identifiers.
def validate_id(dataset_id):
    if not re.fullmatch(r"FD\d+", dataset_id):
        raise HTTPException(400, "Invalid dataset ID")


# Read array metadata without loading the complete dataset.
# Read array metadata without loading the complete dataset.
def npz_summary(path):
    return npz_summary_fast(path)


def unavailable(dataset_id, message):
    return {
        "dataset_id": dataset_id,
        "available": False,
        "message": message
    }


# Return saved preprocessing information.
@router.get("/routing")
def routing(request: Request, dataset_id: str = "FD001"):
    validate_id(dataset_id)

    path = PROCESSED / f"processed_{dataset_id}.npz"

    if not path.is_file():
        return unavailable(
            dataset_id,
            "Processed data is not available."
        )

    with np.load(path, allow_pickle=False) as data:
        xtr = data["Xtr"]
        xva = data["Xva"]
        xte = data["Xte"]

        return {
            "dataset_id": dataset_id,
            "available": True,
            "status": "Processed data available",
            "training_windows": len(xtr),
            "validation_windows": len(xva),
            "testing_windows": len(xte),
            "window_length": xtr.shape[1],
            "selected_sensor_count": xtr.shape[2],
            "training_shape": list(xtr.shape),
            "validation_shape": list(xva.shape),
            "testing_shape": list(xte.shape),
            "source_file": path.name
            
        }


# Return saved diffusion experiment information.
@router.get("/diffusion")
def diffusion(request: Request, dataset_id: str = "FD001"):
    validate_id(dataset_id)

    output = (
        JOINT / "dual_window"
        / f"{dataset_id}_diffusion_output.npz"
    )

    synthetic = (
        JOINT / f"synthetic_{dataset_id}_joint.npz"
    )

    if not output.is_file() and not synthetic.is_file():
        return unavailable(
            dataset_id,
            "Diffusion outputs are not available."
        )

    return {
        "dataset_id": dataset_id,
        "available": True,
        "status": "Saved diffusion results available",
        "diffusion_output_available": output.is_file(),
        "synthetic_data_available": synthetic.is_file(),
        "diffusion_arrays": npz_summary(output),
        "synthetic_arrays": npz_summary(synthetic),
        "joint_checkpoint_files": [
            p.name for p in sorted(JOINT.glob("*.pt"))
        ],
        "graphs": available_graphs(dataset_id, "diffusion", request)
    }


# Return saved routing configuration and arrays.
@router.get("/routing")
def routing(request: Request, dataset_id: str = "FD001"):
    validate_id(dataset_id)

    folder = JOINT / "routing" / dataset_id
    config_path = folder / "router.json"

    if not config_path.is_file():
        return unavailable(
            dataset_id,
            "Routing results are not available."
        )

    with config_path.open() as file:
        config = json.load(file)

    return {
        "dataset_id": dataset_id,
        "available": True,
        "status": "Saved routing results available",
        "configuration": config,
        "short_branch": npz_summary(
            folder / "branch_short.npz"
        ),
        "long_branch": npz_summary(
            folder / "branch_long.npz"
        ),
        "routing_decisions": npz_summary(
            folder / "routing_decisions.npz"
        ),
        "graphs": available_graphs(dataset_id, "routing", request)
    }


@router.get("/routing/config")
def routing_config(dataset_id: str = "FD001"):
    validate_id(dataset_id)

    path = JOINT / "routing" / dataset_id / "router.json"

    if not path.is_file():
        return unavailable(
            dataset_id,
            "Routing configuration is not available."
        )

    with path.open() as file:
        return json.load(file)


# Map graph names to existing experiment images.
def graph_files(dataset_id):
    return {
        "diffusion_output":
            JOINT / f"{dataset_id}_diffusion_output.png",

        "dual_window":
            JOINT / "dual_window"
            / f"{dataset_id}_dual_window_visualization.png",

        "regime_routing":
            JOINT / "routing" / dataset_id
            / "regime_routing.png",

        "routing_distribution":
            JOINT / "routing" / dataset_id
            / "routing_distribution.png"
    }


# Return accessible URLs for saved experimental graphs.
def available_graphs(dataset_id, category, request):
    names = (
        ["diffusion_output", "dual_window"]
        if category == "diffusion"
        else ["regime_routing", "routing_distribution"]
    )

    files = graph_files(dataset_id)

    return {
        name: str(
            request.url_for(
                "research_graph",
                dataset_id=dataset_id,
                graph_name=name
            )
        )
        for name in names
        if files[name].is_file()
    }


# Serve only recognised experimental images.
@router.get("/research/graphs/{dataset_id}/{graph_name}")
def research_graph(dataset_id: str, graph_name: str):
    validate_id(dataset_id)

    path = graph_files(dataset_id).get(graph_name)

    if path is None or not path.is_file():
        raise HTTPException(404, "Graph not available")

    return FileResponse(
        path,
        media_type="image/png",
        headers={"Cache-Control": "no-cache"}
    )
from pathlib import Path
from fastapi import HTTPException
import numpy as np
import re


@router.get("/preprocessing")
def preprocessing(dataset_id: str = "FD001"):

    # Validate the dataset identifier.
    if not re.fullmatch(r"FD[0-9]+", dataset_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset ID"
        )

    # Locate the saved preprocessed dataset.
    root = Path(__file__).resolve().parents[2]

    path = (
        root / "data" / "processed"
        / f"processed_{dataset_id}.npz"
    )

    if not path.exists():
        return {
            "dataset_id": dataset_id,
            "available": False,
            "status": "Preprocessed dataset unavailable"
        }

    # Read actual saved arrays.
    with np.load(path, allow_pickle=False) as data:

        Xtr = data["Xtr"]
        Xva = data["Xva"]
        Xte = data["Xte"]

        ytr = data["ytr"]

        return {
            "dataset_id": dataset_id,
            "available": True,
            "status": "Preprocessing completed",

            "training_windows": int(len(Xtr)),
            "validation_windows": int(len(Xva)),
            "testing_windows": int(len(Xte)),

            "window_length": int(Xtr.shape[1]),
            "selected_sensor_count": int(Xtr.shape[2]),

            "training_shape": list(Xtr.shape),
            "validation_shape": list(Xva.shape),
            "testing_shape": list(Xte.shape),

            "minimum_training_rul": float(ytr.min()),
            "maximum_training_rul": float(ytr.max()),

            "minimum_training_value": float(Xtr.min()),
            "maximum_training_value": float(Xtr.max()),

            "source_file": str(path.relative_to(root))
        }