"""Expose trained TFT results and run inference on saved C-MAPSS test windows.

No training or modification of existing artifacts is performed by these APIs.
"""
import json
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.tft_experiment.evaluate_tft import load_model, route_predictions
from src.tft_experiment.tft_dataset import load_split, RUL_CAP

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / 'outputs' / 'tft'
ROUTING_DIR = ROOT / 'outputs' / 'diffusion_joint' / 'routing'
PROCESSED_DIR = ROOT / 'data' / 'processed'
RAW_DIR = ROOT / 'data' / 'raw'
router = APIRouter(prefix='/api/v1', tags=['TFT Research and Prediction'])
Dataset = Literal['FD001', 'FD002']
Variant = Literal['real_only', 'augmented']
Branch = Literal['short', 'long']
Mode = Literal['auto', 'short', 'long', 'average']
BRANCHES = ('short', 'long')


def folder(dataset_id, variant):
    return OUTPUT_DIR / dataset_id / 'full' / variant


def read_json(path):
    """Return a saved JSON artifact or a clear missing-results error."""
    if not path.is_file():
        raise HTTPException(404, f'Results not available: {path.name}')
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise HTTPException(500, f'Cannot read {path.name}') from exc


def report(dataset_id, variant):
    data = read_json(folder(dataset_id, variant) / 'metrics.json')
    if data.get('dataset_id') != dataset_id or data.get('variant') != variant:
        raise HTTPException(409, 'Evaluation metadata does not match the selected experiment.')
    # Reject stale metrics after retraining rather than mixing different runs.
    for branch in BRANCHES:
        checkpoint = folder(dataset_id, variant) / branch / 'best.pt'
        if not checkpoint.is_file() or checkpoint.stat().st_mtime_ns > (folder(dataset_id, variant) / 'metrics.json').stat().st_mtime_ns:
            raise HTTPException(409, 'Run evaluation again for the current checkpoints.')
    return data


@router.get('/models')
def models(dataset_id: Optional[Dataset] = None, variant: Variant = 'real_only'):
    """Discover actual full-training checkpoints and their recorded configuration."""
    entries = []
    for ds in (dataset_id,) if dataset_id else ('FD001', 'FD002'):
        for branch in BRANCHES:
            run = folder(ds, variant) / branch
            if not (run / 'best.pt').is_file() or not (run / 'history.json').is_file():
                continue
            h = read_json(run / 'history.json')
            if (h.get('dataset_id'), h.get('branch'), h.get('variant'), h.get('smoke')) != (ds, branch, variant, False):
                continue
            entries.append({'id': f'{ds}-{variant}-{branch}', 'dataset_id': ds,
                            'branch': branch, 'name': f'{branch.title()}-window TFT',
                            'variant': variant, 'available': True, 'status': 'trained',
                            'best_epoch': h['best_epoch'], 'config': h['config'], 'data': h['data']})
    return {'dataset_id': dataset_id, 'available': bool(entries), 'models': entries,
            'total_models': len(entries), 'prediction_contract': {
                'method': 'POST', 'path': '/api/v1/predict', 'split': 'test',
                'required': ['dataset_id', 'engine_id'],
                'example': {'dataset_id': 'FD001', 'engine_id': 1, 'mode': 'auto', 'variant': 'real_only'},
                'modes': ['auto', 'short', 'long', 'average'],
                'scope': 'Saved final test window per engine; not arbitrary live sensor streams.'}}


@router.get('/models/versions')
def versions(dataset_id: Optional[Dataset] = None, variant: Variant = 'real_only'):
    return models(dataset_id, variant)


@router.get('/tft/config')
def config(dataset_id: Dataset = 'FD001', variant: Variant = 'real_only'):
    data = models(dataset_id, variant)
    return {'dataset_id': dataset_id, 'variant': variant, 'available': data['available'],
            'architecture': 'Encoder-based TFT adaptation for single-target RUL regression',
            'models': data['models'], 'rul_cap': RUL_CAP, 'prediction_contract': data['prediction_contract']}


@router.get('/tft/training')
def training(dataset_id: Dataset = 'FD001', variant: Variant = 'real_only'):
    """Expose epoch history; smoke runs are intentionally excluded."""
    branches = {}
    for branch in BRANCHES:
        p = folder(dataset_id, variant) / branch / 'history.json'
        if p.is_file():
            branches[branch] = read_json(p)
    return {'dataset_id': dataset_id, 'variant': variant, 'available': bool(branches), 'branches': branches}


@router.get('/metrics')
def metrics(dataset_id: Dataset = 'FD001', variant: Variant = 'real_only'):
    """Return the actual evaluation report, including fusion and test predictions."""
    return {'available': True, **report(dataset_id, variant)}


@router.get('/tft/explainability')
def explainability(dataset_id: Dataset = 'FD001', variant: Variant = 'real_only'):
    data = report(dataset_id, variant)
    return {'dataset_id': dataset_id, 'variant': variant, 'available': True,
            'split': 'test', 'explainability': data['explainability'],
            'fusion': data['fusion'], 'note': 'Average model weights are descriptive, not causal sensor influence.'}


def engine_index(dataset_id, engine_id, X, y):
    """Verify the saved test order using notebook convention and raw RUL labels."""
    with np.load(PROCESSED_DIR / f'processed_{dataset_id}.npz', allow_pickle=False) as p:
        if not np.array_equal(p['Xte'], X) or not np.array_equal(p['yte'], y):
            raise ValueError('Routed test windows do not match the processed test arrays.')
    raw_ids = np.loadtxt(RAW_DIR / f'test_{dataset_id}.txt', usecols=0, dtype=np.float64, ndmin=1)
    if not np.isfinite(raw_ids).all() or not np.equal(raw_ids, np.floor(raw_ids)).all():
        raise ValueError('Raw engine IDs must be finite integers.')
    ids = np.unique(raw_ids)
    raw_rul = np.loadtxt(RAW_DIR / f'RUL_{dataset_id}.txt', dtype=np.float64, ndmin=1)
    # Both preprocessing notebooks group test rows by ascending engine ID.
    if not np.array_equal(ids, np.arange(1, len(y) + 1)) or raw_rul.shape != y.shape:
        raise ValueError('Cannot verify engine ordering and RUL alignment.')
    if not np.array_equal(np.minimum(raw_rul, RUL_CAP), y):
        raise ValueError('Saved test RUL labels do not match the raw labels.')
    if engine_id not in ids:
        raise HTTPException(404, 'Engine not found in the saved test split.')
    i = engine_id - 1
    return i, float(raw_rul[i])


class PredictionRequest(BaseModel):
    dataset_id: Dataset
    engine_id: int = Field(..., ge=1)
    mode: Mode = 'auto'
    variant: Variant = 'real_only'


@router.post('/predict')
def predict(request: PredictionRequest):
    """Run both trained models on the verified final test window of one engine."""
    ds, variant = request.dataset_id, request.variant
    data = report(ds, variant)
    try:
        xs, ys, rs = load_split(ds, 'short', 'test', ROUTING_DIR)
        xl, yl, rl = load_split(ds, 'long', 'test', ROUTING_DIR)
        if not (np.array_equal(ys, yl) and np.array_equal(rs, rl) and np.allclose(xs, xl[:, -15:, :])):
            raise ValueError('Short and long test windows are not aligned.')
        i, actual = engine_index(ds, request.engine_id, xl, yl)
        device = torch.device('cpu')
        outputs = {}
        for branch, X in [('short', xs), ('long', xl)]:
            model, ckpt = load_model(ds, branch, variant, device, OUTPUT_DIR)
            if ckpt['epoch'] != data['best_epochs'][branch]:
                raise ValueError('Evaluation and checkpoint epochs differ.')
            with torch.inference_mode():
                pred, info = model(torch.from_numpy(X[i:i+1]), return_explanation=True)
            if not all(torch.isfinite(t).all().item() for t in (pred, info['sensor_weights'], info['temporal_attention'])):
                raise ValueError('Non-finite prediction or explanation.')
            outputs[branch] = {'predicted_rul': float(pred.item()),
                               'sensor_weights': info['sensor_weights'][0].mean(0).tolist(),
                               'temporal_attention': info['temporal_attention'][0].tolist()}
        short = outputs['short']['predicted_rul']
        long = outputs['long']['predicted_rul']
        weight = float(data['fusion']['short_weight'])
        route = int(rs[i])
        auto = float(route_predictions(np.array([short]), np.array([long]), np.array([route]), weight)[0])
        final = {'auto': auto, 'short': short, 'long': long, 'average': (short + long) / 2}[request.mode]
    except FileNotFoundError as exc:
        raise HTTPException(404, 'Required TFT or dataset artifact is missing.') from exc
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise HTTPException(409, str(exc)) from exc
    return {'dataset_id': ds, 'engine_id': request.engine_id, 'window_index': i,
            'split': 'test', 'variant': variant, 'mode': request.mode,
            'predicted_rul': final, 'actual_rul': actual, 'actual_rul_capped': float(yl[i]),
            'rul_cap': RUL_CAP, 'short_rul': short, 'long_rul': long,
            'route': ('short', 'long', 'both')[route], 'fusion': data['fusion'],
            'branches': outputs, 'source': 'Live TFT inference on saved preprocessed final test window',
            'note': 'Routing decision is saved from the diffusion-based router. Reference labels are not model inputs.'}
