"""Read-only API for saved diffusion sequences and routing decisions."""
import json
import re
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix='/api/v1/research', tags=['Interactive Research'])
ROOT = Path(__file__).resolve().parents[2]
JOINT = ROOT / 'outputs' / 'diffusion_joint'
PROCESSED = ROOT / 'data' / 'processed'

# Both supplied preprocessing notebooks use this order. The saved diffusion
# files do not carry feature names, so this is a reference, not verified provenance.
SENSORS = ['s2', 's3', 's4', 's7', 's8', 's9', 's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21']


def npz_summary_fast(path):
    """Read only NPY headers inside NPZ archives; never expand full tensors."""
    if not path.is_file():
        return None
    result = {}
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if not item.filename.endswith('.npy'):
                continue
            key = item.filename[:-4]
            try:
                with archive.open(item) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        result[key] = {'status': 'Unsupported NPY header version'}
                        continue
                result[key] = {'shape': list(shape), 'dtype': str(dtype)}
            except (ValueError, EOFError, OSError) as exc:
                result[key] = {'status': f'Header unreadable: {exc}'}
    return result


@lru_cache(maxsize=4)
def processed_training(path, modified, size):
    # Reload if the saved preprocessing output changes; never alter it.
    with np.load(path, allow_pickle=False) as data:
        return data['Xtr'], data['ytr']


def stats(values):
    finite = np.asarray(values)[np.isfinite(values)]
    if not finite.size:
        return None
    return { 'minimum': number(finite.min()), 'maximum': number(finite.max()),
             'mean': number(finite.mean()), 'std': number(finite.std()) }


def source_reference(dataset_id, data, main, window, feature, experiment):
    """Compare only a plausible training reference after checking every RUL label."""
    if experiment == 'joint' or 'source_indices' not in data.files:
        return None, 'No source indices are stored for this experiment.'
    path = PROCESSED / f'processed_{dataset_id}.npz'
    if not path.is_file():
        return None, 'The processed training file is missing.'
    try:
        stat = path.stat()
        x, y = processed_training(str(path), stat.st_mtime_ns, stat.st_size)
        ids = data['source_indices']
        labels = data['y' if experiment == 'dual' else 'rul']
        if (x.ndim != 3 or x.shape[1:] != main.shape[1:] or y.shape != (len(x),)
            or ids.shape != (len(main),) or labels.shape != ids.shape
            or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0) or np.any(ids >= len(x))):
            return None, 'Source index or shape checks failed; no reference curve displayed.'
        if not np.allclose(y[ids], labels, rtol=0, atol=1e-5):
            return None, 'Stored RUL labels do not match indexed training labels; no reference curve displayed.'
        return x[int(ids[window]), :, feature], 'All stored RUL labels match indexed training labels. This is a candidate source reference; the generation script must confirm the index mapping. Not a paired denoising benchmark.'
    except (OSError, ValueError, KeyError, IndexError):
        return None, 'Source reference could not be read safely.'


# Only scalar configuration metadata is exposed; never send tensor weights.
@lru_cache(maxsize=4)
def checkpoint_metadata(path, modified, size):
    import torch
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(saved, dict):
        raise ValueError('Checkpoint does not contain a metadata dictionary')
    aliases = {'n_feat': 'Sensor features', 'seq_len': 'Sequence length',
               'd': 'Model dimension', 'depth': 'Transformer blocks', 'heads': 'Attention heads',
               'diffusion_steps': 'Diffusion steps', 'schedule': 'Noise schedule',
               'mlp_ratio': 'Feed-forward expansion', 'drop': 'Dropout'}
    nested = saved.get('cfg', {})
    nested = nested if isinstance(nested, dict) else {}
    config = {}
    for key, label in aliases.items():
        value = saved.get(key, nested.get(key))
        if isinstance(value, (str, bool, int, float)) and (not isinstance(value, float) or np.isfinite(value)):
            config[key] = {'label': label, 'value': value}
    return config


@router.get('/checkpoints')
def checkpoints(dataset_id: str):
    check_id(dataset_id)
    entries = []
    for path in sorted(JOINT.glob('*.pt')):
        try:
            st = path.stat()
            config = checkpoint_metadata(str(path), st.st_mtime_ns, st.st_size)
            entries.append({'filename': path.name, 'configuration': config,
                            'status': 'Metadata available' if config else 'No recognised scalar metadata'})
        except Exception:
            # Do not fall back to unsafe pickle loading for unrecognised files.
            entries.append({'filename': path.name, 'configuration': {},
                            'status': 'Metadata unavailable through safe weights-only loading'})
    return {'dataset_id': dataset_id, 'checkpoints': entries,
            'note': 'Joint checkpoint inventory; which checkpoint produced each experiment has not been established.'}



def check_id(dataset_id):
    if not re.fullmatch(r'FD[0-9]+', dataset_id):
        raise HTTPException(400, 'Invalid dataset ID')


def number(value):
    # JSON does not support NaN or infinity; missing scores remain null.
    return float(value) if np.isfinite(value) else None


def optional_value(data, key, index):
    if key not in data.files:
        return None
    values = data[key]
    if values.ndim != 1 or index >= len(values):
        return None
    return number(values[index])


def require_file(path):
    if not path.is_file():
        raise HTTPException(404, 'Saved results are not available for this dataset')


@router.get('/series')
def series(
    dataset_id: str,
    experiment: Literal['diffusion', 'joint', 'dual'] = 'diffusion',
    window: int = Query(0, ge=0),
    feature: int = Query(0, ge=0),
):
    """Return one saved sensor series, not the entire NPZ file."""
    check_id(dataset_id)
    paths = {
        'diffusion': JOINT / 'dual_window' / f'{dataset_id}_diffusion_output.npz',
        'joint': JOINT / f'synthetic_{dataset_id}_joint.npz',
        'dual': JOINT / 'dual_window' / f'{dataset_id}_dual_window_demo.npz',
    }
    path = paths[experiment]
    require_file(path)
    with np.load(path, allow_pickle=False) as data:
        main = data['X_long' if experiment == 'dual' else 'Xsyn']
        if main.ndim != 3:
            raise HTTPException(500, 'Unexpected saved sequence shape')
        n, length, features = main.shape
        if window >= n or feature >= features:
            raise HTTPException(400, f'Choose window 0–{n-1} and feature 0–{features-1}')
        values = main[window, :, feature]
        rows = [{'step': i + 1, 'value': number(v)} for i, v in enumerate(values)]
        short_length = None
        matches_tail = None
        if experiment == 'dual':
            short = data['X_short']
            if short.ndim != 3 or short.shape[0] != n or short.shape[2] != features or not 0 < short.shape[1] <= length:
                raise HTTPException(500, 'Incompatible short and long arrays')
            short_length = int(short.shape[1])
            matches_tail = bool(np.allclose(short[window], main[window, -short_length:], equal_nan=True))
            # Align short window with the final time steps of the long window.
            for i, row in enumerate(rows):
                row['short'] = number(short[window, i - (length - short_length), feature]) if i >= length - short_length else None
        reference, reference_note = source_reference(dataset_id, data, main, window, feature, experiment)
        if reference is not None:
            for row, reading in zip(rows, reference):
                row['reference'] = number(reading)
        expected_names = SENSORS if dataset_id in ('FD001', 'FD002') and features == len(SENSORS) else []
        return {
            'sensor_names': expected_names,
            'sensor_order_note': 'Names follow the supplied preprocessing notebooks; diffusion artifact feature order is not independently verified.',
            'reference_note': reference_note,
            'reference_available': reference is not None,
            'output_statistics': stats(values),
            'reference_statistics': stats(reference) if reference is not None else None,
            'dataset_id': dataset_id, 'experiment': experiment,
            'source_file': path.name, 'window': window, 'feature': feature,
            'window_count': int(n), 'feature_count': int(features),
            'window_length': int(length), 'short_length': short_length,
            'short_matches_long_tail': matches_tail,
            'rul': optional_value(data, 'y' if experiment == 'dual' else 'rul', window),
            'rul_scale': 'stored conditioning scale; not verified as cycles' if experiment == 'joint' else 'saved RUL label (cycles)',
            'saved_regime': optional_value(data, 'regime', window),
            'source_index': optional_value(data, 'source_indices', window),
            'readings': rows,
        }


@router.get('/routing-inspect')
def routing_inspect(
    dataset_id: str,
    split: Literal['train', 'val', 'test', 'synthetic'] = 'synthetic',
    window: int = Query(0, ge=0),
):
    """Explain a stored decision and count unique assignments for one split."""
    check_id(dataset_id)
    folder = JOINT / 'routing' / dataset_id
    path = folder / 'routing_decisions.npz'
    config_path = folder / 'router.json'
    require_file(path)
    require_file(config_path)
    config = json.loads(config_path.read_text())
    lo, hi = float(config['lo']), float(config['hi'])
    with np.load(path, allow_pickle=False) as data:
        scores = data[f'g_{split}']
        branches = data[f'branch_{split}']
        if scores.ndim != 1 or branches.shape != scores.shape:
            raise HTTPException(500, 'Incompatible routing arrays')
        if not np.isin(branches, [0, 1, 2]).all():
            raise HTTPException(500, 'Unexpected routing code')
        n = len(branches)
        if window >= n:
            raise HTTPException(400, f'Choose window 0–{n-1}')
        score = number(scores[window])
        code = int(branches[window])
        expected = 2 if score is None else 0 if score < lo else 1 if score >= hi else 2
        names = ['short', 'long', 'both']
        if code != expected:
            explanation = 'Saved assignment differs from the current threshold rule. Check experiment provenance.'
        elif score is None:
            explanation = 'Gradualness is undefined. The saved decision uses both branches.'
        elif code == 0:
            explanation = 'The score is below the lower threshold, so the short branch is selected.'
        elif code == 1:
            explanation = 'The score reaches or exceeds the upper threshold, so the long branch is selected.'
        else:
            explanation = 'The score lies between the thresholds, so both branches are selected.'
        distribution = []
        for c, name in enumerate(names):
            count = int(np.count_nonzero(branches == c))
            distribution.append({'branch': name, 'count': count, 'percentage': 100 * count / n})
        return {
            'dataset_id': dataset_id, 'split': split, 'window': window,
            'window_count': n, 'gradualness': score, 'branch': names[code],
            'lower_threshold': lo, 'upper_threshold': hi,
            'short_window': config['short_window'], 'long_window': config['long_window'],
            'explanation': explanation, 'distribution': distribution,
            'saved_regime': optional_value(data, 'saved_regime', window) if split == 'synthetic' else None,
        }
