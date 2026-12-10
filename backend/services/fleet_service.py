"""Operator-facing maintenance status from verified saved TFT evaluation predictions.
These are benchmark snapshots, not live industrial safety assessments.
"""
import math
import re
from typing import Literal
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, HTTPException
from backend.services.dataset_service import get_all_engines
from backend.services import tft_service as tft

router = APIRouter(prefix='/api/v1', tags=['Equipment Health and Maintenance'])
CRITICAL_RUL = 15.0
ATTENTION_RUL = 30.0
POLICY = {'critical_at_or_below': CRITICAL_RUL, 'attention_at_or_below': ATTENTION_RUL,
          'unit': 'operating cycles', 'type': 'illustrative research-demo thresholds'}


def classify(rul):
    if rul is None:
        return 'unknown', 'Not evaluated', 'Compatible model evaluation required.'
    if rul <= CRITICAL_RUL:
        return 'critical', 'Critical', 'Prioritise inspection and review maintenance needs.'
    if rul <= ATTENTION_RUL:
        return 'attention', 'Attention required', 'Plan maintenance and monitor condition.'
    return 'healthy', 'Healthy (estimated)', 'Continue monitoring; condition is not safety-certified.'


def verified_predictions(dataset_id, variant, engines):
    """Verify the saved prediction-to-engine mapping, routing and evaluation freshness."""
    report = tft.report(dataset_id, variant)
    path = tft.folder(dataset_id, variant) / 'metrics.json'
    stamp = path.stat().st_mtime_ns
    xs, ys, rs = tft.load_split(dataset_id, 'short', 'test', tft.ROUTING_DIR)
    xl, yl, rl = tft.load_split(dataset_id, 'long', 'test', tft.ROUTING_DIR)
    if not len(yl) or not (np.array_equal(ys, yl) and np.array_equal(rs, rl) and np.allclose(xs, xl[:, -15:, :])):
        raise ValueError('Test branches do not align.')
    tft.engine_index(dataset_id, 1, xl, yl)
    if sorted(int(e['engine_id']) for e in engines) != list(range(1, len(yl) + 1)):
        raise ValueError('Equipment IDs do not match evaluated windows.')
    rows = report['test_predictions']
    if len(rows) != len(yl):
        raise ValueError('Prediction count does not match equipment count.')
    indexed = {r['window_index']: r for r in rows}
    if set(indexed) != set(range(len(yl))):
        raise ValueError('Saved prediction indexes are invalid.')
    weight = float(report['fusion']['short_weight'])
    if not 0 <= weight <= 1:
        raise ValueError('Invalid fusion weights.')
    output = {}
    for i in range(len(yl)):
        row = indexed[i]
        short, long, final = (float(row[k]) for k in ('short_rul', 'long_rul', 'predicted_rul'))
        if not all(math.isfinite(v) and 0 <= v <= tft.RUL_CAP for v in (short, long, final)):
            raise ValueError('Invalid prediction values.')
        route = int(rl[i])
        expected = short if route == 0 else long if route == 1 else weight * short + (1-weight)*long
        if row['route'] != ('short', 'long', 'both')[route] or float(row['actual_rul']) != float(yl[i]) or not math.isclose(final, expected, rel_tol=1e-5, abs_tol=1e-4):
            raise ValueError('Saved predictions do not match the current labels or routing.')
        output[i+1] = (final, row['route'])
    # A snapshot cannot be advertised as current after its source artifacts change.
    inputs = [tft.PROCESSED_DIR / f'processed_{dataset_id}.npz',
              tft.RAW_DIR / f'test_{dataset_id}.txt', tft.RAW_DIR / f'RUL_{dataset_id}.txt']
    inputs.extend(tft.ROUTING_DIR / dataset_id / f'branch_{b}.npz' for b in ('short','long'))
    if any(p.stat().st_mtime_ns > stamp for p in inputs):
        raise ValueError('Input files changed since evaluation. Re-evaluate before showing health status.')
    if path.stat().st_mtime_ns != stamp:
        raise ValueError('Evaluation changed while loading; refresh again.')
    return output, str(stamp), datetime.fromtimestamp(stamp/1e9, timezone.utc).isoformat()


def dataset_snapshot(dataset_id, split, variant):
    if not re.fullmatch(r'FD[0-9]+', dataset_id):
        raise HTTPException(422, 'Invalid dataset ID.')
    try:
        raw = get_all_engines(dataset_id, split)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(422, 'Cannot read equipment records.') from exc
    rows = raw['engines']
    predictions, revision, evaluated_at = {}, None, None
    reason = None
    if split != 'test':
        reason = 'Health predictions are available only for the final saved test window, not training trajectories.'
    elif dataset_id not in ('FD001', 'FD002'):
        reason = 'No compatible TFT model has been evaluated for this dataset.'
    else:
        try:
            predictions, revision, evaluated_at = verified_predictions(dataset_id, variant, rows)
        except HTTPException as exc:
            reason = str(exc.detail)
        except (ValueError, KeyError, RuntimeError, OSError, TypeError, OverflowError) as exc:
            reason = f'Cannot verify evaluated predictions: {exc}'
    result = []
    for engine in rows:
        engine_id = int(engine['engine_id'])
        rul, route = predictions.get(engine_id, (None, None))
        severity, status, recommendation = classify(rul)
        result.append({**engine, 'dataset_id': dataset_id, 'split': split,
                       'predicted_rul': rul, 'health_status': status, 'severity': severity,
                       'recommendation': recommendation, 'route': route,
                       'evaluation_revision': revision, 'evaluated_at': evaluated_at})
    return result, reason


def fleet_snapshot(dataset_id, split, variant):
    ids = [dataset_id]
    if dataset_id == 'all':
        ids = sorted({p.stem.split('_', 1)[1] for p in tft.RAW_DIR.glob(f'{split}_FD*.txt')
                      if re.fullmatch(r'FD[0-9]+', p.stem.split('_', 1)[1])})
    rows, notes = [], []
    for ds in ids:
        try:
            items, reason = dataset_snapshot(ds, split, variant)
            rows.extend(items)
            if reason:
                notes.append({'dataset_id': ds, 'message': reason})
        except HTTPException as exc:
            if dataset_id != 'all':
                raise
            notes.append({'dataset_id': ds, 'message': str(exc.detail)})
    order = {'critical': 0, 'attention': 1, 'healthy': 2, 'unknown': 3}
    rows.sort(key=lambda e: (order[e['severity']], e['predicted_rul'] if e['predicted_rul'] is not None else math.inf, e['dataset_id'], e['engine_id']))
    counts = {s: sum(e['severity'] == s for e in rows) for s in order}
    alerts = [{'id': f"{e['dataset_id']}:{e['engine_id']}:{variant}:{e['evaluation_revision']}:{e['severity']}:{CRITICAL_RUL}:{ATTENTION_RUL}",
               'dataset_id': e['dataset_id'], 'engine_id': e['engine_id'], 'engine_name': e['engine_name'],
               'severity': e['severity'], 'predicted_rul': e['predicted_rul'], 'message': e['recommendation'],
               'evaluated_at': e['evaluated_at']} for e in rows if e['severity'] in ('critical','attention')]
    return {'dataset_id': dataset_id, 'split': split, 'variant': variant, 'total_engines': len(rows),
            'engines': rows, 'counts': counts, 'alerts': alerts, 'total_alerts': len(alerts), 'notes': notes,
            'policy': POLICY, 'source': 'Saved evaluated auto-routed TFT predictions on final test windows',
            'disclaimer': 'Benchmark snapshot. Estimated maintenance priorities, not live or certified safety assessments.'}


@router.get('/fleet-health')
def fleet_health(dataset_id: str = 'FD001', split: Literal['train','test'] = 'test', variant: tft.Variant = 'real_only'):
    return fleet_snapshot(dataset_id, split, variant)


@router.get('/maintenance')
def maintenance(dataset_id: str = 'FD001', variant: tft.Variant = 'real_only'):
    return fleet_snapshot(dataset_id, 'test', variant)


@router.get('/notifications')
def notifications(dataset_id: str = 'FD001', variant: tft.Variant = 'real_only'):
    return fleet_snapshot(dataset_id, 'test', variant)
