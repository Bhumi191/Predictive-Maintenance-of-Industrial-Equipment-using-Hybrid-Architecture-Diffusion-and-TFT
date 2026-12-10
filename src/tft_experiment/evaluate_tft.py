"""Evaluate saved dual-window TFTs; fit fusion on validation only, test once."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .tft_dataset import load_split, make_loader, ROUTING_DIR
from .tft_model import TFTRegressor
from .train_tft import choose_device

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / 'outputs' / 'tft'


def load_model(dataset, branch, variant, device, output_dir=OUTPUT_DIR):
    """Reload the best full-training checkpoint, never a smoke checkpoint."""
    path = Path(output_dir) / dataset / 'full' / variant / branch / 'best.pt'
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if (ckpt.get('dataset_id'), ckpt.get('branch'), ckpt.get('variant'), ckpt.get('smoke')) != (dataset, branch, variant, False):
        raise ValueError(f'Checkpoint metadata mismatch: {path}')
    model = TFTRegressor(**ckpt['config'])
    model.load_state_dict(ckpt['model_state'])
    return model.to(device).eval(), ckpt


@torch.inference_mode()
def predict(model, X, y, device, batch_size=64):
    """Return predictions in cycles; labels are not supplied to the model."""
    predictions, sensor, attention = [], [], []
    for x, _ in make_loader(X, y, batch_size=batch_size):
        pred, info = model(x.to(device), return_explanation=True)
        predictions.append(pred.cpu().numpy())
        sensor.append(info['sensor_weights'].mean(dim=1).cpu().numpy())
        attention.append(info['temporal_attention'].cpu().numpy())
    result = tuple(np.concatenate(items, axis=0) for items in (predictions, sensor, attention))
    if not all(np.isfinite(a).all() for a in result):
        raise ValueError('Non-finite model output')
    return result


def metrics(y, pred):
    """Report errors against the stored capped RUL targets (0–125 cycles)."""
    e = np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if not e.size:
        return None
    if not np.isfinite(e).all():
        raise ValueError('Non-finite prediction errors')
    # Late predictions (positive errors) receive a steeper asymmetric penalty.
    score = np.expm1(np.where(e < 0, -e / 13.0, e / 10.0)).sum()
    return {'samples': int(e.size), 'mae': float(np.abs(e).mean()),
            'rmse': float(np.sqrt(np.mean(e ** 2))), 'nasa_score': float(score)}


def fit_fusion(y, short, long, route):
    """Find the MSE-optimal convex short weight on validation Both samples."""
    mask = route == 2
    d = (short[mask] - long[mask]).astype(np.float64)
    target = (y[mask] - long[mask]).astype(np.float64)
    denom = float(np.dot(d, d))
    w = float(np.clip(np.dot(d, target) / denom, 0, 1)) if denom > 1e-12 else 0.5
    return w, int(mask.sum())


def route_predictions(short, long, route, weight):
    """0=short, 1=long, 2=both. Use the frozen validation fusion weight."""
    if not np.isin(route, (0, 1, 2)).all():
        raise ValueError('Unrecognized route')
    return np.where(route == 0, short, np.where(route == 1, long, weight * short + (1-weight) * long))


def evaluate(dataset, variant, device, output_dir=OUTPUT_DIR, routing_dir=ROUTING_DIR):
    """Evaluate aligned branches, saving JSON for API use and numerical arrays."""
    models, checkpoints = {}, {}
    for branch in ('short', 'long'):
        models[branch], checkpoints[branch] = load_model(dataset, branch, variant, device, output_dir)
    predictions = {}
    for split in ('val', 'test'):
        xs, ys, rs = load_split(dataset, 'short', split, routing_dir)
        xl, yl, rl = load_split(dataset, 'long', split, routing_dir)
        if not (np.array_equal(ys, yl) and np.array_equal(rs, rl) and np.allclose(xs, xl[:, -15:, :])):
            raise ValueError(f'Misaligned {split} arrays')
        ps, ss, ats = predict(models['short'], xs, ys, device)
        pl, sl, atl = predict(models['long'], xl, yl, device)
        predictions[split] = {'actual_rul': ys, 'route': rs, 'short': ps, 'long': pl,
                              'short_sensor_weights': ss, 'long_sensor_weights': sl,
                              'short_attention': ats, 'long_attention': atl}
        if split == 'val':
            weight, n_both = fit_fusion(ys, ps, pl, rs)
        # The weight is fit above, before any test predictions are processed.
        predictions[split]['hybrid'] = route_predictions(ps, pl, rs, weight)
        predictions[split]['average'] = (ps + pl) / 2
    report = {'dataset_id': dataset, 'variant': variant, 'target': 'capped RUL (0–125 cycles)',
              'fusion': {'short_weight': weight, 'long_weight': 1-weight,
                         'fitted_on': 'validation Both branch only', 'validation_both_samples': n_both},
              'best_epochs': {b: c['epoch'] for b, c in checkpoints.items()}}
    for split, p in predictions.items():
        report[split] = {b: metrics(p['actual_rul'], p[b]) for b in ('short', 'long', 'average', 'hybrid')}
        report[split]['route_counts'] = {b: int((p['route'] == i).sum()) for i, b in enumerate(('short', 'long', 'both'))}
        report[split]['hybrid_by_route'] = {b: metrics(p['actual_rul'][p['route']==i], p['hybrid'][p['route']==i]) for i,b in enumerate(('short','long','both'))}
    test = predictions['test']
    report['test_predictions'] = [{'window_index': i, 'actual_rul': float(test['actual_rul'][i]),
                                   'short_rul': float(test['short'][i]), 'long_rul': float(test['long'][i]),
                                   'predicted_rul': float(test['hybrid'][i]),
                                   'route': ('short','long','both')[int(test['route'][i])]}
                                  for i in range(len(test['actual_rul']))]
    report['explainability'] = {b: {'sensor_weights': test[f'{b}_sensor_weights'].mean(0).tolist(),
                                    'temporal_attention': test[f'{b}_attention'].mean(0).tolist()}
                                for b in ('short', 'long')}
    folder = Path(output_dir) / dataset / 'full' / variant
    (folder / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    np.savez_compressed(folder / 'test_predictions.npz', **test)
    print(f'\n{dataset} | {variant} | capped RUL targets')
    print(f'Fusion weights (validation only): short={weight:.4f}, long={1-weight:.4f} | Both samples={n_both}')
    for split in ('val','test'):
        print(f'\n{split.upper()} | routing counts: {report[split]["route_counts"]}')
        for b in ('short','long','average','hybrid'):
            m = report[split][b]
            print(f'{b:8s} MAE={m["mae"]:.2f} | RMSE={m["rmse"]:.2f} | NASA score (capped)={m["nasa_score"]:.2f}')
    print('Saved:', folder / 'metrics.json')
    print('Saved:', folder / 'test_predictions.npz')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['FD001','FD002','both'], default='FD001')
    parser.add_argument('--variant', choices=['real_only','augmented'], default='real_only')
    parser.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='auto')
    args = parser.parse_args()
    device = choose_device(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    for ds in ('FD001','FD002') if args.dataset == 'both' else (args.dataset,):
        evaluate(ds, args.variant, device)


if __name__ == '__main__':
    main()
