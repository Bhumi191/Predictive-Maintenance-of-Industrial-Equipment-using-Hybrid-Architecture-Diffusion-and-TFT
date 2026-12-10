"""Load existing routed C-MAPSS windows for single-target TFT regression."""
from pathlib import Path
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
ROUTING_DIR = ROOT / 'outputs' / 'diffusion_joint' / 'routing'
WINDOW_LENGTHS = {'short': 15, 'long': 30}
N_FEATURES = 14
RUL_CAP = 125.0


def load_split(dataset_id, branch, split, routing_dir=ROUTING_DIR):
    """Read one split and verify shape, target range and branch membership."""
    if dataset_id not in ('FD001', 'FD002'):
        raise ValueError('Only FD001 and FD002 are prepared for TFT.')
    if branch not in WINDOW_LENGTHS:
        raise ValueError('Branch must be short or long.')
    if split not in ('train', 'synthetic', 'val', 'test'):
        raise ValueError('Invalid split.')

    path = Path(routing_dir) / dataset_id / f'branch_{branch}.npz'
    with np.load(path, allow_pickle=False) as data:
        X = np.asarray(data[f'X_{split}'], dtype=np.float32)
        y = np.asarray(data[f'y_{split}'], dtype=np.float32)
        routes = np.asarray(data[f'route_{split}'])

    if X.ndim != 3 or X.shape[1:] != (WINDOW_LENGTHS[branch], N_FEATURES):
        raise ValueError(f'Unexpected input shape: {X.shape}')
    if y.shape != (len(X),) or routes.shape != (len(X),):
        raise ValueError('Inputs, labels and routing decisions are not aligned.')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Non-finite sensor values or RUL labels.')
    if not ((y >= 0) & (y <= RUL_CAP)).all():
        raise ValueError('RUL labels must be in the stored 0–125 cycle range.')
    if not np.isin(routes, (0, 1, 2)).all():
        raise ValueError('Unrecognized routing code.')

    # Train exports contain only the selected branch and Both (2).
    if split in ('train', 'synthetic'):
        allowed = (0, 2) if branch == 'short' else (1, 2)
        if not np.isin(routes, allowed).all():
            raise ValueError('Unexpected branch membership in training data.')
    return X, y, routes


def make_loader(X, y, batch_size=64, shuffle=False, seed=42):
    """Convert arrays to CPU tensors; the training loop moves batches to the GPU."""
    if len(X) == 0 or batch_size < 1:
        raise ValueError('Nonempty data and positive batch size required.')
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, drop_last=False, generator=generator)


def build_train_val_loaders(dataset_id, branch, batch_size=64,
                            include_synthetic=False, seed=42,
                            routing_dir=ROUTING_DIR):
    """Build real-only baseline loaders, optionally augmenting training only."""
    X, y, _ = load_split(dataset_id, branch, 'train', routing_dir)
    real_count = len(X)
    synthetic_count = 0
    if include_synthetic:
        Xsyn, ysyn, _ = load_split(dataset_id, branch, 'synthetic', routing_dir)
        synthetic_count = len(Xsyn)
        X = np.concatenate((X, Xsyn), axis=0)
        y = np.concatenate((y, ysyn), axis=0)

    # Keep all validation samples in their original order for later fusion.
    Xval, yval, val_routes = load_split(dataset_id, branch, 'val', routing_dir)
    train_loader = make_loader(X, y, batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(Xval, yval, batch_size)
    info = {'dataset_id': dataset_id, 'branch': branch,
            'real_train': real_count, 'synthetic_train': synthetic_count,
            'train_total': len(X), 'val_total': len(Xval),
            'window_length': WINDOW_LENGTHS[branch], 'n_features': N_FEATURES}
    return train_loader, val_loader, val_routes, info


def build_test_loader(dataset_id, branch, batch_size=64, routing_dir=ROUTING_DIR):
    """Load held-out test windows only for final evaluation, with saved routes."""
    X, y, routes = load_split(dataset_id, branch, 'test', routing_dir)
    return make_loader(X, y, batch_size), routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['FD001', 'FD002'], default='FD001')
    parser.add_argument('--branch', choices=['short', 'long', 'both'], default='both')
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    branches = ('short', 'long') if args.branch == 'both' else (args.branch,)
    for branch in branches:
        train, val, _, info = build_train_val_loaders(
            args.dataset, branch, args.batch_size)
        X, y = next(iter(train))
        Xval, yval = next(iter(val))
        print('\nDATASET:', args.dataset, '| BRANCH:', branch)
        print('Real training windows:', info['real_train'])
        print('Synthetic windows used:', info['synthetic_train'])
        print('Validation windows:', info['val_total'])
        print('Training batches:', len(train))
        print('Validation batches:', len(val))
        print('Training batch X:', tuple(X.shape), '| y:', tuple(y.shape))
        print('Validation batch X:', tuple(Xval.shape), '| y:', tuple(yval.shape))
        print('Input dtype:', X.dtype, '| Target dtype:', y.dtype)
        print('DATA LOADER CHECK PASSED')


if __name__ == '__main__':
    main()
