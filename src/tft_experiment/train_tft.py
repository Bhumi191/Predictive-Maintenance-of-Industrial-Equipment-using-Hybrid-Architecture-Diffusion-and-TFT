"""Train independent short/long TFT models using existing routed data."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .tft_dataset import build_train_val_loaders, WINDOW_LENGTHS, RUL_CAP
from .tft_model import TFTRegressor

ROOT = Path(__file__).resolve().parents[2]


def choose_device(name):
    """Prefer Apple MPS, then CUDA, then CPU; allow explicit override."""
    if name == 'auto':
        name = ('mps' if torch.backends.mps.is_available() else
                'cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable; use --device cpu.')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu.')
    return torch.device(name)


def run_epoch(model, loader, device, optimizer=None, max_batches=None):
    """Train or validate; targets are labels only, not model inputs."""
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.MSELoss()
    squared = absolute = 0.0
    count = 0
    with torch.set_grad_enabled(training):
        for step, (x, y) in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            # Scale the loss, while predictions and reported errors remain in cycles.
            loss = loss_fn(prediction / RUL_CAP, y / RUL_CAP)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite loss encountered.')
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            errors = (prediction.detach() - y).float()
            squared += errors.square().sum().item()
            absolute += errors.abs().sum().item()
            count += y.numel()
    if not count:
        raise RuntimeError('No batches processed.')
    return {'loss': squared / count / RUL_CAP**2, 'mae': absolute / count,
            'rmse': math.sqrt(squared / count), 'samples': count}


def train_branch(args, branch, device):
    """Save the best validation checkpoint and full epoch history for one branch."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train, val, _, info = build_train_val_loaders(args.dataset, branch,
        batch_size=args.batch_size, include_synthetic=args.include_synthetic, seed=args.seed)
    config = {'window_length': WINDOW_LENGTHS[branch], 'n_features': 14,
              'hidden_size': args.hidden_size, 'heads': 4, 'dropout': 0.1,
              'rul_cap': RUL_CAP}
    model = TFTRegressor(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    variant = 'augmented' if args.include_synthetic else 'real_only'
    run = ROOT / 'outputs' / 'tft' / args.dataset / ('smoke' if args.smoke else 'full') / variant / branch
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'best.pt').exists() and not args.overwrite:
        raise FileExistsError(f'{run}/best.pt already exists; use --overwrite only to replace it.')
    if args.overwrite:
        for filename in ('best.pt', 'history.json'):
            (run / filename).unlink(missing_ok=True)
    print(f'\n{args.dataset} | {branch.upper()} | {variant} | {device}', flush=True)
    print('Data:', info, '| Parameters:', sum(p.numel() for p in model.parameters()), flush=True)
    history = []
    best = float('inf')
    best_epoch = None
    limit = 20 if args.smoke else None
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        tr = run_epoch(model, train, device, optimizer, limit)
        va = run_epoch(model, val, device, max_batches=limit)
        record = {'epoch': epoch, 'train_loss': tr['loss'], 'val_loss': va['loss'],
                  'train_mae': tr['mae'], 'val_mae': va['mae'], 'val_rmse': va['rmse'],
                  'train_samples': tr['samples'], 'val_samples': va['samples'],
                  'seconds': round(time.perf_counter() - start, 2)}
        history.append(record)
        if va['loss'] < best:
            best = va['loss']
            best_epoch = epoch
            checkpoint = {'architecture': 'encoder_tft_rul', 'config': config,
                'model_state': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'dataset_id': args.dataset, 'branch': branch, 'variant': variant,
                'smoke': args.smoke, 'epoch': epoch, 'validation': va, 'data': info,
                'seed': args.seed}
            torch.save(checkpoint, run / 'best.tmp')
            (run / 'best.tmp').replace(run / 'best.pt')
        payload = {'dataset_id': args.dataset, 'branch': branch, 'variant': variant,
                   'smoke': args.smoke, 'config': config, 'data': info,
                   'best_epoch': best_epoch, 'history': history}
        (run / 'history.tmp').write_text(json.dumps(payload, indent=2))
        (run / 'history.tmp').replace(run / 'history.json')
        print(f'Epoch {epoch}/{args.epochs} | train loss {tr["loss"]:.6f} | '
              f'val loss {va["loss"]:.6f} | val MAE {va["mae"]:.2f} | '
              f'val RMSE {va["rmse"]:.2f} cycles | {record["seconds"]:.1f}s', flush=True)
    print('Saved:', run / 'best.pt', flush=True)
    print('Saved:', run / 'history.json', flush=True)
    if args.smoke:
        print('SMOKE TEST ONLY: limited batches; not final model performance.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['FD001', 'FD002'], default='FD001')
    parser.add_argument('--branch', choices=['short', 'long', 'both'], default='both')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--hidden-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--include-synthetic', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Limit each split to 20 batches; separate output folder.')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.hidden_size < 4 or args.hidden_size % 4 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('Positive epochs, batch size and learning rate; hidden size must be divisible by 4.')
    device = choose_device(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    for branch in ('short', 'long') if args.branch == 'both' else (args.branch,):
        train_branch(args, branch, device)


if __name__ == '__main__':
    main()
