"""Read-only checks for the exported short/long TFT branch datasets."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ROUTING = ROOT / 'outputs' / 'diffusion_joint' / 'routing'
PROCESSED = ROOT / 'data' / 'processed'


def check(condition, message):
    # Fail explicitly even if Python is run with optimisation enabled.
    if not condition:
        raise ValueError(message)


def audit_dataset(dataset):
    folder = ROUTING / dataset
    print('\n' + '=' * 55)
    print('DATASET:', dataset)
    print('=' * 55)
    with np.load(folder / 'branch_short.npz', allow_pickle=False) as short, \
         np.load(folder / 'branch_long.npz', allow_pickle=False) as long, \
         np.load(folder / 'routing_decisions.npz', allow_pickle=False) as routes, \
         np.load(PROCESSED / f'processed_{dataset}.npz', allow_pickle=False) as processed:
        # Check the full routing arrays before selecting branch-specific samples.
        for split in ('train', 'synthetic', 'val', 'test'):
            r = routes[f'branch_{split}']
            check(r.ndim == 1 and np.isin(r, [0, 1, 2]).all(),
                  f'{dataset} {split}: invalid route codes')
            if split != 'synthetic':
                label_key = {'train': 'ytr', 'val': 'yva', 'test': 'yte'}[split]
                check(r.shape == processed[label_key].shape,
                      f'{dataset} {split}: routing/processed label count mismatch')
            counts = {int(k): int(v) for k, v in zip(*np.unique(r, return_counts=True))}
            print(f'{split} routing counts: {counts}')

        # 0 = short, 1 = long, 2 = both; validation/test stay unfiltered.
        for name, data, length, code in [('SHORT', short, 15, 0), ('LONG', long, 30, 1)]:
            print('\nBRANCH:', name)
            for split in ('train', 'synthetic', 'val', 'test'):
                X, y = data[f'X_{split}'], data[f'y_{split}']
                r = routes[f'branch_{split}']
                mask = (r == code) | (r == 2) if split in ('train', 'synthetic') else np.ones(len(r), dtype=bool)
                prefix = f'{dataset} {name} {split}'
                check(X.ndim == 3 and X.shape[1:] == (length, 14), f'{prefix}: incorrect input shape')
                check(y.shape == (len(X),) and len(X) > 0, f'{prefix}: missing or misaligned targets')
                check(np.isfinite(X).all() and np.isfinite(y).all(), f'{prefix}: NaN or infinity')
                check(((y >= 0) & (y <= 125)).all(), f'{prefix}: target outside [0, 125]')
                check(np.array_equal(data[f'route_{split}'], r[mask]), f'{prefix}: route mismatch')
                check(len(X) == int(mask.sum()), f'{prefix}: count mismatch')
                if split != 'synthetic':
                    key = {'train': 'ytr', 'val': 'yva', 'test': 'yte'}[split]
                    check(np.allclose(y, processed[key][mask], rtol=0, atol=1e-5),
                          f'{prefix}: targets do not match processed data order')
                print(f'{split:10} X={X.shape}  y={y.shape}  RUL={y.min():.2f}..{y.max():.2f}')

        # Both models must evaluate the same operating points in the same order.
        for split in ('val', 'test'):
            check(np.array_equal(short[f'y_{split}'], long[f'y_{split}']), f'{split}: label mismatch')
            check(np.allclose(short[f'X_{split}'], long[f'X_{split}'][:, -15:, :]), f'{split}: window mismatch')
            print(f'{split}: same labels, same routes, last 15 cycles match')

        # This is a consistency check, not proof of synthetic generation provenance.
        if 'source_indices' in routes.files:
            idx = routes['source_indices']
            valid = (idx.ndim == 1 and np.issubdtype(idx.dtype, np.integer)
                     and len(idx) == len(routes['branch_synthetic'])
                     and ((idx >= 0) & (idx < len(processed['ytr']))).all())
            print('Synthetic source indices within training array bounds:', bool(valid))
        else:
            print('Synthetic source indices: not stored')
        print('Basic data checks passed:', dataset)


def main():
    print('Python:', sys.version.split()[0])
    print('PyTorch:', torch.__version__)
    print('NumPy:', np.__version__)
    print('MPS available:', torch.backends.mps.is_available())
    for dataset in ('FD001', 'FD002'):
        audit_dataset(dataset)
    print('\nALL BASIC TFT DATA CHECKS PASSED')
    print('Note: synthetic provenance and train-only threshold fitting require code review.')


if __name__ == '__main__':
    main()
