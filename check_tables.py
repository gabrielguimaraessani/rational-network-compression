"""Cross-check the supplied numerical tables without retraining or retiming."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

ROOT = Path(__file__).resolve().parent
MODELS = {f'base_{s}_{w}': w for s in range(4) for w in (32, 48, 64, 96, 128)}
TYPES = {f'r{r}_d{d}': (r, d) for r, d in product((8, 16, 24), (3, 4))}


def inputs():
    images = load_digits().data
    assert images.shape == (1797, 64)
    assert np.array_equal(images, images.astype('u1'))
    assert sha256(images.astype('u1').tobytes()).hexdigest() == (
        '8f26b2bd9d135c256808f68f14fdabddde6d9c7f869ae419704b051f0f14b3b3')
    hashes = {
        'fit': '6065ca1dd161e58c9cb49464abdb92f08701090e78bd228254d8aefcc7cc46c5',
        'validation': 'bd344878e8fca3366aeae46679096a74e3175fb56861ae1ad4efa80768600bb4',
        'test': 'f277a79f176b517ef617f34655f0eec4b6cfb26df962f6806fd100a60dc0ff58',
    }
    with np.load(ROOT / 'data/indices.npz') as split:
        for name, digest in hashes.items():
            assert split[name].dtype.kind in 'iu'
            assert sha256(split[name].astype('<i8').tobytes()).hexdigest() == digest, name
        assert np.array_equal(np.sort(np.concatenate([split[k] for k in hashes])), np.arange(1797))
    assert {p.stem for p in (ROOT / 'data').glob('base*.npz')} == set(MODELS)


def read(name):
    frame = pd.read_csv(ROOT / name)
    assert np.isfinite(frame.select_dtypes(include='number')).all().all(), name
    if 'model' in frame:
        assert (frame.width == frame.model.map(MODELS)).all(), name
    return frame


def verify_row(row, expected):
    assert set(row.index) == set(expected)
    for key, val in expected.items():
        np.testing.assert_allclose(row[key], val, atol=1e-12, rtol=1e-10, err_msg=key)


def panel():
    raw = read('bench/panel.csv')
    cols = ['input_rank', 'output', 'method']
    summary = read('bench/summary.csv').set_index(cols, verify_integrity=True)
    grid = set(product([0, 8, 16, 24], ['10', '9', '8', '6', '4', 'contrast9'],
                       ['original4', 'scalar3', 'joint3']))
    grid.update((r, '10', 'joint4') for r in (0, 8, 16, 24))
    grid.update((r, '10', 'frozen4') for r in (8, 16, 24))
    assert set(summary.index) == grid and len(raw) == 1580
    assert not raw.duplicated(cols + ['model']).any() and (raw.n_test == 360).all()
    assert (raw.flips <= raw.unsafe).all() and (raw.rmse >= raw.floor - 1e-9).all()
    for key, z in raw.groupby(cols):
        assert set(z.model) == set(MODELS) and z.dense_slots.sum() == 122376
        e = {c: z[c].sum() for c in ('slots', 'pivot_slots', 'pivot_bytes', 'flips', 'above_010',
                                      'stored32_flips', 'pivot32_flips')}
        e.update(models=20, test_pairs=7200, peak=z.peak.max(),
                 agree_pct=100 * (1 - e['flips'] / 7200),
                 margin_safe_pct=100 * (1 - z.unsafe.sum() / 7200),
                 saving_pct=100 * (1 - e['slots'] / 122376),
                 pivot_saving_pct=100 * (1 - e['pivot_bytes'] / (4 * 122376)))
        for c in ('rmse', 'contrast_rmse', 'floor', 'stored32_rmse', 'stored32_drift',
                  'pivot32_rmse', 'pivot32_drift', 'train_rmse', 'val_rmse'):
            e[c] = np.sqrt(np.mean(z[c] ** 2))
        verify_row(summary.loc[key], e)
    return raw.set_index(['model'] + cols), summary


def timings(raw, panel_summary):
    accuracy = read('cpu/accuracy.csv').set_index(['model', 'type'], verify_integrity=True)
    keys = set(product(MODELS, ['original', *TYPES]))
    assert set(accuracy.index) == keys
    assert accuracy.drift.between(0, 0.005).all()
    for (model, name), row in accuracy.iterrows():
        r, d = TYPES.get(name, (0, 4))
        assert (row.r, row.d) == (r, d)
        ref = 0 if r == 0 else raw.loc[(model, r, '10', 'joint' + str(d)), 'stored32_rmse']
        assert abs(np.sqrt(row.mse) - ref) <= row.drift + 1e-11
    timings = []
    for seed in (432, 433, 434):
        cfg = json.loads((ROOT / f'cpu/runs/environment{seed}.json').read_text())
        assert (cfg['seed'], cfg['rounds'], cfg['reps']) == (seed, 11, 12)
        run = read(f'cpu/runs/run{seed}.csv')
        assert len(run) == 1540 and (run.nanoseconds > 0).all()
        assert set(zip(run.model, run.type, run.trial)) == {
            (m, k, j) for m, k in keys for j in range(11)}
        assert all((r, d) == TYPES.get(k, (0, 4)) for k, r, d in zip(run.type, run.r, run.d))
        assert run.groupby(['model', 'type']).checksum.nunique().eq(1).all()
        timings.append(run)
    medians = pd.concat(timings).groupby(['model', 'type']).nanoseconds.median().unstack()
    table = read('cpu/summary.csv').set_index('type', verify_integrity=True)
    assert set(table.index) == set(TYPES)
    for name, (r, d) in TYPES.items():
        baseline = panel_summary.loc[(r, '10', 'joint' + str(d))]
        metrics = accuracy.xs(name, level='type')
        e = dict(rank=r, d=d, savings=baseline.saving_pct, slots=baseline.slots,
                 rmse=np.sqrt(metrics.mse.mean()), flips=metrics.flips.sum(),
                 above010=metrics.above010.sum(), ns=medians[name].median())
        for prefix, base in [('speed', 'original'), ('incremental', f'r{r}_d4')]:
            ratios = medians[base] / medians[name]
            e[prefix + '_q1'], e[prefix], e[prefix + '_q3'] = np.percentile(ratios, [25, 50, 75])
            e['faster' if prefix == 'speed' else 'incremental_faster'] = sum(ratios > 1)
        verify_row(table.loc[name], e)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Disable Python optimization before verifying.')
    inputs()
    timings(*panel())
    print('Verified the Digits split, 1,580 fits, 140 accuracy records and 4,620 timing rows.')
