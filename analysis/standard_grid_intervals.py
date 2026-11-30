"""OFT versus Hu et al.'s attack on the 16x16 configuration grid (Tables 3 and 16).

For every victim index, victim configuration, source configuration and image,
the paired difference is the mean of the 49 single-surrogate OFT outcomes minus
the outcome of the one k=49 ensemble run of Hu et al.'s attack. Scopes weight
their configuration pairs equally, the combined rows weight the two victim
indices equally, and all 100 images are weighted equally.

Intervals are 95% percentile intervals over 10,000 paired image resamples: the
100 images of each dataset are resampled with replacement and the same draw is
applied to every run evaluated on that dataset. Victims, source pools, messages
and the recorded attack outputs are held fixed.

    python analysis/standard_grid_intervals.py           # rewrite the CSV
    python analysis/standard_grid_intervals.py --check   # compare with the CSV
"""
import argparse
import csv

import numpy as np

from grid import BITS, DATASET, RESULTS, REPLICATES, evaded, image_draws, load_outcomes, percentile_interval

OUTPUT = RESULTS / 'standard_grid' / 'oft_vs_hu_intervals.csv'
METRICS = ('ER', 'BA', 'LPIPS', 'Linf')
SCOPES = {'all256': np.ones((16, 16), bool), 'matched16': np.eye(16, dtype=bool), 'offdiag240': ~np.eye(16, dtype=bool)}
VICTIMS = {'combined': (0, 1), 'victim1': (0,), 'victim2': (1,)}
FIELDS = ('metric', 'scope', 'victim', 'OFT_mean', 'Hu_mean', 'difference', 'lower', 'upper',
          'replicates', 'pairs', 'victim_count')


def per_image_outcomes():
    """{attack: [victim_index, victim_config, source_config, image, metric]}."""
    data = load_outcomes()
    bits = BITS[:, None, None, None]            # the victim configuration sets the length
    oft_er, oft_ba = [], []
    for v in range(2):
        # Source index v+1 is the victim's own index and is excluded in every cell.
        errors = data['oft_bit_errors'][v][:, :, np.arange(50) != v].astype(np.int64)
        assert errors.min() >= 0
        oft_er.append(evaded(errors, bits).mean(axis=2))
        oft_ba.append(((bits - errors) / bits).mean(axis=2))
    hu_errors = data['hu_bit_errors'].astype(np.int64)
    hu_bits = BITS[None, :, None, None]
    oft = np.stack([np.stack(oft_er), np.stack(oft_ba), data['oft_lpips'], data['oft_linf']], axis=-1)
    hu = np.stack([evaded(hu_errors, hu_bits), (hu_bits - hu_errors) / hu_bits,
                   data['hu_lpips'], data['hu_linf']], axis=-1)
    return oft, hu


def compute():
    oft, hu = per_image_outcomes()
    draws = image_draws()
    rows = []
    for m, metric in enumerate(METRICS):
        for scope, mask in SCOPES.items():
            for victim, selected in VICTIMS.items():
                weights = np.zeros((2, 16, 16))
                for v in selected:
                    weights[v] = mask / (mask.sum() * len(selected))
                # z[dataset, image]: weighted sum over the cells evaluated on that dataset.
                z = np.stack([np.einsum('vts,vtsi->i', weights * (DATASET == d)[None, :, None],
                                        oft[..., m] - hu[..., m]) for d in (0, 1)])
                replicates = np.einsum('di,bdi->b', z, draws) / 100
                lower, upper = percentile_interval(replicates)
                rows.append(dict(metric=metric, scope=scope, victim=victim,
                                 OFT_mean=float(np.sum(oft[..., m].mean(axis=-1) * weights)),
                                 Hu_mean=float(np.sum(hu[..., m].mean(axis=-1) * weights)),
                                 difference=float(z.sum() / 100), lower=float(lower), upper=float(upper),
                                 replicates=REPLICATES, pairs=int(mask.sum()), victim_count=len(selected)))
    return rows


def check(rows, path, numeric, tolerance=1e-9):
    with path.open(newline='') as stream:
        stored = list(csv.DictReader(stream))
    assert len(stored) == len(rows), 'row count'
    worst = 0.
    for new, old in zip(rows, stored):
        for key, value in new.items():
            if key in numeric:
                worst = max(worst, abs(value - float(old[key])))
            else:
                assert str(value) == old[key], (key, value, old[key])
    assert worst <= tolerance, worst
    print(f'{path.name}: {len(rows)} rows reproduced, maximum absolute difference {worst:.1e}')


def write(rows, path, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--check', action='store_true', help='compare with the stored CSV instead of rewriting it')
    args = parser.parse_args()
    result = compute()
    if args.check:
        check(result, OUTPUT, ('OFT_mean', 'Hu_mean', 'difference', 'lower', 'upper'))
    else:
        write(result, OUTPUT, FIELDS)
