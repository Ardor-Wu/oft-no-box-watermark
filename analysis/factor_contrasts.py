"""Factor analysis for ER on the configuration grid (Tables 1 and 5).

For a focal factor, ordered surrogate-victim configuration pairs are grouped by
the surrogate's and the victim's values of the other three factors. The 56
groups that contain both Same and Different pairs give 112 Same and 112
Different pairs; the estimate is mean ER over the Same pairs minus mean ER over
the Different pairs, per victim index, and the combined value averages the two
victim indices.

Intervals are 95% percentile intervals over 10,000 resamples. Images are
resampled within each dataset and shared by all runs on that dataset. For OFT,
source indices are also resampled, once per watermarking method and shared by
its configurations and both victim indices; every cell still excludes its
victim's index. For Hu et al.'s attack only images are resampled, because each
cell is one recorded k=49 ensemble run. Victim checkpoints are held fixed.

    python analysis/factor_contrasts.py           # rewrite the CSV
    python analysis/factor_contrasts.py --check   # compare with the CSV
"""
import argparse

import numpy as np

from grid import (BITS, CONFIGS, DATASET, FACTORS, METHOD, RESULTS, REPLICATES, evaded, factors,
                  image_draws, load_outcomes, percentile_interval, source_draws)
from standard_grid_intervals import check, write

OUTPUT = RESULTS / 'standard_grid' / 'factor_contrasts.csv'
FIELDS = ('attack', 'factor', 'victim', 'same_er', 'different_er', 'diff_pp', 'lower_pp', 'upper_pp',
          'replicates', 'resampling')


def pair_weights():
    """[factor, victim_config, source_config]: (Same weights, Different weights)."""
    values = [factors(c) for c in CONFIGS]
    same, different = np.zeros((4, 16, 16)), np.zeros((4, 16, 16))
    for f in range(4):
        others = [i for i in range(4) if i != f]
        for v in range(16):
            for s in range(16):
                if v == s:
                    continue
                if values[v][f] == values[s][f]:
                    same[f, v, s] = 1
                elif any(values[v][i] != values[s][i] for i in others):
                    # A pair differing only in the focal factor belongs to a dropped group.
                    different[f, v, s] = 1
        assert same[f].sum() == 112 and different[f].sum() == 112
    return same / 112, different / 112


def compute():
    data = load_outcomes()
    oft = evaded(data['oft_bit_errors'].astype(np.int64), BITS[None, :, None, None, None])
    for v in range(2):
        oft[v][:, :, v] = 0                     # excluded slot; its source weight is always zero
    hu = evaded(data['hu_bit_errors'].astype(np.int64), BITS[None, :, None, None])
    same, different = pair_weights()
    eligible = np.stack([np.arange(50) != v for v in range(2)])       # [victim_index, source]
    dataset = np.stack([DATASET == d for d in (0, 1)]).astype(float)   # [dataset, victim_config]
    method = np.stack([METHOD == m for m in (0, 1)]).astype(float)     # [method, source_config]

    def oft_estimates(coefficients, images, sources):
        """[replicate, factor, victim_index] for image/source multiplicities."""
        pool = sources[:, None, :, :] * eligible[None, :, None, :]     # [b, victim, method, source]
        pool = pool / pool.sum(axis=-1, keepdims=True)
        # ER summed over the cells of each (dataset, method): [factor, victim, dataset, method, image, source]
        table = np.einsum('fcs,dc,ms,vcski->fvdmik', coefficients, dataset, method, oft, optimize=True)
        by_source = np.einsum('bdi,fvdmik->bfvmk', images, table, optimize=True) / 100
        return np.einsum('bfvmk,bvmk->bfv', by_source, pool, optimize=True)

    def hu_estimates(coefficients, images):
        table = np.einsum('fcs,dc,vcsi->fvdi', coefficients, dataset, hu, optimize=True)
        return np.einsum('bdi,fvdi->bfv', images, table, optimize=True) / 100

    images, sources = image_draws(), source_draws()
    one_image, one_source = np.ones((1, 2, 100)), np.ones((1, 2, 50))
    views = {'combined': lambda a: a.mean(axis=-1), 'victim1': lambda a: a[..., 0], 'victim2': lambda a: a[..., 1]}
    rows = []
    for attack, estimate, uniform, draws, label in (
            ('oft', oft_estimates, (one_image, one_source), (images, sources), 'images and source checkpoints'),
            ('hu', hu_estimates, (one_image,), (images,), 'images')):
        point_same, point_different = estimate(same, *uniform)[0], estimate(different, *uniform)[0]
        replicates = estimate(same - different, *draws)
        for victim, view in views.items():
            lower, upper = percentile_interval(view(replicates))
            for name in ('method', 'architecture', 'secret_length', 'training_data'):
                f = FACTORS.index(name)
                s, d = float(view(point_same)[f]), float(view(point_different)[f])
                rows.append(dict(attack=attack, factor=name, victim=victim, same_er=s, different_er=d,
                                 diff_pp=100 * (s - d), lower_pp=100 * float(lower[f]), upper_pp=100 * float(upper[f]),
                                 replicates=REPLICATES, resampling=label))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--check', action='store_true', help='compare with the stored CSV instead of rewriting it')
    args = parser.parse_args()
    result = compute()
    if args.check:
        check(result, OUTPUT, ('same_er', 'different_er', 'diff_pp', 'lower_pp', 'upper_pp'))
    else:
        write(result, OUTPUT, FIELDS)
