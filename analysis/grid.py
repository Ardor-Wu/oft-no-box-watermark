"""Shared definitions for the configuration-grid analyses.

The grid has 2^4 = 16 configurations (method x architecture x secret length x
training data). Arrays are indexed [victim_index, victim_config, source_config,
...]; victim_index 0/1 are the paper's victim indices 1/2.
"""
import itertools
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / 'paper_results'
CONFIGS = tuple(f'{m}_{a}{b}{d}' for m, a, b, d in itertools.product(
    ('hidden', 'mbrs'), ('cnn', 'resnet'), (20, 30), ('db', 'mj')))
FACTORS = ('method', 'architecture', 'secret_length', 'training_data')
REPLICATES = 10000
IMAGE_SEED, SOURCE_SEED = 20260923, 20260925


def factors(config):
    """('hidden', 'cnn', 20, 'db') for 'hidden_cnn20db'."""
    method, rest = config.split('_')
    arch = 'resnet' if rest.startswith('resnet') else 'cnn'
    return method, arch, int(rest[len(arch):len(arch) + 2]), rest[-2:]


BITS = np.array([factors(c)[2] for c in CONFIGS])
# Images come from the victim configuration's dataset: 0 = DiffusionDB, 1 = Midjourney.
DATASET = np.array([0 if factors(c)[3] == 'db' else 1 for c in CONFIGS])
METHOD = np.array([0 if factors(c)[0] == 'hidden' else 1 for c in CONFIGS])


def evaded(bit_errors, bits):
    """Two-tailed detection: evasion iff errors lie in the inclusive interval
    [2, 18] for 20-bit and [5, 25] for 30-bit messages."""
    low = np.where(np.asarray(bits) == 20, 2, 5)
    return ((bit_errors >= low) & (bit_errors <= bits - low)).astype(np.float64)


def image_draws(replicates=REPLICATES):
    """[replicate, dataset, image] multiplicities; each dataset's 100 images are
    resampled with replacement, independently across the two datasets."""
    rng = np.random.Generator(np.random.PCG64(IMAGE_SEED))
    return rng.multinomial(100, np.full(100, .01), (replicates, 2))


def source_draws(replicates=REPLICATES):
    """[replicate, method, source index 1..50] multiplicities; source indices are
    resampled once per watermarking method and shared across its configurations."""
    rng = np.random.Generator(np.random.PCG64(SOURCE_SEED))
    return rng.multinomial(50, np.full(50, .02), (replicates, 2))


def percentile_interval(replicates):
    return np.quantile(replicates, [.025, .975], axis=0, method='linear')


def load_outcomes():
    """Per-image outcomes of the 16x16 grid (see paper_results/README.md)."""
    with np.load(RESULTS / 'standard_grid' / 'per_image_outcomes.npz') as z:
        data = {k: z[k] for k in z.files}
    assert tuple(data.pop('configurations')) == CONFIGS
    return data
