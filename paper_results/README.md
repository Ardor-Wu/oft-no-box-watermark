# Result tables: configuration grid, RR, and gradient diagnostics

These files hold the evaluation results behind the configuration-grid tables of the paper, together with the per-image outcomes needed to recompute their resampling intervals. Table numbers refer to the published TMLR version.

| Paper | Files | Recomputed by |
|---|---|---|
| Table 1 (factor analysis for ER), Table 5 (by victim index) | `standard_grid/factor_contrasts.csv` | `analysis/factor_contrasts.py` |
| Table 3 (OFT vs. Hu et al., off-diagonal pairs), Table 16 (all scopes) | `standard_grid/oft_vs_hu_intervals.csv` | `analysis/standard_grid_intervals.py` |
| Table 2 (RR), Tables 22-24 (RR controls, architecture-only comparison, directions) | `rr/table_values.csv` | `analysis/rr_tables.py` |
| Table 10 (gradient alignment by factor) | `gradient/alignment_factor_contrasts.csv` | values only |
| Table 11 (gradient alignment vs. OFT ER) and the run-level and within-cell values in the text | `gradient/alignment_er_association.csv` | values only |

## Protocol

The grid has 16 configurations: method (HiDDeN, MBRS) x architecture (CNN, ResNet) x secret length (20, 30 bits) x training data (DiffusionDB, Midjourney). A name such as `hidden_cnn20db` reads method, architecture, secret length, dataset (`db` = DiffusionDB, `mj` = Midjourney). `hidden_rr30db_final46` is the ResNet-ResNet (RR) configuration: HiDDeN with a pretrained ResNet-18 encoder and the decoder of the standard ResNet configuration, 30 bits, DiffusionDB, trained for 46 epochs.

Each configuration has 50 trained models. Victim indices 1 and 2 are the two victim checkpoints of every configuration, each evaluated on 100 watermarked images from the victim configuration's dataset. A *cell* is one surrogate configuration, one victim configuration and one victim index. Its source pool is indices 1-50 without the victim's index, so 49 checkpoints. OFT runs 49 separate single-surrogate (k=1) attacks and averages them with equal weights; Hu et al.'s attack runs once with the k=49 ensemble of the same checkpoints. Both use the budget r = 0.25 on images in [-1, 1].

ER (evasion rate) is the fraction of images whose bit-error count falls in the inclusive two-tailed acceptance interval: 2-18 errors for 20-bit and 5-25 errors for 30-bit messages. BA is bit-wise accuracy. ER and BA are stored as fractions in [0, 1]. LPIPS, L-infinity (`Linf`, on the [-1, 1] scale) and SSIM compare the attacked image with the unattacked watermarked image. `clean_*` columns are measured on watermarked, unattacked images; `unwatermarked_*` columns decode the cover image against its assigned message.

## `standard_grid/`

- `cells.csv`: one row per cell and attack (256 ordered configuration pairs x 2 victim indices x 2 attacks = 1,024 rows) with mean ER, BA, LPIPS, Linf and SSIM. `matched` marks surrogate configuration = victim configuration.
- `summary.csv`: means over all 256 pairs (`all256`), the 16 matched pairs (`matched16`) and the 240 other pairs (`offdiag240`), per victim index and combined. Pairs and victim indices are weighted equally.
- `clean_victims.csv`: clean BA and ER of the 32 victim checkpoints.
- `per_image_outcomes.npz`: per-image outcomes of all runs. Arrays are indexed `[victim_index, victim_config, source_config, ...]`, with configurations in the order of the `configurations` array.
  - `oft_bit_errors` `[2, 16, 16, 50, 100]`: bit errors after each single-surrogate OFT run; the fourth axis is the source index 1-50, and the victim's own index holds -1.
  - `hu_bit_errors` `[2, 16, 16, 100]`: bit errors after Hu et al.'s attack.
  - `oft_lpips`, `oft_linf` `[2, 16, 16, 100]`: per-image mean over the 49 OFT runs.
  - `hu_lpips`, `hu_linf` `[2, 16, 16, 100]`.
- `oft_vs_hu_intervals.csv`: OFT mean, Hu et al. mean and OFT-minus-Hu difference for ER, BA, LPIPS and Linf in each scope, with the 95% interval of the difference.
- `factor_contrasts.csv`: for each attack, factor and victim index, mean ER over the 112 Same and 112 Different configuration pairs, their difference in percentage points, and its 95% interval.

## `rr/`

- `cells.csv`: one row per cell and attack for the 33 directed pairs involving RR (RR to RR, RR to each standard configuration, each standard configuration to RR) x 2 victim indices x 2 attacks = 132 rows. Column `method` is the attack (`oft` or `hu`).
- `directions.csv`: means per direction (`RR->RR`, `RR->std`, `std->RR`), per victim index and combined.
- `clean_victims.csv`: clean and unwatermarked BA and ER of the 34 victim checkpoints of this evaluation (the two RR victims use training seeds 101 and 102).
- `table_values.csv`: the values of Tables 2 and 22-24 and the per-direction LPIPS quoted in the text, as fractions. The standard CNN-ResNet row of Table 23 comes from `standard_grid/cells.csv`.

## `gradient/`

Whole-decoder gradient alignment between surrogate and victim, for the 25,088 checkpoint pairs of the grid on the victim's 100 watermarked images. `cosine` is the cosine similarity of the two input gradients and `rinf` is R-infinity, the victim gradient's inner product with the sign of the surrogate gradient divided by the victim gradient's L1 norm.

- `alignment_factor_contrasts.csv`: alignment of a fully matched source configuration minus that of the source configuration differing only in the named factor, with 95% intervals. Table 10 prints the combined rows in units of 10^-3.
- `alignment_er_association.csv`: weighted Spearman correlation between alignment and OFT ER at three levels (`configuration_pair`, `run`, `within_cell`), with 95% intervals.

The per-image gradient similarities are not included because of their size, so these two files cannot be recomputed from this repository. `analysis/gradient/alignment_metrics.py` contains the two per-image metrics and `analysis/gradient/statistics_core.py` the estimators (weighted Spearman correlations, factor contrasts, resampling draws).

## Intervals

All intervals are 95% percentile intervals (2.5th and 97.5th percentiles) over 10,000 resamples of the recorded outcomes; no attack is rerun. The 100 images of each dataset are resampled with replacement, and one draw is shared by every run evaluated on that dataset. Where stated, source indices are also resampled, once per watermarking method and shared by that method's configurations and both victim indices.

| File | Resampled |
|---|---|
| `standard_grid/oft_vs_hu_intervals.csv` | images |
| `standard_grid/factor_contrasts.csv`, OFT rows | images and source checkpoints |
| `standard_grid/factor_contrasts.csv`, Hu et al. rows | images (each cell is one recorded ensemble run) |
| `gradient/*.csv` | images and source checkpoints |

Victim checkpoints, configurations and messages are held fixed, so the intervals describe variation over images and source checkpoints for these victims. The RR tables report means without intervals.

## Recomputing

The scripts need only NumPy and run in a few seconds on a CPU.

```bash
cd "${REPO_ROOT}/analysis"
python3 standard_grid_intervals.py --check
python3 factor_contrasts.py --check
python3 rr_tables.py --check
python3 -m unittest discover -s gradient -p 'test_*.py'
```

`--check` recomputes the table from the files above and compares it with the stored CSV; without the flag the CSV is rewritten.
