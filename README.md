# On the Limits of Transfer-based No-box Attacks on Image Watermarking

Code release for the paper [On the Limits of Transfer-based No-box Attacks on Image Watermarking](https://openreview.net/forum?id=eFyizue566) by Qilong Wu and Varun Chandrasekaran, accepted to Transactions on Machine Learning Research (TMLR).

This release contains code for evaluating transfer-based no-box attacks against image watermarking models.
It includes attack entry points, surrogate/victim training code, target-method adapters, and experiment command templates.
Datasets and most checkpoints are intentionally omitted; provide local paths or use the placeholder commands as templates.

## Install

Use Python 3.10 or newer. A CUDA-capable GPU is recommended for full experiments; CPU execution is suitable only for import checks and small smoke tests.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export REPO_ROOT="$(pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}"
```

Optional components such as OTDD or method-specific packages may require additional installation depending on the experiment.

## Quickstart

```bash
export REPO_ROOT="/path/to/oft-no-box-watermark"
cd "${REPO_ROOT}"
PYTHONPATH="${REPO_ROOT}" python3 transfer_attack.py --help
PYTHONPATH="${REPO_ROOT}" python3 train_hidden.py --help
```

The commands in `docs/EXPERIMENTS.md` use `${REPO_ROOT}` placeholders for datasets, checkpoints, and output locations. Replace those paths with your local files before running full experiments.

## Mapping to paper

- Main transfer robustness curves: `transfer_attack.py` command in `docs/EXPERIMENTS.md` section 1.
- Surrogate and victim preparation: `train_hidden.py` command in section 2.
- Factor-importance ablations: `transfer_attack.py` sweep template in section 3.
- Naive transfer baseline: `transfer_attack.py --no_optimization` command in section 4.
- Configuration-grid comparisons, factor analysis, RR summaries and their resampling intervals: analysis scripts in section 5, with the result tables and their mapping to the paper's tables in `paper_results/README.md`.
- Dataset-distance sanity check: `run_otdd.py` command in section 6.
- OFT metric tables of the earlier protocol with one victim checkpoint per configuration: `csv_results/OFT/`.

## License

This release is provided under the Creative Commons Attribution-NonCommercial 4.0 International Public License. See `LICENSE` for the full terms. Vendored third-party components retain their own license files where included.

## Citation

```bibtex
@article{wu2026limits,
  title   = {On the Limits of Transfer-based No-box Attacks on Image Watermarking},
  author  = {Wu, Qilong and Chandrasekaran, Varun},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=eFyizue566}
}
```

## Known limitations

- Sample images are not shipped.
- Large checkpoints and private datasets are not shipped; commands use local placeholder paths.
- Some target-method adapters depend on optional external packages and model weights.
- Full experiments are GPU-intensive and may require multiple hours depending on dataset size and attack settings.

## Hardware notes

Full-scale runs were designed for a CUDA GPU environment with sufficient memory for 128--256 pixel image batches. Reduce `--batch_size` for smaller GPUs or CPU-only smoke tests.
