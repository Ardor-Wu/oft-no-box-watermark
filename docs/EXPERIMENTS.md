# Experiments

Set the repository root before running commands:

```bash
export REPO_ROOT="/path/to/oft-no-box-watermark"
cd "${REPO_ROOT}"
```

All commands below are placeholders that show the intended entry point, path style, and key options. Replace checkpoint and dataset paths with your local files.

## 1. OFT attack: main transfer robustness curves

Maps to the main OFT attack figures/tables comparing surrogate and victim watermarking methods, Figure 4.

```bash
PYTHONPATH="${REPO_ROOT}" python3 "${REPO_ROOT}/transfer_attack.py" \
  --sur_method hidden --vic_method mbrs \
  --sur_checkpoint "${REPO_ROOT}/models/hidden/example_surrogate.pth" \
  --vic_checkpoint "${REPO_ROOT}/models/mbrs/example_victim.pth" \
  --sur_len 30 --vic_len 30 --size 128 --batch_size 32 \
  --data_name DB --eval_dataset DB --val_dataset large_random_1k \
  --r 0.25 --results_tag paper_oft_attack
```

## 2. Surrogate training: watermark model preparation

Maps to the tables reporting surrogate/victim training configurations and clean decoding accuracy (appendix).

```bash
PYTHONPATH="${REPO_ROOT}" python3 "${REPO_ROOT}/train_hidden.py" new \
  --data-dir "${REPO_ROOT}/data" \
  --name paper_surrogate_hidden_cnn_30 \
  --dataset DB --model_type cnn --message 30 --size 128 \
  --batch-size 32 --epochs 300 --gpu 0 \
  --noise 'identity()'
```

## 3. Factor importance analysis: message, budget, and architecture sweeps

Maps to factor-importance ablations over perturbation budget, architecture, message length, and aggregation mode (appendix).

```bash
PYTHONPATH="${REPO_ROOT}" python3 "${REPO_ROOT}/transfer_attack.py" \
  --sur_method hidden --vic_method hidden \
  --sur_arch resnet --vic_arch cnn \
  --sur_len 30 --vic_len 30 --r 0.10 \
  --message_mode flip --PA mean --normalized \
  --sur_checkpoint "${REPO_ROOT}/models/hidden/factor_surrogate.pth" \
  --vic_checkpoint "${REPO_ROOT}/models/hidden/factor_victim.pth" \
  --eval_dataset DB --val_dataset large_random_1k \
  --results_tag paper_factor_importance
```

## 4. Naive transfer: no-optimization baseline

Maps to the no-optimization / naive transfer baseline, Figure 3.

```bash
PYTHONPATH="${REPO_ROOT}" python3 "${REPO_ROOT}/transfer_attack.py" \
  --no_optimization --PA mean \
  --sur_method hidden --vic_method stegastamp \
  --sur_checkpoint "${REPO_ROOT}/models/hidden/naive_surrogate.pth" \
  --vic_checkpoint "${REPO_ROOT}/models/stegastamp/naive_victim.pth" \
  --sur_len 30 --vic_len 100 --size 128 --batch_size 32 \
  --eval_dataset DB --val_dataset large_random_1k \
  --results_tag paper_naive_transfer
```

## 5. Configuration-grid comparisons and resampling intervals

Maps to the configuration-grid tables: the factor analysis (Tables 1 and 5), OFT versus Hu et al.'s attack (Tables 3 and 16), and the ResNet-ResNet (RR) evaluation (Tables 2 and 22-24).

The paper reports 95% percentile intervals from 10,000 resamples of the recorded per-image outcomes, not from repeated attack seeds. The outcomes are in `paper_results/`, so these commands run on a CPU in a few seconds and need no checkpoints or images:

```bash
cd "${REPO_ROOT}/analysis"
python3 standard_grid_intervals.py --check   # Tables 3 and 16
python3 factor_contrasts.py --check          # Tables 1 and 5
python3 rr_tables.py --check                 # Tables 2 and 22-24
```

Each command recomputes its table and compares it with the CSV stored in `paper_results/`; without `--check` the CSV is rewritten. `paper_results/README.md` describes the evaluation protocol, every file and column, and the gradient-alignment results (Tables 10 and 11).

## 6. OTDD dataset distance sanity check

Maps to dataset-distance analysis used to contextualize transfer behavior (appendix).

```bash
PYTHONPATH="${REPO_ROOT}" python3 "${REPO_ROOT}/run_otdd.py"
```
