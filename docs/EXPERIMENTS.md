# Experiments

Set the repository root before running commands:

```bash
export REPO_ROOT="/path/to/anonymous-code"
cd "${REPO_ROOT}"
```

All commands below are placeholders that show the intended entry point, path style, and key options. Replace checkpoint and dataset paths with local reviewer-accessible files.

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

## 5. Statistical significance: repeated seeds

Maps to significance tests and confidence intervals computed from repeated attack seeds (appendix).

```bash
for seed in 1 2 3 4 5; do
  PYTHONPATH="${REPO_ROOT}" python3 "${REPO_ROOT}/transfer_attack.py" \
    --message_seed "${seed}" --fixed_message \
    --sur_method hidden --vic_method trustmark \
    --sur_checkpoint "${REPO_ROOT}/models/hidden/significance_surrogate.pth" \
    --vic_checkpoint "${REPO_ROOT}/models/trustmark/significance_victim.pth" \
    --sur_len 30 --vic_len 100 --size 128 --batch_size 32 \
    --eval_dataset DB --val_dataset large_random_1k \
    --r 0.25 --results_tag "paper_significance_seed_${seed}"
done
```

## 6. OTDD dataset distance sanity check

Maps to dataset-distance analysis used to contextualize transfer behavior (appendix).

```bash
PYTHONPATH="${REPO_ROOT}" python3 "${REPO_ROOT}/run_otdd.py"
```
