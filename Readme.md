# Budget Cipher Plain

This repository accompanies the paper and contains the code used to:

1. generate cipher datasets,
2. train neural and linear distinguishers on those datasets, and
3. aggregate and visualize the results.

The overall flow is:

`Generator/` -> build datasets -> `Models/` -> train models -> `Other/` -> check, aggregate, and plot results

The repo also includes generated datasets, reports, and figures so the experiments can be inspected without rerunning everything from scratch.

## Repository Layout

- `Generator/`: dataset generation scripts
- `Models/`: model definitions and training scripts
- `Ciphers/`: cipher implementations and cipher-specific helper files
- `Helpers/`: shared helper utilities
- `Databases/`: generated `.npz` datasets
- `Reports/`: training reports and CSV summaries
- `Figures/`: plots and aggregated tables
- `Other/`: dataset checks, result aggregation, and plotting scripts
- `Info/`: experiment notes and configuration reminders

## Supported Ciphers

The code currently supports the following 64-bit block ciphers:

- `gift64`
- `present64`
- `rectangle64`
- `speck64`

## Dataset Representations

The unified generator supports three dataset styles:

- `single`: one plaintext pair per sample
- `shared_base`: one shared base plaintext with multiple related differences
- `independent_pairs`: `k` independent plaintext pairs per sample

All datasets are stored as NumPy `.npz` files and use bit-level ciphertext-difference features.

## Requirements

Install the Python dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The project uses:

- `numpy`
- `torch`
- `matplotlib`
- `sklearn`
- `pandas`

## Quick Start

### 1. Generate datasets

The main generator is `Generator/dataset_generator_unified.py`.

For bulk generation, `Generator/build_all_datasets.py` contains the preset experiment loops used in this project. If you use it, make sure its `OUT_DIR` matches your local folder layout.

Example:

```bash
python Generator/dataset_generator_unified.py \
  --cipher speck64 \
  --representation shared_base \
  --generation_type fixed_budget \
  --rounds 5 \
  --budget 262144 \
  --k 3 \
  --deltas 0x0,0x4,0x40,0x400 \
  --seed 20260523 \
  --out_dir Databases/datasets_example \
  --tag paper_run
```

Important notes:

- For `single`, pass `--delta`.
- For `shared_base`, pass `--deltas` and optionally `--k`.
- For `independent_pairs`, pass both `--delta` and `--k`.
- The generator saves a compressed `.npz` file containing:
  - `X`: feature tensor with shape `(N, rows, 64)`
  - `y`: labels (`0` for random, `1` for real)
  - metadata such as cipher, rounds, `k`, budgets, and seed

### 2. Train models

Train one model on one dataset with `Models/train_one.py`.

Example:

```bash
python Models/train_one.py \
  --data_path Databases/datasets_example/speck64_shared_base_r5_k3_Q262144_s20260523_paper_run.npz \
  --model mlp \
  --epochs 20 \
  --batch_size 128 \
  --lr 1e-3 \
  --report_dir Reports/example \
  --results_csv Reports/example_results.csv
```

Available model types:

- `logreg`
- `mlp`
- `conv`
- `resnet`

Training outputs:

- a text report
- a JSON report
- one row appended to a CSV summary

### 3. Train a batch of datasets

`Models/train_all.py` loops over a directory of datasets and trains multiple models on each one.

Example:

```bash
python Models/train_all.py \
  --data_dir Databases/datasets_example \
  --report_dir Reports/example_batch \
  --results_csv Reports/example_batch_results.csv \
  --models logreg mlp conv
```

### 4. Aggregate results

Use `Other/aggregate_results.py` to summarize a CSV of training runs.

Example:

```bash
python Other/aggregate_results.py \
  --input_csv Reports/example_batch_results.csv \
  --out_dir Reports/example_batch_aggregated
```

This creates:

- a raw copy of the input CSV
- a mean/std summary table
- a compact accuracy table

### 5. Plot results

Use the plotting scripts in `Other/` to generate figures from the CSV summaries.

Examples:

```bash
python Other/plot_results.py \
  --csv Reports/example_batch_results.csv \
  --out_dir Figures/example
python Other/plot_diffset_robustness.py \
  --da Reports/diffset_DA_results.csv \
  --db Reports/diffset_DB_results.csv \
  --dc Reports/diffset_DC_results.csv
```

## Existing Project Data

This checkout already contains:

- training outputs under `Reports/`
- exported figures under `Figures/`

That means you can inspect or reuse the results immediately, even if you do not regenerate everything.

## Workflow Summary

1. Choose a cipher, representation, round count, and budget.
2. Generate datasets with `Generator/`.
3. Train one or more models with `Models/`.
4. Collect and analyze results with `Other/`.
5. Compare figures and tables in `Figures/` and `Reports/`.
