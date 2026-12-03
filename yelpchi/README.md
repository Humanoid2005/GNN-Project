# Fraud detection on YelpChi with GraphSAGE, Cluster-GCN and PPRGo

This codebase trains and evaluates the three GNNs from our report on the **FraudYelp (YelpChi)** dataset. It also
includes the graph-free MLP baseline. The task is binary node classification: is a review fraudulent or genuine?

Every default is the best configuration from the report. With no changes, `bash run_pipeline.sh` reproduces the
report's winning setting for every model on the R-U-R relation with the 70 / 10 / 20 split.

## Folder structure

```
submission_codebase/
├── models/
│   ├── GraphSAGE.py     GraphSAGE: sampled neighbours, mean / max / sum aggregator, batch norm, residuals
│   ├── ClusterGCN.py    Cluster-GCN: METIS clusters, full GCN pass per batch, batch norm, residuals
│   ├── PPRGo.py         PPRGo: MLP + top-k personalised-PageRank averaging, APPNP at inference
│   └── MLP.py           graph-free baseline on each review's own 32 features
├── dataloader.py        loads YelpChi (.mat or .zip), builds the graph for one relation, stratified split by %
├── pipeline.py          shared config (all defaults), seeding, model building and metrics
├── train.py             trains one model for every seed, with early stopping; saves checkpoints and logs
├── evaluate.py          loads the checkpoints of a run and scores validation and test
├── requirements.txt     Python packages
├── install.sh           installs requirements.txt and the matching pyg-lib wheel
├── run_pipeline.sh      one place to set every hyperparameter; runs train.py and then evaluate.py
└── data/yelp.zip        the YelpChi dataset (YelpChi.mat)
```

The three layers fit together like this:

- `run_pipeline.sh` holds the settings and calls the two Python entry points.
- `train.py` and `evaluate.py` share everything else through `pipeline.py`.
- Each model in `models/` exposes the same interface:
  - `fit(data, optimizer)` runs one training epoch.
  - `predict(data)` returns logits for every node.

## Setup

- **Python:** 3.9 or newer.
- **Packages:** listed in `requirements.txt`: PyTorch, PyTorch Geometric, Numba, scikit-learn, SciPy and NumPy,
  plus pyg-lib (METIS partitioning for Cluster-GCN, neighbour sampling for GraphSAGE).
- **Installing:** pyg-lib is not on PyPI; its wheel must match your torch / CUDA build. `install.sh` installs
  `requirements.txt` and then fetches the matching pyg-lib wheel from data.pyg.org. It uses `uv pip` if uv is
  installed, otherwise `pip`:

  ```bash
  uv venv && source .venv/bin/activate   # or any other virtual environment
  bash install.sh
  ```

- **Kaggle:** torch, NumPy, SciPy and scikit-learn are preinstalled; `bash install.sh` adds PyG, Numba and pyg-lib
  for Kaggle's own torch / CUDA version.

## Running

**Default run.** This trains and evaluates all four models in turn: GraphSAGE, Cluster-GCN, PPRGo and the MLP. It
uses the R-U-R relation, the 70 / 10 / 20 split and seeds 0, 1 and 2:

```bash
bash run_pipeline.sh
```

**One model:**

```bash
bash run_pipeline.sh --model clustergcn
```

**Train and evaluate separately.** You can train only, then evaluate the saved checkpoints later:

```bash
bash run_pipeline.sh --model pprgo --stage train
bash run_pipeline.sh --model pprgo --stage evaluate
```

**On Kaggle**, run the script in the foreground from a notebook cell. Logs then stream into the cell output, and
"Save & Run All" waits for the run to finish. Kaggle drops the executable bit on uploaded files, so always call the
script with `bash`:

```bash
!cp -r /kaggle/input/<your-dataset>/submission_codebase /kaggle/working/ && cd /kaggle/working/submission_codebase && bash install.sh && bash run_pipeline.sh
```

Kaggle unpacks uploaded zips, so `data/yelp.zip` may arrive as a folder `data/yelp/`. The loader finds
`YelpChi.mat` inside it automatically.

**Calling the Python scripts directly.** Any option you leave out takes the report's value for that model and
relation:

```bash
python3 train.py --model graphsage --edge_type homo --output_path outputs/homo/graphsage
python3 evaluate.py --run_dir outputs/homo/graphsage
```

`python3 train.py --help` lists every option.

## Configuring a run

There are three ways to change a setting:

1. Edit its value in `run_pipeline.sh`.
2. Set it as an environment variable for a single run, without editing anything.
3. Pass it as a command-line flag to `train.py`.

An example of option 2:

```bash
EDGE_TYPE=homo SAGE_AGGR=max SAGE_DROPOUT=0.5 bash run_pipeline.sh --model graphsage
```

### Data and run settings

| Variable | Default | Meaning |
|---|---|---|
| `EDGE_TYPE` | `net_rur` | Relation: `net_rur` (same user), `net_rsr` (same product and star rating), `net_rtr` (same product and month), or `homo` (the union of all three) |
| `TRAIN_PCT` / `VAL_PCT` / `TEST_PCT` | 70 / 10 / 20 | Stratified split in percent (must sum to 100) |
| `SPLIT_SEED` | 42 | Fixes the split; every model and seed uses the same split |
| `SEEDS` | `0 1 2` | Model seeds; results are reported as mean ± std over them |
| `DEVICE` | `auto` | `auto`, `cuda`, `cuda:1` or `cpu` |
| `DATA_PATH` | `data/yelp.zip` | `YelpChi.mat`, a `.zip` containing it, or a folder containing either |
| `OUTPUT_DIR` | `outputs` | Each run goes to `outputs/<edge type>_train<pct>/<model>/` |

### Model hyperparameters

These are the report's values. "Swept" lists the values tried in the ablations. Every model uses Adam with learning
rate `5e-3` and no weight decay (`*_LR`, `*_WEIGHT_DECAY`), 3 layers (`*_LAYERS`) and 256 hidden units (`*_HIDDEN`).

| Model | Variable | Default | Swept / notes |
|---|---|---|---|
| GraphSAGE | `SAGE_AGGR` | `mean` | mean, max, sum |
| | `SAGE_DROPOUT` | 0.2 | 0.2, 0.3, 0.5 |
| | `SAGE_NORM` | `batch_norm` | `batch_norm` or `none` |
| | `SAGE_SKIP` | `true` | residual connections |
| | `SAGE_NUM_NEIGHBOURS` | `25 10 10` | sampled neighbours per hop, one per layer |
| | `SAGE_BATCH_SIZE` | 512 on R-U-R, 4096 elsewhere | the larger batch on dense relations is for speed only |
| | `SAGE_EPOCHS` / `SAGE_PATIENCE` | 300 / 50 | |
| Cluster-GCN | `CLUSTER_NUM_PARTS` | 50 | METIS partitions; 25, 50, 100 |
| | `CLUSTER_DROPOUT` | 0.3 | 0.2, 0.3, 0.5 |
| | `CLUSTER_CLUSTERS_PER_BATCH` | 5 | clusters per training step |
| | `CLUSTER_NORM` | `batch_norm` | `batch_norm` or `none` |
| | `CLUSTER_SKIP` | `true` | residual connections |
| | `CLUSTER_DIAG_LAMBDA` | 0 | diagonal enhancement λ |
| | `CLUSTER_EPOCHS` / `CLUSTER_PATIENCE` | 300 / 50 | |
| PPRGo | `PPR_ALPHA` | 0.1 on R-U-R, 0.5 elsewhere | teleport probability; 0.1, 0.25, 0.5 |
| | `PPR_TOPK` | 64 on R-U-R and homo, 32 on R-S-R and R-T-R | PPR neighbours kept per node; 32, 64 |
| | `PPR_DROPOUT` | 0.2 | 0.2, 0.3, 0.5 |
| | `PPR_NORM` | `none` | `batch_norm` adds batch norm inside the MLP |
| | `PPR_EPS` | 1e-4 | push-algorithm tolerance |
| | `PPR_K` | 2 | APPNP steps used at inference during training (early stopping) |
| | `PPR_EVAL_KS` | `2 5 10 20 50` | evaluate.py scores every K and reports the best on validation |
| | `PPR_EPOCHS` / `PPR_PATIENCE` | 150 / 30 | |
| MLP | `MLP_DROPOUT` | 0.2 | |
| | `MLP_NORM` | `batch_norm` | |
| | `MLP_EPOCHS` / `MLP_PATIENCE` | 300 / 50 | |

When you change `EDGE_TYPE`, the relation-dependent defaults follow automatically: `SAGE_BATCH_SIZE`, `PPR_ALPHA`
and `PPR_TOPK`.

### Batch norm and residual connections

Following the report:

| Model | Batch norm | Residual connections |
|---|---|---|
| GraphSAGE | yes | yes |
| Cluster-GCN | yes | yes |
| PPRGo | no | no |
| MLP | yes | no |

Each one is a switch (`*_NORM`, `SAGE_SKIP`, `CLUSTER_SKIP`). For example, Cluster-GCN without batch norm:

```bash
CLUSTER_NORM=none bash run_pipeline.sh --model clustergcn
```

## What the pipeline does

These steps follow the report's experimental setup.

1. **Data** (`dataloader.py`):
   - Loads the 45,954 reviews, their 32 features, the labels (14.5 % fraud) and the chosen relation's edges.
   - Makes a stratified split by percentage.
   - Standardises features with the mean and std of the **training nodes only**.
   - The setting is transductive: every node and edge is visible, but only training labels enter the loss.
2. **Training** (`train.py`):
   - Cross-entropy weighted by inverse class frequency on the training nodes.
   - Adam optimiser.
   - After every epoch the model scores all nodes; training stops when validation ROC-AUC hasn't improved for
     `patience` epochs.
   - The weights of the best validation epoch are kept.
3. **Evaluation** (`evaluate.py`):
   - Scores validation and test with ROC-AUC (primary), AUPRC, accuracy, and macro-F1.
   - Macro-F1 is reported at threshold 0.5 and at the threshold that maximises it on validation. Test never picks
     anything.
   - For PPRGo, the inference K is also chosen on validation.

## Outputs

Each run folder `outputs/<edge type>_train<pct>/<model>/` contains:

| File | Contents |
|---|---|
| `config.json` | The full configuration of the run. evaluate.py rebuilds the run from it. |
| `checkpoints/seed<k>.pt` | Best checkpoint of each seed |
| `training_log.csv` | Loss, train and validation ROC-AUC, and epoch time, per epoch and seed |
| `train_summary.json` | Per seed: best epoch, epochs run, training time, time per epoch, peak GPU memory, parameter count |
| `metrics.json` | Per-seed and mean ± std validation and test metrics; for PPRGo, the results for every K |
| `evaluation_scores.txt` | A readable summary of the above |

## Reproducing the report's experiments

**Best configuration per relation** (the model comparison table): run every relation.

```bash
for e in net_rur homo net_rsr net_rtr; do EDGE_TYPE=$e bash run_pipeline.sh; done
```

**Ablations** (the GraphSAGE, Cluster-GCN and PPRGo grids): loop over the swept values. For example, the GraphSAGE
grid on one relation:

```bash
for a in mean max sum; do for d in 0.2 0.3 0.5; do
  SAGE_AGGR=$a SAGE_DROPOUT=$d OUTPUT_DIR=outputs/sage_${a}_${d} bash run_pipeline.sh --model graphsage
done; done
```

Give each configuration its own `OUTPUT_DIR`; otherwise runs overwrite each other.

**Amount of training data** (5 / 10 / 20 / 40 % for training, the rest split 1 : 2 into validation and test):

```bash
for t in 5 10 20 40; do
  v=$(awk "BEGIN{print (100-$t)/3}"); s=$(awk "BEGIN{print 100-$t-$v}")
  for e in net_rur homo net_rsr net_rtr; do
    TRAIN_PCT=$t VAL_PCT=$v TEST_PCT=$s EDGE_TYPE=$e bash run_pipeline.sh --model graphsage
    TRAIN_PCT=$t VAL_PCT=$v TEST_PCT=$s EDGE_TYPE=$e bash run_pipeline.sh --model clustergcn
    TRAIN_PCT=$t VAL_PCT=$v TEST_PCT=$s EDGE_TYPE=$e bash run_pipeline.sh --model pprgo
  done
done
```

## Adding a model or changing one

- **New model:**
  1. Add a class in `models/` with `fit(data, optimizer)` and `predict(data)`.
  2. Register it in `models/__init__.py`.
  3. Add its defaults to `DEFAULTS` and its constructor arguments to `MODEL_ARGS` in `pipeline.py`.
  4. Add a `run_<name>` block to `run_pipeline.sh`.
- **New hyperparameter:**
  1. Add it to the model's constructor.
  2. Add a `--flag` in `build_parser` and the name to `MODEL_ARGS`.
  3. Add a default to `DEFAULTS`.
  4. Add a variable and a flag line to `run_pipeline.sh`.
