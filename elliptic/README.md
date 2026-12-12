# Elliptic Bitcoin: GNNs for illicit-transaction detection

Part of the CSE706 (Graph Neural Networks) course project. This folder covers the **Elliptic** dataset: three
scalable GNNs (**GraphSAGE**, **Cluster-GCN**, **PPRGo**) plus **GATv2**, compared with an MLP and a Random
Forest on the standard temporal split, followed by ablations, robustness, topology, t-SNE, explainability,
efficiency and a depth × residual / over-smoothing study.

## Main findings

1. **Feature scaling mattered more than any architecture choice.** Elliptic's features are heavy-tailed.
   Mapping each feature through its training quantiles to a normal distribution raised every neural model by
   +0.14 to +0.24 F1 and closed most of the gap to Random Forest.
2. **The graph adds a small, consistent gain.** Removing or shuffling the edges costs 0.03–0.07 F1, but a tuned
   MLP is almost level with the GNNs: neighbour information largely duplicates a node's own features.
3. **Random Forest still wins F1, through precision** (licit false-positive rate 0.08% vs ~0.9%). The neural
   models rank slightly better (PR-AUC 0.79–0.80 vs 0.77).
4. **The dark-market shutdown (t = 43) breaks every model.** After it, illicit transactions look licit.
   Retraining on new labels restores ranking, and a rolling threshold restores F1. The graph does not help recovery.
5. **Robustness is where the graph pays off.** Under feature noise the message-passing GNNs degrade far less
   than RF or the MLP. Each GNN has its own weak spot under graph attacks (PPRGo: framing; Cluster-GCN and
   GATv2: camouflage).
6. **Depth needs residual connections.** Without them, 12-layer models collapse (Cluster-GCN over-smooths; the
   MLP shows the same collapse without any graph). With LayerNorm + residuals, 12-layer GraphSAGE and GATv2 are
   the best models in the study.

## Results (test timesteps 35–49, illicit class, mean of 5 seeds)

| Model | Test F1 | PR-AUC | F1 35–42 | F1 43–49 | Tuned config (quantile features) |
|---|---|---|---|---|---|
| Random Forest | **0.779** | 0.770 | 0.863 | 0.018 | 50 trees, max_features 50, class weights on |
| MLP | 0.767 | 0.790 | 0.869 | 0.023 | 2 layers, hidden 64, dropout 0.3, lr 1e-2 |
| PPRGo | 0.724 | 0.787 | 0.830 | 0.029 | α 0.5, top-16, dropout 0.5, class weights on |
| Cluster-GCN | 0.762 | 0.789 | 0.862 | 0.025 | timestep clusters, 4 per batch, λ = 0 |
| GraphSAGE | 0.760 | 0.797 | 0.857 | 0.028 | mean aggr., fan-out 25+10, batch 4096, lr 5e-3 |
| GATv2 | 0.760 | 0.794 | 0.859 | 0.028 | as GraphSAGE, 4 heads |
| GraphSAGE, 12 layers + LN + residual | **0.789** | **0.801** | 0.879 | 0.034 | depth ablation |
| GATv2, 12 layers + LN + residual | 0.780 | 0.794 | 0.870 | 0.030 | depth ablation |

With standard (z-score) scaling, the same models scored 0.52 (MLP), 0.56 (PPRGo), 0.62 (Cluster-GCN) and
0.63 (GraphSAGE) F1.

| | |
|---|---|
| ![](results/figures/quantile_before_after.png) | ![](results/analysis/quantile/depth_residual.png) |
| Standard vs quantile scaling | Depth × residual (LayerNorm in all new runs) |
| ![](results/analysis/quantile/tsne.png) | ![](results/figures/robustness_noise_framing.png) |
| t-SNE: post-shutdown illicit nodes (×) fall inside the licit cloud | Robustness to feature noise, camouflage and framing |

## Protocol

- **Data:** 203,769 transactions, 234,355 payment edges, 49 timesteps about two weeks apart, with no edges
  between timesteps. 23% of nodes are labelled; ~11% of labelled training nodes are illicit. Features: 93 local
  + 72 neighbour-aggregated (the timestep column is dropped).
- **Split (temporal, as in Weber et al. 2019):** train 1–29, validation 30–34, test 35–49. Unlabelled nodes stay
  in the graph for message passing. Test is also reported before (35–42) and after (43–49) the shutdown.
- **Selection:** early stopping and every hyperparameter choice on validation illicit F1 only.
- **Seeds:** tuning 3, finals and ablations 5, analyses 3.
- **Features:** quantile transform fitted on the training timesteps for all neural models (RF is invariant to
  monotone transforms). Edges are made undirected.

## Layout

```
src/gnnproj/          the package
  config.py           every experiment setting (all are CLI flags)
  data.py             loading, temporal split, feature transforms, graph ablations and perturbations
  models/             mlp, pprgo, clustergcn, graphsage, gatv2 (common interface in base.py)
  baselines.py        Random Forest / XGBoost, and GNN-embedding + tree hybrids
  train.py            model-agnostic training loop, early stopping, efficiency logging
  analysis.py         robustness, permutation importance, integrated gradients, attention, GNNExplainer
  oversmoothing.py    per-layer over-smoothing measures (--layer_stats)
  run.py              entry point: python -m gnnproj.run ...
jobs/*.txt            every experiment we ran, one gnnproj.run command per line (Kaggle job files)
kaggle_jobs/          bundles the package into a Kaggle kernel, pushes it, fetches the outputs
scripts/              tables and figures from fetched results; job generators; synthetic data
results/analysis/     summary CSVs and figures (standard scaling at top level, final setup in quantile/)
results/figures/      presentation charts
```

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Get the data from Kaggle (`ellipticco/elliptic-data-set`) and unzip it under `data/elliptic/`. The loader looks
under `--data_root`, then `/kaggle/input`, `data/` and `~/data`.

For a quick smoke test without the real data:

```bash
.venv/bin/python scripts/make_synthetic_elliptic.py data/synthetic_elliptic
cd src && ../.venv/bin/python -m gnnproj.run --model graphsage --data_root ../data/synthetic_elliptic --epochs 20 --seeds 0
```

## Running

Each run writes `seed<k>.json` (config, val/test metrics, per-timestep F1, history, efficiency), `seed<k>.npz`
(test/val probabilities) and `summary.json` (mean ± std over seeds) under `<out_dir>/<dataset>/<tag>/<model>/`.

Final configurations (run from `src/`):

```bash
Q="--feature_transform quantile --seeds 0 1 2 3 4 --hidden 64"
python -m gnnproj.run --model rf         --tag final --class_weight true
python -m gnnproj.run --model mlp        --tag final $Q --dropout 0.3 --lr 0.01  --class_weight false
python -m gnnproj.run --model pprgo      --tag final $Q --dropout 0.5 --lr 0.01  --class_weight true \
    --model_kwargs '{"alpha":0.5,"topk":16}'
python -m gnnproj.run --model clustergcn --tag final $Q --dropout 0.3 --lr 0.01  --class_weight false \
    --epochs 1000 --patience 100 --model_kwargs '{"diag_lambda":0.0,"clusters_per_batch":4}'
python -m gnnproj.run --model graphsage  --tag final $Q --dropout 0.3 --lr 0.005 --class_weight false \
    --epochs 1000 --patience 100 --model_kwargs '{"fanout":[25,10],"batch_size":4096}'
python -m gnnproj.run --model gatv2      --tag final $Q --dropout 0.3 --lr 0.005 --class_weight false \
    --epochs 1000 --patience 100 --model_kwargs '{"fanout":[25,10],"batch_size":4096}'
```

### On Kaggle

All reported experiments ran on Kaggle (T4 GPU or CPU). The package is zipped into each kernel, so every
kernel version records the exact code it ran.

```bash
python kaggle_jobs/kaggle_job.py push   jobs/elliptic_deep_gpu1.txt   # '# gpu: true|false' in the file
python kaggle_jobs/kaggle_job.py status elliptic_deep_gpu1
python kaggle_jobs/kaggle_job.py wait   elliptic_deep_gpu1            # poll, then fetch to results/kaggle/
```

Needs the Kaggle CLI and an API token in `~/.kaggle/`. The kernel owner is `$KAGGLE_USERNAME`.

## Experiment switches

| Study | Flag |
|---|---|
| A1 no graph (identity adjacency) | `--graph identity` |
| A2 constant / degree-only features | `--node_features constant` / `degree` |
| A3 depth | `--num_layers N` (PPRGo: `alpha` in `--model_kwargs`) |
| A4 degree-preserving edge shuffle within each timestep | `--graph shuffled` |
| B1 local features only | `--features local` |
| B2 edge direction | `--edge_direction undirected\|in\|out` |
| B3 class weighting | `--class_weight true\|false` |
| B4 fewer training timesteps | `--train_end 10` |
| B5 feature scaling | `--feature_transform standard\|quantile` |
| Residual connections / LayerNorm | `--model_kwargs '{"skip":"res","norm":"layer"}'` (PPRGo: `"norm_layer"`) |
| Over-smoothing measures per layer | `--layer_stats true` |
| Robustness / explainability on the trained model | `--analysis robustness,importance,ig,attention,gnnexplainer` |
| Graph perturbed for training and test | `--edge_drop 0.5`, `--edge_add 1.0` |
| Retraining at each test step | `--train_end t-1 --test_start t --test_end t --early_stopping false` (`scripts/make_retrain_jobs.py`) |
| Model-specific (C) | `--model_kwargs` (see each model's docstring) |

`skip` and `norm` default to off. In that state the models are exactly the ones used for the main results.

## Reproducing the tables and figures

Each script reads the fetched runs in `results/kaggle/` and writes to `results/analysis/` (`quantile/` for the
final setup). Pass `--setup quantile` where a script supports it.

| Output | Script |
|---|---|
| Ablation tables `ablations_<model>.csv` | `scripts/ablation_table.py <model> --suffix _q --csv ...` |
| Retraining, per-timestep F1 | `scripts/analyze_retrain.py --setup quantile --variants retrain_nograph retrain_win10` |
| Rolling threshold after the shutdown | `scripts/adaptive_threshold.py --window 3 --setup quantile` |
| Neighbourhood composition, errors by topology | `scripts/topology_analysis.py --setup quantile` |
| t-SNE and class separation | `scripts/tsne.py` |
| Robustness, feature importance, IG, attention, GNNExplainer | `scripts/summarize_analysis.py` |
| Depth × residual, over-smoothing | `scripts/depth_residual.py` |
| Presentation charts | `scripts/slide_charts.py` |

Job files follow `elliptic_<model>_<stage>[_q]_j<k>.txt`. `_q` marks the quantile-feature rerun that produced
the final numbers; files without it use standard scaling.

## Limitations

- Validation (30–34) is an easy period right after training, so configs within ~0.01 validation F1 are ties
  and can differ by 0.05 on test.
- Post-shutdown test has only 169 illicit nodes over 7 timesteps, so post-shutdown F1 differences of a few
  hundredths are noise.
- The depth study reuses the 2-layer hyperparameters at every depth. Its over-smoothing reruns are not
  bit-identical on GPU (the no-residual 12-layer runs swing between seeds).
- The features are anonymised, so feature-importance results can't be read semantically.
