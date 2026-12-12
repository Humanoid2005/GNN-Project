# GNN Project: Node Classification at Scale

CSE 706 Graph Neural Networks, IIIT Bangalore.

We compare three scalable GNNs, **GraphSAGE**, **Cluster-GCN** and **PPRGo**, against a graph-free MLP on three node
classification datasets with very different graph structure. Each dataset has its own folder, with its own setup
and instructions.

| Folder | Dataset | Task | Graph |
|---|---|---|---|
| [`yelpchi/`](yelpchi/) | FraudYelp (YelpChi) | fraudulent vs genuine review | heterophilous, four relation types |
| [`twitch-gamers/`](twitch-gamers/) | Twitch Gamers | broadcaster language (21 classes) | homophilous social network |
| [`elliptic/`](elliptic/) | Elliptic Bitcoin | illicit vs licit transaction | temporal, 49 disconnected timesteps |

## Best results

| Dataset | Best model | Test result |
|---|---|---|
| YelpChi | GraphSAGE on the R-U-R relation (mean aggregator, dropout 0.2) | ROC-AUC 0.940, AUPRC 0.767 |
| Twitch Gamers | GraphSAGE, 9 layers with residual connections | macro-F1 0.740, accuracy 0.944, macro ROC-AUC 0.966 |
| Elliptic | GraphSAGE, 12 layers with LayerNorm and residual connections | illicit F1 0.789, PR-AUC 0.801 |

- **YelpChi:** only the same-user relation (R-U-R) is homophilous, and every model does best on it. On the dense
  heterophilous relations, PPRGo's fixed averaging is no better than the MLP.
- **Twitch Gamers:** the graph carries almost all the signal; the feature-only MLP predicts at the majority-class
  level. Deeper models with residual connections help all three GNNs.
- **Elliptic:** a quantile feature transform mattered more than the architecture (+0.14 to +0.24 F1). The graph adds
  a small gain (0.03 to 0.07 F1) and robustness to feature noise. Every model fails after the dark-market shutdown
  at timestep 43.
