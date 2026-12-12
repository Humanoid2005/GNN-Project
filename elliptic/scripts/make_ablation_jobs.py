"""Generate the final + ablation job files for one model from its tuned config.

    python scripts/make_ablation_jobs.py pprgo \
        --base "--hidden 128 --dropout 0.3 --lr 0.01" --kwargs '{"alpha":0.5,"topk":16}' --jobs 5

Every run uses 5 seeds and the tuned config, changing exactly one thing.
Model-specific ablations (C, and the model's version of the depth sweep A3)
are listed in MODEL_SPECIFIC.
"""

import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (tag, extra args) shared by every model
COMMON = [
    ("final", "--save_embeddings true"),  # tuned config, also used for t-SNE
    ("final_tuned_threshold", "--tune_threshold true"),
    ("abl_A1_identity_graph", "--graph identity"),
    ("abl_A2_constant_features", "--node_features constant"),
    ("abl_A2_degree_features", "--node_features degree"),
    ("abl_A4_shuffled_edges", "--graph shuffled"),
    ("abl_B1_local_features", "--features local"),
    ("abl_B2_edges_in", "--edge_direction in"),
    ("abl_B2_edges_out", "--edge_direction out"),
    ("abl_B3", None),  # flips the tuned class-weight setting, see below
    ("abl_B4_train_1_10", "--train_end 10"),
    ("abl_B4_train_1_20", "--train_end 20"),
]

# (tag, extra args, model_kwargs overrides)
MODEL_SPECIFIC = {
    "pprgo": [
        # A3 analogue: propagation range is set by alpha (smaller = reaches further), not by layers
        ("abl_A3_alpha_0.05", "", {"alpha": 0.05}),
        ("abl_A3_alpha_0.1", "", {"alpha": 0.1}),
        ("abl_A3_alpha_0.25", "", {"alpha": 0.25}),
        ("abl_C_uniform_weights", "", {"weights": "uniform"}),
        ("abl_C_self_only", "", {"weights": "self"}),
        ("abl_C_topk_8", "", {"topk": 8}),
        ("abl_C_topk_64", "", {"topk": 64}),
    ],
    "graphsage": [
        ("abl_A3_layers_1", "--num_layers 1", {}),
        ("abl_A3_layers_4", "--num_layers 4", {}),
        ("abl_A3_layers_8", "--num_layers 8", {}),
        ("abl_C_no_root_weight", "", {"root_weight": False}),
        ("abl_C_aggr_max", "", {"aggr": "max"}),
        ("abl_C_no_sampling", "", {"fanout": []}),  # full-batch: every neighbour, every step
        ("abl_C_fanout_5_5", "", {"fanout": [5, 5]}),  # heavier sampling
    ],
    "gatv2": [
        ("abl_A3_layers_1", "--num_layers 1", {}),
        ("abl_A3_layers_4", "--num_layers 4", {}),
        ("abl_C_no_residual", "", {"residual": False}),  # attention only, no separate self term
        ("abl_C_heads_1", "", {"heads": 1}),
        ("abl_C_no_sampling", "", {"fanout": []}),
    ],
    "mlp": [
        ("abl_A3_layers_1", "--num_layers 1", {}),
        ("abl_A3_layers_4", "--num_layers 4", {}),
    ],
    "clustergcn": [
        ("abl_A3_layers_1", "--num_layers 1", {}),
        ("abl_A3_layers_4", "--num_layers 4", {}),
        ("abl_A3_layers_8", "--num_layers 8", {}),
        ("abl_C_no_diag_enhancement", "", {"diag_lambda": 0.0}),
        ("abl_C_plain_gcn_conv", "", {"conv": "gcn"}),  # no separate self weight
        ("abl_C_random_partition", "", {"partition": "random"}),  # clusters that cut most edges
        ("abl_C_1_cluster_per_batch", "", {"clusters_per_batch": 1}),
    ],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=sorted(MODEL_SPECIFIC))
    p.add_argument("--base", default="", help="tuned hyperparameters as CLI args")
    p.add_argument("--kwargs", default="{}", help="tuned model_kwargs as JSON")
    p.add_argument("--jobs", type=int, default=5, help="number of parallel Kaggle jobs (CPU limit is 5)")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--suffix", default="", help="appended to job file names, e.g. _nocw")
    a = p.parse_args()

    base_kw = json.loads(a.kwargs)
    weights_off = "--class_weight false" in a.base
    b3 = (
        ("abl_B3_with_class_weight", "--class_weight true")
        if weights_off
        else ("abl_B3_no_class_weight", "--class_weight false")
    )
    specific = list(MODEL_SPECIFIC[a.model])
    if a.model == "clustergcn" and base_kw.get("diag_lambda", 1.0) == 0.0:
        # tuned config already has no diagonal enhancement: ablate by switching it on instead
        specific = [
            ("abl_C_with_diag_enhancement", "", {"diag_lambda": 1.0}) if t == "abl_C_no_diag_enhancement" else (t, e, k)
            for t, e, k in specific
        ]
    common = list(COMMON)
    if "--feature_transform quantile" in a.base:
        common.append(("abl_B5_standard_scaling", "--feature_transform standard"))
    if a.model == "mlp":  # graph ablations do not apply to a model without a graph
        common = [(t, e) for t, e in common if not t.startswith(("abl_A1", "abl_A2_degree", "abl_A4", "abl_B2"))]
    runs = [b3 + ({},) if tag == "abl_B3" else (tag, extra, {}) for tag, extra in common] + specific
    commands = []
    for tag, extra, kw in runs:
        kwargs = json.dumps({**base_kw, **kw}, separators=(",", ":"))
        commands.append(
            f"--model {a.model} --tag {tag} --seeds 0 1 2 3 4 {a.base} {extra} --model_kwargs '{kwargs}'".replace(
                "  ", " "
            )
        )

    for j in range(a.jobs):
        path = os.path.join(ROOT, "jobs", f"elliptic_{a.model}_ablations{a.suffix}_j{j + 1}.txt")
        with open(path, "w") as f:
            f.write(f"# {a.model}: final config + ablations (5 seeds each), part {j + 1}/{a.jobs}\n")
            f.write(f"# tuned base: {a.base} model_kwargs={a.kwargs}\n")
            f.write("# datasets: ellipticco/elliptic-data-set\n")
            f.write(f"# gpu: {'true' if a.gpu else 'false'}\n")
            f.write("\n".join(commands[j :: a.jobs]) + "\n")
        print(path, len(commands[j :: a.jobs]), "runs")


if __name__ == "__main__":
    main()
