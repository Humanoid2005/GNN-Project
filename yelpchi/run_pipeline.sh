#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Train + evaluate fraud detection on YelpChi: for each chosen model, train.py then evaluate.py.
#
# Usage: bash run_pipeline.sh [--model graphsage|clustergcn|pprgo|mlp|all] [--stage train|evaluate|both]
#   --model   which model to run (default: all = GraphSAGE, Cluster-GCN, PPRGo and the MLP baseline, in turn)
#   --stage   train only, evaluate existing checkpoints only, or both (default)
#
# Every setting below is the best configuration from the report and can be edited here, or overridden from the
# environment, e.g.  EDGE_TYPE=homo TRAIN_PCT=20 VAL_PCT=26.67 TEST_PCT=53.33 bash run_pipeline.sh --model graphsage
MODEL=all
STAGE=both
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --model=*) MODEL="${1#*=}"; shift ;;
        --stage) STAGE="$2"; shift 2 ;;
        --stage=*) STAGE="${1#*=}"; shift ;;
        *) echo "Unknown argument: $1 (usage: bash run_pipeline.sh [--model graphsage|clustergcn|pprgo|mlp|all] [--stage train|evaluate|both])"; exit 1 ;;
    esac
done

# Resolve CODE_DIR to the directory containing this script, so it always runs this codebase.
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# YelpChi.mat, or yelp.zip containing it (data/yelp.zip ships with the code; a folder holding either also works).
DATA_PATH="${DATA_PATH:-$CODE_DIR/data/yelp.zip}"
OUTPUT_DIR="${OUTPUT_DIR:-$CODE_DIR/outputs}"
# Python with torch + torch_geometric + scikit-learn + scipy
PYTHON="${PYTHON:-python3}"
export PYTHONUNBUFFERED=1   # print log lines as they happen

# ---------------- Data split (percent; must sum to 100, stratified by class) ----------------
TRAIN_PCT="${TRAIN_PCT:-70}"
VAL_PCT="${VAL_PCT:-10}"
TEST_PCT="${TEST_PCT:-20}"
SPLIT_SEED="${SPLIT_SEED:-42}"   # fixes the split; the same split is used for every seed
SEEDS="${SEEDS:-0 1 2}"          # model initialisation seeds; results are mean ± std over them
DEVICE="${DEVICE:-auto}"         # auto | cuda | cuda:1 | cpu
LOG_EVERY="${LOG_EVERY:-25}"     # print an epoch line every N epochs

# ---------------- Edge type (relation), used by every model ----------------
# net_rur (same user) | net_rsr (same product + star rating) | net_rtr (same product + month) | homo (union)
EDGE_TYPE="${EDGE_TYPE:-net_rur}"
# Settings whose best value differs per relation (report: fixed configuration and PPRGo ablation tables)
case "$EDGE_TYPE" in
    net_rur) DEF_SAGE_BATCH=512;  DEF_PPR_ALPHA=0.1; DEF_PPR_TOPK=64 ;;
    homo)    DEF_SAGE_BATCH=4096; DEF_PPR_ALPHA=0.5; DEF_PPR_TOPK=64 ;;
    net_rsr) DEF_SAGE_BATCH=4096; DEF_PPR_ALPHA=0.5; DEF_PPR_TOPK=32 ;;
    net_rtr) DEF_SAGE_BATCH=4096; DEF_PPR_ALPHA=0.5; DEF_PPR_TOPK=32 ;;
    *) echo "Unknown EDGE_TYPE: $EDGE_TYPE (homo | net_rur | net_rsr | net_rtr)"; exit 1 ;;
esac

# ---------------- GraphSAGE (best on every relation: mean aggregator, dropout 0.2) ----------------
SAGE_EPOCHS="${SAGE_EPOCHS:-300}"
SAGE_PATIENCE="${SAGE_PATIENCE:-50}"
SAGE_LR="${SAGE_LR:-5e-3}"
SAGE_WEIGHT_DECAY="${SAGE_WEIGHT_DECAY:-0}"
SAGE_HIDDEN="${SAGE_HIDDEN:-256}"
SAGE_LAYERS="${SAGE_LAYERS:-3}"
SAGE_DROPOUT="${SAGE_DROPOUT:-0.2}"                 # swept: 0.2 | 0.3 | 0.5
SAGE_NORM="${SAGE_NORM:-batch_norm}"                # batch_norm | none
SAGE_SKIP="${SAGE_SKIP:-true}"                      # residual connections
SAGE_AGGR="${SAGE_AGGR:-mean}"                      # swept: mean | max | sum
SAGE_NUM_NEIGHBOURS="${SAGE_NUM_NEIGHBOURS:-25 10 10}"   # sampled neighbours per hop (one per layer)
SAGE_BATCH_SIZE="${SAGE_BATCH_SIZE:-$DEF_SAGE_BATCH}"    # 512 on net_rur, 4096 on the dense relations (speed only)
SAGE_EVAL_BATCH_SIZE="${SAGE_EVAL_BATCH_SIZE:-2048}"

# ---------------- Cluster-GCN (best on every relation: 50 partitions, dropout 0.3) ----------------
CLUSTER_EPOCHS="${CLUSTER_EPOCHS:-300}"
CLUSTER_PATIENCE="${CLUSTER_PATIENCE:-50}"
CLUSTER_LR="${CLUSTER_LR:-5e-3}"
CLUSTER_WEIGHT_DECAY="${CLUSTER_WEIGHT_DECAY:-0}"
CLUSTER_HIDDEN="${CLUSTER_HIDDEN:-256}"
CLUSTER_LAYERS="${CLUSTER_LAYERS:-3}"
CLUSTER_DROPOUT="${CLUSTER_DROPOUT:-0.3}"           # swept: 0.2 | 0.3 | 0.5
CLUSTER_NORM="${CLUSTER_NORM:-batch_norm}"          # batch_norm | none
CLUSTER_SKIP="${CLUSTER_SKIP:-true}"                # residual connections
CLUSTER_NUM_PARTS="${CLUSTER_NUM_PARTS:-50}"        # METIS partitions; swept: 25 | 50 | 100
CLUSTER_CLUSTERS_PER_BATCH="${CLUSTER_CLUSTERS_PER_BATCH:-5}"
CLUSTER_DIAG_LAMBDA="${CLUSTER_DIAG_LAMBDA:-0}"     # diagonal enhancement weight (lambda)

# ---------------- PPRGo (best: dropout 0.2; alpha / top-k per relation above) ----------------
PPR_EPOCHS="${PPR_EPOCHS:-150}"
PPR_PATIENCE="${PPR_PATIENCE:-30}"
PPR_LR="${PPR_LR:-5e-3}"
PPR_WEIGHT_DECAY="${PPR_WEIGHT_DECAY:-0}"
PPR_HIDDEN="${PPR_HIDDEN:-256}"
PPR_LAYERS="${PPR_LAYERS:-3}"
PPR_DROPOUT="${PPR_DROPOUT:-0.2}"                   # swept: 0.2 | 0.3 | 0.5
PPR_NORM="${PPR_NORM:-none}"                        # batch_norm | none
PPR_ALPHA="${PPR_ALPHA:-$DEF_PPR_ALPHA}"            # teleport probability; swept: 0.1 | 0.25 | 0.5
PPR_TOPK="${PPR_TOPK:-$DEF_PPR_TOPK}"               # PPR neighbours per training node; swept: 32 | 64
PPR_EPS="${PPR_EPS:-1e-4}"                          # push approximation tolerance
PPR_K="${PPR_K:-2}"                                 # APPNP steps at inference during training (early stopping)
PPR_EVAL_KS="${PPR_EVAL_KS:-2 5 10 20 50}"          # evaluate.py picks the best of these on validation
PPR_BATCH_SIZE="${PPR_BATCH_SIZE:-512}"

# ---------------- MLP baseline (graph-free, report: model comparison table) ----------------
MLP_EPOCHS="${MLP_EPOCHS:-300}"
MLP_PATIENCE="${MLP_PATIENCE:-50}"
MLP_LR="${MLP_LR:-5e-3}"
MLP_WEIGHT_DECAY="${MLP_WEIGHT_DECAY:-0}"
MLP_HIDDEN="${MLP_HIDDEN:-256}"
MLP_LAYERS="${MLP_LAYERS:-3}"
MLP_DROPOUT="${MLP_DROPOUT:-0.2}"
MLP_NORM="${MLP_NORM:-batch_norm}"
MLP_BATCH_SIZE="${MLP_BATCH_SIZE:-512}"

# Every run gets its own folder: outputs/<edge type>_train<pct>/<model>
RUN_ROOT="$OUTPUT_DIR/${EDGE_TYPE}_train${TRAIN_PCT}"

# Shared by every model run
COMMON_ARGS=(
    --data_path "$DATA_PATH"
    --edge_type $EDGE_TYPE
    --train_pct $TRAIN_PCT
    --val_pct $VAL_PCT
    --test_pct $TEST_PCT
    --split_seed $SPLIT_SEED
    --seeds $SEEDS
    --device $DEVICE
    --log_every $LOG_EVERY
)

cd "$CODE_DIR"
mkdir -p "$RUN_ROOT"

# run_model <name> <model-specific train.py arguments...>: train.py and/or evaluate.py for one model
run_model() {
    local name=$1; shift
    local run_dir="$RUN_ROOT/$name"
    if [[ "$STAGE" == "train" || "$STAGE" == "both" ]]; then
        echo "==========================================="
        echo "   $name: Train ($EDGE_TYPE, $TRAIN_PCT/$VAL_PCT/$TEST_PCT)"
        echo "==========================================="
        "$PYTHON" train.py --model $name "${COMMON_ARGS[@]}" --output_path "$run_dir" "$@"
    fi
    if [[ "$STAGE" == "evaluate" || "$STAGE" == "both" ]]; then
        echo "==========================================="
        echo "   $name: Evaluate"
        echo "==========================================="
        "$PYTHON" evaluate.py --run_dir "$run_dir" --device $DEVICE
    fi
}

run_graphsage() {
    run_model graphsage \
        --epochs $SAGE_EPOCHS \
        --patience $SAGE_PATIENCE \
        --lr $SAGE_LR \
        --weight_decay $SAGE_WEIGHT_DECAY \
        --hidden_channels $SAGE_HIDDEN \
        --num_layers $SAGE_LAYERS \
        --dropout $SAGE_DROPOUT \
        --norm $SAGE_NORM \
        --skip_connections $SAGE_SKIP \
        --aggr $SAGE_AGGR \
        --num_neighbours $SAGE_NUM_NEIGHBOURS \
        --batch_size $SAGE_BATCH_SIZE \
        --eval_batch_size $SAGE_EVAL_BATCH_SIZE
}

run_clustergcn() {
    run_model clustergcn \
        --epochs $CLUSTER_EPOCHS \
        --patience $CLUSTER_PATIENCE \
        --lr $CLUSTER_LR \
        --weight_decay $CLUSTER_WEIGHT_DECAY \
        --hidden_channels $CLUSTER_HIDDEN \
        --num_layers $CLUSTER_LAYERS \
        --dropout $CLUSTER_DROPOUT \
        --norm $CLUSTER_NORM \
        --skip_connections $CLUSTER_SKIP \
        --num_parts $CLUSTER_NUM_PARTS \
        --clusters_per_batch $CLUSTER_CLUSTERS_PER_BATCH \
        --diag_lambda $CLUSTER_DIAG_LAMBDA
}

run_pprgo() {
    run_model pprgo \
        --epochs $PPR_EPOCHS \
        --patience $PPR_PATIENCE \
        --lr $PPR_LR \
        --weight_decay $PPR_WEIGHT_DECAY \
        --hidden_channels $PPR_HIDDEN \
        --num_layers $PPR_LAYERS \
        --dropout $PPR_DROPOUT \
        --norm $PPR_NORM \
        --alpha $PPR_ALPHA \
        --topk $PPR_TOPK \
        --eps $PPR_EPS \
        --K $PPR_K \
        --eval_Ks $PPR_EVAL_KS \
        --batch_size $PPR_BATCH_SIZE
}

run_mlp() {
    run_model mlp \
        --epochs $MLP_EPOCHS \
        --patience $MLP_PATIENCE \
        --lr $MLP_LR \
        --weight_decay $MLP_WEIGHT_DECAY \
        --hidden_channels $MLP_HIDDEN \
        --num_layers $MLP_LAYERS \
        --dropout $MLP_DROPOUT \
        --norm $MLP_NORM \
        --batch_size $MLP_BATCH_SIZE
}

case "$STAGE" in
    train|evaluate|both) ;;
    *) echo "Unknown stage: $STAGE (train | evaluate | both)"; exit 1 ;;
esac

case "$MODEL" in
    graphsage) run_graphsage ;;
    clustergcn) run_clustergcn ;;
    pprgo) run_pprgo ;;
    mlp) run_mlp ;;
    all) run_graphsage; run_clustergcn; run_pprgo; run_mlp ;;
    *) echo "Unknown model: $MODEL (graphsage | clustergcn | pprgo | mlp | all)"; exit 1 ;;
esac

echo "==========================================="
echo "  Pipeline finished successfully!"
echo "  Metrics: $RUN_ROOT/<model>/evaluation_scores.txt"
echo "==========================================="
