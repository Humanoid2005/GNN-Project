"""Train GraphSAGE, Cluster-GCN, PPRGo or the MLP baseline on YelpChi fraud detection.

For every seed a fresh model is trained on the training nodes with a class-weighted cross-entropy loss (Adam), and
early-stopped on validation ROC-AUC; the weights of the best validation epoch are saved. Written to --output_path:
    config.json            the full resolved configuration (evaluate.py rebuilds the run from it)
    checkpoints/seed<k>.pt best checkpoint of each seed
    training_log.csv       loss, train / val ROC-AUC and epoch time per epoch and seed
    train_summary.json     per seed: best epoch, epochs run, training time, time per epoch, peak GPU memory

Unset hyperparameters take the report's best value for the model and relation (see pipeline.py).

    python3 train.py --model graphsage --edge_type net_rur --output_path outputs/net_rur/graphsage
"""
import csv
import time
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score

from pipeline import (build_model, build_parser, fraud_prob, get_device, load_data, model_hparams, resolve,
                      save_json, set_seed)


def train_seed(cfg, data, device, seed, log_writer, checkpoint_dir):
    """Train one model with early stopping on validation ROC-AUC; save and return info on its best epoch."""
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = build_model(cfg, data.num_features, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    y_train, y_val = data.y[data.train_mask].cpu().numpy(), data.y[data.val_mask].cpu().numpy()
    best_auc, best_epoch, best_state, fit_time, start = -1.0, 0, None, 0.0, time.time()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        loss = model.fit(data, optimizer)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_time = time.time() - t0
        fit_time += epoch_time
        logits = model.predict(data)
        train_auc = roc_auc_score(y_train, fraud_prob(logits, data.train_mask))
        val_auc = roc_auc_score(y_val, fraud_prob(logits, data.val_mask))
        log_writer.writerow([seed, epoch, f"{loss:.5f}", f"{train_auc:.5f}", f"{val_auc:.5f}", f"{epoch_time:.3f}"])
        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % cfg.log_every == 0:
            print(f"  seed {seed} | epoch {epoch:>3} | loss {loss:.4f} | train ROC-AUC {train_auc:.4f} | "
                  f"val ROC-AUC {val_auc:.4f} | best {best_auc:.4f} @ {best_epoch} | {time.time() - start:.0f}s",
                  flush=True)
        if epoch - best_epoch >= cfg.patience:
            print(f"  seed {seed} | early stop at epoch {epoch} (no improvement for {cfg.patience} epochs)", flush=True)
            break
    torch.save(best_state, checkpoint_dir / f"seed{seed}.pt")
    info = {"seed": seed, "best_epoch": best_epoch, "epochs_run": epoch, "best_val_roc_auc": round(best_auc, 5),
            "train_time_s": round(time.time() - start, 1), "time_per_epoch_s": round(fit_time / epoch, 3),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if device.type == "cuda" else None,
            "parameters": sum(p.numel() for p in model.parameters())}
    print(f"  seed {seed} | best epoch {best_epoch} | val ROC-AUC {best_auc:.4f} | {info['train_time_s']:.0f}s",
          flush=True)
    return info


def main():
    cfg = resolve(build_parser(__doc__).parse_args())
    device = get_device(cfg.device)
    out = Path(cfg.output_path)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    save_json(vars(cfg), out / "config.json")
    data = load_data(cfg, device)
    print(f"{cfg.model}: {model_hparams(cfg)} | lr {cfg.lr}, weight decay {cfg.weight_decay}, up to {cfg.epochs} "
          f"epochs (patience {cfg.patience}) | seeds {cfg.seeds}", flush=True)
    per_seed = []
    with open(out / "training_log.csv", "w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["seed", "epoch", "loss", "train_roc_auc", "val_roc_auc", "epoch_time_s"])
        for seed in cfg.seeds:
            print(f"\n=== train {cfg.model} | {cfg.edge_type} | seed {seed} ===", flush=True)
            per_seed.append(train_seed(cfg, data, device, seed, writer, out / "checkpoints"))
    save_json({"per_seed": per_seed}, out / "train_summary.json")
    print(f"\nCheckpoints and logs saved to {out}", flush=True)


if __name__ == "__main__":
    main()
