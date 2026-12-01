"""Shared helpers for the AITA verdict-prediction project.

Imported by notebooks 02, 03 and 04 so that every model uses the same data loading,
input truncation, training loop, metrics, and result format.
"""
import copy
import json
import os
import platform
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **kwargs):
        return x


# ---------------------------------------------------------------------------
# Reproducibility and environment
# ---------------------------------------------------------------------------
def set_seed(seed):
    """Seed Python, NumPy and PyTorch (CPU and GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def environment_info():
    """Package versions and hardware, saved with every run."""
    import sklearn
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)",
    }
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    return info


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_splits(data_dir):
    """Load the train/val/test parquet files and the label list written by notebook 01."""
    splits = {name: pd.read_parquet(os.path.join(data_dir, f"{name}.parquet"))
              for name in ("train", "val", "test")}
    with open(os.path.join(data_dir, "label_map.json")) as f:
        labels = json.load(f)["labels"]
    return splits, labels


def balanced_class_weights(label_ids, n_classes):
    """Inverse-frequency weights: n_samples / (n_classes * n_in_class), as in sklearn's 'balanced'."""
    counts = np.bincount(np.asarray(label_ids), minlength=n_classes).astype(float)
    return torch.tensor(len(label_ids) / (n_classes * np.maximum(counts, 1)), dtype=torch.float)


def truncate_ids(ids, max_len, strategy):
    """Cut a token-id list to max_len.

    head:      first max_len tokens
    tail:      last max_len tokens
    head_tail: first half + last half (posts that fit are left whole)
    """
    if len(ids) <= max_len:
        return list(ids)
    if strategy == "head":
        return list(ids[:max_len])
    if strategy == "tail":
        return list(ids[-max_len:])
    if strategy == "head_tail":
        h = max_len // 2
        return list(ids[:h]) + list(ids[-(max_len - h):])
    raise ValueError(f"unknown truncation strategy: {strategy}")


def build_inputs(token_lists, max_len, strategy, bos_id=None, eos_id=None):
    """Truncate every post; optionally wrap with start/end tokens (counted inside max_len)."""
    n_special = (bos_id is not None) + (eos_id is not None)
    out = []
    for ids in token_lists:
        ids = truncate_ids(ids, max_len - n_special, strategy)
        if bos_id is not None:
            ids = [bos_id] + ids
        if eos_id is not None:
            ids = ids + [eos_id]
        out.append(ids)
    return out


class TokenDataset(Dataset):
    def __init__(self, id_lists, labels):
        self.ids = id_lists
        self.labels = list(labels)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


def make_collate(pad_id):
    """Pad each batch only to its own longest post (dynamic padding saves time)."""
    def collate(batch):
        max_len = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, (ids, _) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[i, :len(ids)] = 1
        labels = torch.tensor([y for _, y in batch], dtype=torch.long)
        return input_ids, mask, labels
    return collate


def make_loader(id_lists, labels, batch_size, pad_id, shuffle, seed=0, num_workers=2):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(TokenDataset(id_lists, labels), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=make_collate(pad_id), generator=gen,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, labels):
    """Macro-F1 (primary), accuracy, balanced accuracy, per-class P/R/F1 and the confusion matrix."""
    idx = list(range(len(labels)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=idx, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=idx, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class": {lab: {"precision": float(p[i]), "recall": float(r[i]),
                            "f1": float(f[i]), "support": int(s[i])} for i, lab in enumerate(labels)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


@torch.no_grad()
def predict(model, loader, device):
    """Return (probabilities, true labels, mean unweighted cross-entropy) for a loader."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    all_probs, all_y, total = [], [], 0.0
    for input_ids, mask, y in loader:
        input_ids, mask, y = input_ids.to(device), mask.to(device), y.to(device)
        with _autocast(device):
            logits = model(input_ids, mask)
        logits = logits.float()
        total += loss_fn(logits, y).item()
        all_probs.append(torch.softmax(logits, -1).cpu())
        all_y.append(y.cpu())
    probs = torch.cat(all_probs).numpy()
    y = torch.cat(all_y).numpy()
    return probs, y, total / len(y)


def train_classifier(model, train_loader, val_loader, device, labels, *, epochs, lr,
                     weight_decay=0.0, class_weights=None, schedule="constant",
                     warmup_frac=0.0, patience=3, grad_clip=1.0, accum_steps=1):
    """Train with AdamW (+ optional linear warmup/decay) and mixed precision on GPU.

    accum_steps > 1 accumulates gradients over several batches, so runs that need a
    smaller batch to fit in memory keep the same effective batch size.

    The checkpoint with the best validation macro-F1 is kept (early stopping on
    validation macro-F1 with the given patience). Validation loss is the plain,
    unweighted cross-entropy so it is comparable across weighted and unweighted runs.

    Returns (model with best weights loaded, history list, best_epoch, train_seconds).
    """
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = -(-len(train_loader) // accum_steps)   # optimizer steps per epoch (ceil)
    total_steps = epochs * steps_per_epoch
    warmup = int(warmup_frac * total_steps)
    if schedule == "linear":
        def lr_lambda(step):
            if step < warmup:
                return (step + 1) / max(1, warmup)
            return max(0.0, (total_steps - step) / max(1, total_steps - warmup))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    else:
        sched = None
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history, best_f1, best_state, best_epoch, bad_epochs = [], -1.0, None, 0, 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        t0, run_loss, preds, ys = time.time(), 0.0, [], []
        opt.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        for b, (input_ids, mask, y) in enumerate(tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False)):
            input_ids, mask, y = input_ids.to(device), mask.to(device), y.to(device)
            with _autocast(device):
                logits = model(input_ids, mask)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss / accum_steps).backward()
            if (b + 1) % accum_steps == 0 or (b + 1) == n_batches:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if sched is not None:
                    sched.step()
            run_loss += loss.item() * len(y)
            preds.append(logits.argmax(-1).cpu())
            ys.append(y.cpu())

        train_y, train_pred = torch.cat(ys).numpy(), torch.cat(preds).numpy()
        val_probs, val_y, val_loss = predict(model, val_loader, device)
        val_pred = val_probs.argmax(1)
        row = {
            "epoch": epoch,
            "train_loss": run_loss / len(train_y),   # training objective (weighted if class weights are used)
            "train_macro_f1": float(f1_score(train_y, train_pred, average="macro",
                                             labels=list(range(len(labels))), zero_division=0)),
            "val_loss": val_loss,                    # unweighted cross-entropy
            "val_macro_f1": float(f1_score(val_y, val_pred, average="macro",
                                           labels=list(range(len(labels))), zero_division=0)),
            "val_accuracy": float(accuracy_score(val_y, val_pred)),
            "epoch_seconds": time.time() - t0,
        }
        history.append(row)
        print(f"epoch {epoch:>2} | train loss {row['train_loss']:.4f} F1 {row['train_macro_f1']:.3f} | "
              f"val loss {row['val_loss']:.4f} F1 {row['val_macro_f1']:.3f} acc {row['val_accuracy']:.3f} | "
              f"{row['epoch_seconds']:.0f}s")

        if row["val_macro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = row["val_macro_f1"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stop: no val macro-F1 improvement for {patience} epochs")
                break

    model.load_state_dict(best_state)
    return model, history, best_epoch, time.time() - start


def count_params(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ---------------------------------------------------------------------------
# Saving and loading results
# ---------------------------------------------------------------------------
def run_dir(results_dir, name):
    return os.path.join(results_dir, name)


def run_done(results_dir, name):
    return os.path.exists(os.path.join(run_dir(results_dir, name), "metrics.json"))


def save_predictions(path, frame, probs, labels):
    """Save post_id, true label, predicted label and per-class probabilities."""
    out = pd.DataFrame({"post_id": frame["post_id"].values,
                        "label_id": frame["label_id"].values,
                        "pred_id": probs.argmax(1)})
    for i, lab in enumerate(labels):
        out[f"prob_{lab}"] = probs[:, i]
    out.to_csv(path, index=False)


def save_run(results_dir, name, payload, splits=None, val_probs=None, test_probs=None, labels=None):
    """Write metrics.json (+ val/test prediction CSVs) to results/<name>/."""
    d = run_dir(results_dir, name)
    os.makedirs(d, exist_ok=True)
    if val_probs is not None:
        save_predictions(os.path.join(d, "val_preds.csv"), splits["val"], val_probs, labels)
    if test_probs is not None:
        save_predictions(os.path.join(d, "test_preds.csv"), splits["test"], test_probs, labels)
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump(payload, f, indent=2, default=str)


def load_all_runs(results_dir):
    """Load every results/<name>/metrics.json into a dict keyed by run name."""
    runs = {}
    if not os.path.isdir(results_dir):
        return runs
    for name in sorted(os.listdir(results_dir)):
        path = os.path.join(results_dir, name, "metrics.json")
        if os.path.exists(path):
            with open(path) as f:
                runs[name] = json.load(f)
    return runs


def plot_history(history, title, path=None):
    """Training/validation loss and macro-F1 curves for one run."""
    import matplotlib.pyplot as plt
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(h["epoch"], h["train_loss"], marker="o", label="train (training objective)")
    axes[0].plot(h["epoch"], h["val_loss"], marker="o", label="val (unweighted CE)")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend()
    axes[1].plot(h["epoch"], h["train_macro_f1"], marker="o", label="train")
    axes[1].plot(h["epoch"], h["val_macro_f1"], marker="o", label="val")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("macro-F1"); axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
