"""Train DenseNet121 on RSNA (two stages: head only, then full fine-tune).

Full run:    python -m src.train
Smoke test:  python -m src.train --subset 800 --warmup-epochs 1 --epochs 1 --num-workers 2
"""
import argparse
import json
import logging
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from src.dataset import SPLITS_DIR, RSNADataset, compute_pos_weight, load_split, make_splits
from src.evaluate import compute_metrics, predict_loader
from src.model import build_model, count_parameters, set_backbone_trainable
from src.preprocessing import get_eval_transform, get_train_transform

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("train")


def set_seed(seed: int) -> None:
    """Make runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    # While the backbone is frozen, keep its BatchNorm statistics fixed too.
    if not any(p.requires_grad for p in model.features.parameters()):
        model.features.eval()

    use_amp = device.type == "cuda"
    total, seen = 0.0, 0
    for images, labels in tqdm(loader, desc="  train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images).squeeze(1)
        loss = criterion(logits.float(), labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total += loss.item() * len(labels)
        seen += len(labels)
    return total / seen


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--warmup-epochs", type=int, default=2, help="stage 1: head only")
    p.add_argument("--epochs", type=int, default=15, help="stage 2: max fine-tune epochs")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr", type=float, default=1e-4, help="stage 2 learning rate")
    p.add_argument("--patience", type=int, default=4, help="early-stopping patience")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--subset", type=int, default=0, help="use only N train patients (smoke test)")
    args = p.parse_args()

    set_seed(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    logger.info("Device: %s", device)

    # ---- data (train + validation only; the TEST split is never touched here) ----
    if not (SPLITS_DIR / "train.csv").exists():
        make_splits()
    train_df, val_df = load_split("train"), load_split("val")
    if args.subset:
        _, train_df = train_test_split(
            train_df, test_size=args.subset, stratify=train_df["label"],
            random_state=config.RANDOM_SEED)
        _, val_df = train_test_split(
            val_df, test_size=max(args.subset // 4, 100), stratify=val_df["label"],
            random_state=config.RANDOM_SEED)
    logger.info("Train: %d patients, Val: %d patients", len(train_df), len(val_df))

    train_loader = DataLoader(
        RSNADataset(train_df, get_train_transform()), batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, pin_memory=use_amp,
        persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(
        RSNADataset(val_df, get_eval_transform()), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=use_amp,
        persistent_workers=args.num_workers > 0)

    # ---- model, loss ----
    model = build_model(pretrained=True).to(device)
    pos_weight = compute_pos_weight(train_df)
    logger.info("pos_weight = %.2f", pos_weight)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    config.MODELS_DIR.mkdir(exist_ok=True)
    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    best = {"auc": -1.0}
    history = []
    epoch_counter = 0

    def run_stage(name, n_epochs, optimizer, scheduler=None, patience=None):
        nonlocal epoch_counter
        bad_epochs = 0
        for _ in range(n_epochs):
            epoch_counter += 1
            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
            val_loss, y_true, y_prob = predict_loader(model, val_loader, device, criterion)
            m = compute_metrics(y_true, y_prob)
            lr_now = optimizer.param_groups[0]["lr"]

            history.append({"epoch": epoch_counter, "stage": name, "lr": lr_now,
                            "train_loss": train_loss, "val_loss": val_loss,
                            **{k: v for k, v in m.items() if k != "confusion_matrix"}})
            logger.info(
                "[%s] epoch %d | train_loss %.4f | val_loss %.4f | val_auc %.4f | "
                "recall %.3f | specificity %.3f | %.0fs",
                name, epoch_counter, train_loss, val_loss, m["roc_auc"],
                m["recall"], m["specificity"], time.time() - t0)

            auc = m["roc_auc"] if not np.isnan(m["roc_auc"]) else 0.0
            if scheduler is not None:
                scheduler.step(auc)
            if auc > best["auc"]:
                best["auc"] = auc
                bad_epochs = 0
                torch.save({
                    "model_state": model.state_dict(),
                    "model_version": config.MODEL_VERSION,
                    "epoch": epoch_counter,
                    "val_auc": auc,
                    "image_size": config.IMAGE_SIZE,
                    "class_names": config.CLASS_NAMES,
                }, config.MODELS_DIR / "best_model.pth")
                logger.info("  saved new best model (val AUC %.4f)", auc)
            else:
                bad_epochs += 1
                if patience and bad_epochs >= patience:
                    logger.info("  early stopping: no improvement for %d epochs", patience)
                    return

    # ---- stage 1: train only the new head ----
    set_backbone_trainable(model, False)
    logger.info("Stage 1 (head only): %s trainable params", f"{count_parameters(model)[1]:,}")
    head_opt = torch.optim.AdamW(model.classifier.parameters(), lr=args.lr_head, weight_decay=1e-4)
    run_stage("head", args.warmup_epochs, head_opt)

    # ---- stage 2: fine-tune everything, lower learning rate ----
    set_backbone_trainable(model, True)
    logger.info("Stage 2 (fine-tune): %s trainable params", f"{count_parameters(model)[1]:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    run_stage("finetune", args.epochs, opt, scheduler=sched, patience=args.patience)

    with open(config.OUTPUTS_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    logger.info("Done. Best val AUC %.4f. Model: models/best_model.pth", best["auc"])


if __name__ == "__main__":
    main()    