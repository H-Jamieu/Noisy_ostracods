#!/usr/bin/env python3
"""Linear probe on frozen backbones for noisy ostracod genus classification."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils.focal_loss import FocalLoss
from utils.linear_probe_backbones import (
    build_dinov3_linear_probe,
    build_torchvision_linear_probe,
    is_dinov3_model_name,
)

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]


class CSVOstracodDataset(Dataset):
    """image_path,label CSV rows joined to img_dir (same layout as trainer.CustomImageDataset)."""

    def __init__(self, annotations_file: str, img_dir: str, transform: Optional[transforms.Compose]):
        self.img_labels = pd.read_csv(annotations_file, header=None)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.img_labels.index)

    def __getitem__(self, idx: int):
        rel = self.img_labels.iloc[idx, 0]
        path = os.path.join(self.img_dir, rel)
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        label = int(self.img_labels.iloc[idx, 1])
        return image, label


def build_transforms(
    imgsz: int, train_aug: str
) -> Tuple[transforms.Compose, transforms.Compose]:
    norm = transforms.Normalize(mean=IMG_MEAN, std=IMG_STD)
    eval_tf = transforms.Compose(
        [
            transforms.Resize([imgsz, imgsz]),
            transforms.ToTensor(),
            norm,
        ]
    )
    if train_aug == "strong":
        train_tf = transforms.Compose(
            [
                transforms.Resize([imgsz, imgsz]),
                transforms.RandomChoice(
                    [
                        transforms.RandomRotation([90, 90]),
                        transforms.RandomRotation([180, 180]),
                        transforms.RandomRotation([270, 270]),
                    ],
                    p=[0.25, 0.25, 0.25],
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomChoice(
                    [
                        transforms.ColorJitter(brightness=0.5),
                        transforms.ColorJitter(brightness=0.5, hue=0.1),
                    ],
                    p=[0.3, 0.3],
                ),
                transforms.RandomGrayscale(0.5),
                transforms.ToTensor(),
                norm,
            ]
        )
    else:
        train_tf = transforms.Compose(
            [
                transforms.Resize([imgsz, imgsz]),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                norm,
            ]
        )
    return train_tf, eval_tf


def accuracy_topk(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int, ...]):
    with torch.inference_mode():
        maxk = max(topk)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            res.append(correct[:k].reshape(-1).float().sum())
        return res


def max_label_in_csv(path: Path) -> int:
    df = pd.read_csv(path, header=None)
    return int(df.iloc[:, 1].max())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parent
    p.add_argument("--data-root", type=str, default=r"E:\ostracods_id\class_images")
    p.add_argument(
        "--train-csv",
        type=str,
        default=str(repo_root / "datasets" / "ostracods_genus_final_train.csv"),
    )
    p.add_argument(
        "--val-csv",
        type=str,
        default=str(repo_root / "datasets" / "ostracods_genus_clean_val.csv"),
    )
    p.add_argument(
        "--test-csv",
        type=str,
        default=str(repo_root / "datasets" / "ostracods_genus_clean_test.csv"),
    )
    p.add_argument("--num-classes", type=int, default=79)
    p.add_argument("--verify-labels", action="store_true", help="Check max label + 1 == num-classes")
    p.add_argument("--model", type=str, default="dinov3_vitl16")
    p.add_argument(
        "--torchvision-pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use DEFAULT weights for torchvision models.",
    )
    p.add_argument(
        "--dinov3-weights",
        type=str,
        default=r"D:\Explores\dinov3\weights\dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    )
    p.add_argument(
        "--dinov3-repo",
        type=str,
        default=None,
        help="Parent directory of the dinov3 package (optional if PYTHONPATH is set).",
    )
    p.add_argument("--dinov3-attach-layer", type=str, default="last")
    p.add_argument("--dinov3-pooling", type=str, choices=["mean", "cls"], default="mean")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--aug", type=str, choices=["strong", "weak"], default="strong")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--base-lr-scale-batch", action="store_true", help="Set lr = --lr * batch_size")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optimizer", type=str, choices=["sgd", "adamw"], default="adamw")
    p.add_argument("--scheduler", type=str, choices=["steplr", "cosine", "none"], default="steplr")
    p.add_argument("--step-size", type=int, default=7)
    p.add_argument("--gamma", type=float, default=0.1, help="StepLR multiplicative factor (not focal gamma).")
    p.add_argument(
        "--criterion",
        type=str,
        choices=["cross_entropy", "focal"],
        default="cross_entropy",
        help="Training loss: cross_entropy or focal (focal uses --focal-gamma / --focal-alpha).",
    )
    p.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focal loss focusing parameter gamma (only if --criterion focal).",
    )
    p.add_argument(
        "--focal-alpha",
        type=float,
        default=1.0,
        help="Focal loss scalar alpha (only if --criterion focal). Set to 0 to omit alpha scaling.",
    )
    p.add_argument("--patience", type=int, default=15, help="Early stopping epochs (0 = disabled)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", help="Use CUDA autocast")
    p.add_argument("--save-dir", type=str, default="./ckpt_linear_probe")
    p.add_argument("--run-name", type=str, default="")
    p.add_argument(
        "--run-log-csv",
        type=str,
        default="",
        help="Append one CSV row per successful run. Default: {save_dir}/hyperparameter_runs.csv",
    )
    p.add_argument(
        "--no-run-log",
        action="store_true",
        help="Disable appending to the hyperparameter CSV.",
    )
    p.add_argument(
        "--ablation-note",
        type=str,
        default="",
        help="Optional short note stored in the run log CSV.",
    )
    p.add_argument(
        "--skip-if-ablation-done",
        action="store_true",
        help="If hyperparameter_runs.csv already has status=ok for this ablation_note, exit without training.",
    )
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


RUN_LOG_FIELDS = [
    "timestamp_utc",
    "run_name",
    "status",
    "checkpoint_path",
    "meta_json_path",
    "epoch_log_csv_path",
    "best_val_top1",
    "best_val_top5",
    "best_epoch",
    "model",
    "criterion",
    "lr_base",
    "lr_effective",
    "batch_size",
    "weight_decay",
    "optimizer",
    "scheduler",
    "step_size",
    "sched_gamma",
    "patience",
    "epochs_max",
    "seed",
    "aug",
    "dinov3_pooling",
    "focal_gamma",
    "focal_alpha",
    "base_lr_scale_batch",
    "amp",
    "num_classes",
    "data_root",
    "dinov3_weights",
    "train_csv",
    "val_csv",
    "ablation_note",
]


def _read_csv_header(path: Path) -> Optional[list[str]]:
    if not path.is_file():
        return None
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            row = next(reader)
        except StopIteration:
            return None
        return list(row)


def merge_run_log_fieldnames(csv_path: Path) -> list[str]:
    """Preserve existing CSV columns (order first), append any new RUN_LOG_FIELDS."""
    existing = _read_csv_header(csv_path)
    if not existing:
        return list(RUN_LOG_FIELDS)
    seen = set(existing)
    out = list(existing)
    for name in RUN_LOG_FIELDS:
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


def ablation_already_logged_ok(csv_path: Path, ablation_note: str) -> bool:
    """True if a data row exists with matching ablation_note and status ok."""
    if not ablation_note or not csv_path.is_file():
        return False
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return False
        for row in reader:
            if not row:
                continue
            if (row.get("ablation_note") or "").strip() != ablation_note.strip():
                continue
            if (row.get("status") or "").strip().lower() == "ok":
                return True
    return False


def append_hyperparameter_run_log(
    csv_path: Path,
    row: Dict[str, object],
    fieldnames: Optional[list[str]] = None,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    names = fieldnames if fieldnames is not None else merge_run_log_fieldnames(csv_path)
    write_header = not csv_path.is_file()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in names})


EPOCH_LOG_FIELDS = ["epoch", "train_loss", "val_top1", "val_top5"]


def append_epoch_log_row(epoch_csv: Path, row: Dict[str, object]) -> None:
    epoch_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not epoch_csv.is_file()
    with epoch_csv.open("a", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=EPOCH_LOG_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in EPOCH_LOG_FIELDS})


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    amp: bool,
) -> Tuple[float, float]:
    model.eval()
    n = 0
    top1 = 0.0
    top5 = 0.0
    use_top5 = num_classes >= 5
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(images)
        bs = images.size(0)
        acc1, acc5 = accuracy_topk(logits.float(), labels, (1, 5))
        top1 += acc1.item()
        if use_top5:
            top5 += acc5.item()
        n += bs
    t1 = top1 / max(n, 1)
    t5 = (top5 / max(n, 1)) if use_top5 else float("nan")
    return t1, t5


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp: bool,
    scaler: Optional[torch.cuda.amp.GradScaler],
) -> float:
    # Frozen backbone: keep eval mode so BatchNorm / dropout in encoder stay off.
    model.eval()
    loss_sum = 0.0
    n = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(images)
            loss = criterion(logits.float(), labels)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * images.size(0)
        n += images.size(0)
    return loss_sum / max(n, 1)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    save_dir_early = Path(args.save_dir)
    log_csv_early = (
        Path(args.run_log_csv)
        if args.run_log_csv
        else save_dir_early / "hyperparameter_runs.csv"
    )
    if args.skip_if_ablation_done and args.ablation_note and ablation_already_logged_ok(
        log_csv_early, args.ablation_note
    ):
        print(
            f"Skipping run: ablation_note already completed in {log_csv_early}: {args.ablation_note!r}",
            file=sys.stderr,
        )
        return

    train_csv = Path(args.train_csv).resolve()
    val_csv = Path(args.val_csv).resolve()
    if args.verify_labels:
        mx = max(max_label_in_csv(train_csv), max_label_in_csv(val_csv))
        if mx + 1 != args.num_classes:
            print(
                f"Warning: max label {mx} implies num_classes={mx+1}, but --num-classes={args.num_classes}",
                file=sys.stderr,
            )

    train_tf, eval_tf = build_transforms(args.imgsz, args.aug)
    train_ds = CSVOstracodDataset(str(train_csv), args.data_root, train_tf)
    val_ds = CSVOstracodDataset(str(val_csv), args.data_root, eval_tf)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(args.amp and device.type == "cuda")
    scaler: Optional[torch.cuda.amp.GradScaler] = None
    if amp:
        scaler = torch.cuda.amp.GradScaler()

    if is_dinov3_model_name(args.model):
        model, _fdim = build_dinov3_linear_probe(
            args.model,
            args.dinov3_weights,
            args.num_classes,
            device,
            attach_layer=args.dinov3_attach_layer,
            pooling=args.dinov3_pooling,
            dinov3_repo=args.dinov3_repo,
        )
    else:
        model = build_torchvision_linear_probe(
            args.model, args.num_classes, pretrained=args.torchvision_pretrained
        )
        model = model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    lr = args.lr * args.batch_size if args.base_lr_scale_batch else args.lr
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            params, lr=lr, momentum=args.momentum, weight_decay=args.weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)

    if args.scheduler == "steplr":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.step_size, gamma=args.gamma
        )
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )
    else:
        scheduler = None

    if args.criterion == "focal":
        alpha = None if args.focal_alpha == 0 else args.focal_alpha
        criterion = FocalLoss(gamma=args.focal_gamma, alpha=alpha, reduction="mean")
    else:
        criterion = nn.CrossEntropyLoss()

    best_val = -1.0
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    patience_ctr = 0

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    tag = args.run_name or f"{args.model}_linear"
    if args.criterion == "focal" and not args.run_name:
        tag = f"{tag}_focal_g{args.focal_gamma}"
    ckpt_path = save_dir / f"{tag}_best.pth"
    # Same stem as checkpoint (…_best) with .csv — per-epoch metrics log
    epoch_log_csv = save_dir / f"{tag}_best.csv"
    if epoch_log_csv.is_file():
        epoch_log_csv.unlink()

    log_csv = (
        Path(args.run_log_csv)
        if args.run_log_csv
        else save_dir / "hyperparameter_runs.csv"
    )

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, amp, scaler
        )
        if scheduler is not None:
            scheduler.step()
        val_acc, val5 = evaluate(
            model, val_loader, device, args.num_classes, amp
        )

        print(
            f"Epoch {epoch}/{args.epochs}  train_loss={tr_loss:.4f}  "
            f"val_top1={val_acc:.4f}  val_top5={val5:.4f}"
        )
        append_epoch_log_row(
            epoch_log_csv,
            {
                "epoch": epoch,
                "train_loss": f"{tr_loss:.8f}",
                "val_top1": f"{val_acc:.8f}",
                "val_top5": f"{val5:.8f}",
            },
        )

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1

        if args.patience > 0 and patience_ctr >= args.patience:
            print(f"Early stopping at epoch {epoch} (no val improvement for {args.patience} epochs).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_top1, val_top5 = evaluate(
        model, val_loader, device, args.num_classes, amp
    )

    meta = {
        "model_name": args.model,
        "num_classes": args.num_classes,
        "imgsz": args.imgsz,
        "data_root": os.path.abspath(args.data_root),
        "train_csv": str(train_csv),
        "val_csv": str(val_csv),
        "test_csv": str(Path(args.test_csv).resolve()),
        "best_epoch": best_epoch,
        "best_val_top1": val_top1,
        "best_val_top5": val_top5,
        "best_val_acc": best_val,
        "lr_base": args.lr,
        "lr_effective": lr,
        "base_lr_scale_batch": args.base_lr_scale_batch,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "step_size": args.step_size,
        "sched_gamma": args.gamma,
        "patience": args.patience,
        "epochs_max": args.epochs,
        "seed": args.seed,
        "aug": args.aug,
        "torchvision_pretrained": args.torchvision_pretrained,
        "dinov3_weights": args.dinov3_weights if is_dinov3_model_name(args.model) else None,
        "dinov3_repo": args.dinov3_repo,
        "dinov3_attach_layer": args.dinov3_attach_layer if is_dinov3_model_name(args.model) else None,
        "dinov3_pooling": args.dinov3_pooling if is_dinov3_model_name(args.model) else None,
        "criterion": args.criterion,
        "focal_gamma": args.focal_gamma if args.criterion == "focal" else None,
        "focal_alpha": args.focal_alpha if args.criterion == "focal" else None,
        "amp": args.amp,
    }
    payload = {"meta": meta, "state_dict": best_state or model.state_dict()}
    torch.save(payload, ckpt_path)
    meta_path = save_dir / f"{tag}_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved checkpoint to {ckpt_path}")
    print(f"Saved metadata to {meta_path}")
    print(f"Saved per-epoch log to {epoch_log_csv}")

    if not args.no_run_log:
        run_fields = merge_run_log_fieldnames(log_csv)
        append_hyperparameter_run_log(
            log_csv,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "run_name": tag,
                "status": "ok",
                "checkpoint_path": str(ckpt_path.resolve()),
                "meta_json_path": str(meta_path.resolve()),
                "epoch_log_csv_path": str(epoch_log_csv.resolve()),
                "best_val_top1": f"{val_top1:.6f}",
                "best_val_top5": f"{val_top5:.6f}",
                "best_epoch": best_epoch,
                "model": args.model,
                "criterion": args.criterion,
                "lr_base": args.lr,
                "lr_effective": lr,
                "batch_size": args.batch_size,
                "weight_decay": args.weight_decay,
                "optimizer": args.optimizer,
                "scheduler": args.scheduler,
                "step_size": args.step_size,
                "sched_gamma": args.gamma,
                "patience": args.patience,
                "epochs_max": args.epochs,
                "seed": args.seed,
                "aug": args.aug,
                "dinov3_pooling": args.dinov3_pooling,
                "focal_gamma": args.focal_gamma if args.criterion == "focal" else "",
                "focal_alpha": args.focal_alpha if args.criterion == "focal" else "",
                "base_lr_scale_batch": args.base_lr_scale_batch,
                "amp": args.amp,
                "num_classes": args.num_classes,
                "data_root": os.path.abspath(args.data_root),
                "dinov3_weights": args.dinov3_weights,
                "train_csv": str(train_csv),
                "val_csv": str(val_csv),
                "ablation_note": args.ablation_note,
            },
            fieldnames=run_fields,
        )
        print(f"Appended run to {log_csv.resolve()}")


if __name__ == "__main__":
    main()
