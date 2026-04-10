#!/usr/bin/env python3
"""Evaluate a linear-probe checkpoint on the clean test CSV."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train_linear_probe_ostracods import CSVOstracodDataset, accuracy_topk, build_transforms

from utils.linear_probe_backbones import (
    build_dinov3_linear_probe,
    build_torchvision_linear_probe,
    is_dinov3_model_name,
)


@torch.inference_mode()
def run_test(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    amp: bool,
) -> tuple[float, float]:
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


def load_checkpoint(path: Path) -> tuple[dict, dict]:
    obj = torch.load(str(path), map_location="cpu")
    if isinstance(obj, dict) and "meta" in obj and "state_dict" in obj:
        return obj["meta"], obj["state_dict"]
    raise ValueError(
        f"Unexpected checkpoint format in {path}; expected keys 'meta' and 'state_dict'."
    )


def build_model_from_meta(meta: dict, device: torch.device) -> nn.Module:
    name = meta["model_name"]
    num_classes = int(meta["num_classes"])
    if is_dinov3_model_name(name):
        weights = meta.get("dinov3_weights")
        if not weights:
            raise ValueError("meta missing dinov3_weights")
        model, _ = build_dinov3_linear_probe(
            name,
            weights,
            num_classes,
            device,
            attach_layer=meta.get("dinov3_attach_layer") or "last",
            pooling=meta.get("dinov3_pooling") or "mean",
            dinov3_repo=meta.get("dinov3_repo"),
        )
        return model
    pretrained = bool(meta.get("torchvision_pretrained", True))
    model = build_torchvision_linear_probe(name, num_classes, pretrained=pretrained)
    return model.to(device)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, required=True, help=".pth from train_linear_probe_ostracods.py")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--amp", action="store_true")
    p.add_argument(
        "--meta-json",
        type=str,
        default="",
        help="Optional meta JSON (if checkpoint has no embedded meta)",
    )
    p.add_argument("--output-json", type=str, default="", help="Write metrics here")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = Path(args.checkpoint).resolve()
    meta, state = load_checkpoint(ckpt)

    if args.meta_json:
        with open(args.meta_json, encoding="utf-8") as f:
            meta = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(args.amp and device.type == "cuda")

    model = build_model_from_meta(meta, device)
    model.load_state_dict(state, strict=True)

    data_root = meta.get("data_root") or ""
    test_csv = meta.get("test_csv")
    if not test_csv or not os.path.isfile(test_csv):
        raise FileNotFoundError(
            f"Test CSV not found (meta['test_csv']={test_csv!r}). Pass a checkpoint trained with valid paths."
        )
    imgsz = int(meta.get("imgsz", 224))
    _, eval_tf = build_transforms(imgsz, train_aug="weak")
    ds = CSVOstracodDataset(test_csv, data_root, eval_tf)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    num_classes = int(meta["num_classes"])
    t1, t5 = run_test(model, loader, device, num_classes, amp)

    print(f"test_top1={t1:.6f}")
    if num_classes >= 5:
        print(f"test_top5={t5:.6f}")
    out = {
        "test_top1": t1,
        "test_top5": t5 if num_classes >= 5 else None,
        "n_samples": len(ds),
        "checkpoint": str(ckpt),
    }
    if args.output_json:
        outp = Path(args.output_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open("w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Wrote {outp}")


if __name__ == "__main__":
    main()
