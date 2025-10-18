from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from detr.data.coco import CocoDetection, make_coco_transforms
from detr.models.criterion import SetCriterion
from detr.models.detr import DETR
from detr.models.matcher import HungarianMatcher
from detr.util.misc import collate_fn


@dataclass
class TrainConfig:
    train_images: str
    train_ann: str
    val_images: str
    val_ann: str

    # Optional: if omitted, inferred from dataset
    num_classes: int | None = None
    num_queries: int = 100
    batch_size: int = 2
    epochs: int = 150
    lr: float = 1e-4
    weight_decay: float = 1e-4
    lr_backbone: float = 1e-5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    amp: bool = True
    output_dir: str = "checkpoints"
    save_interval: int = 1


def create_dataloaders(cfg: TrainConfig):
    ds_train = CocoDetection(cfg.train_images, cfg.train_ann, transforms=make_coco_transforms("train"))
    ds_val = CocoDetection(cfg.val_images, cfg.val_ann, transforms=make_coco_transforms("val"))

    dl_train = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, collate_fn=collate_fn, pin_memory=True)
    dl_val = DataLoader(ds_val, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=collate_fn, pin_memory=True)
    return dl_train, dl_val, ds_train.num_classes


def create_model(cfg: TrainConfig, num_classes: int) -> DETR:
    model = DETR(num_classes=num_classes, num_queries=cfg.num_queries)
    return model


def create_criterion(num_classes: int) -> SetCriterion:
    matcher = HungarianMatcher(class_cost=1.0, bbox_cost=5.0, giou_cost=2.0)
    weight_dict = {"loss_ce": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0}
    criterion = SetCriterion(num_classes=num_classes, matcher=matcher, weight_dict=weight_dict)
    return criterion


def train_one_epoch(model: DETR, criterion: SetCriterion, optimizer: optim.Optimizer, data_loader: DataLoader, device: str, epoch: int, amp: bool = True):
    model.train()
    criterion.train()

    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    pbar = tqdm(data_loader, desc=f"Train {epoch}")
    total_loss = 0.0
    for images, masks, targets in pbar:
        images = images.to(device)
        masks = masks.to(device)
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            outputs = model(images, masks)
            loss_dict = criterion(outputs, targets)
            loss = sum(loss_dict.values())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / max(1, len(data_loader))


def evaluate_loss(model: DETR, criterion: SetCriterion, data_loader: DataLoader, device: str, amp: bool = True):
    model.eval()
    criterion.eval()
    total_loss = 0.0
    with torch.no_grad():
        pbar = tqdm(data_loader, desc="Val")
        for images, masks, targets in pbar:
            images = images.to(device)
            masks = masks.to(device)
            targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
            with torch.cuda.amp.autocast(enabled=amp):
                outputs = model(images, masks)
                loss_dict = criterion(outputs, targets)
                loss = sum(loss_dict.values())
            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / max(1, len(data_loader))


def main(cfg: TrainConfig):
    device = cfg.device

    dl_train, dl_val, num_classes = create_dataloaders(cfg)
    if cfg.num_classes is None:
        cfg = dataclass_replace(cfg, num_classes=num_classes)
    model = create_model(cfg, cfg.num_classes or num_classes)
    model.to(device)

    criterion = create_criterion(num_classes)
    criterion.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, criterion, optimizer, dl_train, device, epoch, cfg.amp)
        val_loss = evaluate_loss(model, criterion, dl_val, device, cfg.amp)

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
        }
        torch.save(ckpt, out_dir / f"checkpoint_{epoch:03d}.pth")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, out_dir / "best.pth")


if __name__ == "__main__":
    # Example to run via python -m detr.engine.train using a minimal config
    example = TrainConfig(
        train_images="/path/to/coco/train2017",
        train_ann="/path/to/coco/annotations/instances_train2017.json",
        val_images="/path/to/coco/val2017",
        val_ann="/path/to/coco/annotations/instances_val2017.json",
        num_classes=91,
        batch_size=2,
        epochs=150,
    )
    main(example)
