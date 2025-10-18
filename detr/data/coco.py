from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as F
from pycocotools.coco import COCO


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class CocoPaths:
    images: Path
    ann_file: Path


class Compose:
    def __init__(self, transforms: List[Any]):
        self.transforms = transforms

    def __call__(self, image: Image.Image, target: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    def __call__(self, image: Image.Image, target: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        tensor = F.to_tensor(image)
        return tensor, target


class Normalize:
    def __call__(self, image: torch.Tensor, target: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        image = F.normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return image, target


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image: Image.Image | torch.Tensor, target: Dict[str, Any]):
        if np.random.rand() < self.p:
            if isinstance(image, Image.Image):
                w, _ = image.size
                image = F.hflip(image)
            else:
                _, _, w = image.shape
                image = torch.flip(image, dims=[2])
            boxes = target.get("boxes_xyxy")
            if boxes is not None and boxes.numel() > 0:
                x_min = boxes[:, 0].clone()
                x_max = boxes[:, 2].clone()
                boxes[:, 0] = w - x_max
                boxes[:, 2] = w - x_min
                target["boxes_xyxy"] = boxes
        return image, target


class Resize:
    def __init__(self, min_size: int = 800, max_size: int = 1333):
        self.min_size = min_size
        self.max_size = max_size

    def __call__(self, image: Image.Image | torch.Tensor, target: Dict[str, Any]):
        if isinstance(image, Image.Image):
            w, h = image.size
        else:
            _, h, w = image.shape
        scale = min(self.min_size / min(h, w), self.max_size / max(h, w))
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        image = F.resize(image, [new_h, new_w], antialias=True)
        boxes = target.get("boxes_xyxy")
        if boxes is not None and boxes.numel() > 0:
            scale_tensor = torch.tensor([scale, scale, scale, scale], dtype=boxes.dtype, device=boxes.device)
            boxes = boxes * scale_tensor
            target["boxes_xyxy"] = boxes
        target["size"] = torch.tensor([new_h, new_w], dtype=torch.int64)
        return image, target


def convert_to_cxcywh_norm(boxes_xyxy: torch.Tensor, size_hw: torch.Tensor) -> torch.Tensor:
    if boxes_xyxy.numel() == 0:
        return boxes_xyxy.new_zeros((0, 4))
    h, w = size_hw.tolist()
    x_min, y_min, x_max, y_max = boxes_xyxy.unbind(dim=1)
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    bw = (x_max - x_min).clamp(min=0)
    bh = (y_max - y_min).clamp(min=0)
    boxes = torch.stack([cx / w, cy / h, bw / w, bh / h], dim=1)
    return boxes


class CocoDetection(Dataset):
    def __init__(self, images_dir: str | Path, ann_file: str | Path, transforms: Optional[Compose] = None):
        self.images_dir = Path(images_dir)
        self.coco = COCO(str(ann_file))
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.transforms = transforms

        # Build category id mapping (cat_id -> contiguous id starting from 1)
        cats = self.coco.loadCats(self.coco.getCatIds())
        self.cat_id_to_contiguous: Dict[int, int] = {cat["id"]: i + 1 for i, cat in enumerate(sorted(cats, key=lambda c: c["id"]))}
        self.contiguous_to_cat_id: Dict[int, int] = {v: k for k, v in self.cat_id_to_contiguous.items()}
        self.num_classes: int = len(self.cat_id_to_contiguous)

    def __len__(self) -> int:
        return len(self.ids)

    def _load_image(self, image_id: int) -> Image.Image:
        img_info = self.coco.loadImgs(image_id)[0]
        path = self.images_dir / img_info["file_name"]
        return Image.open(path).convert("RGB")

    def _load_target(self, image_id: int, size_hw: Tuple[int, int]) -> Dict[str, Any]:
        ann_ids = self.coco.getAnnIds(imgIds=image_id, iscrowd=None)
        anns = self.coco.loadAnns(ann_ids)
        boxes = []
        labels = []
        areas = []
        iscrowd = []
        for obj in anns:
            if obj.get("iscrowd", 0) == 1:
                continue
            x, y, w, h = obj["bbox"]
            if w <= 1 or h <= 1:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_id_to_contiguous[obj["category_id"]])
            areas.append(obj.get("area", w * h))
            iscrowd.append(0)

        if len(boxes) > 0:
            boxes_xyxy = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
            area_t = torch.tensor(areas, dtype=torch.float32)
            iscrowd_t = torch.tensor(iscrowd, dtype=torch.int64)
        else:
            boxes_xyxy = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            area_t = torch.zeros((0,), dtype=torch.float32)
            iscrowd_t = torch.zeros((0,), dtype=torch.int64)

        target: Dict[str, Any] = {}
        target["boxes_xyxy"] = boxes_xyxy
        target["labels"] = labels_t
        target["area"] = area_t
        target["iscrowd"] = iscrowd_t
        target["image_id"] = torch.tensor([image_id])
        target["orig_size"] = torch.tensor(list(size_hw), dtype=torch.int64)  # [H, W]
        target["size"] = torch.tensor(list(size_hw), dtype=torch.int64)
        return target

    def __getitem__(self, idx: int):
        image_id = self.ids[idx]
        img = self._load_image(image_id)
        w, h = img.size
        target = self._load_target(image_id, (h, w))

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        # Post-process: ensure boxes in cxcywh normalized wrt current size
        size_hw = target["size"]
        boxes_xyxy = target.get("boxes_xyxy", torch.zeros((0, 4), dtype=torch.float32))
        boxes_cxcywh = convert_to_cxcywh_norm(boxes_xyxy, size_hw)
        target["boxes"] = boxes_cxcywh
        return img, target


def make_coco_transforms(split: str) -> Compose:
    assert split in {"train", "val", "test"}
    if split == "train":
        return Compose([
            RandomHorizontalFlip(0.5),
            Resize(min_size=800, max_size=1333),
            ToTensor(),
            Normalize(),
        ])
    else:
        return Compose([
            Resize(min_size=800, max_size=1333),
            ToTensor(),
            Normalize(),
        ])
