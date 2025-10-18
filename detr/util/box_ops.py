from typing import Tuple

import torch
import torch.nn.functional as F


def box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    """Convert bounding boxes from center format to corner format.

    Args:
        x: Tensor[..., 4] in [cx, cy, w, h] normalized or absolute.
    Returns:
        Tensor[..., 4] in [x_min, y_min, x_max, y_max].
    """
    cx, cy, w, h = x.unbind(-1)
    x_min = cx - 0.5 * w
    y_min = cy - 0.5 * h
    x_max = cx + 0.5 * w
    y_max = cy + 0.5 * h
    return torch.stack([x_min, y_min, x_max, y_max], dim=-1)


def box_xyxy_to_cxcywh(x: torch.Tensor) -> torch.Tensor:
    x_min, y_min, x_max, y_max = x.unbind(-1)
    w = x_max - x_min
    h = y_max - y_min
    cx = x_min + 0.5 * w
    cy = y_min + 0.5 * h
    return torch.stack([cx, cy, w, h], dim=-1)


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    return (boxes[..., 2] - boxes[..., 0]).clamp(min=0) * (boxes[..., 3] - boxes[..., 1]).clamp(min=0)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute pairwise IoU between two sets of boxes in xyxy format."""
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[..., 0] * wh[..., 1]

    union = area1[:, None] + area2 - inter
    iou = inter / (union + 1e-6)
    return iou, union


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Generalized IoU from https://giou.stanford.edu/.

    Both sets of boxes are expected in [x0, y0, x1, y1] format.
    Returns:
        NxM matrix of gIoU values in [-1, 1].
    """
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all(), "boxes1 is malformed"
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all(), "boxes2 is malformed"

    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)
    area = wh[..., 0] * wh[..., 1]

    giou = iou - (area - union) / (area + 1e-6)
    return giou
