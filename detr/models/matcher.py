from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn
import torch.nn.functional as F

from detr.util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher(nn.Module):
    """Computes optimal assignment between targets and predictions using Hungarian matching.

    The matching cost is a combination of focal classification cost, L1 bbox cost and giou cost.
    """

    def __init__(self, class_cost: float = 1.0, bbox_cost: float = 5.0, giou_cost: float = 2.0):
        super().__init__()
        self.class_cost = class_cost
        self.bbox_cost = bbox_cost
        self.giou_cost = giou_cost

    @torch.no_grad()
    def forward(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]]):
        bs, num_queries = outputs["pred_logits"].shape[:2]

        out_prob = outputs["pred_logits"].softmax(-1)  # [B, Q, K+1]
        out_bbox = outputs["pred_boxes"]  # [B, Q, 4] in cxcywh

        indices = []
        for b in range(bs):
            tgt_ids = targets[b]["labels"]  # [N]
            tgt_bbox = targets[b]["boxes"]  # [N,4]

            if tgt_bbox.numel() == 0:
                indices.append((torch.as_tensor([], dtype=torch.int64, device=out_bbox.device), torch.as_tensor([], dtype=torch.int64, device=out_bbox.device)))
                continue

            # Classification cost: negative log-probability of the target class
            cost_class = -out_prob[b][:, tgt_ids]

            # Bbox L1 cost on absolute coords
            out_bbox_abs = box_cxcywh_to_xyxy(out_bbox[b])
            tgt_bbox_abs = box_cxcywh_to_xyxy(tgt_bbox)
            cost_bbox = torch.cdist(out_bbox_abs, tgt_bbox_abs, p=1)

            # GIoU cost
            cost_giou = -generalized_box_iou(out_bbox_abs, tgt_bbox_abs)

            c = self.class_cost * cost_class + self.bbox_cost * cost_bbox + self.giou_cost * cost_giou
            i, j = linear_sum_assignment_torch(c)
            indices.append((i, j))
        return indices


def linear_sum_assignment_torch(cost_matrix: torch.Tensor):
    """A simple wrapper using CPU SciPy-like algorithm via PyTorch for small sizes.

    For portability, we move to CPU and use numpy's implementation if available, otherwise a greedy fallback.
    """
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment as lsa

        cm = cost_matrix.detach().cpu().numpy()
        row_ind, col_ind = lsa(cm)
        return torch.as_tensor(row_ind, dtype=torch.int64, device=cost_matrix.device), torch.as_tensor(col_ind, dtype=torch.int64, device=cost_matrix.device)
    except Exception:
        # Greedy fallback (not optimal but works without SciPy)
        c = cost_matrix.clone()
        n_rows, n_cols = c.shape
        rows = []
        cols = []
        for _ in range(min(n_rows, n_cols)):
            idx = torch.nonzero(c == c.min())
            r, t = idx[0].tolist()
            rows.append(r)
            cols.append(t)
            c[r, :] = float("inf")
            c[:, t] = float("inf")
        return torch.as_tensor(rows, dtype=torch.int64, device=cost_matrix.device), torch.as_tensor(cols, dtype=torch.int64, device=cost_matrix.device)
