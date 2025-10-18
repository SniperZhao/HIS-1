from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F


def _max_by_axis(the_list: List[List[int]]) -> List[int]:
    maxes = the_list[0]
    for sublist in the_list[1:]:
        for index, item in enumerate(sublist):
            maxes[index] = max(maxes[index], item)
    return maxes


def collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, Any]]]) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    """Collate that pads images to max size and returns masks.

    Returns:
        images: Tensor [B, 3, H_max, W_max]
        masks: Tensor [B, H_max, W_max] where True indicates padding
        targets: list of dicts length B
    """
    images = [b[0] for b in batch]
    targets = [b[1] for b in batch]

    assert all(isinstance(img, torch.Tensor) for img in images), "Images must be tensors. Add ToTensor() in transforms."

    sizes = [[img.shape[1], img.shape[2]] for img in images]  # [H, W]
    max_h, max_w = _max_by_axis(sizes)
    batch_shape = (len(images), 3, max_h, max_w)

    dtype = images[0].dtype
    device = images[0].device
    padded = torch.zeros(batch_shape, dtype=dtype, device=device)
    masks = torch.ones((len(images), max_h, max_w), dtype=torch.bool, device=device)

    for i, img in enumerate(images):
        c, h, w = img.shape
        padded[i, :, :h, :w] = img
        masks[i, :h, :w] = False

    return padded, masks, targets
