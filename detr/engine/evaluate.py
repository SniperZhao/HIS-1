from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detr.data.coco import CocoDetection, make_coco_transforms
from detr.models.detr import DETR
from detr.util.misc import collate_fn


@dataclass
class EvalConfig:
    val_images: str
    val_ann: str
    checkpoint: str
    batch_size: int = 2
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    conf_thresh: float = 0.0


def postprocess(outputs: Dict[str, torch.Tensor], target_sizes: List[torch.Tensor]):
    # Convert to COCO format (absolute xywh)
    out_logits, out_bbox = outputs["pred_logits"], outputs["pred_boxes"]
    prob = out_logits.softmax(-1)[..., :-1]
    scores, labels = prob.max(-1)

    results = []
    for i in range(out_bbox.shape[0]):
        boxes = out_bbox[i]
        img_h, img_w = target_sizes[i].tolist()
        # from cxcywh normalized to xywh absolute
        cxcywh = boxes
        cx = cxcywh[:, 0] * img_w
        cy = cxcywh[:, 1] * img_h
        w = cxcywh[:, 2] * img_w
        h = cxcywh[:, 3] * img_h
        x = cx - 0.5 * w
        y = cy - 0.5 * h
        boxes_xywh = torch.stack([x, y, w, h], dim=1)
        results.append({
            "scores": scores[i],
            "labels": labels[i],
            "boxes": boxes_xywh
        })
    return results


def coco_evaluate(model: DETR, data_loader: DataLoader, device: str, conf_thresh: float = 0.0):
    model.eval()
    coco: COCO = data_loader.dataset.coco  # type: ignore

    coco_results: List[Dict[str, Any]] = []
    with torch.no_grad():
        for images, masks, targets in tqdm(data_loader, desc="Eval"):
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images, masks)
            target_sizes = [t["size"].to("cpu") for t in targets]
            results = postprocess(outputs, target_sizes)

            for i, target in enumerate(targets):
                image_id = int(target["image_id"][0].item())
                res = results[i]
                for score, label, box in zip(res["scores"].cpu(), res["labels"].cpu(), res["boxes"].cpu()):
                    if score.item() < conf_thresh:
                        continue
                    coco_results.append({
                        "image_id": image_id,
                        "category_id": data_loader.dataset.contiguous_to_cat_id[int(label.item())],  # type: ignore
                        "bbox": [float(x) for x in box.tolist()],
                        "score": float(score.item()),
                    })

    if len(coco_results) == 0:
        print("No detections to evaluate.")
        return None

    coco_dt = coco.loadRes(coco_results)
    coco_eval = COCOeval(coco, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return coco_eval


def main(cfg: EvalConfig):
    device = cfg.device

    ds = CocoDetection(cfg.val_images, cfg.val_ann, transforms=make_coco_transforms("val"))
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=collate_fn, pin_memory=True)

    checkpoint = torch.load(cfg.checkpoint, map_location=device)
    num_classes = ds.num_classes

    model = DETR(num_classes=num_classes)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    coco_evaluate(model, dl, device, cfg.conf_thresh)


if __name__ == "__main__":
    example = EvalConfig(
        val_images="/path/to/coco/val2017",
        val_ann="/path/to/coco/annotations/instances_val2017.json",
        checkpoint="checkpoints/best.pth",
    )
    main(example)
