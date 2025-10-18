from __future__ import annotations

import argparse
import yaml

from detr.engine.evaluate import EvalConfig, main as eval_main


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=str, required=True)
    p.add_argument("--ann", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--conf-thresh", type=float, default=0.0)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = EvalConfig(
        val_images=args.images,
        val_ann=args.ann,
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        conf_thresh=args.conf_thresh,
    )
    eval_main(cfg)


if __name__ == "__main__":
    main()
