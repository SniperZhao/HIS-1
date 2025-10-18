from __future__ import annotations

import argparse
import yaml
from dataclasses import asdict

from detr.engine.train import TrainConfig, main as train_main


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to YAML config")
    return p.parse_args()


def load_config(path: str) -> TrainConfig:
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return TrainConfig(**data)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    train_main(cfg)


if __name__ == "__main__":
    main()
