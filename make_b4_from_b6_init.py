import argparse
from dataclasses import asdict, fields
from pathlib import Path

import torch

from common import build_model
from srssn import ModelConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_ckpt = torch.load(args.source, map_location="cpu")

    if source_ckpt.get("kind") != "baseline":
        raise RuntimeError(
            f"Expected baseline checkpoint, got {source_ckpt.get('kind')}"
        )

    source_cfg = source_ckpt["config"]
    if not isinstance(source_cfg, dict):
        source_cfg = asdict(source_cfg)

    valid_keys = {item.name for item in fields(ModelConfig)}
    b4_cfg_dict = {
        key: value
        for key, value in source_cfg.items()
        if key in valid_keys
    }
    b4_cfg_dict["num_blocks"] = 4

    if int(source_cfg["num_blocks"]) < 4:
        raise RuntimeError(
            f"Source only has {source_cfg['num_blocks']} blocks; need at least 4."
        )

    b4_cfg = ModelConfig(**b4_cfg_dict)
    b4_model = build_model("baseline", b4_cfg)

    source_sd = source_ckpt["state_dict"]
    target_sd = b4_model.state_dict()

    matched = {}
    missing = []
    mismatch = []

    for key, target_value in target_sd.items():
        if key not in source_sd:
            missing.append(key)
            continue

        source_value = source_sd[key]
        if tuple(source_value.shape) != tuple(target_value.shape):
            mismatch.append(
                (key, tuple(source_value.shape), tuple(target_value.shape))
            )
            continue

        matched[key] = source_value

    if missing or mismatch:
        print("missing target keys:", len(missing))
        print("shape mismatches:", len(mismatch))
        if missing:
            print("missing example:", missing[:5])
        if mismatch:
            print("mismatch example:", mismatch[:3])
        raise RuntimeError("Cannot build a strict B4 initialization checkpoint.")

    b4_model.load_state_dict(matched, strict=True)

    skipped_source = [
        key for key in source_sd
        if key not in target_sd
    ]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "kind": "baseline",
            "config": asdict(b4_cfg),
            "state_dict": b4_model.state_dict(),
        },
        output_path,
    )

    print(f"source_num_blocks={source_cfg['num_blocks']}")
    print("target_num_blocks=4")
    print(f"loaded_target_tensors={len(matched)}")
    print(f"skipped_source_tensors={len(skipped_source)}")
    print(f"saved {output_path}")


if __name__ == "__main__":
    main()
