#!/usr/bin/env python3
import argparse
import csv
import time
from pathlib import Path


FIXED_NUM_SAMPLES = 64000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark checkpoints on one fixed 8-second LibriMix mixture."
    )
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--librimix-root", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--sample-rate", type=int, default=8000)
    parser.add_argument("--mode", default="min")
    parser.add_argument("--subset", default="test")
    parser.add_argument("--mix-type", default="mix_clean")
    parser.add_argument("--num-speakers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast during forward.")
    return parser.parse_args()


def strict_load_checkpoint(path, device):
    import torch

    from common import build_model
    from srssn import ModelConfig

    checkpoint = torch.load(path, map_location=device)
    if "kind" not in checkpoint or "config" not in checkpoint or "state_dict" not in checkpoint:
        raise ValueError(f"{path} is missing kind/config/state_dict fields")

    config = ModelConfig(**checkpoint["config"])
    model = build_model(checkpoint["kind"], config)
    result = model.load_state_dict(checkpoint["state_dict"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"Strict load failed for {path}: "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )
    return model.to(device).eval(), config, checkpoint["kind"]


def fixed_8s_mixture(args, device):
    import torch

    from srssn.data import LibriMixDataset

    dataset = LibriMixDataset(
        args.librimix_root,
        sample_rate=args.sample_rate,
        mode=args.mode,
        subset=args.subset,
        mix_type=args.mix_type,
        num_speakers=args.num_speakers,
        segment_seconds=0,
        random_crop=False,
    )
    mixture, _ = dataset[0]
    mixture = mixture.float()
    if mixture.numel() < FIXED_NUM_SAMPLES:
        mixture = torch.nn.functional.pad(mixture, (0, FIXED_NUM_SAMPLES - mixture.numel()))
    else:
        mixture = mixture[:FIXED_NUM_SAMPLES]
    return mixture.unsqueeze(0).to(device)


def effective_block_executions(kind, config):
    if kind == "sti":
        return int(config.total_dprnn_executions or (config.num_blocks + config.sti_num_repeats))
    if kind == "ecsi":
        return int(config.num_blocks + config.ecsi_num_repeats + 1)
    return int(config.num_blocks + config.baseline_repeat_last_block)


def percentile(values, q):
    import torch

    tensor = torch.tensor(values, dtype=torch.float32)
    return float(torch.quantile(tensor, q))


def benchmark_one(checkpoint_path, mixture, args, device):
    import torch

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model, config, kind = strict_load_checkpoint(checkpoint_path, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    times_ms = []

    autocast_enabled = bool(args.amp and device.type == "cuda")
    with torch.inference_mode():
        for _ in range(args.warmup):
            with torch.amp.autocast("cuda", enabled=autocast_enabled):
                model(mixture)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for _ in range(args.iters):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=autocast_enabled):
                model(mixture)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - start) * 1000.0)

    peak_mem_mib = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else 0.0
    )
    mean_ms = sum(times_ms) / max(1, len(times_ms))

    return {
        "checkpoint": str(checkpoint_path),
        "model_kind": kind,
        "num_blocks": config.num_blocks,
        "baseline_repeat_last_block": config.baseline_repeat_last_block,
        "effective_block_executions": effective_block_executions(kind, config),
        "parameter_count": parameter_count,
        "peak_cuda_memory_mib": peak_mem_mib,
        "mean_latency_ms": mean_ms,
        "p50_latency_ms": percentile(times_ms, 0.50),
        "p90_latency_ms": percentile(times_ms, 0.90),
    }


def write_csv(path, rows):
    fieldnames = [
        "checkpoint",
        "model_kind",
        "num_blocks",
        "baseline_repeat_last_block",
        "effective_block_executions",
        "parameter_count",
        "peak_cuda_memory_mib",
        "mean_latency_ms",
        "p50_latency_ms",
        "p90_latency_ms",
    ]
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_markdown(rows):
    print(
        "| Checkpoint | Kind | Blocks | Repeat | Executions | Params | "
        "Peak MiB | Mean ms | P50 ms | P90 ms |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {Path(row['checkpoint']).name} | {row['model_kind']} | "
            f"{row['num_blocks']} | {row['baseline_repeat_last_block']} | "
            f"{row['effective_block_executions']} | {row['parameter_count']} | "
            f"{row['peak_cuda_memory_mib']:.1f} | {row['mean_latency_ms']:.3f} | "
            f"{row['p50_latency_ms']:.3f} | {row['p90_latency_ms']:.3f} |"
        )


def main():
    args = parse_args()
    from common import resolve_device

    device = resolve_device(args.device)
    if args.sample_rate != 8000:
        raise ValueError("Fixed 8-second benchmark expects --sample-rate 8000 for 64000 samples.")
    mixture = fixed_8s_mixture(args, device)
    if tuple(mixture.shape) != (1, FIXED_NUM_SAMPLES):
        raise RuntimeError(f"Expected fixed mixture shape (1, 64000), got {tuple(mixture.shape)}")

    rows = []
    for checkpoint in args.checkpoints:
        print(f"benchmarking {checkpoint}")
        rows.append(benchmark_one(Path(checkpoint), mixture, args, device))

    print_markdown(rows)
    write_csv(args.output_csv, rows)
    print(f"saved {args.output_csv}")


if __name__ == "__main__":
    main()
