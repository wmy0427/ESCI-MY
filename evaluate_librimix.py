import argparse
import csv
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import is_lite_model, is_two_stage_model, load_checkpoint, resolve_device, sti_display_name
from srssn import safe_save_wav
from srssn.data import LibriMixDataset
from srssn.easr import make_easr_gate_labels
from srssn.metrics import (
    evaluate_batch,
    evaluate_utterance_details,
    permutation_confusion,
)


METRIC_KEYS = [
    "SI-SNRi",
    "SI-SDRi",
    "SNRi",
    "SDRi",
    "SSNRi",
    "STOI",
    "STOIi",
    "PESQ",
    "PESQi",
]
CORE_METRIC_KEYS = ["SI-SNRi", "SI-SDRi"]
EXTENDED_METRIC_KEYS = [
    "SI-SNRi",
    "SI-SDRi",
    "SNRi",
    "SDRi",
    "SSNRi",
    "STOI",
    "STOIi",
    "PESQ",
    "PESQi",
]
CORE_SUMMARY_COLUMNS = [
    "model",
    "stage",
    *CORE_METRIC_KEYS,
    "ParamsM",
    "PeakMemMiB",
    "InferMs",
    "InferP50Ms",
    "InferP90Ms",
]
EXTENDED_SUMMARY_COLUMNS = [
    "model",
    "profile",
    "seed",
    "unique_dprnn_blocks",
    "total_dprnn_executions",
    "stage",
    *EXTENDED_METRIC_KEYS,
    "ParamsM",
    "PeakMemMiB",
    "InferMs",
    "InferP50Ms",
    "InferP90Ms",
    "InferStdMs",
    "RefinerParams",
    "DenseRefinerMACs",
    "ActualRefinerMACs",
    "RefinerMACRatio",
    "SelectedWindowRatio",
    "SelectedLatentRatio",
    "SelectedWaveformRatio",
    "ResidualRatio",
    "BaseInferMs",
    "DenseInferMs",
    "RefinerExecution",
    "RefinerBudget",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on LibriMix")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--librimix-root", required=True)
    parser.add_argument("--mode", choices=["min", "max"], default="min")
    parser.add_argument("--subset", default="test")
    parser.add_argument("--mix-type", default="mix_clean")
    parser.add_argument("--sample-rate", type=int, default=8000)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--segment-seconds", type=float, default=2.0)
    parser.add_argument(
        "--export-full-audio",
        action="store_true",
        help="Export full utterances instead of cropped segments for listening.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Maximum test batches; 0 means evaluate the full test split.",
    )
    parser.add_argument("--export-dir", default="")
    parser.add_argument("--export-count", type=int, default=1)
    parser.add_argument("--benchmark-batches", type=int, default=100)
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=20,
        help="Forward passes excluded before inference timing starts.",
    )
    parser.add_argument(
        "--with-stoi-pesq",
        action="store_true",
        help="Also compute STOI/PESQ if pystoi and pesq are installed.",
    )
    parser.add_argument(
        "--metric-set",
        choices=["core", "extended"],
        default="extended",
        help="core reports only SI-SNRi/SI-SDRi; extended also reports optional diagnostic metrics.",
    )
    parser.add_argument(
        "--strict-extra-metrics",
        action="store_true",
        help="Raise if optional STOI/PESQ dependencies are unavailable.",
    )
    parser.add_argument(
        "--export-utterance-metrics",
        action="store_true",
        help="Export one CSV row per utterance and stage.",
    )
    parser.add_argument(
        "--utterance-metrics-name",
        default="utterance_metrics.csv",
        help="Filename under --export-dir for per-utterance metrics.",
    )
    parser.add_argument(
        "--deployment-final-only",
        action="store_true",
        help="Benchmark/deploy final output only; skip coarse waveform decoding and coarse metrics.",
    )
    parser.add_argument(
        "--easr-gate-override",
        choices=["learned", "all", "zero"],
        default="learned",
        help="EASR gate mode during evaluation.",
    )
    parser.add_argument(
        "--export-gate-stats",
        action="store_true",
        help="Write EASR gate statistics JSON when --export-dir is set.",
    )
    parser.add_argument(
        "--refiner-execution",
        choices=["checkpoint", "dense", "sparse"],
        default="checkpoint",
        help="Override S31 local refiner execution mode.",
    )
    parser.add_argument(
        "--refiner-budget",
        type=float,
        default=None,
        help="Override the S31 sparse window budget.",
    )
    parser.add_argument(
        "--export-ec-sti-gate-stats",
        action="store_true",
        help="Export per-utterance EC-STI gates and aggregate JSON.",
    )
    parser.add_argument("--export-ecsi-diagnostics", action="store_true")
    parser.add_argument(
        "--override-ecsi-consistency-lambda",
        type=float,
        default=None,
        help="Override the ECSI checkpoint target consistency lambda for evaluation.",
    )
    parser.add_argument(
        "--ecsi-ablation-override",
        choices=[
            "checkpoint",
            "full",
            "no_competition",
            "no_error",
            "bypass_ecsi",
            "srssn_only",
        ],
        default="checkpoint",
        help="Override ECSI ablation at inference without changing the checkpoint.",
    )
    return parser.parse_args()


def apply_ecsi_ablation_override(model, config, kind, mode):
    if mode == "checkpoint":
        return None
    if kind not in {"ecsi", "srssn_ecsi"}:
        raise ValueError(
            "--ecsi-ablation-override requires an ecsi or srssn_ecsi checkpoint"
        )
    if mode in {"bypass_ecsi", "srssn_only"}:
        if kind != "srssn_ecsi":
            raise ValueError(
                "bypass_ecsi/srssn_only is only valid for srssn_ecsi checkpoints"
            )
        model.set_srssn_ecsi_bypass(True)
        model.ecsi_block.ablation = "full"
        print(f"srssn_ecsi_ablation_override={mode}")
        return mode

    ablation = {
        "full": "full",
        "no_competition": "no_competition",
        "no_error": "no_error_map",
    }[mode]
    if kind == "srssn_ecsi":
        model.set_srssn_ecsi_bypass(False)
        model.ecsi_block.ablation = ablation
        print(f"srssn_ecsi_ablation_override={mode}")
    else:
        model.ecsi_block.ablation = ablation
        print(
            "ECSI evaluation ablation override: "
            f"checkpoint={config.ecsi_ablation} active={ablation}"
        )
    return ablation


def evaluation_model_name(kind, config):
    if kind == "sti":
        return sti_display_name(config)
    if kind == "srssn_ecsi":
        return f"srssn-ecsi-{config.backbone}"
    return f"{kind}-{config.backbone}"


def dataset_item_info(dataset, sample_index):
    item = dataset.items[sample_index] if hasattr(dataset, "items") else None
    if isinstance(item, tuple):
        mixture_path, source_paths = item
    elif item is not None:
        mixture_path = item
        source_paths = [
            source_dir / mixture_path.name
            for source_dir in getattr(dataset, "source_dirs", [])
        ]
    else:
        mixture_path = None
        source_paths = []
    utt_id = (
        Path(mixture_path).stem
        if mixture_path is not None
        else f"sample_{sample_index:05d}"
    )
    return {
        "utt_id": utt_id,
        "mixture_path": str(mixture_path) if mixture_path is not None else "",
        "source1_path": str(source_paths[0]) if len(source_paths) > 0 else "",
        "source2_path": str(source_paths[1]) if len(source_paths) > 1 else "",
    }


def append_utterance_metrics_row(
    rows,
    dataset,
    sample_index,
    model_name,
    stage,
    seed,
    mixture,
    estimate,
    target,
    sample_rate,
    include_stoi_pesq,
    strict_extra_metrics,
    num_speakers,
):
    info = dataset_item_info(dataset, sample_index)
    metrics = evaluate_utterance_details(
        mixture,
        estimate,
        target,
        sample_rate=sample_rate,
        include_stoi_pesq=include_stoi_pesq,
        strict_extra_metrics=strict_extra_metrics,
    )
    row = {
        **info,
        "sample_index": sample_index,
        "model": model_name,
        "stage": stage,
        "seed": seed,
        "num_speakers": num_speakers,
    }
    row.update(metrics)
    rows.append(row)


def write_utterance_metrics_csv(path, rows):
    preferred = [
        "utt_id",
        "sample_index",
        "model",
        "stage",
        "seed",
        "mixture_path",
        "source1_path",
        "source2_path",
        "SI-SNRi",
        "SI-SDRi",
        "SNRi",
        "SDRi",
        "SSNRi",
        "mixture_SI_SNR",
        "estimate_SI_SNR",
        "mixture_SI_SDR",
        "estimate_SI_SDR",
        "permutation",
        "num_speakers",
    ]
    extra = sorted(set().union(*(row.keys() for row in rows)) - set(preferred)) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=preferred + extra)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: csv_metric_value(row.get(field, ""))
                    for field in preferred + extra
                }
            )


def export_listening_sample(out_dir, mixture, target, estimate, sample_rate, coarse=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_count = 0
    safe_save_wav(out_dir / "mixture.wav", mixture, sample_rate)
    safe_save_wav(out_dir / "before_mixture.wav", mixture, sample_rate)
    save_spectrogram(out_dir / "mixture_spectrogram.png", mixture, sample_rate, "Mixture")
    spec_count += 1
    for idx, wav in enumerate(estimate, 1):
        safe_save_wav(out_dir / f"final_s{idx}.wav", wav, sample_rate)
        safe_save_wav(out_dir / f"after_separated_s{idx}.wav", wav, sample_rate)
        save_spectrogram(
            out_dir / f"final_s{idx}_spectrogram.png",
            wav,
            sample_rate,
            f"Final S{idx}",
        )
        spec_count += 1
    for idx, wav in enumerate(target, 1):
        safe_save_wav(out_dir / f"target_s{idx}.wav", wav, sample_rate)
        safe_save_wav(out_dir / f"reference_clean_s{idx}.wav", wav, sample_rate)
        save_spectrogram(
            out_dir / f"target_s{idx}_spectrogram.png",
            wav,
            sample_rate,
            f"Target S{idx}",
        )
        spec_count += 1
    if coarse is not None:
        for idx, wav in enumerate(coarse, 1):
            safe_save_wav(out_dir / f"coarse_s{idx}.wav", wav, sample_rate)
            safe_save_wav(out_dir / f"coarse_separated_s{idx}.wav", wav, sample_rate)
            save_spectrogram(
                out_dir / f"coarse_s{idx}_spectrogram.png",
                wav,
                sample_rate,
                f"Coarse S{idx}",
            )
            spec_count += 1
    return spec_count


def save_spectrogram(path, wav, sample_rate, title):
    wav = torch.nan_to_num(wav.detach().cpu().float(), nan=0.0, posinf=0.0, neginf=0.0)
    if wav.ndim > 1:
        wav = wav.mean(dim=0)
    n_fft = 512 if sample_rate <= 8000 else 1024
    hop_length = n_fft // 4
    window = torch.hann_window(n_fft)
    spec_complex = torch.stft(
        wav,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    )
    spec = spec_complex.abs().pow(2.0)
    spec_db = 10.0 * torch.log10(spec.clamp_min(1e-10))

    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    im = ax.imshow(
        spec_db.numpy(),
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0, wav.numel() / sample_rate, 0, sample_rate / 2],
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=ax, label="Power (dB)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _empty_metric_accumulator():
    return {key: {"sum": 0.0, "count": 0} for key in METRIC_KEYS}


def _add_metrics(accumulator, metrics):
    for key in METRIC_KEYS:
        value = metrics.get(key, float("nan"))
        if value is None or not math.isfinite(value):
            continue
        accumulator[key]["sum"] += float(value)
        accumulator[key]["count"] += 1


def _average_metrics(accumulator):
    averaged = {}
    for key, value in accumulator.items():
        averaged[key] = value["sum"] / value["count"] if value["count"] else float("nan")
    return averaged


def sanitize_metric_value(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    return value


def get_summary_columns(metric_set):
    if metric_set == "core":
        return list(CORE_SUMMARY_COLUMNS)
    if metric_set == "extended":
        return list(EXTENDED_SUMMARY_COLUMNS)
    raise ValueError(f"Unknown metric set: {metric_set}")


def csv_metric_value(value):
    sanitized = sanitize_metric_value(value)
    return "" if sanitized is None else sanitized


def write_metrics_csv(path, rows, metric_keys=None, metric_set=None):
    if metric_set is None:
        if metric_keys is None:
            metric_set = "extended"
        else:
            metric_set = "core" if list(metric_keys) == CORE_METRIC_KEYS else "extended"
    fieldnames = get_summary_columns(metric_set)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: csv_metric_value(row.get(field, ""))
                    for field in fieldnames
                }
            )


def summary_markdown_table(rows, metric_set):
    metric_keys = CORE_METRIC_KEYS if metric_set == "core" else EXTENDED_METRIC_KEYS
    columns = [
        "Model",
        "Stage",
        *metric_keys,
        "ParamsM",
        "PeakMemMiB",
        "InferMs",
        "InferP50Ms",
        "InferP90Ms",
    ]
    header = "| " + " | ".join(columns) + " |"
    separator = "|---|---|" + "|".join(["---:"] * (len(columns) - 2)) + "|"
    body = []
    precisions = {
        "ParamsM": 2,
        "PeakMemMiB": 1,
        "InferMs": 2,
        "InferP50Ms": 2,
        "InferP90Ms": 2,
    }
    for row in rows:
        values = [str(row.get("model", "")), str(row.get("stage", ""))]
        for key in columns[2:]:
            value = sanitize_metric_value(row.get(key))
            if value is None:
                values.append("N/A")
            else:
                values.append(f"{float(value):.{precisions.get(key, 2)}f}")
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator, *body])


def plot_metric_bars(path, rows, metric_keys=None):
    plot_keys = list(metric_keys or CORE_METRIC_KEYS)
    stages = [row["stage"] for row in rows]
    fig, axes = plt.subplots(len(plot_keys), 1, figsize=(9, 2.2 * len(plot_keys)), dpi=150)
    if len(plot_keys) == 1:
        axes = [axes]
    for ax, key in zip(axes, plot_keys):
        values = [row.get(key, float("nan")) for row in rows]
        ax.bar(stages, values, color=["#4C78A8", "#F58518", "#54A24B"][: len(stages)])
        ax.set_ylabel(key)
        ax.grid(True, axis="y", alpha=0.3)
        for idx, value in enumerate(values):
            label = "N/A" if value is None or not math.isfinite(value) else f"{value:.2f}"
            ax.text(idx, 0 if label == "N/A" else value, label, ha="center", va="bottom", fontsize=8)
    axes[-1].set_xlabel("Stage")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion_matrix(path, matrix, title):
    matrix = matrix.detach().cpu()
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    im = ax.imshow(matrix.numpy(), cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Estimated source index")
    ax.set_ylabel("Target source index")
    ax.set_xticks(range(matrix.size(1)))
    ax.set_yticks(range(matrix.size(0)))
    ax.set_xticklabels([f"s{i + 1}" for i in range(matrix.size(1))])
    ax.set_yticklabels([f"s{i + 1}" for i in range(matrix.size(0))])
    for row in range(matrix.size(0)):
        for col in range(matrix.size(1)):
            ax.text(col, row, str(int(matrix[row, col])), ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Count")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


@torch.no_grad()
def main():
    args = parse_args()
    device = resolve_device(args.device)
    model, config, kind = load_checkpoint(args.checkpoint, map_location=device)
    apply_ecsi_ablation_override(
        model,
        config,
        kind,
        args.ecsi_ablation_override,
    )
    if args.override_ecsi_consistency_lambda is not None:
        if kind != "ecsi":
            raise ValueError(
                "--override-ecsi-consistency-lambda requires an ecsi checkpoint"
            )
        if not 0.0 <= args.override_ecsi_consistency_lambda <= 1.0:
            raise ValueError(
                "--override-ecsi-consistency-lambda must be in [0, 1]"
            )
        model.set_consistency_lambda(args.override_ecsi_consistency_lambda)
    if kind == "ecsi":
        print(
            "ECSI evaluation consistency: "
            f"target_consistency_lambda={config.ecsi_final_consistency_lambda:.6f} "
            "effective_consistency_lambda="
            f"{model.effective_consistency_lambda:.6f}"
        )
    if args.export_ec_sti_gate_stats and kind != "ec_sti":
        raise ValueError("--export-ec-sti-gate-stats requires an ec_sti checkpoint")
    if args.export_ec_sti_gate_stats and not args.export_dir:
        raise ValueError("--export-ec-sti-gate-stats requires --export-dir")
    if args.export_ecsi_diagnostics and kind != "ecsi":
        raise ValueError("--export-ecsi-diagnostics requires an ecsi checkpoint")
    if args.export_ecsi_diagnostics and not args.export_dir:
        raise ValueError("--export-ecsi-diagnostics requires --export-dir")
    if args.export_utterance_metrics and not args.export_dir:
        raise ValueError("--export-utterance-metrics requires --export-dir")
    output_metric_keys = (
        CORE_METRIC_KEYS if args.metric_set == "core" else EXTENDED_METRIC_KEYS
    )
    include_extra_metrics = args.metric_set == "extended" and args.with_stoi_pesq
    model.to(device).eval()
    deployment_final_only = args.deployment_final_only and is_two_stage_model(kind)
    if args.deployment_final_only and not is_two_stage_model(kind):
        print("--deployment-final-only has no effect for one-stage baseline models")
    if deployment_final_only:
        print("Deployment final-only mode: coarse waveform decoding and coarse metrics are skipped.")
        if kind == "twostage" or (is_lite_model(kind) and config.lite_refine_domain == "waveform"):
            print(
                "Note: this model needs coarse waveform inside the refiner, "
                "so only coarse metrics/export are skipped."
            )
    dataset = LibriMixDataset(
        args.librimix_root,
        sample_rate=args.sample_rate,
        mode=args.mode,
        subset=args.subset,
        mix_type=args.mix_type,
        num_speakers=config.num_speakers,
        segment_seconds=0 if args.export_full_audio else args.segment_seconds,
        random_crop=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    totals = {"final": _empty_metric_accumulator()}
    confusion = {"final": torch.zeros(config.num_speakers, config.num_speakers, dtype=torch.long)}
    if is_two_stage_model(kind) and not deployment_final_only:
        totals["coarse"] = _empty_metric_accumulator()
        confusion["coarse"] = torch.zeros(config.num_speakers, config.num_speakers, dtype=torch.long)
    count = 0
    exported = 0
    exported_specs = 0
    infer_times = []
    gate_mean_total = 0.0
    gate_positive_total = 0.0
    gate_error_capture_total = 0.0
    gate_soft_coverage_total = 0.0
    gate_zero_max_diff = 0.0
    gate_count = 0
    local_refiner_count = 0
    local_selected_window_total = 0.0
    local_selected_latent_total = 0.0
    local_selected_waveform_total = 0.0
    local_mac_ratio_total = 0.0
    local_residual_ratio_total = 0.0
    local_dense_macs_total = 0
    local_actual_macs_total = 0
    base_infer_times = []
    dense_infer_times = []
    ec_sti_gate_rows = []
    ecsi_diagnostic_rows = []
    export_root = Path(args.export_dir) if args.export_dir else None
    if export_root is not None:
        export_root.mkdir(parents=True, exist_ok=True)
    model_name = evaluation_model_name(kind, config)
    seed = config.seed if getattr(config, "seed", 0) else ""
    utterance_metric_rows = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for mixture, target in loader:
        mixture = mixture.to(device)
        target = target.to(device)
        coarse = None
        dense_estimate = None
        local_execution = (
            config.refiner_execution
            if kind == "local_sparse_refiner" and args.refiner_execution == "checkpoint"
            else args.refiner_execution
        )
        local_budget = (
            config.refiner_budget
            if kind == "local_sparse_refiner" and args.refiner_budget is None
            else args.refiner_budget
        )
        in_benchmark_window = (
            args.warmup_batches
            <= count
            < args.warmup_batches + args.benchmark_batches
        )
        if kind == "local_sparse_refiner" and in_benchmark_window:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            base_start = time.perf_counter()
            model.forward_base(mixture)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            base_infer_times.append((time.perf_counter() - base_start) * 1000.0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        if kind == "local_sparse_refiner":
            if deployment_final_only:
                estimate = model(
                    mixture,
                    execution=local_execution,
                    budget=local_budget,
                )
                local_output = None
            else:
                local_output = model(
                    mixture,
                    return_stats=True,
                    execution=local_execution,
                    budget=local_budget,
                )
                estimate = local_output["final"]
                coarse = local_output["coarse"]
        elif kind == "easr":
            output = model(
                mixture,
                return_coarse=not deployment_final_only,
                gate_override=args.easr_gate_override,
            )
            estimate = output["final"]
            coarse = output["coarse"]
        elif is_two_stage_model(kind) and not deployment_final_only:
            estimate, coarse = model(mixture, return_coarse=True)
        else:
            estimate = model(mixture)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if in_benchmark_window:
            infer_times.append(elapsed_ms)
            if kind == "local_sparse_refiner" and local_execution == "dense":
                dense_infer_times.append(elapsed_ms)
        if (
            kind == "local_sparse_refiner"
            and local_execution == "sparse"
            and not deployment_final_only
        ):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dense_start = time.perf_counter()
            dense_estimate = model(mixture, execution="dense", budget=1.0)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if in_benchmark_window:
                dense_infer_times.append(
                    (time.perf_counter() - dense_start) * 1000.0
                )
        metrics, perms = evaluate_batch(
            mixture,
            estimate,
            target,
            sample_rate=args.sample_rate,
            include_stoi_pesq=include_extra_metrics,
            strict_extra_metrics=args.strict_extra_metrics,
            return_permutation=True,
        )
        _add_metrics(totals["final"], metrics)
        confusion["final"] += permutation_confusion(perms, config.num_speakers)
        if args.export_utterance_metrics:
            append_utterance_metrics_row(
                utterance_metric_rows,
                dataset,
                count,
                model_name,
                "final",
                seed,
                mixture,
                estimate,
                target,
                args.sample_rate,
                include_extra_metrics,
                args.strict_extra_metrics,
                config.num_speakers,
            )
        if kind == "ecsi" and args.export_ecsi_diagnostics:
            diagnostic = model(
                mixture,
                return_diagnostics=True,
                return_intermediate_waveforms=True,
                return_full_maps=True,
            )
            item = dataset.items[count]
            if isinstance(item, tuple):
                item = item[0]
            utterance_id = Path(item).stem
            npz_payload = {}
            previous_si_snri = 0.0
            row = {"utterance_index": count, "utterance_id": utterance_id}
            for index, (diag, wav) in enumerate(
                zip(diagnostic["diagnostics"], diagnostic["iteration_waveforms"]), 1
            ):
                iteration_metrics = evaluate_batch(
                    mixture,
                    wav,
                    target,
                    args.sample_rate,
                    include_stoi_pesq=include_extra_metrics,
                    strict_extra_metrics=args.strict_extra_metrics,
                )
                current = float(iteration_metrics["SI-SNRi"])
                row[f"iteration{index}_si_snri"] = current
                row[f"iteration{index}_improvement"] = current - previous_si_snri
                previous_si_snri = current
                for key in (
                    "error_map",
                    "analytic_error_map",
                    "learned_error_residual_map",
                    "residual_energy",
                    "entropy",
                    "leakage",
                    "update_map",
                ):
                    npz_payload[f"iteration{index}_{key}"] = diag[key].cpu().numpy()
                row[f"iteration{index}_update_ratio"] = float(diag["update_ratio"])
            np.savez_compressed(
                Path(args.export_dir) / f"ecsi_{count:05d}_{utterance_id}.npz",
                **npz_payload,
            )
            ecsi_diagnostic_rows.append(row)
        if kind == "ec_sti" and args.export_ec_sti_gate_stats:
            diagnostic = model(
                mixture,
                return_ec_sti_stats=True,
                return_intermediates=True,
                target=target,
                compute_gain_targets=True,
            )
            sti0_metrics = evaluate_batch(
                mixture,
                diagnostic["sti0"],
                target,
                args.sample_rate,
                include_stoi_pesq=include_extra_metrics,
                strict_extra_metrics=args.strict_extra_metrics,
            )
            repeat1_metrics = evaluate_batch(
                mixture,
                diagnostic["repeat1"],
                target,
                args.sample_rate,
                include_stoi_pesq=include_extra_metrics,
                strict_extra_metrics=args.strict_extra_metrics,
            )
            item = dataset.items[count]
            if isinstance(item, tuple):
                item = item[0]
            utterance_id = Path(item).stem if item is not None else str(count)
            ec_sti_gate_rows.append(
                {
                    "seed": config.seed,
                    "utterance_index": count,
                    "utterance_id": utterance_id,
                    "alpha_repeat1": float(diagnostic["alpha_repeat1"][0]),
                    "alpha_repeat2": float(diagnostic["alpha_repeat2"][0]),
                    "predicted_gain_repeat1": float(diagnostic["predicted_gain_repeat1"][0]),
                    "predicted_gain_repeat2": float(diagnostic["predicted_gain_repeat2"][0]),
                    "actual_gain_repeat1": float(
                        repeat1_metrics["SI-SNRi"] - sti0_metrics["SI-SNRi"]
                    ),
                    "actual_gain_repeat2": float(
                        metrics["SI-SNRi"] - repeat1_metrics["SI-SNRi"]
                    ),
                    "sti0_SI-SNRi": float(sti0_metrics["SI-SNRi"]),
                    "sti1_SI-SNRi": float(repeat1_metrics["SI-SNRi"]),
                    "sti2_SI-SNRi": float(metrics["SI-SNRi"]),
                    "final_SI-SNRi": float(metrics["SI-SNRi"]),
                }
            )
        if coarse is not None:
            coarse_metrics, coarse_perms = evaluate_batch(
                mixture,
                coarse,
                target,
                sample_rate=args.sample_rate,
                include_stoi_pesq=include_extra_metrics,
                strict_extra_metrics=args.strict_extra_metrics,
                return_permutation=True,
            )
            _add_metrics(totals["coarse"], coarse_metrics)
            confusion["coarse"] += permutation_confusion(coarse_perms, config.num_speakers)
            if args.export_utterance_metrics:
                append_utterance_metrics_row(
                    utterance_metric_rows,
                    dataset,
                    count,
                    model_name,
                    "coarse",
                    seed,
                    mixture,
                    coarse,
                    target,
                    args.sample_rate,
                    include_extra_metrics,
                    args.strict_extra_metrics,
                    config.num_speakers,
                )
        if dense_estimate is not None:
            if "dense" not in totals:
                totals["dense"] = _empty_metric_accumulator()
                confusion["dense"] = torch.zeros(
                    config.num_speakers,
                    config.num_speakers,
                    dtype=torch.long,
                )
            dense_metrics, dense_perms = evaluate_batch(
                mixture,
                dense_estimate,
                target,
                sample_rate=args.sample_rate,
                include_stoi_pesq=include_extra_metrics,
                strict_extra_metrics=args.strict_extra_metrics,
                return_permutation=True,
            )
            _add_metrics(totals["dense"], dense_metrics)
            confusion["dense"] += permutation_confusion(
                dense_perms,
                config.num_speakers,
            )
            if args.export_utterance_metrics:
                append_utterance_metrics_row(
                    utterance_metric_rows,
                    dataset,
                    count,
                    model_name,
                    "dense",
                    seed,
                    mixture,
                    dense_estimate,
                    target,
                    args.sample_rate,
                    include_extra_metrics,
                    args.strict_extra_metrics,
                    config.num_speakers,
                )
        if kind == "local_sparse_refiner" and local_output is not None:
            local_selected_window_total += float(local_output["selected_window_ratio"])
            local_selected_latent_total += float(local_output["selected_latent_ratio"])
            local_selected_waveform_total += float(
                local_output["selected_waveform_ratio"]
            )
            local_mac_ratio_total += float(local_output["refiner_mac_ratio"])
            local_residual_ratio_total += float(local_output["residual_ratio"])
            local_dense_macs_total += int(local_output["dense_refiner_macs"])
            local_actual_macs_total += int(local_output["actual_refiner_macs"])
            local_refiner_count += 1
        if kind == "easr":
            gate = output.get("active_gate", output["gate"]).detach()
            gate_mean_total += float(gate.mean())
            gate_positive_total += float((gate > 0.5).float().mean())
            if coarse is not None:
                gate_labels, gate_valid, chunk_error = make_easr_gate_labels(
                    coarse,
                    target,
                    gate_chunks=output["gate_logits"].size(-1),
                    gate_chunk_frames=config.easr_gate_chunk_frames,
                    coarse_stride=config.coarse_stride,
                    target_ratio=config.easr_target_ratio,
                )
                gate_labels = gate_labels.to(device)
                gate_valid = gate_valid.to(device)
                chunk_error = chunk_error.to(device)
                gate_error_capture_total += float(
                    (chunk_error * gate_labels * gate_valid).sum()
                    / (chunk_error * gate_valid).sum().clamp_min(1e-8)
                )
                gate_soft_coverage_total += float(
                    (chunk_error * gate * gate_valid).sum()
                    / (chunk_error * gate_valid).sum().clamp_min(1e-8)
                )
                if args.easr_gate_override == "zero":
                    gate_zero_max_diff = max(
                        gate_zero_max_diff,
                        float((estimate - coarse).abs().max()),
                    )
            gate_count += 1
        if export_root and not args.export_utterance_metrics and exported < args.export_count:
            exported_specs += export_listening_sample(
                export_root / f"sample_{exported:03d}",
                mixture[0].cpu(),
                target[0].cpu(),
                estimate[0].cpu(),
                args.sample_rate,
                coarse[0].cpu() if coarse is not None else None,
            )
            exported += 1
        count += 1
        if args.max_batches > 0 and count >= args.max_batches:
            break
    avg = {stage: _average_metrics(values) for stage, values in totals.items()}
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    peak_mem_mib = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else 0.0
    )
    infer_ms = sum(infer_times) / max(1, len(infer_times))
    infer_tensor = torch.tensor(infer_times, dtype=torch.float32) if infer_times else torch.tensor([0.0])
    infer_p50_ms = float(torch.quantile(infer_tensor, 0.50))
    infer_p90_ms = float(torch.quantile(infer_tensor, 0.90))
    infer_std_ms = float(torch.std(infer_tensor, unbiased=False))
    base_infer_ms = sum(base_infer_times) / max(1, len(base_infer_times))
    dense_infer_ms = sum(dense_infer_times) / max(1, len(dense_infer_times))
    profile = config.sti_profile if kind in {"sti", "ec_sti"} else ""
    unique_blocks = config.unique_dprnn_blocks if kind in {"sti", "ec_sti"} else ""
    total_executions = config.total_dprnn_executions if kind in {"sti", "ec_sti"} else ""
    rows = []
    local_fields = {}
    if kind == "local_sparse_refiner":
        local_fields = {
            "RefinerParams": model.refiner_parameter_count(),
            "DenseRefinerMACs": local_dense_macs_total // max(1, local_refiner_count),
            "ActualRefinerMACs": local_actual_macs_total // max(1, local_refiner_count),
            "RefinerMACRatio": local_mac_ratio_total / max(1, local_refiner_count),
            "SelectedWindowRatio": local_selected_window_total / max(1, local_refiner_count),
            "SelectedLatentRatio": local_selected_latent_total / max(1, local_refiner_count),
            "SelectedWaveformRatio": local_selected_waveform_total / max(1, local_refiner_count),
            "ResidualRatio": local_residual_ratio_total / max(1, local_refiner_count),
            "BaseInferMs": base_infer_ms,
            "DenseInferMs": dense_infer_ms,
            "RefinerExecution": local_execution,
            "RefinerBudget": local_budget,
        }
    if "coarse" in avg:
        rows.append(
            {
                "model": model_name,
                "profile": profile,
                "seed": seed,
                "unique_dprnn_blocks": unique_blocks,
                "total_dprnn_executions": total_executions,
                "stage": "coarse",
                **avg["coarse"],
                "ParamsM": params_m,
                "PeakMemMiB": peak_mem_mib,
                "InferMs": infer_ms,
                "InferP50Ms": infer_p50_ms,
                "InferP90Ms": infer_p90_ms,
                "InferStdMs": infer_std_ms,
                **local_fields,
            }
        )
    if "dense" in avg:
        rows.append(
            {
                "model": model_name,
                "profile": profile,
                "seed": seed,
                "unique_dprnn_blocks": unique_blocks,
                "total_dprnn_executions": total_executions,
                "stage": "dense",
                **avg["dense"],
                "ParamsM": params_m,
                "PeakMemMiB": peak_mem_mib,
                "InferMs": dense_infer_ms,
                "InferP50Ms": 0.0,
                "InferP90Ms": 0.0,
                "InferStdMs": 0.0,
                **local_fields,
            }
        )
    rows.append(
        {
            "model": model_name,
            "profile": profile,
            "seed": seed,
            "unique_dprnn_blocks": unique_blocks,
            "total_dprnn_executions": total_executions,
            "stage": "final",
            **avg["final"],
            "ParamsM": params_m,
            "PeakMemMiB": peak_mem_mib,
            "InferMs": infer_ms,
            "InferP50Ms": infer_p50_ms,
            "InferP90Ms": infer_p90_ms,
            "InferStdMs": infer_std_ms,
            **local_fields,
        }
    )
    print(summary_markdown_table(rows, args.metric_set))
    if kind == "easr":
        gate_stats = {
            "gate_override": args.easr_gate_override,
            "gate_mean": gate_mean_total / max(1, gate_count),
            "gate_positive_ratio": gate_positive_total / max(1, gate_count),
            "gate_error_capture_ratio": gate_error_capture_total / max(1, gate_count),
            "gate_soft_error_coverage": gate_soft_coverage_total / max(1, gate_count),
            "gate_zero_final_coarse_max_abs_diff": gate_zero_max_diff,
            "deployment_final_only": deployment_final_only,
        }
        print(
            "EASR gate stats: "
            f"override={gate_stats['gate_override']} "
            f"mean={gate_stats['gate_mean']:.4f} "
            f"positive_ratio={gate_stats['gate_positive_ratio']:.4f} "
            f"error_capture={gate_stats['gate_error_capture_ratio']:.4f} "
            f"soft_error_coverage={gate_stats['gate_soft_error_coverage']:.4f} "
            f"zero_max_diff={gate_stats['gate_zero_final_coarse_max_abs_diff']:.8f}"
        )
    if kind == "local_sparse_refiner" and "coarse" in avg:
        dense_stage = avg.get("dense", avg["final"])
        dense_gain = dense_stage["SI-SNRi"] - avg["coarse"]["SI-SNRi"]
        final_gain = avg["final"]["SI-SNRi"] - avg["coarse"]["SI-SNRi"]
        retention = final_gain / dense_gain if abs(dense_gain) > 1e-8 else float("nan")
        print(
            "S31 refiner stats: "
            f"execution={local_execution} budget={local_budget} "
            f"B4_SI-SNRi={avg['coarse']['SI-SNRi']:.4f} "
            f"dense_SI-SNRi={dense_stage['SI-SNRi']:.4f} "
            f"dense_gain_over_B4={dense_gain:+.4f} "
            f"final_gain_over_B4={final_gain:+.4f} "
            f"retention={retention:.4f} "
            f"selected_window_ratio={local_fields['SelectedWindowRatio']:.4f} "
            f"selected_waveform_ratio={local_fields['SelectedWaveformRatio']:.4f} "
            f"refiner_mac_ratio={local_fields['RefinerMACRatio']:.4f} "
            f"refiner_params={local_fields['RefinerParams']} "
            f"base_ms={base_infer_ms:.4f} dense_ms={dense_infer_ms:.4f} "
            f"final_ms={infer_ms:.4f}"
        )

    if export_root:
        if exported > 0:
            print(f"exported listening wav files to {export_root}")
            print(f"exported spectrogram png files: {exported_specs}")
        metrics_csv = export_root / "metrics_summary.csv"
        write_metrics_csv(metrics_csv, rows, metric_set=args.metric_set)
        if args.export_utterance_metrics:
            utterance_csv = export_root / args.utterance_metrics_name
            write_utterance_metrics_csv(utterance_csv, utterance_metric_rows)
            print(f"saved utterance metrics csv to {utterance_csv}")
        if kind == "ec_sti" and args.export_ec_sti_gate_stats:
            gate_csv = export_root / "per_utterance_ec_sti_gates.csv"
            with gate_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=list(ec_sti_gate_rows[0].keys()) if ec_sti_gate_rows else [],
                )
                if ec_sti_gate_rows:
                    writer.writeheader()
                    writer.writerows(ec_sti_gate_rows)
            summary = {"num_utterances": len(ec_sti_gate_rows)}
            for key in (
                "alpha_repeat1",
                "alpha_repeat2",
                "predicted_gain_repeat1",
                "predicted_gain_repeat2",
                "actual_gain_repeat1",
                "actual_gain_repeat2",
            ):
                values = torch.tensor([row[key] for row in ec_sti_gate_rows])
                summary[key] = {
                    "mean": float(values.mean()) if values.numel() else float("nan"),
                    "std": float(values.std(unbiased=False)) if values.numel() else float("nan"),
                    "min": float(values.min()) if values.numel() else float("nan"),
                    "max": float(values.max()) if values.numel() else float("nan"),
                }
            summary_path = export_root / "ec_sti_gate_summary.json"
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"saved EC-STI gate CSV to {gate_csv}")
            print(f"saved EC-STI gate summary to {summary_path}")
        if kind == "ecsi" and args.export_ecsi_diagnostics:
            diagnostic_csv = export_root / "ecsi_diagnostics.csv"
            with diagnostic_csv.open("w", newline="", encoding="utf-8") as handle:
                fieldnames = sorted({key for row in ecsi_diagnostic_rows for key in row})
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader(); writer.writerows(ecsi_diagnostic_rows)
            print(f"saved ECSI diagnostics to {diagnostic_csv}")
        if kind == "easr" and args.export_gate_stats:
            gate_stats_path = export_root / "easr_gate_stats.json"
            gate_stats_path.write_text(
                json.dumps(gate_stats, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"saved EASR gate stats to {gate_stats_path}")
        plot_metric_bars(
            export_root / "metrics_bar.png",
            rows,
            metric_keys=output_metric_keys,
        )
        for stage, matrix in confusion.items():
            plot_confusion_matrix(
                export_root / f"pit_permutation_confusion_{stage}.png",
                matrix,
                f"PIT permutation confusion ({stage})",
            )
        print(f"saved metrics csv to {metrics_csv}")
        print(f"saved result plots to {export_root}")


if __name__ == "__main__":
    main()
