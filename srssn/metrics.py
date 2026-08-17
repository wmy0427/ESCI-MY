import itertools
import math

import torch

from .losses import si_snr

_EXTRA_METRIC_WARNING_PRINTED = False


def _safe_mean(values):
    valid = [value for value in values if value is not None and math.isfinite(value)]
    return sum(valid) / len(valid) if valid else float("nan")


def _snr(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8):
    noise = estimate - target
    ratio = (torch.sum(target**2, dim=-1) + eps) / (
        torch.sum(noise**2, dim=-1) + eps
    )
    return 10.0 * torch.log10(ratio + eps)


def _sdr(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8):
    return _snr(estimate, target, eps=eps)


def _si_sdr(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8):
    target = target - target.mean(dim=-1, keepdim=True)
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    scale = torch.sum(estimate * target, dim=-1, keepdim=True) / (
        torch.sum(target**2, dim=-1, keepdim=True) + eps
    )
    projection = scale * target
    noise = estimate - projection
    ratio = (torch.sum(projection**2, dim=-1) + eps) / (
        torch.sum(noise**2, dim=-1) + eps
    )
    return 10.0 * torch.log10(ratio + eps)


def _segmental_snr(
    estimate: torch.Tensor,
    target: torch.Tensor,
    frame_len: int = 160,
    hop_len: int = 80,
    eps: float = 1e-8,
):
    if target.size(-1) < frame_len:
        return _snr(estimate, target, eps=eps)
    est_frames = estimate.unfold(-1, frame_len, hop_len)
    tgt_frames = target.unfold(-1, frame_len, hop_len)
    noise = est_frames - tgt_frames
    ratio = (torch.sum(tgt_frames**2, dim=-1) + eps) / (
        torch.sum(noise**2, dim=-1) + eps
    )
    values = 10.0 * torch.log10(ratio + eps)
    return values.clamp(-10.0, 35.0).mean(dim=-1)


def _best_permutation(estimate: torch.Tensor, target: torch.Tensor):
    n_spks = target.size(1)
    perms = list(itertools.permutations(range(n_spks)))
    scores = []
    for perm in perms:
        scores.append(si_snr(estimate[:, perm, :], target).mean(dim=1))
    best_perm = torch.stack(scores, dim=1).argmax(dim=1)
    return perms, best_perm


def pit_align_with_permutation(estimate: torch.Tensor, target: torch.Tensor):
    perms, best_perm = _best_permutation(estimate, target)
    aligned = []
    for batch_idx, perm_idx in enumerate(best_perm.tolist()):
        aligned.append(estimate[batch_idx, list(perms[perm_idx]), :])
    return torch.stack(aligned, dim=0), [perms[idx] for idx in best_perm.tolist()]


def permutation_confusion(permutations, num_speakers: int):
    matrix = torch.zeros(num_speakers, num_speakers, dtype=torch.long)
    for perm in permutations:
        for target_idx, estimate_idx in enumerate(perm):
            matrix[target_idx, estimate_idx] += 1
    return matrix


def _stoi_pesq_scores(aligned, target, mix_ref, sample_rate, strict: bool = False):
    global _EXTRA_METRIC_WARNING_PRINTED
    scores = {"STOI": float("nan"), "STOIi": float("nan"), "PESQ": float("nan"), "PESQi": float("nan")}
    stoi_values = []
    stoi_mix_values = []
    pesq_values = []
    pesq_mix_values = []
    aligned_np = aligned.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    mix_np = mix_ref.detach().cpu().numpy()

    try:
        from pystoi import stoi
    except Exception as exc:
        stoi = None
        if strict:
            raise RuntimeError("pystoi is required for --with-stoi-pesq") from exc
    if stoi is not None:
        for batch_idx in range(target_np.shape[0]):
            for spk_idx in range(target_np.shape[1]):
                try:
                    stoi_values.append(
                        float(stoi(target_np[batch_idx, spk_idx], aligned_np[batch_idx, spk_idx], sample_rate, extended=False))
                    )
                    stoi_mix_values.append(
                        float(stoi(target_np[batch_idx, spk_idx], mix_np[batch_idx, spk_idx], sample_rate, extended=False))
                    )
                except Exception:
                    pass

    try:
        from pesq import pesq
    except Exception as exc:
        pesq = None
        if strict:
            raise RuntimeError("pesq is required for --with-stoi-pesq") from exc
    if pesq is not None and sample_rate in {8000, 16000}:
        mode = "nb" if sample_rate == 8000 else "wb"
        for batch_idx in range(target_np.shape[0]):
            for spk_idx in range(target_np.shape[1]):
                try:
                    pesq_values.append(
                        float(pesq(sample_rate, target_np[batch_idx, spk_idx], aligned_np[batch_idx, spk_idx], mode))
                    )
                    pesq_mix_values.append(
                        float(pesq(sample_rate, target_np[batch_idx, spk_idx], mix_np[batch_idx, spk_idx], mode))
                    )
                except Exception:
                    pass

    stoi_score = _safe_mean(stoi_values)
    stoi_mix = _safe_mean(stoi_mix_values)
    pesq_score = _safe_mean(pesq_values)
    pesq_mix = _safe_mean(pesq_mix_values)
    scores["STOI"] = stoi_score
    scores["PESQ"] = pesq_score
    scores["STOIi"] = stoi_score - stoi_mix if math.isfinite(stoi_score) and math.isfinite(stoi_mix) else float("nan")
    scores["PESQi"] = pesq_score - pesq_mix if math.isfinite(pesq_score) and math.isfinite(pesq_mix) else float("nan")
    if (
        (stoi is None or pesq is None)
        and not strict
        and not _EXTRA_METRIC_WARNING_PRINTED
    ):
        missing = []
        if stoi is None:
            missing.append("pystoi")
        if pesq is None:
            missing.append("pesq")
        print(
            "WARNING: optional STOI/PESQ dependencies missing; "
            f"{', '.join(missing)} unavailable, reporting N/A for those metrics."
        )
        _EXTRA_METRIC_WARNING_PRINTED = True
    return scores


@torch.no_grad()
def evaluate_batch(
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    sample_rate: int = 8000,
    include_stoi_pesq: bool = False,
    strict_extra_metrics: bool = False,
    return_permutation: bool = False,
):
    """Compute separation metrics using best PIT alignment.

    Shapes:
    - mixture: [batch, time] or [batch, 1, time]
    - estimate: [batch, speakers, time]
    - target: [batch, speakers, time]
    """
    if mixture.ndim == 3:
        mixture = mixture.squeeze(1)
    estimate = estimate[..., : target.size(-1)]
    mixture = mixture[..., : target.size(-1)]
    aligned, permutations = pit_align_with_permutation(estimate, target)

    mix_ref = mixture.unsqueeze(1).expand_as(target)
    frame_len = max(1, int(round(0.020 * sample_rate)))
    hop_len = max(1, int(round(0.010 * sample_rate)))
    metrics = {
        "SI-SNRi": (si_snr(aligned, target) - si_snr(mix_ref, target)).mean().item(),
        "SI-SDRi": (_si_sdr(aligned, target) - _si_sdr(mix_ref, target)).mean().item(),
        "SNRi": (_snr(aligned, target) - _snr(mix_ref, target)).mean().item(),
        "SDRi": float("nan"),
        "SSNRi": (
            _segmental_snr(aligned, target, frame_len=frame_len, hop_len=hop_len)
            - _segmental_snr(mix_ref, target, frame_len=frame_len, hop_len=hop_len)
        ).mean().item(),
    }
    if include_stoi_pesq:
        metrics.update(
            _stoi_pesq_scores(
                aligned,
                target,
                mix_ref,
                sample_rate,
                strict=strict_extra_metrics,
            )
        )
    if return_permutation:
        return metrics, permutations
    return metrics


@torch.no_grad()
def evaluate_utterance_details(
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    sample_rate: int = 8000,
    include_stoi_pesq: bool = False,
    strict_extra_metrics: bool = False,
):
    """Return batch-size-1 PIT metrics plus absolute mixture/estimate scores."""
    metrics, permutations = evaluate_batch(
        mixture,
        estimate,
        target,
        sample_rate=sample_rate,
        include_stoi_pesq=include_stoi_pesq,
        strict_extra_metrics=strict_extra_metrics,
        return_permutation=True,
    )
    if mixture.ndim == 3:
        mixture = mixture.squeeze(1)
    estimate = estimate[..., : target.size(-1)]
    mixture = mixture[..., : target.size(-1)]
    aligned, permutations = pit_align_with_permutation(estimate, target)
    mix_ref = mixture.unsqueeze(1).expand_as(target)
    details = dict(metrics)
    details.update(
        {
            "mixture_SI_SNR": si_snr(mix_ref, target).mean().item(),
            "estimate_SI_SNR": si_snr(aligned, target).mean().item(),
            "mixture_SI_SDR": _si_sdr(mix_ref, target).mean().item(),
            "estimate_SI_SDR": _si_sdr(aligned, target).mean().item(),
            "permutation": "|".join(str(index) for index in permutations[0])
            if permutations
            else "",
        }
    )
    return details


def markdown_table(rows):
    header = "| Model | SI-SNRi (dB) | SI-SDRi (dB) |"
    sep = "|---|---:|---:|"
    body = [
        f"| {name} | {metrics['SI-SNRi']:.2f} | {metrics['SI-SDRi']:.2f} |"
        for name, metrics in rows
    ]
    return "\n".join([header, sep, *body])


def _format_value(value):
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:.2f}"


def full_markdown_table(rows, metric_keys=None):
    metric_keys = list(metric_keys or ["SI-SNRi", "SI-SDRi"])
    headers = [
        "Model",
        "Stage",
        *metric_keys,
        "Params (M)",
        "Peak Mem (MiB)",
        "Infer Mean (ms)",
        "P50 (ms)",
        "P90 (ms)",
    ]
    header = "| " + " | ".join(headers) + " |"
    sep = "|---|---|" + "|".join(["---:"] * (len(headers) - 2)) + "|"
    body = []
    for row in rows:
        values = [
            row["model"],
            row["stage"],
            *[_format_value(row.get(key)) for key in metric_keys],
            f"{row['ParamsM']:.2f}",
            f"{row['PeakMemMiB']:.1f}",
            f"{row['InferMs']:.2f}",
            f"{row.get('InferP50Ms', row['InferMs']):.2f}",
            f"{row.get('InferP90Ms', row['InferMs']):.2f}",
        ]
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header, sep, *body])
