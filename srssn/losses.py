import itertools

import torch
from torch.nn import functional as F


def si_snr(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8):
    """Scale-invariant SNR for tensors shaped [..., time]."""
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    projection = (
        torch.sum(estimate * target, dim=-1, keepdim=True)
        * target
        / (torch.sum(target**2, dim=-1, keepdim=True) + eps)
    )
    noise = estimate - projection
    ratio = (torch.sum(projection**2, dim=-1) + eps) / (
        torch.sum(noise**2, dim=-1) + eps
    )
    return 10.0 * torch.log10(ratio + eps)


def pit_si_snr_loss(estimate: torch.Tensor, target: torch.Tensor):
    """Negative best-permutation mean SI-SNR.

    estimate and target must be [batch, speakers, time].
    """
    if estimate.ndim != 3 or target.ndim != 3:
        raise ValueError("estimate and target must be [batch, speakers, time]")
    if estimate.shape[:2] != target.shape[:2]:
        raise ValueError("estimate and target must share batch and speaker shape")

    n_spks = target.size(1)
    scores = []
    for perm in itertools.permutations(range(n_spks)):
        scores.append(si_snr(estimate, target[:, perm, :]).mean(dim=1))
    best = torch.stack(scores, dim=1).max(dim=1).values
    return -best.mean()


def pit_si_snr_score(estimate: torch.Tensor, target: torch.Tensor):
    """Best-permutation mean SI-SNR per batch item."""
    if estimate.ndim != 3 or target.ndim != 3:
        raise ValueError("estimate and target must be [batch, speakers, time]")
    if estimate.shape[:2] != target.shape[:2]:
        raise ValueError("estimate and target must share batch and speaker shape")

    n_spks = target.size(1)
    scores = []
    for perm in itertools.permutations(range(n_spks)):
        scores.append(si_snr(estimate, target[:, perm, :]).mean(dim=1))
    return torch.stack(scores, dim=1).max(dim=1).values


def pit_si_snr_gain_loss(
    estimate: torch.Tensor,
    coarse: torch.Tensor,
    target: torch.Tensor,
    margin: float = 0.3,
):
    """Hinge loss that encourages final SI-SNR to exceed coarse SI-SNR."""
    final_score = pit_si_snr_score(estimate, target)
    coarse_score = pit_si_snr_score(coarse, target).detach()
    return torch.relu(margin - (final_score - coarse_score)).mean()


def pit_target_for_estimate(estimate: torch.Tensor, target: torch.Tensor):
    """Return target reordered to the best source order for estimate."""
    if estimate.ndim != 3 or target.ndim != 3:
        raise ValueError("estimate and target must be [batch, speakers, time]")
    if estimate.shape[:2] != target.shape[:2]:
        raise ValueError("estimate and target must share batch and speaker shape")

    n_spks = target.size(1)
    perms = list(itertools.permutations(range(n_spks)))
    scores = []
    for perm in perms:
        scores.append(si_snr(estimate, target[:, perm, :]).mean(dim=1))
    best_perm = torch.stack(scores, dim=1).argmax(dim=1)
    aligned = []
    for batch_idx, perm_idx in enumerate(best_perm.tolist()):
        aligned.append(target[batch_idx, list(perms[perm_idx]), :])
    return torch.stack(aligned, dim=0)


def residual_refinement_loss(
    residual: torch.Tensor,
    coarse: torch.Tensor,
    target: torch.Tensor,
):
    """Supervise residual with PIT-aligned oracle correction target."""
    residual = residual[..., : target.size(-1)]
    coarse = coarse[..., : target.size(-1)]
    aligned_target = pit_target_for_estimate(coarse.detach(), target)
    residual_target = aligned_target - coarse.detach()
    return F.smooth_l1_loss(residual, residual_target)


def pit_align(estimate: torch.Tensor, target: torch.Tensor):
    """Return estimate reordered by best SI-SNR permutation per batch item."""
    n_spks = target.size(1)
    perms = list(itertools.permutations(range(n_spks)))
    scores = []
    for perm in perms:
        scores.append(si_snr(estimate[:, perm, :], target).mean(dim=1))
    best_perm = torch.stack(scores, dim=1).argmax(dim=1)
    aligned = []
    for batch_idx, perm_idx in enumerate(best_perm.tolist()):
        aligned.append(estimate[batch_idx, list(perms[perm_idx]), :])
    return torch.stack(aligned, dim=0)


def gain_match_to_target(
    estimate: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
):
    """Least-squares global gain matching per utterance and source."""
    scale = torch.sum(estimate * target, dim=-1, keepdim=True) / (
        torch.sum(estimate**2, dim=-1, keepdim=True) + eps
    )
    return estimate * scale


def _log_magnitude_stft(
    waveform: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
):
    batch, speakers, time = waveform.shape
    flat = waveform.float().reshape(batch * speakers, time)
    window = torch.hann_window(
        win_length,
        device=flat.device,
        dtype=flat.dtype,
    )
    spec = torch.stft(
        flat,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    mag = torch.log1p(spec.abs())
    return mag.view(batch, speakers, mag.size(-2), mag.size(-1))


def _local_teacher_gap_mask(
    gap: torch.Tensor,
    mode: str,
    quantile: float,
    min_gap: float,
):
    if mode == "global":
        return torch.ones_like(gap, dtype=torch.bool)
    if mode != "local":
        raise ValueError("teacher gap mode must be global or local")

    detached_gap = gap.detach()
    masks = []
    for item_gap in detached_gap:
        threshold = torch.quantile(item_gap.float(), quantile)
        threshold = torch.maximum(
            threshold,
            item_gap.new_tensor(float(min_gap)),
        )
        masks.append((item_gap > 0.0) & (item_gap >= threshold))
    return torch.stack(masks, dim=0)


def teacher_gap_exchange_loss(
    final_estimate: torch.Tensor,
    coarse_estimate: torch.Tensor,
    teacher_estimate: torch.Tensor,
    target: torch.Tensor,
    n_fft: int = 256,
    hop_length: int = 64,
    win_length: int = 256,
    mode: str = "local",
    quantile: float = 0.70,
    min_gap: float = 0.0,
):
    """Teacher-gap guided source contrast loss for exchange-only refinement.

    Only the final estimate should receive gradients. Coarse/teacher gap labels
    and the local mask are detached by construction.
    """
    if final_estimate.ndim != 3 or target.ndim != 3:
        raise ValueError("final_estimate and target must be [batch, speakers, time]")
    if final_estimate.size(1) != 2:
        raise ValueError("teacher_gap_exchange_loss currently requires two speakers")

    length = target.size(-1)
    final_estimate = final_estimate[..., :length]
    coarse_estimate = coarse_estimate[..., :length]
    teacher_estimate = teacher_estimate[..., :length]

    final_aligned = pit_align(final_estimate, target)
    with torch.no_grad():
        coarse_aligned = pit_align(coarse_estimate.detach(), target)
        teacher_aligned = pit_align(teacher_estimate.detach(), target)

    final_matched = gain_match_to_target(final_aligned.float(), target.float())
    with torch.no_grad():
        coarse_matched = gain_match_to_target(coarse_aligned.float(), target.float())
        teacher_matched = gain_match_to_target(
            teacher_aligned.float(),
            target.float(),
        )
        target_float = target.float()

    target_mag = _log_magnitude_stft(
        target_float,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
    )
    final_mag = _log_magnitude_stft(
        final_matched,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
    )
    with torch.no_grad():
        coarse_mag = _log_magnitude_stft(
            coarse_matched,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
        )
        teacher_mag = _log_magnitude_stft(
            teacher_matched,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
        )
        coarse_error = (target_mag - coarse_mag).abs().mean(dim=(1, 2))
        teacher_error = (target_mag - teacher_mag).abs().mean(dim=(1, 2))
        gap = coarse_error - teacher_error
        active = _local_teacher_gap_mask(
            gap,
            mode=mode,
            quantile=quantile,
            min_gap=min_gap,
        )

    if not active.any():
        zero = final_estimate.sum() * 0.0
        return zero, {
            "active_fraction": 0.0,
            "mean_gap_active": 0.0,
            "mean_gap_all": float(gap.mean().detach().cpu()),
            "raw_exchange_contrast_loss": 0.0,
        }

    final_contrast = final_mag[:, 0] - final_mag[:, 1]
    with torch.no_grad():
        teacher_contrast = teacher_mag[:, 0] - teacher_mag[:, 1]
        weight = active.detach().to(final_contrast.dtype).unsqueeze(1)

    raw = (final_contrast - teacher_contrast).abs()
    loss = (raw * weight).sum() / (
        final_contrast.size(1) * weight.sum().clamp_min(1.0)
    )
    active_gap = gap.detach()[active]
    stats = {
        "active_fraction": float(active.float().mean().detach().cpu()),
        "mean_gap_active": float(active_gap.mean().detach().cpu()),
        "mean_gap_all": float(gap.mean().detach().cpu()),
        "raw_exchange_contrast_loss": float(loss.detach().cpu()),
    }
    return loss, stats


def match_global_gain(
    estimate: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
):
    """Zero-mean least-squares gain matching per source."""
    est_zm = estimate - estimate.mean(dim=-1, keepdim=True)
    tgt_zm = target - target.mean(dim=-1, keepdim=True)
    scale = torch.sum(est_zm * tgt_zm, dim=-1, keepdim=True) / (
        torch.sum(est_zm.square(), dim=-1, keepdim=True) + eps
    )
    return estimate * scale


def teacher_gap_distillation_loss(
    student_estimate: torch.Tensor,
    anchor_estimate: torch.Tensor,
    teacher_estimate: torch.Tensor,
    target: torch.Tensor,
    mode: str = "global",
    quantile: float = 0.70,
    min_gap: float = 0.0,
    n_fft: int = 256,
    hop_length: int = 64,
    win_length: int = 256,
):
    """Teacher-gap guided full-separator distillation.

    Anchor/teacher/target-derived labels are detached. Only student_estimate
    receives gradients.
    """
    if student_estimate.ndim != 3 or target.ndim != 3:
        raise ValueError("student_estimate and target must be [batch, speakers, time]")
    if student_estimate.shape[:2] != target.shape[:2]:
        raise ValueError("student_estimate and target must share batch/speaker shape")
    if mode not in {"global", "local"}:
        raise ValueError("mode must be global or local")

    length = target.size(-1)
    student_estimate = student_estimate[..., :length]
    anchor_estimate = anchor_estimate[..., :length]
    teacher_estimate = teacher_estimate[..., :length]

    student = pit_align(student_estimate, target)
    with torch.no_grad():
        anchor = pit_align(anchor_estimate.detach(), target)
        teacher = pit_align(teacher_estimate.detach(), target)

    device_type = student_estimate.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        target_float = target.float()
        student = match_global_gain(student.float(), target_float)
        with torch.no_grad():
            anchor = match_global_gain(anchor.float(), target_float)
            teacher = match_global_gain(teacher.float(), target_float)

        target_mag = _log_magnitude_stft(
            target_float,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
        )
        student_mag = _log_magnitude_stft(
            student,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
        )
        with torch.no_grad():
            anchor_mag = _log_magnitude_stft(
                anchor,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
            )
            teacher_mag = _log_magnitude_stft(
                teacher,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
            )
            anchor_error = (target_mag - anchor_mag).abs().mean(dim=(1, 2))
            teacher_error = (target_mag - teacher_mag).abs().mean(dim=(1, 2))
            gap = anchor_error - teacher_error

            if mode == "global":
                q = torch.ones_like(gap, dtype=student_mag.dtype)
            else:
                threshold = torch.quantile(
                    gap.float(),
                    quantile,
                    dim=-1,
                    keepdim=True,
                )
                threshold = torch.maximum(
                    threshold,
                    gap.new_tensor(float(min_gap)),
                )
                q = ((gap > 0.0) & (gap >= threshold)).to(student_mag.dtype)
            q = q.detach()

        active_count = q.sum()
        if float(active_count.detach().cpu()) == 0.0:
            zero = student_estimate.sum() * 0.0
            return zero, {
                "active_fraction": 0.0,
                "mean_gap_active": 0.0,
                "mean_gap_all": float(gap.mean().detach().cpu()),
                "raw_distill_loss": 0.0,
            }

        distance = (student_mag - teacher_mag.detach()).abs()
        weight = q[:, None, None, :]
        loss = (distance * weight).sum() / (
            active_count * distance.size(1) * distance.size(2) + 1e-8
        )

    active_gap = gap.detach()[q.bool()]
    stats = {
        "active_fraction": float(q.float().mean().detach().cpu()),
        "mean_gap_active": float(active_gap.mean().detach().cpu()),
        "mean_gap_all": float(gap.mean().detach().cpu()),
        "raw_distill_loss": float(loss.detach().cpu()),
    }
    return loss, stats
