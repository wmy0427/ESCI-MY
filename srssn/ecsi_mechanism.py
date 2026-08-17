import math

import torch
from torch.nn import functional as F

from .losses import pit_target_for_estimate


S34_STAT_KEYS = (
    "hard_region_ratio",
    "easy_region_ratio",
    "update_gate_hard",
    "update_gate_easy",
    "update_gate_gap",
    "update_abs_hard",
    "update_abs_easy",
    "update_abs_hard_easy_ratio",
    "hard_gain",
    "hard_gain_loss",
    "easy_identity_loss",
    "gate_margin_loss",
    "comp_margin_loss",
    "full_error_local",
    "no_comp_error_local",
    "full_minus_no_comp_gain",
    "update_contrast_loss",
    "easy_update_cap_loss",
    "update_contrast_target_ratio",
    "easy_update_cap_ratio",
)


def zero_s34_stats(reference):
    zero = reference.sum() * 0.0
    return {key: zero for key in S34_STAT_KEYS}


def _masked_mean(value, mask):
    expanded = mask.to(value.dtype).expand_as(value)
    return (value * expanded).sum() / expanded.sum().clamp_min(1.0)


def chunk_mask_to_waveform_mask(chunk_mask, chunk_samples, length):
    """Expand [B, chunks] chunk selections to a [B, 1, T] waveform mask."""
    if chunk_mask.ndim != 2:
        raise ValueError("chunk_mask must be [batch, chunks]")
    if chunk_samples <= 0:
        raise ValueError("chunk_samples must be positive")
    if length < 0:
        raise ValueError("length must be non-negative")
    batch, chunks = chunk_mask.shape
    waveform_mask = chunk_mask[:, :, None].expand(batch, chunks, int(chunk_samples))
    waveform_mask = waveform_mask.reshape(batch, 1, chunks * int(chunk_samples))
    return waveform_mask[..., : int(length)]


def normalized_anchor_l1_loss(student, teacher, mask=None, eps=1e-8):
    """Scale-normalized L1 anchor loss with safe zero for empty masks."""
    length = min(student.size(-1), teacher.size(-1))
    if length <= 0:
        return (student.sum() + teacher.sum()) * 0.0
    student = student[..., :length]
    teacher = teacher[..., :length]
    difference = torch.nan_to_num((student - teacher).abs().float())
    reference = torch.nan_to_num(teacher.detach().abs().float())
    if mask is None:
        numerator = difference.mean()
        denominator = reference.mean().clamp_min(float(eps))
        return numerator / denominator

    mask = mask[..., :length].to(device=student.device, dtype=torch.bool)
    if mask.ndim != 3:
        raise ValueError("mask must be [batch, 1, time] or [batch, speakers, time]")
    expanded = mask.expand_as(difference)
    valid = expanded.sum()
    zero = difference.sum() * 0.0
    if not bool((valid > 0).detach().cpu()):
        return zero
    numerator = (difference * expanded).sum() / valid.clamp_min(1)
    denominator = (reference * expanded).sum() / valid.clamp_min(1)
    return numerator / denominator.clamp_min(float(eps))


def ecsi_anchor_losses(
    coarse_waveform,
    final_student,
    final_teacher,
    target_waveform,
    chunk_frames,
    encoder_stride,
    hard_ratio=0.30,
    easy_ratio=0.30,
    eps=1e-8,
):
    """S34-v7 performance-preserving anchor losses on easy regions and globally."""
    length = min(
        coarse_waveform.size(-1),
        final_student.size(-1),
        final_teacher.size(-1),
        target_waveform.size(-1),
    )
    coarse = coarse_waveform[..., :length]
    target = target_waveform[..., :length]
    chunk_samples = int(chunk_frames) * int(encoder_stride)
    with torch.no_grad():
        aligned_target = pit_target_for_estimate(coarse.detach(), target)
        coarse_error = normalized_local_waveform_error(
            coarse.detach(), aligned_target, chunk_samples
        )
        _, easy_mask_chunks = build_hard_easy_masks(
            coarse_error,
            hard_ratio=hard_ratio,
            easy_ratio=easy_ratio,
        )
        easy_waveform_mask = chunk_mask_to_waveform_mask(
            easy_mask_chunks,
            chunk_samples,
            length,
        ).to(device=final_student.device)
    easy_anchor = normalized_anchor_l1_loss(
        final_student,
        final_teacher.detach(),
        mask=easy_waveform_mask,
        eps=eps,
    )
    global_anchor = normalized_anchor_l1_loss(
        final_student,
        final_teacher.detach(),
        mask=None,
        eps=eps,
    )
    return {
        "easy_anchor_loss": easy_anchor,
        "global_anchor_loss": global_anchor,
        "easy_anchor_region_ratio": easy_waveform_mask.float().mean(),
    }


def update_differentiation_losses(
    update_abs_hard,
    update_abs_easy,
    update_abs_global,
    hard_valid,
    easy_valid,
    target_ratio=1.5,
    easy_cap_ratio=0.8,
    eps=1e-8,
):
    """S34-v4 normalized update contrast/cap constraints."""
    zero = (update_abs_hard + update_abs_easy + update_abs_global) * 0.0
    hard_valid = torch.as_tensor(
        hard_valid, device=zero.device, dtype=torch.bool
    )
    easy_valid = torch.as_tensor(
        easy_valid, device=zero.device, dtype=torch.bool
    )
    hard_easy_ratio = update_abs_hard / (
        update_abs_easy.detach() + float(eps)
    )
    contrast = F.relu(float(target_ratio) - hard_easy_ratio)
    contrast = torch.where(hard_valid & easy_valid, contrast, zero)
    easy_global_ratio = update_abs_easy / (
        update_abs_global.detach() + float(eps)
    )
    easy_cap = F.relu(easy_global_ratio - float(easy_cap_ratio))
    easy_cap = torch.where(easy_valid, easy_cap, zero)
    return contrast, easy_cap


def build_hard_easy_masks(local_error, hard_ratio=0.30, easy_ratio=0.30):
    """Select disjoint hard/easy chunks independently for each utterance."""
    if local_error.ndim != 2:
        raise ValueError("local_error must be [batch, chunks]")
    if not 0.0 <= hard_ratio <= 1.0 or not 0.0 <= easy_ratio <= 1.0:
        raise ValueError("hard/easy ratios must be in [0, 1]")
    if hard_ratio + easy_ratio > 1.0 + 1e-8:
        raise ValueError("hard_ratio + easy_ratio must not exceed 1")

    chunks = local_error.size(1)
    hard_count = min(chunks, int(math.ceil(chunks * hard_ratio)))
    easy_count = min(chunks - hard_count, int(math.ceil(chunks * easy_ratio)))
    order = torch.argsort(local_error.detach(), dim=1, descending=True)
    hard = torch.zeros_like(local_error, dtype=torch.bool)
    easy = torch.zeros_like(local_error, dtype=torch.bool)
    if hard_count:
        hard.scatter_(1, order[:, :hard_count], True)
    if easy_count:
        easy.scatter_(1, order[:, chunks - easy_count :], True)
    return hard, easy


def _waveform_chunks(waveform, chunk_samples):
    if waveform.ndim != 3:
        raise ValueError("waveform must be [batch, speakers, time]")
    if chunk_samples <= 0:
        raise ValueError("chunk_samples must be positive")
    length = waveform.size(-1)
    chunks = max(1, int(math.ceil(length / chunk_samples)))
    padded_length = chunks * chunk_samples
    padded = F.pad(waveform, (0, padded_length - length))
    valid = waveform.new_ones(waveform.size(0), 1, length)
    valid = F.pad(valid, (0, padded_length - length))
    return (
        padded.view(waveform.size(0), waveform.size(1), chunks, chunk_samples),
        valid.view(waveform.size(0), 1, chunks, chunk_samples),
    )


def normalized_local_waveform_error(estimate, target, chunk_samples, eps=1e-8):
    estimate_chunks, valid = _waveform_chunks(estimate, chunk_samples)
    target_chunks, _ = _waveform_chunks(target, chunk_samples)
    valid_samples = valid.sum(dim=(1, 3)).clamp_min(1.0)
    speakers = estimate.size(1)
    absolute_error = ((estimate_chunks - target_chunks).abs() * valid).sum(
        dim=(1, 3)
    ) / (valid_samples * speakers)
    target_energy = (target_chunks.abs() * valid).sum(dim=(1, 3)) / (
        valid_samples * speakers
    )
    return absolute_error / (target_energy + eps)


def normalized_local_identity_error(final, coarse, target, chunk_samples, eps=1e-8):
    final_chunks, valid = _waveform_chunks(final, chunk_samples)
    coarse_chunks, _ = _waveform_chunks(coarse, chunk_samples)
    target_chunks, _ = _waveform_chunks(target, chunk_samples)
    valid_samples = valid.sum(dim=(1, 3)).clamp_min(1.0)
    speakers = final.size(1)
    change = ((final_chunks - coarse_chunks).abs() * valid).sum(dim=(1, 3)) / (
        valid_samples * speakers
    )
    coarse_energy = (coarse_chunks.detach().abs() * valid).sum(dim=(1, 3)) / (
        valid_samples * speakers
    )
    target_energy = (target_chunks.detach().abs() * valid).sum(dim=(1, 3)) / (
        valid_samples * speakers
    )
    return change / (0.5 * (coarse_energy + target_energy) + eps)


def _latent_chunk_mean(value, chunk_frames, output_chunks):
    """Reduce [B,K,C,T] diagnostics onto the waveform difficulty chunks."""
    scalar = value.float().mean(dim=(1, 2))
    required = output_chunks * chunk_frames
    scalar = scalar[..., :required]
    scalar = F.pad(scalar, (0, max(0, required - scalar.size(-1))))
    return scalar.view(scalar.size(0), output_chunks, chunk_frames).mean(dim=-1)


def ecsi_mechanism_losses(
    coarse_waveform,
    final_waveform,
    target_waveform,
    diagnostics,
    chunk_frames,
    encoder_stride,
    hard_ratio=0.30,
    easy_ratio=0.30,
    hard_gain_margin=0.01,
    gate_margin=0.10,
    comp_margin=0.005,
    update_contrast_target_ratio=1.5,
    easy_update_cap_ratio=0.8,
    no_comp_waveform=None,
):
    """Compute S34 losses using one coarse-derived global PIT assignment."""
    if not diagnostics:
        return zero_s34_stats(final_waveform)
    length = min(
        coarse_waveform.size(-1),
        final_waveform.size(-1),
        target_waveform.size(-1),
    )
    coarse = coarse_waveform[..., :length]
    final = final_waveform[..., :length]
    target = target_waveform[..., :length]
    with torch.no_grad():
        aligned_target = pit_target_for_estimate(coarse.detach(), target)
    chunk_samples = int(chunk_frames) * int(encoder_stride)
    with torch.no_grad():
        coarse_error = normalized_local_waveform_error(
            coarse.detach(), aligned_target, chunk_samples
        )
        hard_mask, easy_mask = build_hard_easy_masks(
            coarse_error, hard_ratio=hard_ratio, easy_ratio=easy_ratio
        )
    final_error = normalized_local_waveform_error(
        final, aligned_target, chunk_samples
    )
    gain = coarse_error - final_error
    hard_gain = _masked_mean(gain, hard_mask)
    hard_gain_loss = _masked_mean(
        F.relu(final.new_tensor(float(hard_gain_margin)) - gain), hard_mask
    )
    identity_error = normalized_local_identity_error(
        final, coarse.detach(), aligned_target, chunk_samples
    )
    easy_identity_loss = _masked_mean(identity_error, easy_mask)

    final_diagnostics = diagnostics[-1]
    update_gate = final_diagnostics.get("_update_gate_map_for_backward")
    update_map = final_diagnostics.get("_update_map_for_backward")
    if update_gate is None:
        update_gate = final_diagnostics.get("update_gate_map")
    if update_map is None:
        update_map = final_diagnostics.get("update_map")
    if update_gate is None or update_map is None:
        gate_hard = final.sum() * 0.0
        gate_easy = final.sum() * 0.0
        update_hard = final.sum() * 0.0
        update_easy = final.sum() * 0.0
        update_global = final.sum() * 0.0
        update_map_valid = False
    else:
        output_chunks = coarse_error.size(1)
        gate_chunks = _latent_chunk_mean(
            update_gate, int(chunk_frames), output_chunks
        )
        update_chunks = _latent_chunk_mean(
            update_map.abs(), int(chunk_frames), output_chunks
        )
        gate_hard = _masked_mean(gate_chunks, hard_mask)
        gate_easy = _masked_mean(gate_chunks, easy_mask)
        update_hard = _masked_mean(update_chunks, hard_mask)
        update_easy = _masked_mean(update_chunks, easy_mask)
        update_global = update_map.float().abs().mean()
        update_map_valid = True
    hard_valid = hard_mask.any() & final.new_tensor(update_map_valid, dtype=torch.bool)
    easy_valid = easy_mask.any() & final.new_tensor(update_map_valid, dtype=torch.bool)
    update_contrast_loss, easy_update_cap_loss = update_differentiation_losses(
        update_hard,
        update_easy,
        update_global,
        hard_valid=hard_valid,
        easy_valid=easy_valid,
        target_ratio=update_contrast_target_ratio,
        easy_cap_ratio=easy_update_cap_ratio,
    )
    gate_gap = gate_hard - gate_easy
    gate_margin_loss = F.relu(
        final.new_tensor(float(gate_margin)) - gate_gap
    )

    if no_comp_waveform is None:
        no_comp_error_mean = final.sum() * 0.0
        full_minus_no_comp_gain = final.sum() * 0.0
        comp_margin_loss = final.sum() * 0.0
    else:
        no_comp = no_comp_waveform.detach()[..., :length]
        with torch.no_grad():
            no_comp_error = normalized_local_waveform_error(
                no_comp, aligned_target, chunk_samples
            )
        no_comp_error_mean = no_comp_error.mean()
        full_minus_no_comp_gain = (no_comp_error - final_error).mean()
        comp_margin_loss = F.relu(
            final.new_tensor(float(comp_margin))
            - (no_comp_error.detach() - final_error)
        ).mean()

    return {
        "hard_region_ratio": hard_mask.float().mean(),
        "easy_region_ratio": easy_mask.float().mean(),
        "update_gate_hard": gate_hard,
        "update_gate_easy": gate_easy,
        "update_gate_gap": gate_gap,
        "update_abs_hard": update_hard,
        "update_abs_easy": update_easy,
        "update_abs_hard_easy_ratio": update_hard / update_easy.clamp_min(1e-8),
        "hard_gain": hard_gain,
        "hard_gain_loss": hard_gain_loss,
        "easy_identity_loss": easy_identity_loss,
        "gate_margin_loss": gate_margin_loss,
        "comp_margin_loss": comp_margin_loss,
        "full_error_local": final_error.mean(),
        "no_comp_error_local": no_comp_error_mean,
        "full_minus_no_comp_gain": full_minus_no_comp_gain,
        "update_contrast_loss": update_contrast_loss,
        "easy_update_cap_loss": easy_update_cap_loss,
        "update_contrast_target_ratio": final.new_tensor(
            float(update_contrast_target_ratio)
        ),
        "easy_update_cap_ratio": final.new_tensor(float(easy_update_cap_ratio)),
    }
