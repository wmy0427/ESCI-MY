"""Interval utilities and true segment-wise Shared Tail Iteration execution."""

import math

import torch


def merge_intervals(intervals):
    cleaned = sorted((int(start), int(end)) for start, end in intervals if end > start)
    merged = []
    for start, end in cleaned:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [tuple(interval) for interval in merged]


def expand_intervals(intervals, halo_frames, total_frames):
    halo_frames = max(0, int(halo_frames))
    expanded = [
        (max(0, start - halo_frames), min(total_frames, end + halo_frames))
        for start, end in intervals
    ]
    return merge_intervals(expanded)


def selected_windows_to_latent_intervals(
    windows,
    selected_mask,
    *,
    encoder_kernel,
    encoder_stride,
    latent_frames,
):
    """Map selected waveform windows to encoder frames with receptive overlap."""
    intervals = []
    for selected, (sample_start, sample_end) in zip(selected_mask.tolist(), windows):
        if not selected:
            continue
        first = math.floor((sample_start - encoder_kernel) / encoder_stride) + 1
        last = math.floor((sample_end - 1) / encoder_stride) + 1
        first = max(0, min(latent_frames, first))
        last = max(0, min(latent_frames, last))
        if last > first:
            intervals.append((first, last))
    return intervals


def selected_windows_to_waveform_intervals(windows, selected_mask, waveform_samples):
    """Return the exact union of selected half-open waveform sample intervals."""
    intervals = []
    for selected, (sample_start, sample_end) in zip(selected_mask.tolist(), windows):
        if selected:
            intervals.append(
                (
                    max(0, int(sample_start)),
                    min(int(waveform_samples), int(sample_end)),
                )
            )
    return merge_intervals(intervals)


def intervals_to_mask(intervals, length, *, device=None):
    mask = torch.zeros(int(length), dtype=torch.bool, device=device)
    for start, end in merge_intervals(intervals):
        mask[start:end] = True
    return mask


def _chunk_span(interval, chunk_size, chunk_count):
    """Map a latent-frame interval to exactly overlapping DPRNN chunk columns."""
    start, end = interval
    hop = chunk_size // 2
    overlapping = [
        index
        for index in range(chunk_count)
        if index * hop < end and index * hop + chunk_size > start
    ]
    if not overlapping:
        return None
    return overlapping[0], overlapping[-1] + 1


def _merge_chunk_spans(spans):
    return merge_intervals(span for span in spans if span is not None)


def latent_intervals_to_chunk_spans(intervals, *, chunk_size, chunk_count):
    """Map latent intervals through the actual 50%-overlap DPRNN framing rule."""
    return _merge_chunk_spans(
        _chunk_span(interval, chunk_size, chunk_count)
        for interval in merge_intervals(intervals)
    )


def waveform_windows_to_chunk_plan(
    windows,
    selected_mask,
    *,
    waveform_samples,
    encoder_kernel,
    encoder_stride,
    latent_frames,
    chunk_size,
    chunk_count,
):
    """Explicit waveform-window -> encoder-frame -> DPRNN-chunk mapping."""
    waveform_intervals = selected_windows_to_waveform_intervals(
        windows,
        selected_mask,
        waveform_samples,
    )
    latent_intervals = merge_intervals(
        selected_windows_to_latent_intervals(
            windows,
            selected_mask,
            encoder_kernel=encoder_kernel,
            encoder_stride=encoder_stride,
            latent_frames=latent_frames,
        )
    )
    chunk_spans = latent_intervals_to_chunk_spans(
        latent_intervals,
        chunk_size=chunk_size,
        chunk_count=chunk_count,
    )
    return {
        "waveform_intervals": waveform_intervals,
        "latent_intervals": latent_intervals,
        "chunk_spans": chunk_spans,
    }


def chunk_element_gate(
    selected_intervals,
    *,
    chunk_size,
    chunk_start,
    chunk_end,
    device,
):
    hop = chunk_size // 2
    chunk_indices = torch.arange(chunk_start, chunk_end, device=device)
    within = torch.arange(chunk_size, device=device)
    positions = within[:, None] + chunk_indices[None, :] * hop
    gate = torch.zeros_like(positions, dtype=torch.bool)
    for start, end in merge_intervals(selected_intervals):
        gate |= (positions >= start) & (positions < end)
    return gate.view(1, 1, chunk_size, chunk_end - chunk_start)


def latent_masked_chunks(separator, base_chunks, selected_intervals, repeats):
    """Compute the full tail, then apply only its selected chunk residual."""
    full_chunks = separator.run_shared_tail(base_chunks, repeats)
    chunk_size = base_chunks.size(2)
    gate = chunk_element_gate(
        selected_intervals,
        chunk_size=chunk_size,
        chunk_start=0,
        chunk_end=base_chunks.size(3),
        device=base_chunks.device,
    )
    return base_chunks + gate.to(base_chunks.dtype) * (full_chunks - base_chunks)


def center_region_error(local_chunks, full_chunks, selected_intervals, *, eps=1e-8):
    """Compare local and full-tail chunk states only in the selected center."""
    if local_chunks.shape != full_chunks.shape:
        raise ValueError("local_chunks and full_chunks must have the same shape")
    gate = chunk_element_gate(
        selected_intervals,
        chunk_size=local_chunks.size(2),
        chunk_start=0,
        chunk_end=local_chunks.size(3),
        device=local_chunks.device,
    ).expand_as(local_chunks)
    selected_elements = int(gate.sum().item())
    if selected_elements == 0:
        return float("nan"), float("nan")
    absolute_error = (local_chunks - full_chunks).abs().masked_select(gate)
    reference = full_chunks.abs().masked_select(gate)
    mae = absolute_error.mean()
    relative_error = absolute_error.sum() / reference.sum().clamp_min(eps)
    return float(mae.item()), float(relative_error.item())


def local_sparse_chunks(
    separator,
    base_chunks,
    selected_intervals,
    *,
    feature_len,
    halo_frames,
    repeats,
):
    """Run shared-tail repeats only on merged chunk spans covering selected regions."""
    selected_intervals = [
        (max(0, start), min(feature_len, end))
        for start, end in selected_intervals
        if end > start
    ]
    central = merge_intervals(selected_intervals)
    expanded = expand_intervals(central, halo_frames, feature_len)
    chunk_size = base_chunks.size(2)
    chunk_count = base_chunks.size(3)
    selected_chunk_spans = latent_intervals_to_chunk_spans(
        central,
        chunk_size=chunk_size,
        chunk_count=chunk_count,
    )
    chunk_spans = latent_intervals_to_chunk_spans(
        expanded,
        chunk_size=chunk_size,
        chunk_count=chunk_count,
    )

    selected_chunk_columns = sum(end - start for start, end in selected_chunk_spans)
    selected_frames = sum(end - start for start, end in central)
    expanded_frames = sum(end - start for start, end in expanded)

    # The 100% endpoint must execute the two repeats on the complete original
    # 4D chunk tensor. It deliberately bypasses all local slicing/scattering.
    if central == [(0, feature_len)]:
        refined = separator.run_shared_tail(base_chunks, repeats)
        return refined, {
            "selected_latent_ratio": 1.0,
            "merged_compute_region_ratio": 1.0,
            "selected_chunk_ratio": 1.0,
            "processed_chunk_ratio": 1.0,
            "effective_compute_ratio": 1.0,
            "processed_chunk_columns": chunk_count,
            "processed_latent_frames": chunk_count * chunk_size,
            "segment_count_before_merge": len(selected_intervals),
            "segment_count_after_merge": 1,
            "compute_segment_count": 1,
            "used_full_tensor_fast_path": True,
        }

    sparse = base_chunks.clone()
    processed_chunk_columns = 0
    for chunk_start, chunk_end in chunk_spans:
        segment_in = base_chunks[..., chunk_start:chunk_end]
        segment_out = separator.run_shared_tail(segment_in, repeats)
        segment_delta = segment_out - segment_in
        gate = chunk_element_gate(
            central,
            chunk_size=chunk_size,
            chunk_start=chunk_start,
            chunk_end=chunk_end,
            device=base_chunks.device,
        )
        sparse[..., chunk_start:chunk_end] = (
            sparse[..., chunk_start:chunk_end]
            + gate.to(segment_delta.dtype) * segment_delta
        )
        processed_chunk_columns += chunk_end - chunk_start

    return sparse, {
        "selected_latent_ratio": selected_frames / max(feature_len, 1),
        "merged_compute_region_ratio": expanded_frames / max(feature_len, 1),
        "selected_chunk_ratio": selected_chunk_columns / max(chunk_count, 1),
        "processed_chunk_ratio": processed_chunk_columns / max(chunk_count, 1),
        "effective_compute_ratio": processed_chunk_columns / max(chunk_count, 1),
        "processed_chunk_columns": processed_chunk_columns,
        "processed_latent_frames": processed_chunk_columns * chunk_size,
        "segment_count_before_merge": len(selected_intervals),
        "segment_count_after_merge": len(central),
        "compute_segment_count": len(chunk_spans),
        "used_full_tensor_fast_path": False,
    }
