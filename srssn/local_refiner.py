"""Finite-context residual refinement for sparse-ready TasNet inference."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .separators import DualPathSeparator


def parse_dilations(value):
    if isinstance(value, str):
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    else:
        values = [int(item) for item in value]
    if not values or any(item < 1 for item in values):
        raise ValueError("refiner dilations must contain positive integers")
    return tuple(values)


def milliseconds_to_frames(milliseconds, sample_rate, encoder_stride, *, minimum=0):
    if milliseconds < 0:
        raise ValueError("milliseconds must be >= 0")
    frames = round(float(milliseconds) * sample_rate / 1000.0 / encoder_stride)
    return max(int(minimum), int(frames))


def window_starts(length, window_frames, hop_frames, *, device=None):
    """Return fixed-grid starts; the last window is zero padded when necessary."""
    if length < 1:
        raise ValueError("length must be positive")
    if window_frames < 1 or hop_frames < 1:
        raise ValueError("window_frames and hop_frames must be positive")
    return torch.arange(0, length, hop_frames, device=device, dtype=torch.long)


class ChannelRMSNorm(nn.Module):
    """RMS normalization over channels independently at every time position."""

    def __init__(self, channels, eps=1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, x):
        scale = x.pow(2).mean(dim=1, keepdim=True).add(self.eps).rsqrt()
        return x * scale * self.weight.view(1, -1, 1)


class ChannelLayerNorm(nn.Module):
    """Layer normalization over channels only, with no sequence statistics."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


def make_channel_norm(kind, channels):
    if kind == "rms":
        return ChannelRMSNorm(channels)
    if kind == "layer":
        return ChannelLayerNorm(channels)
    if kind == "none":
        return nn.Identity()
    raise ValueError("refiner_norm must be one of: rms, layer, none")


class DepthwiseSeparableResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation, norm):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("refiner kernel size must be a positive odd integer")
        padding = dilation * (kernel_size - 1) // 2
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
        )
        self.norm = make_channel_norm(norm, channels)
        self.pointwise = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        residual = self.depthwise(x)
        residual = F.silu(self.norm(residual))
        return x + self.pointwise(residual)


class LocalResidualRefiner(nn.Module):
    """Length-independent temporal convolution refiner with finite context."""

    def __init__(
        self,
        channels,
        hidden_channels=64,
        num_blocks=3,
        kernel_size=5,
        dilations=(1, 2, 4),
        norm="rms",
    ):
        super().__init__()
        dilations = parse_dilations(dilations)
        if num_blocks < 1:
            raise ValueError("refiner_num_blocks must be >= 1")
        if len(dilations) != num_blocks:
            raise ValueError(
                "refiner_dilations count must equal refiner_num_blocks: "
                f"{len(dilations)} != {num_blocks}"
            )
        self.input_projection = nn.Conv1d(channels, hidden_channels, 1)
        self.blocks = nn.ModuleList(
            [
                DepthwiseSeparableResidualBlock(
                    hidden_channels,
                    kernel_size,
                    dilation,
                    norm,
                )
                for dilation in dilations
            ]
        )
        self.output_projection = nn.Conv1d(hidden_channels, channels, 1)
        self.residual_scale = nn.Parameter(torch.zeros(()))
        self.channels = int(channels)
        self.hidden_channels = int(hidden_channels)
        self.kernel_size = int(kernel_size)

    def forward(self, window_batch):
        x = self.input_projection(window_batch)
        for block in self.blocks:
            x = block(x)
        return self.residual_scale * self.output_projection(F.silu(x))

    def macs_per_window(self, input_frames):
        macs = self.channels * self.hidden_channels * input_frames
        for block in self.blocks:
            macs += self.hidden_channels * self.kernel_size * input_frames
            macs += self.hidden_channels * self.hidden_channels * input_frames
        macs += self.hidden_channels * self.channels * input_frames
        return int(macs)


class BatchedWindowExecutor(nn.Module):
    """Gather selected windows, call one refiner batch, and scatter center deltas."""

    def __init__(self):
        super().__init__()

    @staticmethod
    def _selection_scores(base, center_indices, center_valid):
        clamped = center_indices.clamp(max=base.size(-1) - 1)
        centers = base[:, :, clamped]
        valid = center_valid.to(base.dtype).view(1, 1, *center_valid.shape)
        energy = centers.pow(2).mul(valid).sum(dim=(1, 3))
        denominator = valid.sum(dim=(1, 3)).clamp_min(1.0)
        return energy / denominator

    def forward(
        self,
        base,
        *,
        refiner,
        window_frames,
        hop_frames,
        context_frames,
        execution="dense",
        budget=1.0,
        selection_scores=None,
    ):
        if base.ndim != 3:
            raise ValueError("base latent must have shape [B, C, T]")
        if execution not in {"dense", "sparse"}:
            raise ValueError("refiner execution must be dense or sparse")
        if not 0.0 <= budget <= 1.0:
            raise ValueError("refiner budget must lie in [0, 1]")

        batch, channels, length = base.shape
        starts = window_starts(
            length,
            window_frames,
            hop_frames,
            device=base.device,
        )
        window_count = starts.numel()
        center_offsets = torch.arange(window_frames, device=base.device)
        center_indices = starts[:, None] + center_offsets[None, :]
        center_valid = center_indices < length

        if execution == "dense" or budget >= 1.0:
            selected_indices = torch.arange(window_count, device=base.device)
            selected_indices = selected_indices.unsqueeze(0).expand(batch, -1)
        else:
            selected_count = int(math.ceil(window_count * budget))
            if selected_count == 0:
                zero = base.new_zeros(())
                return base, base.new_zeros(base.shape), {
                    "selected_window_ratio": zero,
                    "selected_latent_ratio": zero,
                    "refiner_mac_ratio": zero,
                    "selected_windows": 0,
                    "total_windows": int(window_count),
                    "dense_refiner_macs": int(
                        batch
                        * window_count
                        * refiner.macs_per_window(
                            window_frames + 2 * context_frames
                        )
                    ),
                    "actual_refiner_macs": 0,
                    "_selected_latent_mask": torch.zeros(
                        batch,
                        1,
                        length,
                        dtype=torch.bool,
                        device=base.device,
                    ),
                }
            if selection_scores is None:
                selection_scores = self._selection_scores(
                    base,
                    center_indices,
                    center_valid,
                )
            if selection_scores.shape != (batch, window_count):
                raise ValueError(
                    "selection_scores must have shape "
                    f"{(batch, window_count)}, got {tuple(selection_scores.shape)}"
                )
            selected_indices = torch.topk(
                selection_scores,
                k=selected_count,
                dim=1,
                sorted=True,
            ).indices

        input_frames = window_frames + 2 * context_frames
        input_offsets = torch.arange(input_frames, device=base.device)
        input_indices = starts[:, None] + input_offsets[None, :]
        padded = F.pad(base, (context_frames, context_frames + window_frames))
        all_windows = padded[:, :, input_indices].permute(0, 2, 1, 3)
        gather_index = selected_indices[:, :, None, None].expand(
            -1,
            -1,
            channels,
            input_frames,
        )
        selected_windows = torch.gather(all_windows, 1, gather_index)
        selected_count = selected_windows.size(1)

        residual_windows = refiner(
            selected_windows.reshape(batch * selected_count, channels, input_frames)
        ).reshape(batch, selected_count, channels, input_frames)
        center_residual = residual_windows[
            ..., context_frames : context_frames + window_frames
        ]

        selected_centers = center_indices.unsqueeze(0).expand(batch, -1, -1)
        selected_centers = torch.gather(
            selected_centers,
            1,
            selected_indices[:, :, None].expand(-1, -1, window_frames),
        )
        selected_valid = selected_centers < length
        scatter_indices = selected_centers.clamp(max=length - 1)

        residual_sum = base.new_zeros(batch, channels, length)
        residual_sum.scatter_add_(
            2,
            scatter_indices[:, None].expand(-1, channels, -1, -1).flatten(2),
            (
                center_residual
                * selected_valid[:, :, None].to(center_residual.dtype)
            ).permute(0, 2, 1, 3).flatten(2),
        )
        overlap_count = base.new_zeros(batch, 1, length)
        overlap_count.scatter_add_(
            2,
            scatter_indices.flatten(1).unsqueeze(1),
            selected_valid.flatten(1).unsqueeze(1).to(base.dtype),
        )
        residual = residual_sum / overlap_count.clamp_min(1.0)
        refined = base + residual

        selected_window_ratio = base.new_tensor(selected_count / window_count)
        selected_latent_ratio = (overlap_count > 0).to(base.dtype).mean()
        dense_macs = (
            batch * window_count * refiner.macs_per_window(input_frames)
        )
        actual_macs = (
            batch * selected_count * refiner.macs_per_window(input_frames)
        )
        return refined, residual, {
            "selected_window_ratio": selected_window_ratio,
            "selected_latent_ratio": selected_latent_ratio,
            "refiner_mac_ratio": base.new_tensor(actual_macs / max(dense_macs, 1)),
            "selected_windows": int(selected_count),
            "total_windows": int(window_count),
            "dense_refiner_macs": int(dense_macs),
            "actual_refiner_macs": int(actual_macs),
            "_selected_latent_mask": overlap_count > 0,
        }


def _match_length(x, length):
    if x.size(-1) < length:
        return F.pad(x, (0, length - x.size(-1)))
    return x[..., :length]


class LocalSparseRefinerTasNet(nn.Module):
    """Strong B4 base plus a finite-context local residual refiner."""

    def __init__(self, config):
        super().__init__()
        if config.backbone != "dprnn":
            raise ValueError("local_sparse_refiner currently requires DPRNN")
        if config.baseline_repeat_last_block != 0:
            raise ValueError("local_sparse_refiner does not use shared DPRNN repeats")
        self.config = config
        self.coarse_encoder = nn.Sequential(
            nn.Conv1d(
                1,
                config.coarse_channels,
                config.coarse_kernel_size,
                stride=config.coarse_stride,
                bias=False,
            ),
            nn.ReLU(),
        )
        self.coarse_separator = DualPathSeparator(
            config.backbone,
            config.coarse_channels,
            config.num_speakers,
            config.chunk_size,
            config.bottleneck_channels,
            config.hidden_channels,
            config.num_blocks,
            config.nhead,
            checkpoint_blocks=config.checkpoint_blocks,
        )
        self.coarse_decoder = nn.ConvTranspose1d(
            config.coarse_channels,
            1,
            config.coarse_kernel_size,
            stride=config.coarse_stride,
            bias=False,
        )
        self.refiner = LocalResidualRefiner(
            config.bottleneck_channels,
            hidden_channels=config.refiner_hidden_channels,
            num_blocks=config.refiner_num_blocks,
            kernel_size=config.refiner_kernel_size,
            dilations=config.refiner_dilations,
            norm=config.refiner_norm,
        )
        self.window_executor = BatchedWindowExecutor()

    def set_base_trainable(self, trainable):
        for module in (
            self.coarse_encoder,
            self.coarse_separator,
            self.coarse_decoder,
        ):
            for parameter in module.parameters():
                parameter.requires_grad_(trainable)

    def refiner_parameter_count(self):
        return sum(parameter.numel() for parameter in self.refiner.parameters())

    def _base_context(self, mixture):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        features = self.coarse_encoder(mixture)
        chunks, framed_len, feature_len = (
            self.coarse_separator.encode_and_run_unique_blocks(features)
        )
        separator_features = self.coarse_separator.features_from_chunks(
            chunks,
            framed_len,
            feature_len,
        )
        return {
            "mixture_features": features,
            "separator_features": separator_features,
            "original_len": original_len,
        }

    def _decode(self, context, separator_features):
        masks = self.coarse_separator.masks_from_features(separator_features)
        latents = context["mixture_features"].unsqueeze(1) * masks
        batch, speakers, channels, frames = latents.shape
        waveform = self.coarse_decoder(
            latents.reshape(batch * speakers, channels, frames)
        )
        return _match_length(
            waveform.view(batch, speakers, -1),
            context["original_len"],
        )

    def forward_base(self, mixture):
        context = self._base_context(mixture)
        return self._decode(context, context["separator_features"])

    def forward(
        self,
        mixture,
        return_coarse=False,
        return_residual=False,
        return_stats=False,
        execution=None,
        budget=None,
        selection_scores=None,
    ):
        context = self._base_context(mixture)
        base_features = context["separator_features"]
        window_frames = milliseconds_to_frames(
            self.config.refiner_window_ms,
            self.config.sample_rate,
            self.config.coarse_stride,
            minimum=1,
        )
        hop_frames = max(1, round(window_frames * self.config.refiner_hop_ratio))
        context_frames = milliseconds_to_frames(
            self.config.refiner_context_ms,
            self.config.sample_rate,
            self.config.coarse_stride,
        )
        refined_features, residual, stats = self.window_executor(
            base_features,
            refiner=self.refiner,
            window_frames=window_frames,
            hop_frames=hop_frames,
            context_frames=context_frames,
            execution=execution or self.config.refiner_execution,
            budget=self.config.refiner_budget if budget is None else budget,
            selection_scores=selection_scores,
        )
        selected_latent_mask = stats.pop("_selected_latent_mask")
        selected_waveform_mask = F.conv_transpose1d(
            selected_latent_mask.to(base_features.dtype),
            torch.ones(
                1,
                1,
                self.config.coarse_kernel_size,
                device=base_features.device,
                dtype=base_features.dtype,
            ),
            stride=self.config.coarse_stride,
        )
        selected_waveform_mask = _match_length(
            selected_waveform_mask,
            context["original_len"],
        )
        stats["selected_waveform_ratio"] = (
            selected_waveform_mask > 0
        ).to(base_features.dtype).mean()
        final_waveform = self._decode(context, refined_features)
        base_waveform = None
        if return_coarse or return_stats:
            base_waveform = self._decode(context, base_features)
        if return_stats:
            residual_ratio = residual.pow(2).mean().sqrt() / (
                base_features.pow(2).mean().sqrt() + 1e-8
            )
            return {
                "final": final_waveform,
                "coarse": base_waveform,
                "residual": residual,
                "residual_ratio": residual_ratio,
                **stats,
            }
        if return_coarse and return_residual:
            return final_waveform, base_waveform, residual
        if return_coarse:
            return final_waveform, base_waveform
        if return_residual:
            return final_waveform, residual
        return final_waveform
