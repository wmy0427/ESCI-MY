import math

import torch
from torch import nn
from torch.nn import functional as F

from .losses import pit_align
from .model import match_length
from .separators import DualPathSeparator


class DepthwiseTCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.norm = nn.GroupNorm(1, channels)
        self.prelu = nn.PReLU(channels)
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(channels, channels, 1, bias=False)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.prelu(x)
        x = self.depthwise(x)
        x = self.pointwise(x)
        return residual + x


class EASRRefiner(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels = config.coarse_channels
        hidden = config.easr_hidden_channels
        self.channels = channels
        self.gate_chunk_frames = config.easr_gate_chunk_frames
        self.residual_limit = config.easr_residual_limit
        self.shared_stem = nn.Sequential(
            nn.Conv1d(5 * channels, hidden, 1, bias=False),
            nn.GroupNorm(1, hidden),
            nn.PReLU(hidden),
        )
        self.gate_head = nn.Sequential(
            nn.Conv1d(hidden, config.easr_gate_hidden_channels, 1),
            nn.PReLU(config.easr_gate_hidden_channels),
            nn.Conv1d(config.easr_gate_hidden_channels, 1, 1),
        )
        dilations = [1, 2, 4]
        blocks = []
        for index in range(config.easr_refiner_blocks):
            blocks.append(
                DepthwiseTCNBlock(
                    hidden,
                    kernel_size=config.easr_refiner_kernel_size,
                    dilation=dilations[index % len(dilations)],
                )
            )
        self.refiner = nn.Sequential(*blocks)
        self.residual_head = nn.Conv1d(hidden, 2 * channels, 1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, f_mix, coarse_latent, gate_override=None, return_debug=False):
        f1c = coarse_latent[:, 0]
        f2c = coarse_latent[:, 1]
        mixture_residual = f_mix - (f1c + f2c)
        z = torch.cat(
            [f_mix, f1c, f2c, torch.abs(f1c - f2c), mixture_residual],
            dim=1,
        )
        h = self.shared_stem(z)
        h_chunk = F.avg_pool1d(
            h,
            kernel_size=self.gate_chunk_frames,
            stride=self.gate_chunk_frames,
            ceil_mode=True,
        )
        gate_logits = self.gate_head(h_chunk)
        gate = torch.sigmoid(gate_logits)
        if gate_override in {None, "learned"}:
            active_gate = gate
        elif gate_override == "all":
            active_gate = torch.ones_like(gate)
        elif gate_override == "zero":
            active_gate = torch.zeros_like(gate)
        else:
            raise ValueError("gate_override must be None, learned, all, or zero")
        gate_time = active_gate.repeat_interleave(self.gate_chunk_frames, dim=-1)
        if gate_time.size(-1) < f_mix.size(-1):
            gate_time = F.pad(gate_time, (0, f_mix.size(-1) - gate_time.size(-1)))
        gate_time = gate_time[..., : f_mix.size(-1)]

        h_refined = self.refiner(h)
        bsz, _, time = h_refined.shape
        residual_logits = self.residual_head(h_refined)
        residual_mask = self.residual_limit * torch.tanh(residual_logits)
        residual_mask = residual_mask.view(bsz, 2, self.channels, time)
        delta_latent = residual_mask * f_mix.unsqueeze(1)
        gated_delta = gate_time.unsqueeze(1) * delta_latent
        final_latent = coarse_latent + gated_delta
        with torch.no_grad():
            residual_ratio = (
                torch.mean(torch.abs(gated_delta.detach()))
                / (torch.mean(torch.abs(coarse_latent.detach())) + 1e-8)
            )

        out = {
            "final_latent": final_latent,
            "gate": gate,
            "active_gate": active_gate,
            "gate_logits": gate_logits,
            "gate_time": gate_time,
            "residual_ratio": residual_ratio,
        }
        if return_debug:
            out.update(
                {
                    "z": z,
                    "residual_mask": residual_mask,
                    "delta_latent": delta_latent,
                    "coarse_latent": coarse_latent,
                }
            )
        return out


class EASRSeparator(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.num_speakers != 2:
            raise ValueError("EASR currently supports exactly 2 speakers")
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
        self.refiner = EASRRefiner(config)

    def _decode(self, latents, original_len):
        bsz, n_spks, channels, time = latents.shape
        wav = self.coarse_decoder(latents.reshape(bsz * n_spks, channels, time))
        return match_length(wav.view(bsz, n_spks, -1), original_len)

    def forward(
        self,
        mixture,
        return_coarse=True,
        gate_override=None,
        return_debug=False,
    ):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        f_mix = self.coarse_encoder(mixture)
        coarse_masks = self.coarse_separator(f_mix)
        coarse_latent = f_mix.unsqueeze(1) * coarse_masks
        refiner_out = self.refiner(
            f_mix,
            coarse_latent,
            gate_override=gate_override,
            return_debug=return_debug,
        )
        final_wav = self._decode(refiner_out["final_latent"], original_len)
        coarse_wav = self._decode(coarse_latent, original_len) if return_coarse else None
        output = {
            "final": final_wav,
            "coarse": coarse_wav,
            "gate": refiner_out["gate"],
            "active_gate": refiner_out["active_gate"],
            "gate_logits": refiner_out["gate_logits"],
            "residual_ratio": refiner_out["residual_ratio"],
        }
        if return_debug:
            output.update(
                {
                    "gate_time": refiner_out["gate_time"],
                    "residual_mask": refiner_out["residual_mask"],
                    "delta_latent": refiner_out["delta_latent"],
                    "coarse_latent": coarse_latent,
                    "final_latent": refiner_out["final_latent"],
                    "z": refiner_out["z"],
                    "f_mix": f_mix,
                }
            )
        return output


def make_easr_gate_labels(
    coarse_wav,
    target,
    gate_chunks,
    gate_chunk_frames,
    coarse_stride,
    target_ratio,
):
    with torch.no_grad():
        aligned = pit_align(coarse_wav.detach(), target)
        sample_error = torch.abs(aligned - target).mean(dim=1)
        chunk_samples = max(1, int(gate_chunk_frames) * int(coarse_stride))
        chunk_error = F.avg_pool1d(
            sample_error.unsqueeze(1),
            kernel_size=chunk_samples,
            stride=chunk_samples,
            ceil_mode=True,
        )
        if chunk_error.size(-1) != gate_chunks:
            chunk_error = F.interpolate(chunk_error, size=gate_chunks, mode="nearest")
        labels = torch.zeros_like(chunk_error)
        for batch_idx in range(chunk_error.size(0)):
            valid_count = chunk_error.size(-1)
            selected = max(1, math.ceil(float(target_ratio) * valid_count))
            selected = min(selected, valid_count)
            topk = chunk_error[batch_idx : batch_idx + 1].topk(selected, dim=-1).indices
            labels[batch_idx : batch_idx + 1].scatter_(-1, topk, 1.0)
        valid_mask = torch.ones_like(labels)
    return labels, valid_mask, chunk_error
