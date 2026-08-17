from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .separators import DualPathSeparator


@dataclass
class ModelConfig:
    model_kind: str = ""
    sample_rate: int = 8000
    num_speakers: int = 2
    backbone: str = "dprnn"
    coarse_channels: int = 256
    coarse_kernel_size: int = 16
    coarse_stride: int = 8
    refine_channels: int = 256
    refine_kernel_size: int = 2
    refine_stride: int = 1
    refine_groups: int = 4
    chunk_size: int = 100
    bottleneck_channels: int = 64
    lite_hidden_channels: int = 0
    hidden_channels: int = 128
    num_blocks: int = 6
    baseline_repeat_last_block: int = 0
    sti_num_repeats: int = 0
    sti_profile: str = ""
    unique_dprnn_blocks: int = 0
    total_dprnn_executions: int = 0
    sti_shared_block_index: int = 3
    seed: int = 0
    learning_rate: float = 0.0
    multi_exit_block: int = 3
    early_adapter_channels: int = 0
    branch_shared_blocks: int = 2
    nhead: int = 4
    checkpoint_blocks: bool = False
    detach_refine: bool = False
    detach_coarse: bool = False
    fge_scales: str = ""
    use_gate: bool = True
    lite_scales: str = "4"
    lite_num_blocks: int = 1
    lite_temporal_downsample: int = 1
    lite_residual_scale: float = 1.0
    lite_refine_domain: str = "waveform"
    latent_mask_limit: float = 0.5
    latent_refiner_rule: str = "independent"
    latent_residual_mode: str = "multiplicative"
    latent_add_limit: float = 0.25
    scale_correct_final: bool = False
    debug_residual: bool = False
    debug_residual_batches: int = 5
    use_orthogonal_residual: bool = False
    orthogonal_residual_scale: float = 0.1
    lite_refiner_type: str = "fge"
    temporal_channels: int = 64
    temporal_downsample: int = 4
    temporal_blocks: int = 4
    temporal_kernel_size: int = 5
    temporal_dilations: str = "1,2,4,8"
    easr_hidden_channels: int = 96
    easr_gate_hidden_channels: int = 32
    easr_refiner_blocks: int = 3
    easr_refiner_kernel_size: int = 3
    easr_gate_chunk_frames: int = 100
    easr_residual_limit: float = 0.5
    easr_target_ratio: float = 0.30
    easr_gate_label: str = "waveform_l1_topk"
    easr_gate_loss_weight: float = 0.10
    easr_budget_loss_weight: float = 0.10
    easr_mix_loss_weight: float = 0.05
    easr_freeze_coarse_epochs: int = 4
    easr_coarse_unfreeze_scope: str = "none"
    debug_easr: bool = False
    debug_easr_batches: int = 3
    refiner_window_ms: float = 100.0
    refiner_hop_ratio: float = 1.0
    refiner_context_ms: float = 50.0
    refiner_hidden_channels: int = 64
    refiner_num_blocks: int = 3
    refiner_kernel_size: int = 5
    refiner_dilations: str = "1,2,4"
    refiner_norm: str = "rms"
    refiner_execution: str = "dense"
    refiner_budget: float = 1.0
    ec_sti_gate_hidden: int = 16
    ec_sti_gate_init_prob: float = 0.95
    ec_sti_gate_detach_input: bool = True
    ec_sti_conditioning: str = "state_error"
    ec_sti_alpha_range: float = 0.5
    ecsi_num_repeats: int = 1
    ecsi_hidden_channels: int = 64
    ecsi_kernel_size: int = 3
    ecsi_dilations: str = "1,2,4"
    ecsi_error_groups: int = 1
    ecsi_consistency_lambda: float = 0.5
    ecsi_final_consistency_lambda: float = 0.5
    ecsi_consistency_warmup_epochs: int = 5
    ecsi_freeze_trunk_epochs: int = 3
    ecsi_error_mode: str = "analytic_only"
    ecsi_bypass: bool = False
    ecsi_ablation: str = "full"
    ecsi_return_diagnostics: bool = False
    ecsi_update_scale_min: float = 0.02
    ecsi_update_scale_max: float = 0.20
    ecsi_update_scale_init: float = 0.08
    ecsi_update_mode: str = "basic"
    ecsi_hard_error_q: float = 0.75
    ecsi_hard_loss_weight: float = 0.05
    ecsi_update_budget_weight: float = 0.01
    ecsi_low_error_identity_weight: float = 0.02
    ecsi_calibration_hidden: int = 64
    ecsi_hard_gate_margin: float = 0.05
    ecsi_difficulty_chunk_frames: int = 25
    ecsi_hard_ratio: float = 0.30
    ecsi_easy_ratio: float = 0.30
    ecsi_hard_gain_margin: float = 0.01
    ecsi_hard_gain_loss_weight: float = 0.0
    ecsi_easy_identity_loss_weight: float = 0.0
    ecsi_gate_margin: float = 0.10
    ecsi_gate_margin_loss_weight: float = 0.0
    ecsi_comp_margin: float = 0.005
    ecsi_comp_margin_loss_weight: float = 0.0
    ecsi_comp_aux_interval: int = 1
    ecsi_update_contrast_loss_weight: float = 0.0
    ecsi_update_contrast_target_ratio: float = 1.5
    ecsi_easy_update_cap_loss_weight: float = 0.0
    ecsi_easy_update_cap_ratio: float = 0.8
    debug_ecsi_mechanism: bool = False
    debug_ecsi_mechanism_batches: int = 3
    srssn_ecsi_insert_position: str = "before_refine"
    srssn_ecsi_freeze_srssn: bool = True
    srssn_ecsi_hidden_channels: int = 64
    srssn_ecsi_kernel_size: int = 3
    srssn_ecsi_dilations: str = "1,2,4"
    srssn_ecsi_update_scale_min: float = 0.001
    srssn_ecsi_update_scale_max: float = 0.08
    srssn_ecsi_update_scale_init: float = 0.02
    srssn_ecsi_control_mode: str = "cscc"
    srssn_selfcal_target_params: int = 195524
    srssn_selfcal_param_tolerance: float = 0.03
    srssn_selfcal_selected_hidden_channels: int = 0

    def to_dict(self):
        return asdict(self)


def match_length(x: torch.Tensor, length: int):
    if x.size(-1) < length:
        return F.pad(x, (0, length - x.size(-1)))
    return x[..., :length]


def parse_scales(scales: str):
    return tuple(int(item.strip()) for item in scales.split(",") if item.strip())


def should_detach_coarse(config: ModelConfig):
    return config.detach_coarse or config.detach_refine


def fge_scales(config: ModelConfig):
    return config.fge_scales or config.lite_scales


def detach_for_refine(x: torch.Tensor, enabled: bool, training: bool):
    return x.detach() if enabled and training else x


def project_to_reference_scale(reference: torch.Tensor, estimate: torch.Tensor):
    scale = torch.sum(reference * estimate, dim=-1, keepdim=True) / (
        torch.sum(estimate**2, dim=-1, keepdim=True) + 1e-8
    )
    return estimate * scale


def orthogonalize_residual(residual: torch.Tensor, reference: torch.Tensor):
    projection_scale = torch.sum(residual * reference, dim=-1, keepdim=True) / (
        torch.sum(reference**2, dim=-1, keepdim=True) + 1e-8
    )
    return residual - projection_scale * reference


def decode_with_optional_detached_decoder(
    decoder: nn.ConvTranspose1d,
    latents: torch.Tensor,
    detach_decoder: bool,
):
    if not detach_decoder:
        return decoder(latents)
    bias = decoder.bias.detach() if decoder.bias is not None else None
    return F.conv_transpose1d(
        latents,
        decoder.weight.detach(),
        bias=bias,
        stride=decoder.stride,
        padding=decoder.padding,
        output_padding=decoder.output_padding,
        groups=decoder.groups,
        dilation=decoder.dilation,
    )


class MultiScaleDepthwiseFGE(nn.Module):
    def __init__(self, channels: int, scales, use_gate: bool):
        super().__init__()
        self.scales = tuple(scales)
        if not self.scales:
            raise ValueError("fge_scales must contain at least one kernel size")
        self.use_gate = use_gate
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        padding=kernel_size // 2,
                        groups=channels,
                        bias=False,
                    ),
                    nn.PReLU(),
                    nn.Conv1d(channels, channels, 1, bias=False),
                )
                for kernel_size in self.scales
            ]
        )
        self.gate = nn.Conv1d(channels, len(self.scales), 1) if use_gate else None
        self.proj = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm = nn.GroupNorm(1, channels)
        self.act = nn.PReLU()

    def forward(self, x):
        branch_outputs = [match_length(branch(x), x.size(-1)) for branch in self.branches]
        if self.use_gate:
            stacked = torch.stack(branch_outputs, dim=1)
            weights = torch.softmax(self.gate(x), dim=1).unsqueeze(2)
            fused = (stacked * weights).sum(dim=1)
        else:
            fused = sum(branch_outputs) / len(branch_outputs)
        return x + self.act(self.norm(self.proj(fused)))


class ResidualFineGrainedRefiner(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        channels = config.bottleneck_channels
        scales = parse_scales(fge_scales(config))
        blocks = []
        for _ in range(config.lite_num_blocks):
            blocks.append(MultiScaleDepthwiseFGE(channels, scales, config.use_gate))
        self.net = nn.Sequential(
            nn.Conv1d(config.num_speakers + 1, channels, 1, bias=False),
            nn.PReLU(),
            *blocks,
            nn.Conv1d(channels, config.num_speakers, 1, bias=False),
        )
        self.residual_scale = config.lite_residual_scale

    def forward(self, mixture, coarse_wav):
        refine_input = torch.cat([mixture, coarse_wav], dim=1)
        return self.residual_scale * self.net(refine_input)


class LatentResidualMaskRefiner(nn.Module):
    """Lightweight latent refiner with independent or exchange-only updates."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        coarse_channels = config.coarse_channels
        hidden_channels = config.lite_hidden_channels or config.bottleneck_channels
        scales = parse_scales(fge_scales(config))

        self.input_proj = nn.Sequential(
            nn.Conv1d(
                coarse_channels * 2,
                hidden_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.PReLU(),
        )
        self.blocks = nn.ModuleList(
            [
                MultiScaleDepthwiseFGE(
                    hidden_channels,
                    scales,
                    config.use_gate,
                )
                for _ in range(config.lite_num_blocks)
            ]
        )
        self.mask_head = nn.Conv1d(
            hidden_channels,
            coarse_channels,
            kernel_size=1,
            bias=True,
        )
        self.gate_head = nn.Conv1d(
            hidden_channels,
            coarse_channels,
            kernel_size=1,
            bias=True,
        )
        self.mask_limit = config.latent_mask_limit
        self.latent_refiner_rule = config.latent_refiner_rule
        self.residual_mode = config.latent_residual_mode
        self.add_limit = config.latent_add_limit
        self.temporal_downsample = max(1, int(config.lite_temporal_downsample))

        if self.latent_refiner_rule not in {"independent", "exchange"}:
            raise ValueError("latent_refiner_rule must be independent or exchange")

        nn.init.zeros_(self.mask_head.weight)
        nn.init.zeros_(self.mask_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    def _run_trunk(self, refine_input: torch.Tensor, latent_time: int):
        if self.temporal_downsample > 1:
            refine_input = F.avg_pool1d(
                refine_input,
                kernel_size=self.temporal_downsample,
                stride=self.temporal_downsample,
                ceil_mode=True,
            )

        x = self.input_proj(refine_input)
        for block in self.blocks:
            x = block(x)

        mask_logits = self.mask_head(x)
        gate_logits = self.gate_head(x)
        if mask_logits.size(-1) != latent_time:
            mask_logits = F.interpolate(
                mask_logits,
                size=latent_time,
                mode="linear",
                align_corners=False,
            )
            gate_logits = F.interpolate(
                gate_logits,
                size=latent_time,
                mode="linear",
                align_corners=False,
            )
        return mask_logits, gate_logits

    def _independent_update(
        self,
        coarse_latents: torch.Tensor,
        mask_logits: torch.Tensor,
        bsz: int,
        n_spks: int,
        channels: int,
        latent_time: int,
    ):
        residual = self.mask_limit * torch.tanh(mask_logits)
        base_latents = coarse_latents.reshape(
            bsz * n_spks,
            channels,
            latent_time,
        )
        refined_latents = base_latents * torch.exp(residual)
        return (
            refined_latents.view(bsz, n_spks, channels, latent_time),
            residual.view(bsz, n_spks, channels, latent_time),
        )

    def _exchange_update(
        self,
        coarse_latents: torch.Tensor,
        mask_logits: torch.Tensor,
        bsz: int,
        n_spks: int,
        channels: int,
        latent_time: int,
    ):
        if n_spks != 2:
            raise ValueError("exchange latent refiner currently requires two speakers")

        exchange_logits = mask_logits.view(bsz, n_spks, channels, latent_time)
        exchange_shift = 0.5 * (exchange_logits[:, 0] - exchange_logits[:, 1])
        exchange_shift = self.mask_limit * torch.tanh(exchange_shift)

        total = coarse_latents[:, 0] + coarse_latents[:, 1]
        eps = torch.finfo(coarse_latents.dtype).eps
        proportion = coarse_latents[:, 0] / total.clamp_min(eps)
        proportion = proportion.clamp(eps, 1.0 - eps)
        refined_proportion = torch.sigmoid(torch.logit(proportion) + exchange_shift)

        first = total * refined_proportion
        second = total * (1.0 - refined_proportion)
        refined_latents = torch.stack([first, second], dim=1)
        correction = refined_latents - coarse_latents
        return refined_latents, correction

    def forward(
        self,
        coarse_features: torch.Tensor,
        coarse_latents: torch.Tensor,
        return_aux: bool = False,
    ):
        bsz, n_spks, channels, latent_time = coarse_latents.shape
        mixture_features = coarse_features.unsqueeze(1).expand(
            -1,
            n_spks,
            -1,
            -1,
        )
        refine_input = torch.cat(
            [coarse_latents, mixture_features],
            dim=2,
        ).reshape(
            bsz * n_spks,
            channels * 2,
            latent_time,
        )

        mask_logits, gate_logits = self._run_trunk(refine_input, latent_time)

        if self.latent_refiner_rule == "exchange":
            refined_latents, correction = self._exchange_update(
                coarse_latents,
                mask_logits,
                bsz,
                n_spks,
                channels,
                latent_time,
            )
        else:
            refined_latents, correction = self._independent_update(
                coarse_latents,
                mask_logits,
                bsz,
                n_spks,
                channels,
                latent_time,
            )
        if not return_aux:
            return refined_latents

        return (
            refined_latents,
            correction,
            gate_logits.view(bsz, n_spks, channels, latent_time),
        )


class TemporalContextBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.PReLU(),
            nn.Conv1d(channels, channels, 1, bias=False),
            nn.GroupNorm(1, channels),
        )
        self.act = nn.PReLU()

    def forward(self, x):
        y = match_length(self.net(x), x.size(-1))
        return self.act(x + y)


class TemporalContextResidualRefiner(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        channels = config.temporal_channels
        downsample = max(1, config.temporal_downsample)
        dilations = parse_scales(config.temporal_dilations)
        if not dilations:
            raise ValueError("temporal_dilations must contain at least one dilation")
        blocks = []
        for idx in range(config.temporal_blocks):
            dilation = dilations[idx % len(dilations)]
            blocks.append(
                TemporalContextBlock(
                    channels,
                    config.temporal_kernel_size,
                    dilation,
                )
            )
        self.encoder = nn.Sequential(
            nn.Conv1d(
                config.num_speakers + 1,
                channels,
                kernel_size=2 * downsample + 1,
                stride=downsample,
                padding=downsample,
                bias=False,
            ),
            nn.PReLU(),
        )
        self.temporal = nn.Sequential(*blocks)
        self.output = nn.Conv1d(channels, config.num_speakers, 1, bias=False)
        self.residual_scale = config.lite_residual_scale

    def forward(self, mixture, coarse_wav):
        original_len = mixture.size(-1)
        refine_input = torch.cat([mixture, coarse_wav], dim=1)
        x = self.encoder(refine_input)
        x = self.temporal(x)
        x = F.interpolate(x, size=original_len, mode="linear", align_corners=False)
        return self.residual_scale * self.output(x)


class TasNetBaseline(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.Conv1d(
                1,
                config.coarse_channels,
                config.coarse_kernel_size,
                stride=config.coarse_stride,
                bias=False,
            ),
            nn.ReLU(),
        )
        self.separator = DualPathSeparator(
            config.backbone,
            config.coarse_channels,
            config.num_speakers,
            config.chunk_size,
            config.bottleneck_channels,
            config.hidden_channels,
            config.num_blocks,
            config.nhead,
            checkpoint_blocks=config.checkpoint_blocks,
            repeat_last_block=config.baseline_repeat_last_block,
            shared_block_index=config.sti_shared_block_index,
        )
        self.decoder = nn.ConvTranspose1d(
            config.coarse_channels,
            1,
            config.coarse_kernel_size,
            stride=config.coarse_stride,
            bias=False,
        )

    def encode_and_run_unique_blocks(self, mixture):
        """Encode audio and stop after the separator's unique DPRNN blocks."""
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        features = self.encoder(mixture)
        chunks, framed_len, feature_len = (
            self.separator.encode_and_run_unique_blocks(features)
        )
        return {
            "features": features,
            "chunks": chunks,
            "framed_len": framed_len,
            "feature_len": feature_len,
            "original_len": original_len,
        }

    def run_shared_tail(self, chunks, repeats):
        return self.separator.run_shared_tail(chunks, repeats)

    def separated_latents_from_chunks(self, context, chunks):
        masks = self.separator.masks_from_chunks(
            chunks,
            context["framed_len"],
            context["feature_len"],
        )
        return context["features"].unsqueeze(1) * masks

    def decode_from_latents(self, latents, original_len):
        bsz, n_spks, channels, time = latents.shape
        wav = self.decoder(latents.reshape(bsz * n_spks, channels, time))
        return match_length(wav.view(bsz, n_spks, -1), original_len)

    def decode_from_chunks(self, context, chunks):
        latents = self.separated_latents_from_chunks(context, chunks)
        return self.decode_from_latents(latents, context["original_len"])

    def forward(self, mixture, return_coarse=False):
        context = self.encode_and_run_unique_blocks(mixture)
        chunks = self.run_shared_tail(
            context["chunks"],
            self.separator.repeat_last_block,
        )
        wav = self.decode_from_chunks(context, chunks)
        if return_coarse:
            return wav, wav
        return wav


class MultiExitTasNet(nn.Module):
    """Shared DPRNN separator with an early coarse mask and a final mask."""

    def __init__(self, config: ModelConfig):
        super().__init__()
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
            early_exit_block=config.multi_exit_block,
            early_adapter_channels=config.early_adapter_channels,
        )
        self.coarse_decoder = nn.ConvTranspose1d(
            config.coarse_channels,
            1,
            config.coarse_kernel_size,
            stride=config.coarse_stride,
            bias=False,
        )

    def initialize_early_head_from_final(self):
        if self.coarse_separator.early_mask is None:
            raise RuntimeError("MultiExitTasNet was created without an early exit head.")
        self.coarse_separator.early_mask.load_state_dict(
            self.coarse_separator.mask.state_dict()
        )

    def _decode(self, features, masks, original_len):
        latents = features.unsqueeze(1) * masks
        bsz, n_spks, channels, frames = latents.shape
        wav = self.coarse_decoder(latents.reshape(bsz * n_spks, channels, frames))
        return match_length(wav.view(bsz, n_spks, -1), original_len)

    def forward_early(self, mixture):
        """Return early-exit waveform without running later DPRNN blocks."""
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        features = self.coarse_encoder(mixture)
        early_masks = self.coarse_separator.forward_early(features)
        return self._decode(features, early_masks, original_len)

    def forward(self, mixture, return_coarse=False):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        features = self.coarse_encoder(mixture)
        final_masks, early_masks = self.coarse_separator.forward_multi_exit(
            features,
            return_early=return_coarse,
        )
        final_wav = self._decode(features, final_masks, original_len)
        if return_coarse:
            early_wav = self._decode(features, early_masks, original_len)
            return final_wav, early_wav
        return final_wav


class SimpleTwoStage(nn.Module):
    """V1: baseline coarse separation followed by a residual refiner."""

    def __init__(self, config: ModelConfig):
        super().__init__()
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

        self.refine_encoder = nn.Sequential(
            nn.Conv1d(
                config.num_speakers + 1,
                config.refine_channels,
                config.coarse_kernel_size,
                stride=config.coarse_stride,
                bias=False,
            ),
            nn.ReLU(),
        )
        self.refine_separator = DualPathSeparator(
            config.backbone,
            config.refine_channels,
            config.num_speakers,
            config.chunk_size,
            config.bottleneck_channels,
            config.hidden_channels,
            config.num_blocks,
            config.nhead,
            checkpoint_blocks=config.checkpoint_blocks,
        )
        self.refine_decoder = nn.ConvTranspose1d(
            config.refine_channels,
            1,
            config.coarse_kernel_size,
            stride=config.coarse_stride,
            bias=False,
        )

    def forward(self, mixture, return_coarse=False):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)

        coarse_features = self.coarse_encoder(mixture)
        coarse_masks = self.coarse_separator(coarse_features)
        coarse_latents = coarse_features.unsqueeze(1) * coarse_masks
        bsz, n_spks, channels, coarse_time = coarse_latents.shape
        coarse_wav = self.coarse_decoder(
            coarse_latents.reshape(bsz * n_spks, channels, coarse_time)
        )
        coarse_wav = match_length(coarse_wav.view(bsz, n_spks, -1), original_len)

        coarse_for_refine = detach_for_refine(
            coarse_wav, should_detach_coarse(self.config), self.training
        )
        refine_input = torch.cat([mixture, coarse_for_refine], dim=1)
        refine_features = self.refine_encoder(refine_input)
        refine_masks = self.refine_separator(refine_features)
        residual_latents = refine_features.unsqueeze(1) * refine_masks
        _, _, refine_channels, refine_time = residual_latents.shape
        residual = self.refine_decoder(
            residual_latents.reshape(bsz * n_spks, refine_channels, refine_time)
        )
        residual = match_length(residual.view(bsz, n_spks, -1), original_len)
        final_wav = coarse_for_refine + residual
        if return_coarse:
            return final_wav, coarse_wav
        return final_wav


class SRSSN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        if config.coarse_channels % config.refine_groups != 0:
            raise ValueError("coarse_channels must be divisible by refine_groups")
        group_channels = config.coarse_channels // config.refine_groups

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

        self.refine_encoder = nn.Sequential(
            nn.Conv1d(
                group_channels,
                config.refine_channels,
                config.refine_kernel_size,
                stride=config.refine_stride,
                bias=False,
            ),
            nn.ReLU(),
        )
        self.refine_separator = DualPathSeparator(
            config.backbone,
            config.refine_channels,
            config.num_speakers,
            config.chunk_size,
            config.bottleneck_channels,
            config.hidden_channels,
            config.num_blocks,
            config.nhead,
            checkpoint_blocks=config.checkpoint_blocks,
        )
        self.refine_decoder_1 = nn.Sequential(
            nn.ConvTranspose1d(
                config.refine_channels,
                group_channels,
                config.refine_kernel_size,
                stride=config.refine_stride,
                bias=False,
            ),
            nn.ReLU(),
        )
        self.refine_decoder_2 = nn.ConvTranspose1d(
            config.coarse_channels,
            1,
            config.coarse_kernel_size,
            stride=config.coarse_stride,
            bias=False,
        )

    def forward(self, mixture, return_coarse=False):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        coarse_features = self.coarse_encoder(mixture)
        coarse_masks = self.coarse_separator(coarse_features)
        coarse_latents = coarse_features.unsqueeze(1) * coarse_masks

        bsz, n_spks, channels, coarse_time = coarse_latents.shape
        refine_latents = detach_for_refine(
            coarse_latents, should_detach_coarse(self.config), self.training
        )
        refined_wav = match_length(self._refine(refine_latents), original_len)
        if return_coarse:
            coarse_wav = self.coarse_decoder(
                coarse_latents.reshape(bsz * n_spks, channels, coarse_time)
            )
            coarse_wav = match_length(
                coarse_wav.view(bsz, n_spks, -1),
                original_len,
            )
            return refined_wav, coarse_wav
        return refined_wav

    def _refine(self, coarse_latents):
        cfg = self.config
        bsz, n_spks, channels, coarse_time = coarse_latents.shape
        group_channels = channels // cfg.refine_groups

        grouped = coarse_latents.view(
            bsz, n_spks, cfg.refine_groups, group_channels, coarse_time
        )
        grouped = grouped.reshape(
            bsz * n_spks * cfg.refine_groups, group_channels, coarse_time
        )

        fine = self.refine_encoder(grouped)
        _, refine_channels, refine_time = fine.shape
        masks = self.refine_separator(fine)
        components = fine.unsqueeze(1) * masks

        components = components.view(
            bsz,
            n_spks,
            cfg.refine_groups,
            n_spks,
            refine_channels,
            refine_time,
        )
        refined_groups = components.sum(dim=1).permute(0, 2, 1, 3, 4)
        refined_groups = refined_groups.reshape(
            bsz * cfg.refine_groups * n_spks, refine_channels, refine_time
        )
        coarse_groups = self.refine_decoder_1(refined_groups)
        coarse_groups = match_length(coarse_groups, coarse_time)
        coarse_groups = coarse_groups.view(
            bsz, cfg.refine_groups, n_spks, group_channels, coarse_time
        )
        coarse_features = coarse_groups.permute(0, 2, 1, 3, 4).reshape(
            bsz * n_spks, channels, coarse_time
        )
        wav = self.refine_decoder_2(coarse_features)
        return wav.view(bsz, n_spks, -1)


class SRSSNECSI(SRSSN):
    """V2/SRSSN with CSCC or parameter-matched self calibration."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        if config.num_speakers != 2:
            raise ValueError("SRSSN-ECSI currently targets 2-speaker Libri2Mix")
        if config.srssn_ecsi_insert_position not in {"before_refine", "after_refine"}:
            raise ValueError("Unknown SRSSN-ECSI insert position")
        if config.srssn_ecsi_control_mode not in {"cscc", "self_calibration"}:
            raise ValueError("Unknown SRSSN-ECSI control mode")
        from .ecsi import (
            ECSIBlock,
            SelfCalibrationBlock,
            select_selfcal_hidden_channels,
        )

        self.srssn_ecsi_insert_position = config.srssn_ecsi_insert_position
        self.srssn_ecsi_control_mode = config.srssn_ecsi_control_mode
        self.srssn_ecsi_bypass_ecsi = False
        ecsi_channels = (
            config.coarse_channels
            if self.srssn_ecsi_insert_position == "before_refine"
            else config.refine_channels
        )
        dilations = tuple(
            int(value)
            for value in config.srssn_ecsi_dilations.split(",")
            if value.strip()
        )
        self.srssn_selfcal_selected_hidden_channels = 0
        self.srssn_selfcal_param_target = int(config.srssn_selfcal_target_params)
        self.srssn_selfcal_param_error_ratio = 0.0
        if self.srssn_ecsi_control_mode == "cscc":
            self.ecsi_block = ECSIBlock(
                ecsi_channels,
                hidden_channels=config.srssn_ecsi_hidden_channels,
                kernel_size=config.srssn_ecsi_kernel_size,
                dilations=dilations,
                error_groups=1,
                consistency_lambda=0.0,
                ablation="full",
                update_scale_min=config.srssn_ecsi_update_scale_min,
                update_scale_max=config.srssn_ecsi_update_scale_max,
                update_scale_init=config.srssn_ecsi_update_scale_init,
                error_mode="analytic_only",
                update_mode="residual_calibrated",
                hard_error_q=0.75,
                calibration_hidden=config.srssn_ecsi_hidden_channels,
                hard_gate_margin=0.05,
            )
        else:
            selected_hidden = int(
                config.srssn_selfcal_selected_hidden_channels
            )
            if selected_hidden <= 0:
                if self.srssn_selfcal_param_target > 0:
                    selected_hidden, _ = select_selfcal_hidden_channels(
                        ecsi_channels,
                        self.srssn_selfcal_param_target,
                        kernel_size=config.srssn_ecsi_kernel_size,
                        dilations=dilations,
                    )
                else:
                    selected_hidden = int(config.srssn_ecsi_hidden_channels)
            self.ecsi_block = SelfCalibrationBlock(
                ecsi_channels,
                hidden_channels=selected_hidden,
                kernel_size=config.srssn_ecsi_kernel_size,
                dilations=dilations,
                update_scale_min=config.srssn_ecsi_update_scale_min,
                update_scale_max=config.srssn_ecsi_update_scale_max,
                update_scale_init=config.srssn_ecsi_update_scale_init,
            )
            self.srssn_selfcal_selected_hidden_channels = selected_hidden
            config.srssn_selfcal_selected_hidden_channels = selected_hidden
            selfcal_params = sum(
                parameter.numel() for parameter in self.ecsi_block.parameters()
            )
            if self.srssn_selfcal_param_target > 0:
                self.srssn_selfcal_param_error_ratio = abs(
                    selfcal_params - self.srssn_selfcal_param_target
                ) / self.srssn_selfcal_param_target
                if (
                    self.srssn_selfcal_param_error_ratio
                    > float(config.srssn_selfcal_param_tolerance)
                ):
                    raise ValueError(
                        "SelfCal parameter match exceeds tolerance: "
                        f"params={selfcal_params}, "
                        f"target={self.srssn_selfcal_param_target}, "
                        "error_ratio="
                        f"{self.srssn_selfcal_param_error_ratio:.6f}, "
                        f"tolerance={config.srssn_selfcal_param_tolerance:.6f}"
                    )

    def set_srssn_trainable(self, trainable: bool):
        for name, parameter in self.named_parameters():
            if not name.startswith("ecsi_block."):
                parameter.requires_grad_(bool(trainable))

    def set_srssn_ecsi_bypass(self, enabled: bool):
        self.srssn_ecsi_bypass_ecsi = bool(enabled)

    def parameter_breakdown(self):
        srssn_total = 0
        srssn_trainable = 0
        ecsi_total = 0
        ecsi_trainable = 0
        for name, parameter in self.named_parameters():
            if name.startswith("ecsi_block."):
                ecsi_total += parameter.numel()
                if parameter.requires_grad:
                    ecsi_trainable += parameter.numel()
            else:
                srssn_total += parameter.numel()
                if parameter.requires_grad:
                    srssn_trainable += parameter.numel()
        is_selfcal = self.srssn_ecsi_control_mode == "self_calibration"
        return {
            "srssn": srssn_total,
            "srssn_trainable": srssn_trainable,
            "ecsi": ecsi_total,
            "ecsi_trainable": ecsi_trainable,
            "cscc": 0 if is_selfcal else ecsi_total,
            "selfcal": ecsi_total if is_selfcal else 0,
            "selfcal_trainable": ecsi_trainable if is_selfcal else 0,
            "total": srssn_total + ecsi_total,
        }

    def control_summary(self):
        breakdown = self.parameter_breakdown()
        return {
            "srssn_ecsi_control_mode": self.srssn_ecsi_control_mode,
            "cscc_params": breakdown["cscc"],
            "ecsi_params": breakdown["ecsi"],
            "selfcal_params": breakdown["selfcal"],
            "selfcal_selected_hidden_channels": (
                self.srssn_selfcal_selected_hidden_channels
            ),
            "selfcal_param_target": self.srssn_selfcal_param_target,
            "selfcal_param_error_ratio": self.srssn_selfcal_param_error_ratio,
            "uses_cross_speaker_features": (
                self.srssn_ecsi_control_mode == "cscc"
            ),
        }

    @staticmethod
    def _latent_probabilities(states):
        magnitude = states.float().abs()
        probabilities = magnitude / magnitude.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return probabilities.to(states.dtype)

    def _apply_ecsi(
        self,
        mixture_features,
        states,
        return_diagnostics=False,
        return_full_maps=False,
    ):
        if self.srssn_ecsi_control_mode == "self_calibration":
            return self.ecsi_block(
                states,
                return_diagnostics=return_diagnostics,
                return_full_maps=return_full_maps,
            )
        probabilities = self._latent_probabilities(states)
        if return_diagnostics:
            updated, diagnostics = self.ecsi_block(
                mixture_features,
                states,
                probabilities,
                return_diagnostics=True,
                return_full_maps=return_full_maps,
                consistency_lambda=0.0,
            )
            return updated, diagnostics
        return self.ecsi_block(
            mixture_features,
            states,
            probabilities,
            return_diagnostics=False,
            consistency_lambda=0.0,
        )

    def forward(
        self,
        mixture,
        return_coarse=False,
        return_diagnostics=False,
        return_full_maps=False,
    ):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        coarse_features = self.coarse_encoder(mixture)
        coarse_masks = self.coarse_separator(coarse_features)
        coarse_latents = coarse_features.unsqueeze(1) * coarse_masks

        bsz, n_spks, channels, coarse_time = coarse_latents.shape
        refine_latents = detach_for_refine(
            coarse_latents,
            should_detach_coarse(self.config),
            self.training,
        )
        diagnostics = None
        if self.srssn_ecsi_insert_position == "before_refine":
            if self.srssn_ecsi_bypass_ecsi:
                diagnostics = None
            elif return_diagnostics:
                refine_latents, diagnostics = self._apply_ecsi(
                    coarse_features,
                    refine_latents,
                    return_diagnostics=True,
                    return_full_maps=return_full_maps,
                )
            else:
                refine_latents = self._apply_ecsi(coarse_features, refine_latents)
            refined_wav = match_length(self._refine(refine_latents), original_len)
        else:
            refined_wav, diagnostics = self._refine_after_ecsi(
                refine_latents,
                return_diagnostics=return_diagnostics,
                return_full_maps=return_full_maps,
            )
            refined_wav = match_length(refined_wav, original_len)

        coarse_wav = None
        if return_coarse or return_diagnostics:
            coarse_wav = self.coarse_decoder(
                coarse_latents.reshape(bsz * n_spks, channels, coarse_time)
            )
            coarse_wav = match_length(
                coarse_wav.view(bsz, n_spks, -1),
                original_len,
            )
        if return_diagnostics:
            return {
                "final": refined_wav,
                "coarse": coarse_wav,
                "diagnostics": diagnostics,
            }
        if return_coarse:
            return refined_wav, coarse_wav
        return refined_wav

    def _refine_after_ecsi(
        self,
        coarse_latents,
        return_diagnostics=False,
        return_full_maps=False,
    ):
        cfg = self.config
        bsz, n_spks, channels, coarse_time = coarse_latents.shape
        group_channels = channels // cfg.refine_groups

        grouped = coarse_latents.view(
            bsz, n_spks, cfg.refine_groups, group_channels, coarse_time
        )
        grouped = grouped.reshape(
            bsz * n_spks * cfg.refine_groups, group_channels, coarse_time
        )

        fine = self.refine_encoder(grouped)
        _, refine_channels, refine_time = fine.shape
        masks = self.refine_separator(fine)
        components = fine.unsqueeze(1) * masks

        components = components.view(
            bsz,
            n_spks,
            cfg.refine_groups,
            n_spks,
            refine_channels,
            refine_time,
        )
        refined_groups = components.sum(dim=1).permute(0, 2, 1, 3, 4)
        fine_groups = fine.view(
            bsz,
            n_spks,
            cfg.refine_groups,
            refine_channels,
            refine_time,
        )
        mixture_groups = fine_groups.sum(dim=1).reshape(
            bsz * cfg.refine_groups,
            refine_channels,
            refine_time,
        )
        ecsi_states = refined_groups.reshape(
            bsz * cfg.refine_groups,
            n_spks,
            refine_channels,
            refine_time,
        )
        if self.srssn_ecsi_bypass_ecsi:
            diagnostics = None
        elif return_diagnostics:
            ecsi_states, diagnostics = self._apply_ecsi(
                mixture_groups,
                ecsi_states,
                return_diagnostics=True,
                return_full_maps=return_full_maps,
            )
        else:
            ecsi_states = self._apply_ecsi(mixture_groups, ecsi_states)
            diagnostics = None
        refined_groups = ecsi_states.view(
            bsz,
            cfg.refine_groups,
            n_spks,
            refine_channels,
            refine_time,
        )
        refined_groups = refined_groups.reshape(
            bsz * cfg.refine_groups * n_spks,
            refine_channels,
            refine_time,
        )
        coarse_groups = self.refine_decoder_1(refined_groups)
        coarse_groups = match_length(coarse_groups, coarse_time)
        coarse_groups = coarse_groups.view(
            bsz, cfg.refine_groups, n_spks, group_channels, coarse_time
        )
        coarse_features = coarse_groups.permute(0, 2, 1, 3, 4).reshape(
            bsz * n_spks, channels, coarse_time
        )
        wav = self.refine_decoder_2(coarse_features)
        return wav.view(bsz, n_spks, -1), diagnostics


class SRSSNLite(nn.Module):
    """V2-Lite: coarse separation followed by lightweight residual refinement."""

    def __init__(self, config: ModelConfig):
        super().__init__()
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
        if config.lite_refine_domain == "waveform":
            if config.lite_refiner_type == "fge":
                self.refiner = ResidualFineGrainedRefiner(config)
            elif config.lite_refiner_type == "temporal":
                self.refiner = TemporalContextResidualRefiner(config)
            else:
                raise ValueError("lite_refiner_type must be fge or temporal")
            if config.use_orthogonal_residual:
                self.orthogonal_gate_logit = nn.Parameter(torch.zeros(1))
        elif config.lite_refine_domain == "latent":
            if config.use_orthogonal_residual:
                raise ValueError(
                    "use_orthogonal_residual is only for waveform refinement. "
                    "Use latent residual masks for latent refinement."
                )
            self.refiner = LatentResidualMaskRefiner(config)
        else:
            raise ValueError("lite_refine_domain must be waveform or latent")
        self._debug_residual_prints = 0

    def forward(self, mixture, return_coarse=False, return_residual=False):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)

        coarse_features = self.coarse_encoder(mixture)
        coarse_masks = self.coarse_separator(coarse_features)
        coarse_latents = coarse_features.unsqueeze(1) * coarse_masks
        bsz, n_spks, channels, coarse_time = coarse_latents.shape
        coarse_wav = None

        residual = None
        if self.config.lite_refine_domain == "latent":
            latent_base = detach_for_refine(
                coarse_latents,
                should_detach_coarse(self.config),
                self.training,
            )
            feature_condition = detach_for_refine(
                coarse_features,
                should_detach_coarse(self.config),
                self.training,
            )
            refined_latents, correction, latent_gate = self.refiner(
                feature_condition,
                latent_base,
                return_aux=True,
            )
            final_wav = decode_with_optional_detached_decoder(
                self.coarse_decoder,
                refined_latents.reshape(
                    bsz * n_spks,
                    channels,
                    coarse_time,
                ),
                should_detach_coarse(self.config),
            )
            final_wav = match_length(
                final_wav.view(bsz, n_spks, -1),
                original_len,
            )
            if self.config.debug_residual and not self.training:
                self._print_latent_debug(correction, latent_gate)
            if return_coarse:
                coarse_wav = self.coarse_decoder(
                    coarse_latents.reshape(bsz * n_spks, channels, coarse_time)
                )
                coarse_wav = match_length(
                    coarse_wav.view(bsz, n_spks, -1),
                    original_len,
                )
        else:
            coarse_wav = self.coarse_decoder(
                coarse_latents.reshape(bsz * n_spks, channels, coarse_time)
            )
            coarse_wav = match_length(
                coarse_wav.view(bsz, n_spks, -1),
                original_len,
            )
            coarse_for_refine = detach_for_refine(
                coarse_wav,
                should_detach_coarse(self.config),
                self.training,
            )
            residual = self.refiner(mixture, coarse_for_refine)
            residual = match_length(residual, original_len)
            if self.config.use_orthogonal_residual:
                residual = orthogonalize_residual(
                    residual,
                    coarse_for_refine.detach(),
                )
                gate = 2.0 * torch.sigmoid(self.orthogonal_gate_logit)
                residual = self.config.orthogonal_residual_scale * gate * residual
            final_wav = coarse_for_refine + residual
            if self.config.debug_residual and not self.training:
                self._print_residual_debug(final_wav, coarse_wav)
            if self.config.scale_correct_final:
                final_wav = project_to_reference_scale(coarse_for_refine, final_wav)
        if return_coarse and return_residual:
            return final_wav, coarse_wav, residual
        if return_coarse:
            return final_wav, coarse_wav
        if return_residual:
            return final_wav, residual
        return final_wav

    def _print_residual_debug(self, final_wav, coarse_wav):
        if self._debug_residual_prints >= self.config.debug_residual_batches:
            return
        with torch.no_grad():
            delta = final_wav - coarse_wav
            coarse_rms = coarse_wav.pow(2).mean().sqrt()
            residual_rms = delta.pow(2).mean().sqrt()
            ratio = residual_rms / (coarse_rms + 1e-8)
            print(
                "debug | coarse_rms=",
                float(coarse_rms),
                "residual_rms=",
                float(residual_rms),
                "residual/coarse=",
                float(ratio),
            )
        self._debug_residual_prints += 1

    def _print_latent_debug(self, correction, gate):
        if self._debug_residual_prints >= self.config.debug_residual_batches:
            return
        with torch.no_grad():
            correction_abs = correction.abs().mean()
            correction_rms = correction.pow(2).mean().sqrt()
            gate_mean = gate.mean()
            print(
                "latent_debug | correction_abs=",
                float(correction_abs),
                "correction_rms=",
                float(correction_rms),
                "gate_mean=",
                float(gate_mean),
            )
        self._debug_residual_prints += 1
