import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import match_length
from .separators import DualPathSeparator


def _channel_norm(x, eps=1e-6):
    return x / x.pow(2).sum(dim=2, keepdim=True).sqrt().clamp_min(eps)


def _time_normalize(x, eps=1e-5):
    work = x.float()
    mean = work.mean(dim=-1, keepdim=True)
    std = work.std(dim=-1, keepdim=True, unbiased=False)
    return ((work - mean) / (std + eps)).clamp(-5.0, 5.0)


def center_time_residual(x):
    """Remove time-constant offsets while preserving temporal corrections."""
    return x - x.mean(dim=-1, keepdim=True)


def _bounded_raw_from_value(value, minimum, maximum):
    if not (0.0 < minimum < value < maximum):
        raise ValueError(
            "ECSI update scale requires 0 < min < init < max, got "
            f"min={minimum}, init={value}, max={maximum}"
        )
    ratio = (value - minimum) / (maximum - minimum)
    return math.log(ratio / (1.0 - ratio))


class StructuredErrorEstimator(nn.Module):
    def __init__(
        self,
        channels,
        hidden_channels,
        error_groups=1,
        error_mode="analytic_only",
    ):
        super().__init__()
        if error_mode not in {"analytic_only", "analytic_plus_learned"}:
            raise ValueError(f"Unknown ECSI error mode: {error_mode}")
        self.error_groups = int(error_groups)
        self.error_mode = error_mode
        self.raw_residual_weight = nn.Parameter(torch.tensor(0.0))
        self.raw_entropy_weight = nn.Parameter(torch.tensor(0.0))
        self.raw_leakage_weight = nn.Parameter(torch.tensor(0.0))
        self.net = (
            nn.Sequential(
                nn.Conv1d(2 * channels + 4, hidden_channels, 1),
                nn.SiLU(),
                nn.Conv1d(hidden_channels, self.error_groups, 1),
            )
            if self.error_mode == "analytic_plus_learned"
            else None
        )

    def forward(self, mixture, states, probabilities):
        batch, speakers, channels, time = states.shape
        residual = mixture - states.sum(dim=1)
        work = states.float()
        residual_f = residual.float()
        probs = probabilities.float().clamp_min(1e-8)
        residual_energy = residual_f.abs().mean(dim=1, keepdim=True)
        entropy = -(probs * probs.log()).sum(dim=1).mean(dim=1, keepdim=True)
        entropy = entropy / max(math.log(speakers), 1e-6)
        normalized = _channel_norm(work)
        similarity = torch.einsum("bkct,bjct->bkjt", normalized, normalized).abs()
        eye = torch.eye(speakers, device=states.device, dtype=torch.bool)[None, :, :, None]
        leakage = similarity.masked_fill(eye, 0.0).sum(dim=2) / max(speakers - 1, 1)
        leakage = leakage.unsqueeze(2)
        source_energy = work.abs().mean(dim=2, keepdim=True)
        if self.error_mode == "analytic_plus_learned":
            inputs = torch.cat(
                (
                    work,
                    residual_f[:, None].expand(-1, speakers, -1, -1),
                    residual_energy[:, None].expand(-1, speakers, -1, -1),
                    entropy[:, None].expand(-1, speakers, -1, -1),
                    leakage,
                    source_energy,
                ),
                dim=2,
            ).reshape(batch * speakers, 2 * channels + 4, time)
            learned_residual = self.net(inputs).reshape(
                batch, speakers, self.error_groups, time
            )
            learned_residual_centered = center_time_residual(learned_residual)
        else:
            learned_residual_centered = work.new_zeros(
                batch, speakers, self.error_groups, time
            )
        residual_signal = residual_energy[:, None].expand(
            -1, speakers, self.error_groups, -1
        )
        entropy_signal = entropy[:, None].expand(
            -1, speakers, self.error_groups, -1
        )
        leakage_signal = leakage.expand(-1, -1, self.error_groups, -1)

        nr = _time_normalize(residual_signal)
        nu = _time_normalize(entropy_signal)
        nl = _time_normalize(leakage_signal)
        wr = F.softplus(self.raw_residual_weight.float()) + 1e-6
        wu = F.softplus(self.raw_entropy_weight.float()) + 1e-6
        wl = F.softplus(self.raw_leakage_weight.float()) + 1e-6
        analytic_logit = (wr * nr + wu * nu + wl * nl) / (wr + wu + wl)
        analytic_error = torch.sigmoid(analytic_logit)
        if self.error_mode == "analytic_plus_learned":
            error = (
                analytic_error
                + 0.1 * torch.tanh(learned_residual_centered.float())
            ).clamp(0.0, 1.0)
        else:
            error = analytic_error
        return error.to(states.dtype), {
            "residual": residual,
            "residual_energy": residual_energy.to(states.dtype),
            "entropy": entropy.to(states.dtype),
            "leakage": leakage.to(states.dtype),
            "analytic_error": analytic_error.to(states.dtype),
            "learned_error_residual": learned_residual_centered.to(states.dtype),
            "residual_error_weight": wr.detach(),
            "entropy_error_weight": wu.detach(),
            "leakage_error_weight": wl.detach(),
        }


class _ChannelLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class PairwiseCompetitionNetwork(nn.Module):
    def __init__(self, input_channels, hidden_channels, output_channels, kernel_size, dilations):
        super().__init__()
        self.input_projection = nn.Conv1d(input_channels, hidden_channels, 1)
        self.blocks = nn.ModuleList()
        for dilation in dilations:
            padding = dilation * (kernel_size - 1) // 2
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(hidden_channels, hidden_channels, kernel_size, padding=padding, dilation=dilation, groups=hidden_channels),
                    _ChannelLayerNorm(hidden_channels),
                    nn.SiLU(),
                    nn.Conv1d(hidden_channels, hidden_channels, 1),
                    nn.SiLU(),
                )
            )
        self.output_projection = nn.Conv1d(hidden_channels, output_channels, 1)

    def forward(self, x):
        x = self.input_projection(x)
        for block in self.blocks:
            x = x + block(x)
        return self.output_projection(x)


def _masked_mean(value, mask):
    """Mean over a broadcast mask, returning a graph-connected zero if empty."""
    expanded = mask.to(dtype=value.dtype).expand_as(value)
    return (value * expanded).sum() / expanded.sum().clamp_min(1.0)


def _quantile_region_masks(error_region, quantile):
    """Return tie-safe top-(1-q) hard and complementary easy masks."""
    flat = error_region.detach().reshape(-1)
    hard_count = int(math.ceil((1.0 - float(quantile)) * flat.numel()))
    hard_count = min(max(hard_count, 0), flat.numel())
    hard_flat = torch.zeros_like(flat, dtype=torch.bool)
    if hard_count > 0:
        indices = torch.topk(flat, hard_count, sorted=False).indices
        hard_flat.scatter_(0, indices, True)
    hard_mask = hard_flat.view_as(error_region)
    return hard_mask, ~hard_mask


class ResidualCalibratedUpdate(nn.Module):
    """Shared speaker-wise update conditioned on error and competition features."""

    def __init__(self, channels, error_groups=1, hidden_channels=64):
        super().__init__()
        input_channels = 3 * channels + error_groups + 2
        self.error_groups = int(error_groups)
        self.input_projection = nn.Conv1d(input_channels, hidden_channels, 1)
        self.norm = _ChannelLayerNorm(hidden_channels)
        self.delta_projection = nn.Conv1d(hidden_channels, channels, 1)
        self.gate_projection = nn.Conv1d(hidden_channels, channels, 1)
        self.error_gate_projection = nn.Conv1d(
            self.error_groups, channels, 1, bias=False
        )

        # Begin with a conservative update, while giving the analytic error map
        # a monotonic prior so hard regions are distinguishable from easy ones.
        nn.init.xavier_uniform_(self.delta_projection.weight, gain=0.02)
        nn.init.zeros_(self.delta_projection.bias)
        nn.init.zeros_(self.gate_projection.weight)
        nn.init.constant_(self.gate_projection.bias, -2.0)
        nn.init.constant_(
            self.error_gate_projection.weight,
            4.0 / max(1, self.error_groups),
        )

    def forward(
        self,
        state,
        interaction,
        error,
        residual,
        entropy,
        leakage,
        update_scale,
    ):
        feature = torch.cat(
            (state, interaction, residual, error, entropy, leakage), dim=1
        )
        hidden = F.silu(self.norm(self.input_projection(feature)))
        gate_logits = self.gate_projection(hidden)
        gate_logits = gate_logits + self.error_gate_projection(error.float()).to(
            gate_logits.dtype
        )
        update_gate = torch.sigmoid(gate_logits)
        raw_delta = torch.tanh(self.delta_projection(hidden))
        calibrated_delta = (
            raw_delta * update_gate * update_scale.to(raw_delta.dtype)
        )
        return calibrated_delta, update_gate


class SelfCalibrationBlock(nn.Module):
    """Speaker-shared latent calibration with no cross-speaker inputs."""

    uses_cross_speaker_features = False

    def __init__(
        self,
        channels,
        hidden_channels=64,
        kernel_size=3,
        dilations=(1, 2, 4),
        update_scale_min=0.001,
        update_scale_max=0.08,
        update_scale_init=0.02,
    ):
        super().__init__()
        if int(channels) <= 0 or int(hidden_channels) <= 0:
            raise ValueError("SelfCal channels must be positive")
        if int(kernel_size) <= 0 or int(kernel_size) % 2 == 0:
            raise ValueError("SelfCal kernel size must be a positive odd integer")
        if not dilations or any(int(value) <= 0 for value in dilations):
            raise ValueError("SelfCal dilations must be positive")

        self.channels = int(channels)
        self.hidden_channels = int(hidden_channels)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(int(value) for value in dilations)
        self.input_projection = nn.Conv1d(self.channels, self.hidden_channels, 1)
        self.blocks = nn.ModuleList()
        for dilation in self.dilations:
            padding = dilation * (self.kernel_size - 1) // 2
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(
                        self.hidden_channels,
                        self.hidden_channels,
                        self.kernel_size,
                        padding=padding,
                        dilation=dilation,
                        groups=self.hidden_channels,
                    ),
                    _ChannelLayerNorm(self.hidden_channels),
                    nn.SiLU(),
                    nn.Conv1d(self.hidden_channels, self.hidden_channels, 1),
                    nn.SiLU(),
                )
            )
        self.delta_projection = nn.Conv1d(
            self.hidden_channels, self.channels, 1
        )
        self.gate_projection = nn.Conv1d(
            self.hidden_channels, self.channels, 1
        )
        nn.init.xavier_uniform_(self.delta_projection.weight, gain=0.02)
        nn.init.zeros_(self.delta_projection.bias)
        nn.init.zeros_(self.gate_projection.weight)
        nn.init.constant_(self.gate_projection.bias, -2.0)

        raw = _bounded_raw_from_value(
            float(update_scale_init),
            float(update_scale_min),
            float(update_scale_max),
        )
        self.update_scale_min = float(update_scale_min)
        self.update_scale_max = float(update_scale_max)
        self.raw_update_scale = nn.Parameter(torch.tensor(raw))

    @staticmethod
    def parameter_count_for(
        channels,
        hidden_channels,
        kernel_size=3,
        num_dilations=3,
    ):
        channels = int(channels)
        hidden = int(hidden_channels)
        kernel_size = int(kernel_size)
        num_dilations = int(num_dilations)
        input_projection = channels * hidden + hidden
        temporal_blocks = num_dilations * (
            hidden * hidden + (kernel_size + 4) * hidden
        )
        output_projections = 2 * (hidden * channels + channels)
        return input_projection + temporal_blocks + output_projections + 1

    def update_scale(self):
        scale = torch.sigmoid(self.raw_update_scale.double())
        bounded = self.update_scale_min + (
            self.update_scale_max - self.update_scale_min
        ) * scale
        return bounded.clamp(self.update_scale_min, self.update_scale_max)

    def forward(
        self,
        states,
        return_diagnostics=False,
        return_full_maps=False,
    ):
        if states.ndim != 4:
            raise ValueError("SelfCal states must have shape [B, S, C, T]")
        batch, speakers, channels, time = states.shape
        if channels != self.channels:
            raise ValueError(
                f"SelfCal expected {self.channels} channels, got {channels}"
            )

        # Folding speakers into the batch applies one shared module independently
        # to each speaker. No operation aggregates across the speaker dimension.
        own_state = states.reshape(batch * speakers, channels, time)
        hidden = self.input_projection(own_state)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        delta = torch.tanh(self.delta_projection(hidden))
        gate = torch.sigmoid(self.gate_projection(hidden))
        update = self.update_scale().to(delta.dtype) * gate * delta
        next_states = (own_state + update).reshape(
            batch, speakers, channels, time
        )
        if not return_diagnostics:
            return next_states

        update_map = update.reshape(batch, speakers, channels, time)
        gate_map = gate.reshape(batch, speakers, channels, time)
        state_norm = states.float().pow(2).mean().sqrt().clamp_min(1e-8)
        diagnostics = {
            "update_ratio": (
                update_map.float().pow(2).mean().sqrt() / state_norm
            ).detach(),
            "ecsi_update_scale": self.update_scale().detach(),
            "finite": torch.isfinite(next_states).all().detach(),
            "uses_cross_speaker_features": False,
        }
        if return_full_maps:
            diagnostics.update(
                {
                    "update_map": update_map.detach(),
                    "update_gate_map": gate_map.detach(),
                }
            )
        return next_states, diagnostics


def select_selfcal_hidden_channels(
    channels,
    target_params,
    kernel_size=3,
    dilations=(1, 2, 4),
    minimum=16,
    maximum=256,
):
    if int(minimum) <= 0 or int(maximum) < int(minimum):
        raise ValueError("Invalid SelfCal hidden-channel search range")
    target_params = int(target_params)
    if target_params <= 0:
        raise ValueError("SelfCal target parameter count must be positive")
    candidates = []
    for hidden in range(int(minimum), int(maximum) + 1):
        count = SelfCalibrationBlock.parameter_count_for(
            channels,
            hidden,
            kernel_size,
            len(tuple(dilations)),
        )
        candidates.append((abs(count - target_params), hidden, count))
    _, hidden, count = min(candidates)
    return hidden, count


class ECSIBlock(nn.Module):
    def __init__(
        self,
        channels,
        hidden_channels=64,
        kernel_size=3,
        dilations=(1, 2, 4),
        error_groups=1,
        consistency_lambda=0.5,
        ablation="full",
        update_scale_min=0.02,
        update_scale_max=0.20,
        update_scale_init=0.08,
        error_mode="analytic_only",
        update_mode="basic",
        hard_error_q=0.75,
        calibration_hidden=64,
        hard_gate_margin=0.05,
    ):
        super().__init__()
        if ablation not in {"full", "no_error_map", "no_competition", "no_consistency"}:
            raise ValueError("Unknown ECSI ablation")
        if update_mode not in {"basic", "residual_calibrated"}:
            raise ValueError(f"Unknown ECSI update mode: {update_mode}")
        if not 0.0 <= float(hard_error_q) <= 1.0:
            raise ValueError("ECSI hard-error quantile must be in [0, 1]")
        if int(calibration_hidden) <= 0:
            raise ValueError("ECSI calibration hidden channels must be positive")
        if float(hard_gate_margin) < 0.0:
            raise ValueError("ECSI hard gate margin must be non-negative")
        self.error_mode = error_mode
        self.update_mode = update_mode
        self.hard_error_q = float(hard_error_q)
        self.hard_gate_margin = float(hard_gate_margin)
        self.error_estimator = StructuredErrorEstimator(
            channels,
            hidden_channels,
            error_groups,
            error_mode=error_mode,
        )
        self.competition = PairwiseCompetitionNetwork(
            5 * channels + error_groups + 2,
            hidden_channels,
            channels,
            kernel_size,
            tuple(dilations),
        )
        nn.init.zeros_(self.competition.output_projection.weight)
        if self.competition.output_projection.bias is not None:
            nn.init.zeros_(self.competition.output_projection.bias)
        self.calibrated_update = (
            ResidualCalibratedUpdate(
                channels,
                error_groups=error_groups,
                hidden_channels=calibration_hidden,
            )
            if update_mode == "residual_calibrated"
            else None
        )
        raw = _bounded_raw_from_value(
            float(update_scale_init),
            float(update_scale_min),
            float(update_scale_max),
        )
        self.update_scale_min = float(update_scale_min)
        self.update_scale_max = float(update_scale_max)
        self.raw_update_scale = nn.Parameter(torch.tensor(raw))
        self.consistency_lambda = float(consistency_lambda)
        self.ablation = ablation

    def update_scale(self):
        scale = torch.sigmoid(self.raw_update_scale.double())
        bounded = self.update_scale_min + (
            self.update_scale_max - self.update_scale_min
        ) * scale
        return bounded.clamp(self.update_scale_min, self.update_scale_max)

    def forward(
        self,
        mixture,
        states,
        probabilities,
        final_iteration=False,
        return_diagnostics=False,
        return_full_maps=False,
        consistency_lambda=None,
        competition_override=None,
    ):
        batch, speakers, channels, time = states.shape
        error, info = self.error_estimator(mixture, states, probabilities)
        conditioned_error = torch.full_like(error, 0.5) if self.ablation == "no_error_map" else error
        competition_disabled = (
            self.ablation == "no_competition"
            if competition_override is None
            else not bool(competition_override)
        )
        error_loss = states.new_zeros(())
        messages = []
        for i in range(speakers):
            pair_messages = []
            for j in range(speakers):
                if i == j:
                    continue
                sj = states[:, j]
                difference = states[:, i] - sj
                product = states[:, i] * sj
                if competition_disabled:
                    sj = torch.zeros_like(sj); difference = torch.zeros_like(difference); product = torch.zeros_like(product)
                pair_input = torch.cat(
                    (states[:, i], sj, difference, product, info["residual"], conditioned_error[:, i], info["entropy"], info["leakage"][:, i]),
                    dim=1,
                )
                pair_messages.append(self.competition(pair_input))
            messages.append(torch.stack(pair_messages, dim=1).mean(dim=1))
        raw_update = torch.stack(messages, dim=1)
        if self.update_mode == "residual_calibrated":
            calibrated_updates = []
            update_gates = []
            interaction_features = []
            for i in range(speakers):
                interaction = (
                    torch.zeros_like(raw_update[:, i])
                    if competition_disabled
                    else raw_update[:, i]
                )
                calibrated_delta, update_gate = self.calibrated_update(
                    states[:, i],
                    interaction,
                    conditioned_error[:, i],
                    info["residual"],
                    info["entropy"],
                    info["leakage"][:, i],
                    self.update_scale(),
                )
                interaction_features.append(interaction)
                calibrated_updates.append(calibrated_delta)
                update_gates.append(update_gate)
            update = torch.stack(calibrated_updates, dim=1)
            update_gate = torch.stack(update_gates, dim=1)
            interaction_feature = torch.stack(interaction_features, dim=1)
        else:
            update = self.update_scale().to(raw_update.dtype) * torch.tanh(raw_update)
            update_gate = None
            interaction_feature = raw_update

        raw_next = states + update
        pre_residual = mixture - raw_next.sum(dim=1)
        effective_lambda = (
            self.consistency_lambda
            if consistency_lambda is None
            else float(consistency_lambda)
        )
        if self.ablation == "no_consistency":
            effective_lambda = 0.0
            next_states = raw_next
        else:
            weights = probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-8)
            next_states = raw_next + effective_lambda * weights * pre_residual[:, None]
        post_residual = mixture - next_states.sum(dim=1)
        if not return_diagnostics:
            return next_states
        if update_gate is None:
            update_gate = torch.zeros_like(update)
        error_region = conditioned_error.float().mean(dim=2, keepdim=True)
        if self.ablation == "no_error_map":
            hard_mask = torch.zeros_like(error_region, dtype=torch.bool)
            easy_mask = torch.ones_like(error_region, dtype=torch.bool)
        else:
            hard_mask, easy_mask = _quantile_region_masks(
                error_region, self.hard_error_q
            )
        if self.update_mode == "residual_calibrated":
            absolute_update = update.float().abs()
            gate_float = update_gate.float()
            update_budget_loss = absolute_update.mean()
            low_error_identity_loss = _masked_mean(absolute_update, easy_mask)
            hard_update_mean = _masked_mean(absolute_update, hard_mask)
            easy_update_mean = _masked_mean(absolute_update, easy_mask)
            hard_gate_mean = _masked_mean(gate_float, hard_mask)
            easy_gate_mean = _masked_mean(gate_float, easy_mask)
            if self.ablation == "no_error_map":
                hard_error_activation_reward = update.sum() * 0.0
                hard_gate_margin_loss = update.sum() * 0.0
            else:
                hard_error_activation_reward = -hard_update_mean
                hard_gate_margin_loss = F.relu(
                    update.new_tensor(self.hard_gate_margin)
                    - (hard_gate_mean - easy_gate_mean)
                )
        else:
            zero = update.sum() * 0.0
            update_budget_loss = zero
            low_error_identity_loss = zero
            hard_update_mean = zero
            easy_update_mean = zero
            hard_gate_mean = zero
            easy_gate_mean = zero
            hard_error_activation_reward = zero
            hard_gate_margin_loss = zero
        eps = 1e-8
        state_norm = states.float().pow(2).mean().sqrt().clamp_min(eps)
        diagnostics = {
            "update_ratio": (update.float().pow(2).mean().sqrt() / state_norm).detach(),
            "identity_update_max_abs": update.float().abs().max().detach(),
            "identity_update_mean_abs": update.float().abs().mean().detach(),
            "effective_consistency_lambda": states.new_tensor(
                effective_lambda, dtype=torch.float32
            ).detach(),
            "residual_ratio_before": (pre_residual.float().pow(2).mean().sqrt() / mixture.float().pow(2).mean().sqrt().clamp_min(eps)).detach(),
            "residual_ratio_after": (post_residual.float().pow(2).mean().sqrt() / mixture.float().pow(2).mean().sqrt().clamp_min(eps)).detach(),
            "error_mean": error.float().mean().detach(),
            "error_std": error.float().std(unbiased=False).detach(),
            "error_p10": torch.quantile(error.float(), 0.1).detach(),
            "error_p90": torch.quantile(error.float(), 0.9).detach(),
            "analytic_error_mean": info["analytic_error"].float().mean().detach(),
            "analytic_error_std": info["analytic_error"].float().std(unbiased=False).detach(),
            "learned_error_residual_mean": info["learned_error_residual"].float().mean().detach(),
            "learned_error_residual_std": info["learned_error_residual"].float().std(unbiased=False).detach(),
            "residual_error_weight": info["residual_error_weight"].detach(),
            "entropy_error_weight": info["entropy_error_weight"].detach(),
            "leakage_error_weight": info["leakage_error_weight"].detach(),
            "ecsi_update_scale": self.update_scale().detach(),
            "ecsi_error_loss": error_loss.detach(),
            "_ecsi_error_loss_for_backward": error_loss,
            "hard_error_fraction": hard_mask.float().mean().detach(),
            "update_gate_mean": update_gate.float().mean().detach(),
            "update_gate_hard_mean": hard_gate_mean.detach(),
            "update_gate_easy_mean": easy_gate_mean.detach(),
            "update_gate_hard_minus_easy": (
                hard_gate_mean - easy_gate_mean
            ).detach(),
            "delta_abs_mean": update.float().abs().mean().detach(),
            "delta_abs_hard_mean": hard_update_mean.detach(),
            "delta_abs_easy_mean": easy_update_mean.detach(),
            "delta_abs_hard_minus_easy": (
                hard_update_mean - easy_update_mean
            ).detach(),
            "update_budget_loss": update_budget_loss.detach(),
            "low_error_identity_loss": low_error_identity_loss.detach(),
            "hard_error_activation_reward": hard_error_activation_reward.detach(),
            "hard_gate_margin_loss": hard_gate_margin_loss.detach(),
            "_update_budget_loss_for_backward": update_budget_loss,
            "_low_error_identity_loss_for_backward": low_error_identity_loss,
            "_hard_error_activation_reward_for_backward": hard_error_activation_reward,
            "_hard_gate_margin_loss_for_backward": hard_gate_margin_loss,
            "_update_gate_map_for_backward": update_gate,
            "_update_map_for_backward": update,
            "_states_after_update": raw_next,
            "leakage_mean": info["leakage"].float().mean().detach(),
            "entropy_mean": info["entropy"].float().mean().detach(),
            "final_consistency_error": post_residual.float().abs().max().detach(),
            "source_latent_negative_fraction": (next_states < 0).float().mean().detach(),
            "finite": torch.isfinite(next_states).all().detach(),
        }
        if return_full_maps:
            diagnostics.update(
                {
                    "error_map": error.detach(),
                    "conditioned_error_map": conditioned_error.detach(),
                    "analytic_error_map": info["analytic_error"].detach(),
                    "learned_error_residual_map": info["learned_error_residual"].detach(),
                    "residual_energy": info["residual_energy"].detach(),
                    "entropy": info["entropy"].detach(),
                    "leakage": info["leakage"].detach(),
                    "update_map": update.detach(),
                    "update_gate_map": update_gate.detach(),
                    "cross_speaker_feature_map": interaction_feature.detach(),
                    "hard_error_mask": hard_mask.detach(),
                    "easy_error_mask": easy_mask.detach(),
                }
            )
        return next_states, diagnostics


class ECSITasNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.backbone != "dprnn" or config.num_blocks != 3:
            raise ValueError("ECSI requires a three-block DPRNN trunk")
        self.config = config
        self.encoder = nn.Sequential(nn.Conv1d(1, config.coarse_channels, config.coarse_kernel_size, stride=config.coarse_stride, bias=False), nn.ReLU())
        self.separator = DualPathSeparator(config.backbone, config.coarse_channels, config.num_speakers, config.chunk_size, config.bottleneck_channels, config.hidden_channels, config.num_blocks, config.nhead, checkpoint_blocks=config.checkpoint_blocks)
        dilations = tuple(int(value) for value in config.ecsi_dilations.split(",") if value)
        self.ecsi_block = ECSIBlock(
            config.coarse_channels,
            config.ecsi_hidden_channels,
            config.ecsi_kernel_size,
            dilations,
            config.ecsi_error_groups,
            config.ecsi_consistency_lambda,
            config.ecsi_ablation,
            config.ecsi_update_scale_min,
            config.ecsi_update_scale_max,
            config.ecsi_update_scale_init,
            config.ecsi_error_mode,
            config.ecsi_update_mode,
            config.ecsi_hard_error_q,
            config.ecsi_calibration_hidden,
            config.ecsi_hard_gate_margin,
        )
        self.decoder = nn.ConvTranspose1d(config.coarse_channels, 1, config.coarse_kernel_size, stride=config.coarse_stride, bias=False)
        self.num_executions = int(config.ecsi_num_repeats) + 1
        self.bypass = bool(config.ecsi_bypass)
        self.target_consistency_lambda = float(
            config.ecsi_final_consistency_lambda
        )
        self.effective_consistency_lambda = self.target_consistency_lambda

    def parameter_breakdown(self):
        trunk = sum(p.numel() for module in (self.encoder, self.separator, self.decoder) for p in module.parameters())
        ecsi_total = sum(p.numel() for p in self.ecsi_block.parameters())
        ecsi = sum(
            p.numel() for p in self.ecsi_block.parameters() if p.requires_grad
        )
        return {
            "trunk": trunk,
            "ecsi": ecsi,
            "ecsi_total": ecsi_total,
            "total": trunk + ecsi_total,
        }

    def set_consistency_lambda(self, value):
        value = float(value)
        if value < 0.0 or value > 1.0:
            raise ValueError("ECSI consistency lambda must be in [0, 1]")
        self.effective_consistency_lambda = value

    def set_trunk_trainable(self, trainable):
        for module in (self.encoder, self.separator, self.decoder):
            for parameter in module.parameters():
                parameter.requires_grad_(bool(trainable))

    def _decode(self, states, original_len):
        batch, speakers, channels, time = states.shape
        waveform = self.decoder(states.reshape(batch * speakers, channels, time))
        return match_length(
            waveform.view(batch, speakers, -1),
            original_len,
        )

    def forward_from_ecsi_cache(
        self,
        cache,
        competition_override=None,
        consistency_lambda=None,
    ):
        """Run only ECSI iterations and decoding from an existing trunk cache."""
        encoded, base_states, probabilities, original_len = cache
        states = base_states
        effective_lambda = (
            self.effective_consistency_lambda
            if consistency_lambda is None
            else float(consistency_lambda)
        )
        for index in range(self.num_executions):
            states = self.ecsi_block(
                encoded,
                states,
                probabilities,
                final_iteration=index == self.num_executions - 1,
                return_diagnostics=False,
                consistency_lambda=effective_lambda,
                competition_override=competition_override,
            )
        return self._decode(states, original_len)

    def forward(
        self,
        mixture,
        return_diagnostics=False,
        return_intermediate_waveforms=False,
        return_full_maps=False,
        return_stage_waveforms=False,
        bypass=None,
        consistency_lambda=None,
        competition_override=None,
        return_ecsi_cache=False,
    ):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        encoded = self.encoder(mixture)
        chunks, framed_len, feature_len = self.separator.encode_and_run_unique_blocks(encoded)
        continuous = self.separator.features_from_chunks(chunks, framed_len, feature_len)
        logits = self.separator.mask[0](self.separator.prelu(continuous))
        logits = logits.view(encoded.size(0), self.config.num_speakers, self.config.coarse_channels, encoded.size(-1))
        masks = F.relu(logits)
        base_states = masks * encoded[:, None]
        use_bypass = self.bypass if bypass is None else bool(bypass)
        if use_bypass:
            base_waveform = self._decode(base_states, original_len)
            if not return_diagnostics:
                return base_waveform
            return {
                "final": base_waveform,
                "before_ecsi": base_waveform,
                "after_update": base_waveform,
                "after_consistency": base_waveform,
                "diagnostics": [],
                "error_loss": base_waveform.new_zeros(()),
                "update_budget_loss": base_waveform.new_zeros(()),
                "low_error_identity_loss": base_waveform.new_zeros(()),
                "hard_error_activation_reward": base_waveform.new_zeros(()),
                "hard_gate_margin_loss": base_waveform.new_zeros(()),
                "iteration_waveforms": [],
                "final_states": base_states.detach(),
                "probabilities": None,
                "bypass": True,
                "_ecsi_cache": None,
            }

        probabilities = torch.softmax(logits.float(), dim=1).to(encoded.dtype)
        states = base_states
        iteration_diagnostics = []
        iteration_states = []
        error_losses = []
        update_budget_losses = []
        low_error_identity_losses = []
        hard_error_activation_rewards = []
        hard_gate_margin_losses = []
        final_after_update = base_states
        effective_lambda = (
            self.effective_consistency_lambda
            if consistency_lambda is None
            else float(consistency_lambda)
        )
        for index in range(self.num_executions):
            final_iteration = index == self.num_executions - 1
            if return_diagnostics:
                states, diagnostics = self.ecsi_block(
                    encoded,
                    states,
                    probabilities,
                    final_iteration=final_iteration,
                    return_diagnostics=True,
                    return_full_maps=return_full_maps,
                    consistency_lambda=effective_lambda,
                    competition_override=competition_override,
                )
                final_after_update = diagnostics["_states_after_update"]
                iteration_diagnostics.append(diagnostics)
                error_losses.append(diagnostics["_ecsi_error_loss_for_backward"])
                update_budget_losses.append(
                    diagnostics["_update_budget_loss_for_backward"]
                )
                low_error_identity_losses.append(
                    diagnostics["_low_error_identity_loss_for_backward"]
                )
                hard_error_activation_rewards.append(
                    diagnostics["_hard_error_activation_reward_for_backward"]
                )
                hard_gate_margin_losses.append(
                    diagnostics["_hard_gate_margin_loss_for_backward"]
                )
                iteration_states.append(states)
            else:
                states = self.ecsi_block(
                    encoded,
                    states,
                    probabilities,
                    final_iteration=final_iteration,
                    return_diagnostics=False,
                    consistency_lambda=effective_lambda,
                    competition_override=competition_override,
                )
        waveform = self._decode(states, original_len)
        if not return_diagnostics:
            return waveform
        iteration_waveforms = []
        if return_intermediate_waveforms:
            for item in iteration_states:
                decoded = self.decoder(item.reshape(-1, item.size(2), item.size(3)))
                iteration_waveforms.append(
                    match_length(decoded.view(encoded.size(0), self.config.num_speakers, -1), original_len)
                )
        before_waveform = None
        after_update_waveform = None
        if return_stage_waveforms:
            before_waveform = self._decode(base_states, original_len)
            after_update_waveform = self._decode(final_after_update, original_len)
        return {
            "final": waveform,
            "before_ecsi": before_waveform,
            "after_update": after_update_waveform,
            "after_consistency": waveform,
            "diagnostics": iteration_diagnostics,
            "error_loss": (
                torch.stack(error_losses).mean() if error_losses else waveform.new_zeros(())
            ),
            "update_budget_loss": (
                torch.stack(update_budget_losses).mean()
                if update_budget_losses
                else waveform.new_zeros(())
            ),
            "low_error_identity_loss": (
                torch.stack(low_error_identity_losses).mean()
                if low_error_identity_losses
                else waveform.new_zeros(())
            ),
            "hard_error_activation_reward": (
                torch.stack(hard_error_activation_rewards).mean()
                if hard_error_activation_rewards
                else waveform.new_zeros(())
            ),
            "hard_gate_margin_loss": (
                torch.stack(hard_gate_margin_losses).mean()
                if hard_gate_margin_losses
                else waveform.new_zeros(())
            ),
            "iteration_waveforms": iteration_waveforms,
            "final_states": states.detach(),
            "probabilities": probabilities.detach(),
            "bypass": False,
            "_ecsi_cache": (
                (encoded, base_states, probabilities, original_len)
                if return_ecsi_cache
                else None
            ),
        }
