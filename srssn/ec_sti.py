import torch
from torch import nn
from torch.nn import functional as F

from .losses import pit_si_snr_score
from .model import TasNetBaseline


class StateConditionedRepeatGate(nn.Module):
    """Shared condition encoder with independent alpha and gain heads."""

    def __init__(self, hidden_channels=16, alpha_range=0.5, detach_input=True):
        super().__init__()
        if hidden_channels < 1:
            raise ValueError("ec_sti_gate_hidden must be >= 1")
        if alpha_range < 0:
            raise ValueError("ec_sti_alpha_range must be non-negative")
        self.alpha_range = float(alpha_range)
        self.detach_input = bool(detach_input)
        self.condition_encoder = nn.Sequential(nn.Linear(7, hidden_channels), nn.SiLU())
        self.alpha_head = nn.Linear(hidden_channels, 1)
        self.gain_head = nn.Linear(hidden_channels, 1)
        nn.init.zeros_(self.alpha_head.weight)
        nn.init.zeros_(self.alpha_head.bias)
        nn.init.zeros_(self.gain_head.weight)
        nn.init.zeros_(self.gain_head.bias)

    @staticmethod
    def state_features(
        state,
        previous_state,
        mixture_state,
        repeat_index,
        total_repeats,
        eps=1e-6,
    ):
        dims = tuple(range(1, state.ndim))
        rms = state.pow(2).mean(dim=dims).sqrt().clamp_min(eps)
        std_ratio = state.std(dim=dims, unbiased=False) / rms
        delta = state - previous_state
        delta_rms_ratio = delta.pow(2).mean(dim=dims).sqrt() / rms
        delta_abs_ratio = delta.abs().mean(dim=dims) / rms
        mixture_rms = mixture_state.pow(2).mean(dim=dims).sqrt()
        correlation = (state * previous_state).mean(dim=dims) / (
            state.pow(2).mean(dim=dims).sqrt()
            * previous_state.pow(2).mean(dim=dims).sqrt()
            + eps
        )
        repeat_fraction = torch.full_like(
            rms, float(repeat_index) / float(total_repeats)
        )
        return torch.stack(
            (
                rms,
                std_ratio,
                delta_rms_ratio,
                delta_abs_ratio,
                mixture_rms,
                correlation,
                repeat_fraction,
            ),
            dim=-1,
        )

    def forward(
        self,
        state,
        previous_state,
        mixture_state,
        repeat_index,
        total_repeats,
    ):
        features = self.state_features(
            state,
            previous_state,
            mixture_state,
            repeat_index,
            total_repeats,
        )
        if self.detach_input:
            features = features.detach()
        embedding = self.condition_encoder(features)
        alpha = 1.0 + self.alpha_range * torch.tanh(
            self.alpha_head(embedding).squeeze(-1)
        )
        predicted_gain = self.gain_head(embedding).squeeze(-1)
        return alpha, predicted_gain


def per_sample_repeat_gain(before, after, target):
    """Detached permutation-invariant SI-SNR gain for every batch item."""
    with torch.no_grad():
        detached_target = target.detach().float()
        before_score = pit_si_snr_score(before.detach().float(), detached_target)
        after_score = pit_si_snr_score(after.detach().float(), detached_target)
        return (after_score - before_score).detach()


def ec_sti_gain_prediction_loss(output, beta=0.1):
    required = (
        "gain_target_repeat1",
        "gain_target_repeat2",
        "predicted_gain_repeat1",
        "predicted_gain_repeat2",
    )
    missing = [key for key in required if key not in output]
    if missing:
        raise ValueError(f"EC-STI gain targets are missing: {missing}")
    losses = [
        F.smooth_l1_loss(
            output[f"predicted_gain_repeat{index}"],
            output[f"gain_target_repeat{index}"],
            beta=beta,
        )
        for index in (1, 2)
    ]
    return sum(losses) / len(losses)


class ECSTITasNet(TasNetBaseline):
    """Error-aware conditional shared-tail iteration with no extra DPRNN block."""

    def __init__(self, config):
        if config.backbone != "dprnn" or int(config.num_blocks) != 4:
            raise ValueError("EC-STI requires four unique DPRNN blocks")
        if int(config.sti_num_repeats) != 2:
            raise ValueError("EC-STI requires exactly two shared-tail repeats")
        if config.ec_sti_conditioning not in {"fixed", "state", "state_error"}:
            raise ValueError("Unknown EC-STI conditioning mode")
        super().__init__(config)
        self.separator.repeat_last_block = 0
        self.ec_sti_gate = StateConditionedRepeatGate(
            hidden_channels=config.ec_sti_gate_hidden,
            alpha_range=config.ec_sti_alpha_range,
            detach_input=config.ec_sti_gate_detach_input,
        )
        self.conditioning = config.ec_sti_conditioning
        self.total_repeats = 2

    def gate_parameters(self):
        return self.ec_sti_gate.parameters()

    def parameter_breakdown(self, trainable_only=False):
        modules = {
            "condition": self.ec_sti_gate.condition_encoder,
            "alpha": self.ec_sti_gate.alpha_head,
            "gain": self.ec_sti_gate.gain_head,
        }
        return {
            key: sum(
                parameter.numel()
                for parameter in module.parameters()
                if not trainable_only or parameter.requires_grad
            )
            for key, module in modules.items()
        }

    def set_training_phase(self, phase):
        if phase not in {"gate_only", "joint"}:
            raise ValueError("EC-STI phase must be gate_only or joint")
        gate_ids = {id(parameter) for parameter in self.ec_sti_gate.parameters()}
        for parameter in self.parameters():
            parameter.requires_grad_(phase == "joint" or id(parameter) in gate_ids)
        if self.conditioning != "state_error":
            for parameter in self.ec_sti_gate.gain_head.parameters():
                parameter.requires_grad_(False)
        if self.conditioning == "fixed":
            for parameter in self.ec_sti_gate.parameters():
                parameter.requires_grad_(False)

    def forward(
        self,
        mixture,
        return_ec_sti_stats=False,
        return_intermediates=False,
        target=None,
        compute_gain_targets=False,
    ):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        features = self.encoder(mixture)
        chunks, previous, mixture_chunks, framed_len, feature_len = (
            self.separator.encode_and_run_unique_blocks_with_pre_tail(features)
        )
        context = {
            "features": features,
            "framed_len": framed_len,
            "feature_len": feature_len,
            "original_len": original_len,
        }
        sti0_chunks = chunks
        alphas, predictions, update_ratios, repeat_chunks = [], [], [], []
        for repeat_index in range(1, self.total_repeats + 1):
            if self.conditioning == "fixed":
                alpha = chunks.new_ones(chunks.size(0))
                predicted_gain = chunks.new_full((chunks.size(0),), float("nan"))
            else:
                alpha, predicted_gain = self.ec_sti_gate(
                    chunks,
                    previous,
                    mixture_chunks,
                    repeat_index,
                    self.total_repeats,
                )
            candidate = self.separator._run_block(
                self.separator.blocks[self.separator.shared_block_index], chunks
            )
            alpha_view = alpha.view(alpha.size(0), *([1] * (chunks.ndim - 1)))
            update = alpha_view * (candidate - chunks)
            dims = tuple(range(1, chunks.ndim))
            update_ratio = update.pow(2).mean(dim=dims).sqrt() / (
                chunks.pow(2).mean(dim=dims).sqrt().clamp_min(1e-6)
            )
            next_chunks = chunks + update
            previous, chunks = chunks, next_chunks
            alphas.append(alpha)
            predictions.append(predicted_gain)
            update_ratios.append(update_ratio)
            repeat_chunks.append(chunks)

        final = self.decode_from_chunks(context, chunks)
        need_intermediate_decode = return_intermediates or compute_gain_targets
        if not return_ec_sti_stats and not need_intermediate_decode:
            return final
        output = {
            "final": final,
            "alpha_repeat1": alphas[0],
            "alpha_repeat2": alphas[1],
            "predicted_gain_repeat1": predictions[0],
            "predicted_gain_repeat2": predictions[1],
            "state_update_ratio_repeat1": update_ratios[0],
            "state_update_ratio_repeat2": update_ratios[1],
        }
        if need_intermediate_decode:
            sti0 = self.decode_from_chunks(context, sti0_chunks)
            repeat1 = self.decode_from_chunks(context, repeat_chunks[0])
            output.update({"sti0": sti0, "repeat1": repeat1, "repeat2": final})
            if compute_gain_targets:
                if target is None:
                    raise ValueError("target is required when compute_gain_targets=True")
                output["gain_target_repeat1"] = per_sample_repeat_gain(
                    sti0, repeat1, target
                )
                output["gain_target_repeat2"] = per_sample_repeat_gain(
                    repeat1, final, target
                )
        return output
