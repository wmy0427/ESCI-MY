import argparse
import os

from pathlib import Path

import torch

from srssn.branch_multiexit import BranchMultiExitTasNet
from srssn.easr import EASRSeparator
from srssn.local_refiner import LocalSparseRefinerTasNet
from srssn.ec_sti import ECSTITasNet
from srssn.ecsi import ECSITasNet
from srssn import (
    ModelConfig,
    MultiExitTasNet,
    SRSSN,
    SRSSNECSI,
    SRSSNLite,
    SimpleTwoStage,
    TasNetBaseline,
)


LITE_MODEL_VARIANTS = {
    "lite1": {
        "fge_scales": "4",
        "use_gate": False,
        "detach_coarse": False,
        "use_orthogonal_residual": False,
        "lite_refiner_type": "fge",
    },
    "lite2": {
        "fge_scales": "2,4",
        "use_gate": False,
        "detach_coarse": False,
        "use_orthogonal_residual": False,
        "lite_refiner_type": "fge",
    },
    "litegate": {
        "fge_scales": "2,4,8",
        "use_gate": True,
        "detach_coarse": False,
        "use_orthogonal_residual": False,
        "lite_refiner_type": "fge",
    },
    "litegate_detach": {
        "fge_scales": "2,4,8",
        "use_gate": True,
        "detach_coarse": True,
        "use_orthogonal_residual": False,
        "lite_refiner_type": "fge",
    },
    "litegate_ogrr": {
        "fge_scales": "2,4,8",
        "use_gate": True,
        "detach_coarse": False,
        "use_orthogonal_residual": True,
        "lite_refiner_type": "fge",
    },
    "ogrr": {
        "fge_scales": "2,4,8",
        "use_gate": True,
        "detach_coarse": False,
        "use_orthogonal_residual": True,
        "lite_refiner_type": "fge",
    },
    "ogrr_detach": {
        "fge_scales": "2,4,8",
        "use_gate": True,
        "detach_coarse": True,
        "use_orthogonal_residual": True,
        "lite_refiner_type": "fge",
    },
    "litetcn": {
        "fge_scales": "4",
        "use_gate": False,
        "detach_coarse": False,
        "use_orthogonal_residual": False,
        "lite_refiner_type": "temporal",
    },
    "litetcn_detach": {
        "fge_scales": "4",
        "use_gate": False,
        "detach_coarse": True,
        "use_orthogonal_residual": False,
        "lite_refiner_type": "temporal",
    },
}

MODEL_CHOICES = [
    "baseline",
    "sti",
    "ec_sti",
    "ecsi",
    "multiexit",
    "branch_multiexit",
    "easr",
    "twostage",
    "srssn",
    "srssn_ecsi",
    "srssn_lite",
    "local_sparse_refiner",
    *LITE_MODEL_VARIANTS,
]


STI_SUPPORTED_REPEATS = {0, 1, 2}


def get_sti_profile(num_repeats: int) -> str:
    if num_repeats == 0:
        return "baseline"
    if num_repeats == 1:
        return "balanced"
    if num_repeats == 2:
        return "accuracy"
    raise ValueError(
        "STI currently supports repeats in {0, 1, 2}. "
        "Repeat-3 is intentionally disabled because STI-2 already shows "
        "diminishing quality gain and near-deep-model latency."
    )


def sti_display_name(config: ModelConfig) -> str:
    repeats = int(config.sti_num_repeats)
    profile = get_sti_profile(repeats)
    if repeats == 0:
        return "STI-0 / baseline"
    if repeats == 1:
        return "STI-1 / balanced"
    return "STI-2 / accuracy"


def configure_sti_config(config: ModelConfig, repeats: int):
    repeats = int(repeats)
    profile = get_sti_profile(repeats)
    config.sti_num_repeats = repeats
    config.sti_profile = profile
    config.model_kind = "sti"
    config.num_blocks = 4
    config.baseline_repeat_last_block = repeats
    config.unique_dprnn_blocks = 4
    config.total_dprnn_executions = 4 + repeats
    if not 0 <= int(config.sti_shared_block_index) <= 3:
        raise ValueError("sti_shared_block_index must be one of 0, 1, 2, 3")
    return config


def configure_ec_sti_config(config: ModelConfig):
    config.model_kind = "ec_sti"
    config.num_blocks = 4
    config.sti_num_repeats = 2
    config.sti_profile = "error_conditioned"
    config.baseline_repeat_last_block = 0
    config.unique_dprnn_blocks = 4
    config.total_dprnn_executions = 6
    if not 0 <= int(config.sti_shared_block_index) <= 3:
        raise ValueError("sti_shared_block_index must be one of 0, 1, 2, 3")
    return config


def resolve_device(device: str):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this Python environment. "
            "Your GPU exists, but this PyTorch installation does not have CUDA support."
        )
    resolved = torch.device(device)
    if resolved.type == "cuda":
        print(f"Using device: {resolved} ({torch.cuda.get_device_name(resolved)})")
    else:
        print(f"Using device: {resolved}")
    return resolved


def tiny_config(backbone="dprnn", num_speakers=2):
    return ModelConfig(
        num_speakers=num_speakers,
        backbone=backbone,
        coarse_channels=32,
        refine_channels=32,
        refine_groups=4,
        chunk_size=20,
        bottleneck_channels=16,
        hidden_channels=16,
        num_blocks=1,
        nhead=4,
    )


def build_model(kind: str, config: ModelConfig):
    if kind in LITE_MODEL_VARIANTS:
        apply_lite_variant(kind, config)
        return SRSSNLite(config)
    if kind == "baseline":
        return TasNetBaseline(config)
    if kind == "sti":
        configure_sti_config(config, config.sti_num_repeats)
        return TasNetBaseline(config)
    if kind == "ec_sti":
        configure_ec_sti_config(config)
        return ECSTITasNet(config)
    if kind == "ecsi":
        return ECSITasNet(config)
    if kind == "multiexit":
        return MultiExitTasNet(config)
    if kind == "branch_multiexit":
        return BranchMultiExitTasNet(config)
    if kind == "easr":
        return EASRSeparator(config)
    if kind == "twostage":
        return SimpleTwoStage(config)
    if kind == "srssn":
        return SRSSN(config)
    if kind == "srssn_ecsi":
        return SRSSNECSI(config)
    if kind == "srssn_lite":
        return SRSSNLite(config)
    if kind == "local_sparse_refiner":
        return LocalSparseRefinerTasNet(config)
    raise ValueError(f"model must be one of: {', '.join(MODEL_CHOICES)}")


def apply_lite_variant(kind: str, config: ModelConfig):
    variant = LITE_MODEL_VARIANTS[kind]
    config.fge_scales = variant["fge_scales"]
    config.lite_scales = variant["fge_scales"]
    config.use_gate = variant["use_gate"]
    config.detach_coarse = variant["detach_coarse"]
    config.detach_refine = variant["detach_coarse"]
    config.use_orthogonal_residual = variant["use_orthogonal_residual"]
    config.lite_refiner_type = variant["lite_refiner_type"]


def is_two_stage_model(kind: str):
    return kind in {
        "multiexit",
        "branch_multiexit",
        "easr",
        "twostage",
        "srssn",
        "srssn_ecsi",
        "srssn_lite",
        "local_sparse_refiner",
        *LITE_MODEL_VARIANTS,
    }


def is_lite_model(kind: str):
    return kind in {"srssn_lite", *LITE_MODEL_VARIANTS}


def make_optimizer(model, lr: float, coarse_lr=None, weight_decay: float = 1e-5):
    coarse_lr = lr if coarse_lr is None else coarse_lr
    coarse_modules = ["coarse_encoder", "coarse_separator", "coarse_decoder"]
    coarse_param_ids = set()
    for name in coarse_modules:
        module = getattr(model, name, None)
        if module is None:
            continue
        coarse_param_ids.update(id(parameter) for parameter in module.parameters())

    coarse_params = []
    other_params = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in coarse_param_ids:
            coarse_params.append(parameter)
        else:
            other_params.append(parameter)

    param_groups = []
    if coarse_params:
        param_groups.append({"params": coarse_params, "lr": coarse_lr, "name": "coarse"})
    if other_params:
        param_groups.append({"params": other_params, "lr": lr, "name": "refine"})
    optimizer = torch.optim.Adam(param_groups, weight_decay=weight_decay)
    return optimizer, {
        "coarse": sum(parameter.numel() for parameter in coarse_params),
        "refine": sum(parameter.numel() for parameter in other_params),
        "coarse_lr": coarse_lr,
        "lr": lr,
    }


def make_ec_sti_optimizer(model, lr, gate_lr, weight_decay=1e-5):
    gate_ids = {id(parameter) for parameter in model.ec_sti_gate.parameters()}
    gate_params = []
    non_gate_params = []
    for parameter in model.parameters():
        (gate_params if id(parameter) in gate_ids else non_gate_params).append(parameter)
    optimizer = torch.optim.Adam(
        [
            {"params": non_gate_params, "lr": lr, "name": "backbone"},
            {"params": gate_params, "lr": gate_lr, "name": "ec_sti_gate"},
        ],
        weight_decay=weight_decay,
    )
    return optimizer, {
        "non_gate": sum(parameter.numel() for parameter in non_gate_params),
        "gate": sum(parameter.numel() for parameter in gate_params),
        "lr": lr,
        "gate_lr": gate_lr,
    }


def make_ecsi_optimizer(model, trunk_lr, ecsi_lr, weight_decay=1e-5):
    if not hasattr(model, "ecsi_block"):
        raise ValueError("make_ecsi_optimizer requires a model.ecsi_block module")
    ecsi_param_ids = {
        id(parameter)
        for parameter in model.ecsi_block.parameters()
        if parameter.requires_grad
    }
    ecsi_params = []
    trunk_params = []
    seen = set()
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        parameter_id = id(parameter)
        if parameter_id in seen:
            raise RuntimeError("Duplicate trainable parameter encountered in ECSI model")
        seen.add(parameter_id)
        if parameter_id in ecsi_param_ids:
            ecsi_params.append(parameter)
        else:
            trunk_params.append(parameter)

    grouped = {id(parameter) for parameter in ecsi_params + trunk_params}
    all_trainable = {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
    overlap = {id(parameter) for parameter in ecsi_params} & {
        id(parameter) for parameter in trunk_params
    }
    if overlap or grouped != all_trainable:
        raise RuntimeError("ECSI optimizer grouping lost or duplicated parameters")
    if not trunk_params or not ecsi_params:
        raise RuntimeError(
            "ECSI optimizer requires non-empty trunk and ECSI parameter groups"
        )

    optimizer = torch.optim.Adam(
        [
            {"params": trunk_params, "lr": trunk_lr, "name": "ecsi_trunk"},
            {"params": ecsi_params, "lr": ecsi_lr, "name": "ecsi_module"},
        ],
        weight_decay=weight_decay,
    )
    return optimizer, {
        "trunk": sum(parameter.numel() for parameter in trunk_params),
        "ecsi": sum(parameter.numel() for parameter in ecsi_params),
        "trunk_lr": trunk_lr,
        "ecsi_lr": ecsi_lr,
    }


def make_srssn_ecsi_optimizer(
    model,
    lr,
    ecsi_lr,
    weight_decay=1e-5,
    refine_tail_param_names=None,
    refine_tail_lr=0.0,
    refine_tail_weight_decay=0.0,
):
    if not hasattr(model, "ecsi_block"):
        raise ValueError("make_srssn_ecsi_optimizer requires model.ecsi_block")
    ecsi_param_ids = {id(parameter) for parameter in model.ecsi_block.parameters()}
    refine_tail_param_names = set(refine_tail_param_names or [])
    srssn_params = []
    ecsi_params = []
    refine_tail_params = []
    for name, parameter in model.named_parameters():
        if id(parameter) in ecsi_param_ids:
            if parameter.requires_grad:
                ecsi_params.append(parameter)
        elif name in refine_tail_param_names:
            refine_tail_params.append(parameter)
        elif parameter.requires_grad:
            srssn_params.append(parameter)
        else:
            continue
    if not ecsi_params:
        raise RuntimeError("SRSSN-ECSI optimizer has no trainable ECSI parameters")
    param_groups = []
    if srssn_params:
        param_groups.append({"params": srssn_params, "lr": lr, "name": "srssn"})
    if refine_tail_params:
        param_groups.append(
            {
                "params": refine_tail_params,
                "lr": refine_tail_lr,
                "weight_decay": refine_tail_weight_decay,
                "name": "refine_tail",
            }
        )
    param_groups.append({"params": ecsi_params, "lr": ecsi_lr, "name": "ecsi"})
    optimizer = torch.optim.Adam(param_groups, weight_decay=weight_decay)
    breakdown = model.parameter_breakdown()
    return optimizer, {
        "srssn_params": breakdown["srssn"],
        "srssn_trainable": sum(parameter.numel() for parameter in srssn_params),
        "refine_tail_params": sum(parameter.numel() for parameter in refine_tail_params),
        "refine_tail_trainable": sum(
            parameter.numel() for parameter in refine_tail_params if parameter.requires_grad
        ),
        "ecsi_params": breakdown["ecsi"],
        "ecsi_trainable": sum(parameter.numel() for parameter in ecsi_params),
        "lr": lr,
        "ecsi_lr": ecsi_lr,
        "refine_tail_lr": refine_tail_lr,
    }


def make_srssn_tailft_optimizer(
    model,
    tail_param_names,
    tail_lr=0.0,
    tail_weight_decay=0.0,
):
    tail_param_names = set(tail_param_names or [])
    named = dict(model.named_parameters())
    tail_params = [named[name] for name in tail_param_names if name in named]
    if not tail_params:
        raise RuntimeError("SRSSN tailFT optimizer has no refine-tail parameters")
    optimizer = torch.optim.Adam(
        [
            {
                "params": tail_params,
                "lr": tail_lr,
                "weight_decay": tail_weight_decay,
                "name": "tailft",
            }
        ]
    )
    return optimizer, {
        "tailft_params": sum(parameter.numel() for parameter in tail_params),
        "tailft_trainable": sum(
            parameter.numel() for parameter in tail_params if parameter.requires_grad
        ),
        "tailft_lr": tail_lr,
    }


def model_config_from_args(args):
    config = ModelConfig(
        model_kind=args.model,
        sample_rate=args.sample_rate,
        num_speakers=args.num_speakers,
        backbone=args.backbone,
        coarse_channels=args.coarse_channels,
        coarse_kernel_size=args.coarse_kernel_size,
        coarse_stride=args.coarse_stride,
        refine_channels=args.refine_channels,
        refine_kernel_size=args.refine_kernel_size,
        refine_stride=args.refine_stride,
        refine_groups=args.refine_groups,
        chunk_size=args.chunk_size,
        bottleneck_channels=args.bottleneck_channels,
        lite_hidden_channels=args.lite_hidden_channels,
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        baseline_repeat_last_block=args.baseline_repeat_last_block,
        sti_shared_block_index=args.sti_shared_block_index,
        sti_num_repeats=0 if args.sti_num_repeats is None else args.sti_num_repeats,
        seed=getattr(args, "seed", 0),
        learning_rate=getattr(args, "lr", 0.0),
        multi_exit_block=args.multi_exit_block,
        early_adapter_channels=args.early_adapter_channels,
        branch_shared_blocks=args.branch_shared_blocks,
        nhead=args.nhead,
        checkpoint_blocks=args.checkpoint_blocks,
        detach_refine=args.detach_refine,
        detach_coarse=args.detach_coarse or args.detach_refine,
        fge_scales=args.fge_scales or args.lite_scales,
        use_gate=not args.disable_gate,
        lite_scales=args.lite_scales,
        lite_num_blocks=args.lite_num_blocks,
        lite_temporal_downsample=args.lite_temporal_downsample,
        lite_residual_scale=args.lite_residual_scale,
        lite_refine_domain=args.lite_refine_domain,
        latent_mask_limit=args.latent_mask_limit,
        latent_refiner_rule=args.latent_refiner_rule,
        latent_residual_mode=args.latent_residual_mode,
        latent_add_limit=args.latent_add_limit,
        scale_correct_final=args.scale_correct_final,
        debug_residual=args.debug_residual,
        debug_residual_batches=args.debug_residual_batches,
        use_orthogonal_residual=args.use_orthogonal_residual,
        orthogonal_residual_scale=args.orthogonal_residual_scale,
        lite_refiner_type=args.lite_refiner_type,
        temporal_channels=args.temporal_channels,
        temporal_downsample=args.temporal_downsample,
        temporal_blocks=args.temporal_blocks,
        temporal_kernel_size=args.temporal_kernel_size,
        temporal_dilations=args.temporal_dilations,
        easr_hidden_channels=args.easr_hidden_channels,
        easr_gate_hidden_channels=args.easr_gate_hidden_channels,
        easr_refiner_blocks=args.easr_refiner_blocks,
        easr_refiner_kernel_size=args.easr_refiner_kernel_size,
        easr_gate_chunk_frames=args.easr_gate_chunk_frames,
        easr_residual_limit=args.easr_residual_limit,
        easr_target_ratio=args.easr_target_ratio,
        easr_gate_label=args.easr_gate_label,
        easr_gate_loss_weight=args.easr_gate_loss_weight,
        easr_budget_loss_weight=args.easr_budget_loss_weight,
        easr_mix_loss_weight=args.easr_mix_loss_weight,
        easr_freeze_coarse_epochs=args.easr_freeze_coarse_epochs,
        easr_coarse_unfreeze_scope=args.easr_coarse_unfreeze_scope,
        debug_easr=args.debug_easr,
        debug_easr_batches=args.debug_easr_batches,
        refiner_window_ms=args.refiner_window_ms,
        refiner_hop_ratio=args.refiner_hop_ratio,
        refiner_context_ms=args.refiner_context_ms,
        refiner_hidden_channels=args.refiner_hidden_channels,
        refiner_num_blocks=args.refiner_num_blocks,
        refiner_kernel_size=args.refiner_kernel_size,
        refiner_dilations=args.refiner_dilations,
        refiner_norm=args.refiner_norm,
        refiner_execution=args.refiner_execution,
        refiner_budget=args.refiner_budget,
        ec_sti_gate_hidden=args.ec_sti_gate_hidden,
        ec_sti_gate_init_prob=args.ec_sti_gate_init_prob,
        ec_sti_gate_detach_input=args.ec_sti_gate_detach_input,
        ec_sti_conditioning=args.ec_sti_conditioning,
        ec_sti_alpha_range=args.ec_sti_alpha_range,
        ecsi_num_repeats=args.ecsi_num_repeats,
        ecsi_hidden_channels=args.ecsi_hidden_channels,
        ecsi_kernel_size=args.ecsi_kernel_size,
        ecsi_dilations=args.ecsi_dilations,
        ecsi_error_groups=args.ecsi_error_groups,
        ecsi_consistency_lambda=args.ecsi_consistency_lambda,
        ecsi_final_consistency_lambda=args.ecsi_final_consistency_lambda,
        ecsi_consistency_warmup_epochs=args.ecsi_consistency_warmup_epochs,
        ecsi_freeze_trunk_epochs=args.ecsi_freeze_trunk_epochs,
        ecsi_error_mode=args.ecsi_error_mode,
        ecsi_bypass=args.ecsi_bypass,
        ecsi_ablation=args.ecsi_ablation,
        ecsi_return_diagnostics=args.ecsi_return_diagnostics,
        ecsi_update_scale_min=args.ecsi_update_scale_min,
        ecsi_update_scale_max=args.ecsi_update_scale_max,
        ecsi_update_scale_init=args.ecsi_update_scale_init,
        ecsi_update_mode=args.ecsi_update_mode,
        ecsi_hard_error_q=args.ecsi_hard_error_q,
        ecsi_hard_loss_weight=args.ecsi_hard_loss_weight,
        ecsi_update_budget_weight=args.ecsi_update_budget_weight,
        ecsi_low_error_identity_weight=args.ecsi_low_error_identity_weight,
        ecsi_calibration_hidden=args.ecsi_calibration_hidden,
        ecsi_hard_gate_margin=args.ecsi_hard_gate_margin,
        ecsi_difficulty_chunk_frames=args.ecsi_difficulty_chunk_frames,
        ecsi_hard_ratio=args.ecsi_hard_ratio,
        ecsi_easy_ratio=args.ecsi_easy_ratio,
        ecsi_hard_gain_margin=args.ecsi_hard_gain_margin,
        ecsi_hard_gain_loss_weight=args.ecsi_hard_gain_loss_weight,
        ecsi_easy_identity_loss_weight=args.ecsi_easy_identity_loss_weight,
        ecsi_gate_margin=args.ecsi_gate_margin,
        ecsi_gate_margin_loss_weight=args.ecsi_gate_margin_loss_weight,
        ecsi_comp_margin=args.ecsi_comp_margin,
        ecsi_comp_margin_loss_weight=args.ecsi_comp_margin_loss_weight,
        ecsi_comp_aux_interval=args.ecsi_comp_aux_interval,
        ecsi_update_contrast_loss_weight=args.ecsi_update_contrast_loss_weight,
        ecsi_update_contrast_target_ratio=args.ecsi_update_contrast_target_ratio,
        ecsi_easy_update_cap_loss_weight=args.ecsi_easy_update_cap_loss_weight,
        ecsi_easy_update_cap_ratio=args.ecsi_easy_update_cap_ratio,
        debug_ecsi_mechanism=args.debug_ecsi_mechanism,
        debug_ecsi_mechanism_batches=args.debug_ecsi_mechanism_batches,
        srssn_ecsi_insert_position=args.srssn_ecsi_insert_position,
        srssn_ecsi_freeze_srssn=args.srssn_ecsi_freeze_srssn,
        srssn_ecsi_hidden_channels=args.srssn_ecsi_hidden_channels,
        srssn_ecsi_kernel_size=args.srssn_ecsi_kernel_size,
        srssn_ecsi_dilations=args.srssn_ecsi_dilations,
        srssn_ecsi_update_scale_min=args.srssn_ecsi_update_scale_min,
        srssn_ecsi_update_scale_max=args.srssn_ecsi_update_scale_max,
        srssn_ecsi_update_scale_init=args.srssn_ecsi_update_scale_init,
        srssn_ecsi_control_mode=args.srssn_ecsi_control_mode,
        srssn_selfcal_target_params=args.srssn_selfcal_target_params,
        srssn_selfcal_param_tolerance=args.srssn_selfcal_param_tolerance,
    )
    if args.model == "sti":
        configure_sti_config(config, args.sti_num_repeats)
    elif args.model == "ec_sti":
        configure_ec_sti_config(config)
    return config


def add_model_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="srssn",
        help="baseline=V0, sti=Shared Tail Iteration family, twostage=V1, srssn=V2, srssn_lite=custom V2-Lite, lite*=fixed V2-Lite experiments.",
    )
    parser.add_argument("--backbone", choices=["dprnn", "dptnet"], default="dprnn")
    parser.add_argument("--num-speakers", type=int, default=2)
    parser.add_argument("--coarse-channels", type=int, default=256)
    parser.add_argument("--coarse-kernel-size", type=int, default=16)
    parser.add_argument("--coarse-stride", type=int, default=8)
    parser.add_argument("--refine-channels", type=int, default=256)
    parser.add_argument("--refine-kernel-size", type=int, default=2)
    parser.add_argument("--refine-stride", type=int, default=1)
    parser.add_argument("--refine-groups", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--bottleneck-channels", type=int, default=64)
    parser.add_argument(
        "--lite-hidden-channels",
        type=int,
        default=0,
        help="Hidden channels inside the lightweight latent refiner; 0 uses bottleneck_channels.",
    )
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--num-blocks", type=int, default=6)
    parser.add_argument("--baseline-repeat-last-block", type=int, default=0)
    parser.add_argument(
        "--sti-shared-block-index",
        type=int,
        choices=[0, 1, 2, 3],
        default=3,
        help="Existing DPRNN block reused by STI/EC-STI repeats.",
    )
    parser.add_argument(
        "--sti-num-repeats",
        type=int,
        default=None,
        help="Shared Tail Iteration repeats. Required for --model sti; allowed values: 0, 1, 2.",
    )
    parser.add_argument("--ec-sti-gate-hidden", type=int, default=16)
    parser.add_argument("--ec-sti-gate-init-prob", type=float, default=0.95)
    parser.add_argument(
        "--ec-sti-conditioning",
        choices=["fixed", "state", "state_error"],
        default="state_error",
    )
    parser.add_argument("--ec-sti-alpha-range", type=float, default=0.5)
    parser.add_argument("--ecsi-num-repeats", type=int, choices=[0, 1, 2], default=1)
    parser.add_argument("--ecsi-hidden-channels", type=int, default=64)
    parser.add_argument("--ecsi-kernel-size", type=int, default=3)
    parser.add_argument("--ecsi-dilations", default="1,2,4")
    parser.add_argument("--ecsi-error-groups", type=int, default=1)
    parser.add_argument("--ecsi-consistency-lambda", type=float, default=0.5)
    parser.add_argument(
        "--ecsi-final-consistency-lambda", type=float, default=0.5
    )
    parser.add_argument(
        "--ecsi-consistency-warmup-epochs", type=int, default=5
    )
    parser.add_argument("--ecsi-freeze-trunk-epochs", type=int, default=3)
    parser.add_argument(
        "--ecsi-error-mode",
        choices=["analytic_only", "analytic_plus_learned"],
        default="analytic_only",
    )
    parser.add_argument("--ecsi-bypass", action="store_true")
    parser.add_argument("--ecsi-ablation", choices=["full", "no_error_map", "no_competition", "no_consistency"], default="full")
    parser.add_argument("--ecsi-return-diagnostics", action="store_true")
    parser.add_argument("--ecsi-update-scale-min", type=float, default=0.02)
    parser.add_argument("--ecsi-update-scale-max", type=float, default=0.20)
    parser.add_argument("--ecsi-update-scale-init", type=float, default=0.08)
    parser.add_argument(
        "--ecsi-update-mode",
        choices=["basic", "residual_calibrated"],
        default="basic",
    )
    parser.add_argument("--ecsi-hard-error-q", type=float, default=0.75)
    parser.add_argument("--ecsi-hard-loss-weight", type=float, default=0.05)
    parser.add_argument("--ecsi-update-budget-weight", type=float, default=0.01)
    parser.add_argument(
        "--ecsi-low-error-identity-weight", type=float, default=0.02
    )
    parser.add_argument("--ecsi-calibration-hidden", type=int, default=64)
    parser.add_argument("--ecsi-hard-gate-margin", type=float, default=0.05)
    parser.add_argument("--ecsi-difficulty-chunk-frames", type=int, default=25)
    parser.add_argument("--ecsi-hard-ratio", type=float, default=0.30)
    parser.add_argument("--ecsi-easy-ratio", type=float, default=0.30)
    parser.add_argument("--ecsi-hard-gain-margin", type=float, default=0.01)
    parser.add_argument("--ecsi-hard-gain-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--ecsi-easy-identity-loss-weight", type=float, default=0.0
    )
    parser.add_argument("--ecsi-gate-margin", type=float, default=0.10)
    parser.add_argument("--ecsi-gate-margin-loss-weight", type=float, default=0.0)
    parser.add_argument("--ecsi-comp-margin", type=float, default=0.005)
    parser.add_argument("--ecsi-comp-margin-loss-weight", type=float, default=0.0)
    parser.add_argument("--ecsi-comp-aux-interval", type=int, default=1)
    parser.add_argument(
        "--ecsi-update-contrast-loss-weight", type=float, default=0.0
    )
    parser.add_argument(
        "--ecsi-update-contrast-target-ratio", type=float, default=1.5
    )
    parser.add_argument(
        "--ecsi-easy-update-cap-loss-weight", type=float, default=0.0
    )
    parser.add_argument("--ecsi-easy-update-cap-ratio", type=float, default=0.8)
    parser.add_argument("--debug-ecsi-mechanism", action="store_true")
    parser.add_argument("--debug-ecsi-mechanism-batches", type=int, default=3)
    parser.add_argument(
        "--srssn-ecsi-insert-position",
        choices=["before_refine", "after_refine"],
        default="before_refine",
    )
    parser.add_argument(
        "--srssn-ecsi-freeze-srssn",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--srssn-ecsi-lr", type=float, default=1e-4)
    parser.add_argument("--srssn-ecsi-hidden-channels", type=int, default=64)
    parser.add_argument("--srssn-ecsi-kernel-size", type=int, default=3)
    parser.add_argument("--srssn-ecsi-dilations", default="1,2,4")
    parser.add_argument("--srssn-ecsi-update-scale-min", type=float, default=0.001)
    parser.add_argument("--srssn-ecsi-update-scale-max", type=float, default=0.08)
    parser.add_argument("--srssn-ecsi-update-scale-init", type=float, default=0.02)
    parser.add_argument(
        "--srssn-ecsi-control-mode",
        choices=["cscc", "self_calibration"],
        default="cscc",
        help="Use cross-speaker CSCC or speaker-wise SelfCal in SRSSN-ECSI.",
    )
    parser.add_argument("--srssn-selfcal-target-params", type=int, default=195524)
    parser.add_argument("--srssn-selfcal-param-tolerance", type=float, default=0.03)
    parser.add_argument("--srssn-ecsi-unfreeze-refine-tail-epoch", type=int, default=-1)
    parser.add_argument("--srssn-ecsi-unfreeze-refine-tail-blocks", type=int, default=0)
    parser.add_argument("--srssn-ecsi-refine-tail-lr", type=float, default=1e-5)
    parser.add_argument("--srssn-ecsi-refine-tail-weight-decay", type=float, default=0.0)
    parser.add_argument("--srssn-tailft-enable", action="store_true")
    parser.add_argument("--srssn-tailft-unfreeze-epoch", type=int, default=-1)
    parser.add_argument("--srssn-tailft-unfreeze-blocks", type=int, default=0)
    parser.add_argument("--srssn-tailft-lr", type=float, default=1e-5)
    parser.add_argument("--srssn-tailft-weight-decay", type=float, default=0.0)
    gate_detach = parser.add_mutually_exclusive_group()
    gate_detach.add_argument(
        "--ec-sti-gate-detach-input",
        dest="ec_sti_gate_detach_input",
        action="store_true",
        help="Detach EC-STI global statistics before the shared gate (default).",
    )
    gate_detach.add_argument(
        "--no-ec-sti-gate-detach-input",
        dest="ec_sti_gate_detach_input",
        action="store_false",
    )
    parser.set_defaults(ec_sti_gate_detach_input=True)
    parser.add_argument(
        "--multi-exit-block",
        type=int,
        default=3,
        help="Block index used by the early exit in the multiexit model.",
    )
    parser.add_argument(
        "--early-adapter-channels",
        type=int,
        default=0,
        help="Hidden channels of the residual adapter used only by multiexit early branch.",
    )
    parser.add_argument(
        "--branch-shared-blocks",
        type=int,
        default=2,
        help="Shared DPRNN block count in branch_multiexit.",
    )
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument(
        "--checkpoint-blocks",
        action="store_true",
        help="Use gradient checkpointing inside dual-path separator blocks.",
    )
    parser.add_argument(
        "--detach-refine",
        action="store_true",
        help="Detach coarse output before the refining stage during training.",
    )
    parser.add_argument(
        "--detach-coarse",
        action="store_true",
        help="Preferred alias for --detach-refine; saved in config as detach_coarse.",
    )
    parser.add_argument(
        "--fge-scales",
        default="",
        help="Preferred FGE scale field saved in checkpoints, e.g. 2,4,8.",
    )
    parser.add_argument(
        "--disable-gate",
        action="store_true",
        help="Use unweighted average fusion instead of gated FGE fusion.",
    )
    parser.add_argument(
        "--lite-scales",
        default="4",
        help="Comma-separated depthwise FGE kernel sizes for srssn_lite, e.g. 2,4,8.",
    )
    parser.add_argument(
        "--lite-refiner-type",
        choices=["fge", "temporal"],
        default="fge",
        help="Use direct FGE or downsampled temporal-context residual refinement.",
    )
    parser.add_argument("--lite-num-blocks", type=int, default=1)
    parser.add_argument(
        "--lite-temporal-downsample",
        type=int,
        default=1,
        help="Temporal downsampling factor inside latent refiner; 1 disables it.",
    )
    parser.add_argument("--lite-residual-scale", type=float, default=1.0)
    parser.add_argument(
        "--lite-refine-domain",
        choices=["waveform", "latent"],
        default="waveform",
        help="Refine coarse outputs in waveform domain or coarse latent domain.",
    )
    parser.add_argument(
        "--latent-mask-limit",
        type=float,
        default=0.5,
        help="Maximum magnitude of latent residual mask correction. Recommended range: 0.25 to 0.75.",
    )
    parser.add_argument(
        "--latent-refiner-rule",
        choices=["independent", "exchange"],
        default="independent",
        help="R0 independent latent residual or R1 exchange-only latent redistribution.",
    )
    parser.add_argument(
        "--latent-residual-mode",
        choices=["multiplicative", "hybrid"],
        default="multiplicative",
        help="Use multiplicative-only or hybrid additive-multiplicative latent refinement.",
    )
    parser.add_argument(
        "--latent-add-limit",
        type=float,
        default=0.25,
        help="Maximum additive latent correction in hybrid mode.",
    )
    parser.add_argument("--temporal-channels", type=int, default=64)
    parser.add_argument("--temporal-downsample", type=int, default=4)
    parser.add_argument("--temporal-blocks", type=int, default=4)
    parser.add_argument("--temporal-kernel-size", type=int, default=5)
    parser.add_argument("--temporal-dilations", default="1,2,4,8")
    parser.add_argument("--easr-hidden-channels", type=int, default=96)
    parser.add_argument("--easr-gate-hidden-channels", type=int, default=32)
    parser.add_argument("--easr-refiner-blocks", type=int, default=3)
    parser.add_argument("--easr-refiner-kernel-size", type=int, default=3)
    parser.add_argument("--easr-gate-chunk-frames", type=int, default=100)
    parser.add_argument("--easr-residual-limit", type=float, default=0.5)
    parser.add_argument("--easr-target-ratio", type=float, default=0.30)
    parser.add_argument("--easr-gate-label", default="waveform_l1_topk")
    parser.add_argument("--easr-gate-loss-weight", type=float, default=0.10)
    parser.add_argument("--easr-budget-loss-weight", type=float, default=0.10)
    parser.add_argument("--easr-mix-loss-weight", type=float, default=0.05)
    parser.add_argument("--easr-freeze-coarse-epochs", type=int, default=4)
    parser.add_argument(
        "--easr-coarse-unfreeze-scope",
        choices=["none", "decoder", "last_block", "last_block_decoder", "all"],
        default="none",
    )
    parser.add_argument("--debug-easr", action="store_true")
    parser.add_argument("--debug-easr-batches", type=int, default=3)
    parser.add_argument("--refiner-window-ms", type=float, default=100.0)
    parser.add_argument("--refiner-hop-ratio", type=float, default=1.0)
    parser.add_argument("--refiner-context-ms", type=float, default=50.0)
    parser.add_argument("--refiner-hidden-channels", type=int, default=64)
    parser.add_argument("--refiner-num-blocks", type=int, default=3)
    parser.add_argument("--refiner-kernel-size", type=int, default=5)
    parser.add_argument("--refiner-dilations", default="1,2,4")
    parser.add_argument(
        "--refiner-norm",
        choices=["rms", "layer", "none"],
        default="rms",
    )
    parser.add_argument(
        "--refiner-execution",
        choices=["dense", "sparse"],
        default="dense",
    )
    parser.add_argument("--refiner-budget", type=float, default=1.0)
    parser.add_argument(
        "--scale-correct-final",
        action="store_true",
        help="Project Lite final output back to the coarse output energy scale.",
    )
    parser.add_argument(
        "--use-orthogonal-residual",
        action="store_true",
        help="Remove the residual component parallel to coarse output in SRSSNLite.",
    )
    parser.add_argument("--orthogonal-residual-scale", type=float, default=0.1)
    parser.add_argument(
        "--debug-residual",
        action="store_true",
        help="Print Lite residual RMS diagnostics during evaluation/validation.",
    )
    parser.add_argument("--debug-residual-batches", type=int, default=5)
    parser.add_argument("--sample-rate", type=int, default=8000)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")


def save_checkpoint(
    path,
    model,
    config: ModelConfig,
    kind: str,
    epoch=None,
    best_metric=None,
    extra_config=None,
    optimizer=None,
    scaler=None,
    scheduler=None,
    global_step=None,
    history_rows=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config_dict = {}
    if extra_config:
        config_dict.update(_checkpoint_safe_config(extra_config))
    config_dict.update(_checkpoint_safe_config(config.to_dict()))
    payload = {
        "kind": kind,
        "config": config_dict,
        "state_dict": model.state_dict(),
    }
    if epoch is not None:
        payload["epoch"] = int(epoch)
    if best_metric is not None:
        payload["best_metric"] = float(best_metric)
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if global_step is not None:
        payload["global_step"] = int(global_step)
    if history_rows is not None:
        payload["history_rows"] = list(history_rows)

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _checkpoint_safe_config(config):
    safe = {}
    for key, value in dict(config).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
        elif isinstance(value, (list, tuple)):
            safe[key] = list(value)
        else:
            safe[key] = str(value)
    return safe


def load_checkpoint(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    fields = ModelConfig.__dataclass_fields__
    config_values = {
        key: value for key, value in ckpt["config"].items() if key in fields
    }
    if ckpt.get("kind") == "ecsi":
        config_values.setdefault("ecsi_error_mode", "analytic_plus_learned")
        config_values.setdefault(
            "ecsi_final_consistency_lambda",
            config_values.get("ecsi_consistency_lambda", 0.5),
        )
    config = ModelConfig(**config_values)
    model = build_model(ckpt["kind"], config)
    model.load_state_dict(ckpt["state_dict"])
    return model, config, ckpt["kind"]


def load_srssn_into_srssn_ecsi(model, checkpoint_path, map_location="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if checkpoint.get("kind") != "srssn":
        raise ValueError(
            "SRSSN-ECSI initialization requires a srssn checkpoint, got "
            f"{checkpoint.get('kind')}"
        )
    source = checkpoint["state_dict"]
    target = model.state_dict()
    missing = sorted(set(target) - set(source))
    unexpected = sorted(set(source) - set(target))
    shape_mismatch = sorted(
        key
        for key in set(source) & set(target)
        if tuple(source[key].shape) != tuple(target[key].shape)
    )
    bad_missing = [key for key in missing if not key.startswith("ecsi_block.")]
    if unexpected or bad_missing or shape_mismatch:
        raise RuntimeError(
            "SRSSN-ECSI initialization failed: "
            f"unexpected={unexpected}, bad_missing={bad_missing}, "
            f"shape_mismatch={shape_mismatch}"
        )
    result = model.load_state_dict(source, strict=False)
    bad_runtime_missing = [
        key for key in result.missing_keys if not key.startswith("ecsi_block.")
    ]
    if result.unexpected_keys or bad_runtime_missing:
        raise RuntimeError(
            "SRSSN-ECSI load_state_dict failed: "
            f"unexpected={result.unexpected_keys}, "
            f"bad_missing={bad_runtime_missing}"
        )
    return {
        "loaded_tensor_count": len(source),
        "missing_ecsi_tensor_count": len(result.missing_keys),
        "missing_ecsi_keys": list(result.missing_keys),
    }


def _sti_source_structure(config_dict):
    unique_blocks = int(config_dict.get("unique_dprnn_blocks") or config_dict.get("num_blocks", 0))
    repeats = int(
        config_dict.get("sti_num_repeats")
        or config_dict.get("baseline_repeat_last_block", 0)
    )
    total = int(config_dict.get("total_dprnn_executions") or unique_blocks + repeats)
    return unique_blocks, repeats, total


def load_sti_into_ec_sti(model, checkpoint_path, map_location="cpu"):
    """Strictly load every STI-2 tensor while allowing only new gate keys."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if checkpoint.get("kind") not in {"sti", "baseline"}:
        raise ValueError("EC-STI initialization requires an STI/baseline checkpoint")
    config_dict = checkpoint.get("config", {})
    unique_blocks, repeats, total = _sti_source_structure(config_dict)
    if (unique_blocks, repeats, total) != (4, 2, 6):
        raise ValueError(
            "EC-STI source must be STI-2 with structure (4, 2, 6), got "
            f"({unique_blocks}, {repeats}, {total})"
        )

    source = checkpoint["state_dict"]
    target = model.state_dict()
    gate_keys = {key for key in target if key.startswith("ec_sti_gate.")}
    non_gate_keys = set(target) - gate_keys
    missing_non_gate = sorted(non_gate_keys - set(source))
    unexpected = sorted(set(source) - non_gate_keys)
    shape_mismatch = sorted(
        key
        for key in non_gate_keys & set(source)
        if target[key].shape != source[key].shape
    )
    if missing_non_gate or unexpected or shape_mismatch:
        raise RuntimeError(
            "EC-STI strict-except-gate load failed: "
            f"missing_non_gate={missing_non_gate}, unexpected={unexpected}, "
            f"shape_mismatch={shape_mismatch}"
        )
    result = model.load_state_dict(source, strict=False)
    missing_gate = sorted(result.missing_keys)
    if set(missing_gate) != gate_keys or result.unexpected_keys:
        raise RuntimeError(
            "EC-STI strict-except-gate invariant failed: "
            f"missing_gate={missing_gate}, unexpected={result.unexpected_keys}"
        )
    return {
        "missing_gate_keys": missing_gate,
        "unexpected_keys": [],
        "shape_mismatch": [],
        "source_unique_blocks": unique_blocks,
        "source_repeats": repeats,
        "source_total_executions": total,
    }


def load_b4_into_ecsi(model, checkpoint_path, map_location="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if checkpoint.get("kind") != "baseline":
        raise ValueError("ECSI partial initialization requires a baseline B4 checkpoint")
    source_config = checkpoint.get("config", {})
    if source_config.get("backbone") != "dprnn" or int(
        source_config.get("num_blocks", 0)
    ) != 4:
        raise ValueError(
            "ECSI partial initialization requires a four-block DPRNN baseline "
            f"checkpoint, got backbone={source_config.get('backbone')}, "
            f"num_blocks={source_config.get('num_blocks')}"
        )
    source = checkpoint["state_dict"]
    target = model.state_dict()
    required = {key for key in target if not key.startswith("ecsi_block.")}
    intentionally_skipped = sorted(
        key for key in source if key.startswith("separator.blocks.3.")
    )
    source_usable = {key: value for key, value in source.items() if key in required}
    missing = sorted(required - set(source_usable))
    mismatch = sorted(
        key for key in required & set(source_usable) if target[key].shape != source_usable[key].shape
    )
    unexpected = sorted(set(source) - required - set(intentionally_skipped))
    if missing or mismatch or unexpected:
        raise RuntimeError(
            "ECSI B4 initialization failed: "
            f"missing={missing}, shape_mismatch={mismatch}, unexpected={unexpected}"
        )
    result = model.load_state_dict(source_usable, strict=False)
    new_ecsi = sorted(key for key in result.missing_keys if key.startswith("ecsi_block."))
    if set(result.missing_keys) != set(new_ecsi) or result.unexpected_keys:
        raise RuntimeError("ECSI partial-load invariant failed")
    return {
        "loaded_keys": len(source_usable),
        "loaded_prefixes": ["encoder", "separator.norm/bottleneck/blocks.0:2/mask", "decoder"],
        "intentionally_skipped_keys": intentionally_skipped,
        "new_ecsi_keys": new_ecsi,
        "new_ecsi_parameters": sum(p.numel() for p in model.ecsi_block.parameters()),
    }


def load_baseline_into_ecsi(model, checkpoint_path, map_location="cpu"):
    """Load a structurally identical B3 baseline trunk into ECSI."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if checkpoint.get("kind") != "baseline":
        raise ValueError(
            "--ecsi-init-from-baseline requires a baseline checkpoint, got "
            f"{checkpoint.get('kind')!r}"
        )
    source_config = checkpoint.get("config", {})
    if source_config.get("backbone") != "dprnn" or int(
        source_config.get("num_blocks", 0)
    ) != 3:
        raise ValueError(
            "ECSI baseline preservation requires a three-block DPRNN baseline; "
            f"got backbone={source_config.get('backbone')!r}, "
            f"num_blocks={source_config.get('num_blocks')!r}"
        )

    critical_fields = (
        "num_speakers",
        "coarse_channels",
        "coarse_kernel_size",
        "coarse_stride",
        "chunk_size",
        "bottleneck_channels",
        "hidden_channels",
        "num_blocks",
        "baseline_repeat_last_block",
        "nhead",
    )
    current_config = model.config.to_dict()
    config_mismatch = [
        f"{key}: checkpoint={source_config.get(key)!r}, "
        f"current={current_config.get(key)!r}"
        for key in critical_fields
        if source_config.get(key) != current_config.get(key)
    ]

    source = checkpoint.get("state_dict", {})
    target = model.state_dict()
    required = {key for key in target if not key.startswith("ecsi_block.")}
    missing = sorted(required - set(source))
    unexpected = sorted(set(source) - required)
    shape_mismatch = sorted(
        f"{key}: checkpoint={tuple(source[key].shape)}, "
        f"current={tuple(target[key].shape)}"
        for key in required & set(source)
        if source[key].shape != target[key].shape
    )
    if config_mismatch or missing or unexpected or shape_mismatch:
        raise RuntimeError(
            "ECSI B3 baseline initialization failed: "
            f"config_mismatch={config_mismatch}, missing={missing}, "
            f"unexpected={unexpected}, shape_mismatch={shape_mismatch}"
        )

    merged = dict(target)
    merged.update({key: source[key] for key in required})
    model.load_state_dict(merged, strict=True)

    categories = {
        "encoder": [key for key in required if key.startswith("encoder.")],
        "separator": [
            key
            for key in required
            if key.startswith("separator.")
            and not key.startswith(("separator.prelu.", "separator.mask."))
        ],
        "projection": [
            key
            for key in required
            if key.startswith(("separator.prelu.", "separator.mask."))
        ],
        "decoder": [key for key in required if key.startswith("decoder.")],
    }
    return {
        "loaded_tensor_count": len(required),
        "missing_keys": [],
        "unexpected_keys": [],
        "shape_mismatches": [],
        "loaded_encoder_count": len(categories["encoder"]),
        "loaded_separator_count": len(categories["separator"]),
        "loaded_projection_count": len(categories["projection"]),
        "loaded_decoder_count": len(categories["decoder"]),
        "new_ecsi_parameters": sum(
            parameter.numel() for parameter in model.ecsi_block.parameters()
        ),
    }


def load_baseline_into_coarse(model, checkpoint_path, map_location="cpu"):
    checkpoint_path = Path(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location=map_location)
    if ckpt.get("kind") != "baseline":
        raise ValueError(
            f"{checkpoint_path} is a {ckpt.get('kind')} checkpoint, not a baseline checkpoint"
        )
    mapped = {}
    prefixes = {
        "encoder.": "coarse_encoder.",
        "separator.": "coarse_separator.",
        "decoder.": "coarse_decoder.",
    }
    for key, value in ckpt["state_dict"].items():
        for source_prefix, target_prefix in prefixes.items():
            if key.startswith(source_prefix):
                mapped[target_prefix + key[len(source_prefix) :]] = value
                break
    if not mapped:
        raise ValueError(f"No baseline weights were found in {checkpoint_path}")
    result = model.load_state_dict(mapped, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(
            "Unexpected keys while loading baseline into coarse stage: "
            + ", ".join(result.unexpected_keys)
        )
    return len(mapped)


def load_baseline_into_local_refiner(model, checkpoint_path, map_location="cpu"):
    """Strictly map every B4 base tensor into an S31 local refiner model."""
    checkpoint_path = Path(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location=map_location)
    if ckpt.get("kind") != "baseline":
        raise ValueError(
            f"{checkpoint_path} is a {ckpt.get('kind')} checkpoint, not baseline"
        )
    prefixes = {
        "encoder.": "coarse_encoder.",
        "separator.": "coarse_separator.",
        "decoder.": "coarse_decoder.",
    }
    mapped = {}
    for key, value in ckpt["state_dict"].items():
        for source_prefix, target_prefix in prefixes.items():
            if key.startswith(source_prefix):
                mapped[target_prefix + key[len(source_prefix) :]] = value
                break

    target_state = model.state_dict()
    expected = {
        key
        for key in target_state
        if key.startswith(
            ("coarse_encoder.", "coarse_separator.", "coarse_decoder.")
        )
    }
    missing = sorted(expected - set(mapped))
    unexpected = sorted(set(mapped) - expected)
    shape_mismatch = sorted(
        key
        for key in expected & set(mapped)
        if target_state[key].shape != mapped[key].shape
    )
    if missing or unexpected or shape_mismatch:
        raise RuntimeError(
            "S31 B4 initialization is not structurally exact: "
            f"missing={missing}, unexpected={unexpected}, "
            f"shape_mismatch={shape_mismatch}"
        )
    result = model.load_state_dict(mapped, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(
            "Unexpected S31 B4 initialization keys: "
            + ", ".join(result.unexpected_keys)
        )
    return len(mapped)


def set_coarse_trainable(model, trainable: bool, scope: str = "all"):
    scopes = {
        "all": [
            "coarse_encoder",
            "coarse_separator",
            "coarse_decoder",
        ],
        "decoder": [
            "coarse_decoder",
        ],
    }
    if scope not in scopes:
        raise ValueError(f"Unknown coarse scope: {scope}")

    changed = 0
    for name in scopes[scope]:
        module = getattr(model, name, None)
        if module is None:
            continue

        for parameter in module.parameters():
            parameter.requires_grad = trainable
            changed += 1
    return changed
